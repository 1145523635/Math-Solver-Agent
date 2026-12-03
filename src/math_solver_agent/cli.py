import argparse
import asyncio
import os
import sys
from contextlib import aclosing

from .demo import DEMO_QUESTION, demo_agent
from .events import Delta, Done, PythonResult, SolverError
from .solver import MathSolverAgent

_PYTHON_LABELS = {
    "executed": "Python 已执行并输出结果",
    "unverified": "未通过 Python 验证",
    "skipped": "本题已跳过 Python 执行",
}
_EXECUTION_LABELS = {
    "success": "成功",
    "failed": "失败",
    "timeout": "超时",
    "unavailable": "沙盒不可用",
}


async def _print_answer(agent: MathSolverAgent, question: str) -> None:
    """正文写入 stdout，执行状态写入 stderr。"""
    has_text = False
    ends_with_newline = True
    try:
        async with aclosing(agent.solve(question)) as events:
            async for event in events:
                if isinstance(event, Delta):
                    # 忽略模型输出中的终端控制字符。
                    text = "".join(char for char in event.text if char.isprintable() or char in "\n\t")
                    if text:
                        print(text, end="", flush=True)
                        has_text = True
                        ends_with_newline = text.endswith("\n")
                elif isinstance(event, PythonResult):
                    label = _EXECUTION_LABELS[event.result.status]
                    print(f"Python 第 {event.attempt} 次执行{label}", file=sys.stderr)
                elif isinstance(event, Done):
                    print(_PYTHON_LABELS[event.python_status], file=sys.stderr)
                    if event.reason == "length":
                        print("解答已达到模型输出上限。", file=sys.stderr)
    finally:
        if has_text and not ends_with_newline:
            print(flush=True)


async def _run(question: str, mock: bool) -> None:
    if mock:
        if question.strip() != DEMO_QUESTION:
            raise SolverError(f"模拟模式使用固定题目「{DEMO_QUESTION}」。")
        print("模拟模式，模型和沙盒响应均为固定示例。", file=sys.stderr)
        await _print_answer(demo_agent(), question)
        return

    base_url = os.environ.get("MATH_MODEL_BASE_URL", "").strip()
    if not base_url:
        raise SolverError("请配置 MATH_MODEL_BASE_URL。")
    async with MathSolverAgent.connect(
        base_url=base_url,
        model_id=os.environ.get("MATH_MODEL_ID", ""),
        api_key=os.environ.get("MATH_MODEL_API_KEY", "").strip() or None,
        sandbox_url=os.environ.get("SANDBOX_FUSION_URL", "").strip() or None,
    ) as agent:
        await _print_answer(agent, question)


def main() -> int:
    parser = argparse.ArgumentParser(description="使用模型和 Python 沙盒分步解答数学题。")
    parser.add_argument("question", help="数学题目")
    parser.add_argument("--mock", action="store_true", help="离线运行固定示例")
    args = parser.parse_args()
    try:
        asyncio.run(_run(args.question, args.mock))
    except SolverError as error:
        print(f"解题失败。{error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("已取消解题。", file=sys.stderr)
        return 130
    return 0
