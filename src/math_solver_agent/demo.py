from collections.abc import AsyncGenerator
from typing import Any

from .adapters import ModelEnd
from .events import Delta, PythonExecutionResult, SolverError
from .solver import MathSolverAgent

DEMO_QUESTION = "解方程 2x + 3 = 11"


class _DemoModel:
    async def complete(self, prompt: str, context: dict[str, Any]) -> str:
        return "```python\nprint((11 - 3) // 2)\n```"

    async def stream(
        self, prompt: str, context: dict[str, Any]
    ) -> AsyncGenerator[Delta | ModelEnd, None]:
        if context["question"] != DEMO_QUESTION:
            raise SolverError(f"模拟模式使用固定题目「{DEMO_QUESTION}」。")
        yield Delta("1. 两边减去 3，得到 $2x = 8$。\n")
        yield Delta("2. 两边除以 2，得到 **$x = 4$**。\n")
        yield ModelEnd("stop")


class _DemoSandbox:
    async def run(self, code: str) -> PythonExecutionResult:
        return PythonExecutionResult(status="success", stdout="4\n", exit_code=0)


def demo_agent() -> MathSolverAgent:
    """使用固定的模型和沙盒响应演示同一个解题流程。"""
    return MathSolverAgent(_DemoModel(), _DemoSandbox())
