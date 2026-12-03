# Math Solver Agent

一个独立的数学解题 Python 库和命令行工具。模型先生成计算或验算用的 Python 代码，SandboxFusion
负责执行，随后模型根据执行结果流式输出中文解题步骤和答案。每道题是一次独立请求，进程内的
执行结果会作为这道题的上下文。

## 安装与离线演示

需要 Python 3.11 或更新版本。在 macOS 终端进入项目目录后执行下面的命令。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
math-solver-agent --mock "解方程 2x + 3 = 11"
```

模拟模式使用这道固定题目，演示从 Python 执行事件到解题正文的流程。模拟运行无需模型 API Key
或沙盒，命令会标出使用的是固定响应。

## 连接真实模型和沙盒

设置以下环境变量。模型服务需提供 OpenAI 兼容的聊天补全接口和 SSE 流式响应。

| 变量 | 用途 |
| --- | --- |
| `MATH_MODEL_BASE_URL` | 模型基础地址，例如 `https://aihubmix.com/v1`。程序会追加 `/chat/completions`。 |
| `MATH_MODEL_ID` | 供应商提供的模型 ID。 |
| `MATH_MODEL_API_KEY` | 该平台的 API Key。无鉴权的服务可留空。 |
| `SANDBOX_FUSION_URL` | 已启动的 SandboxFusion 基础地址，例如 `http://127.0.0.1:8080`。程序会追加 `/run_code`。 |

首次配置可以复制 `.env.example` 为 `.env` 并填值。命令行读取当前进程的环境变量，运行前把
`.env` 加载到当前 shell。

```bash
set -a
source .env
set +a
math-solver-agent "一个直角三角形的两条直角边分别长 6 和 8，斜边多长？"
```

程序把生成代码交给独立的 SandboxFusion 执行。部署沙盒时应让执行环境与本机、模型密钥和其他
业务数据隔离。沙盒缺失、不可用或两次尝试失败时，仍可得到文字解答，状态会显示「未通过 Python
验证」。执行成功表示脚本运行并输出了结果，结果是否符合题意仍需结合解答判断。
[SandboxFusion 执行接口](https://bytedance.github.io/SandboxFusion/zh-Hans/docs/api/run-code-run-code-post/)

命令行将解答正文写到 stdout，将执行状态和错误写到 stderr。按 `Ctrl+C` 可取消。配置错误、
超时或流中断返回非零状态，流中断前已输出的文字仍可查看。

| 常见提示 | 检查项 |
| --- | --- |
| 请配置模型地址或 ID | 确认已在运行命令的 shell 中加载环境变量。 |
| 模型服务返回 HTTP 401 或 403 | 核对 API Key、模型权限和服务地址。 |
| 沙盒不可用 | 检查当前机器能否访问已配置的 SandboxFusion 地址。 |
| 模型未返回 SSE 流式解答 | 确认所选模型以及中间代理支持流式聊天补全。 |

## 在 Python 中调用

```python
import asyncio
import os
from contextlib import aclosing

from math_solver_agent import Delta, Done, MathSolverAgent


async def main():
    async with MathSolverAgent.connect(
        base_url=os.environ["MATH_MODEL_BASE_URL"],
        model_id=os.environ["MATH_MODEL_ID"],
        api_key=os.environ.get("MATH_MODEL_API_KEY"),
        sandbox_url=os.environ.get("SANDBOX_FUSION_URL") or None,
    ) as agent:
        async with aclosing(agent.solve("计算 1 到 100 的整数和")) as events:
            async for event in events:
                if isinstance(event, Delta):
                    print(event.text, end="", flush=True)
                elif isinstance(event, Done):
                    print(f"\nPython 状态 {event.python_status}")


asyncio.run(main())
```

事件还包括 `PythonStart` 和 `PythonResult`，分别提供待执行代码和沙盒结果。
`Done.python_status` 的取值为 `executed`、`unverified` 和 `skipped`。
配置无效、解答失败或超时会抛出 `SolverError`。提前停止迭代时可用 `aclosing` 释放当前请求，
也可以取消消费事件的异步任务。

## 测试

在虚拟环境中运行。

```bash
python -m unittest discover -s tests -v
```

自动测试通过模拟 HTTP 响应检查模型、沙盒和流式协议，真实联调使用你自己的模型和沙盒配置。

## 许可证

[MIT](LICENSE)
