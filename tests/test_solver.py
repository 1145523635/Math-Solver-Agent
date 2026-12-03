import asyncio
import json
import unittest
from contextlib import aclosing
from unittest.mock import patch

import httpx

from math_solver_agent import Delta, Done, MathSolverAgent, PythonResult, SolverError
from math_solver_agent.adapters import OpenAICompatibleModel, SandboxFusion

QUESTION = "解方程 2x + 3 = 11"
CODE = "```python\nprint(4)\n```"


def _frame(text: str = "", reason: str | None = None) -> bytes:
    chunk = {"choices": [{"delta": {"content": text}, "finish_reason": reason}]}
    return b"data: " + json.dumps(chunk, ensure_ascii=False).encode() + b"\r\n\r\n"


def _answer() -> bytes:
    return _frame("答案是 $x=4$。") + _frame(reason="stop") + b"data: [DONE]\r\n\r\n"


def _execution(stdout: str = "4\n", stderr: str = "", *, exit_code: int = 0) -> dict:
    return {
        "status": "Success" if exit_code == 0 else "Failed",
        "run_result": {
            "status": "Finished" if exit_code == 0 else "Error",
            "stdout": stdout,
            "stderr": stderr,
            "return_code": exit_code,
            "execution_time": 0.012,
        },
    }


class _Stream(httpx.AsyncByteStream):
    def __init__(self, body: bytes, *, block: bool = False) -> None:
        self.body = body
        self.block = block
        self.waiting = asyncio.Event()
        self.closed = False

    async def __aiter__(self):
        for start in range(0, len(self.body), 5):
            yield self.body[start : start + 5]
        if self.block:
            self.waiting.set()
            await asyncio.Event().wait()

    async def aclose(self) -> None:
        self.closed = True


class SolverTest(unittest.IsolatedAsyncioTestCase):
    def make_agent(self, *, code=None, runs=None, stream=None, sandbox=True):
        model_replies = iter([CODE] if code is None else code)
        sandbox_replies = iter([_execution()] if runs is None else runs)
        contexts: list[dict] = []
        scripts: list[dict] = []
        upstream = stream if stream is not None else _Stream(_answer())

        async def request_handler(request: httpx.Request) -> httpx.Response:
            data = json.loads(request.content)
            if str(request.url) == "https://model.example/v1/chat/completions":
                self.assertEqual(request.headers["Authorization"], "Bearer demo-key")
                self.assertEqual(data["model"], "demo-model")
                contexts.append(json.loads(data["messages"][1]["content"]))
                if data["stream"]:
                    return httpx.Response(
                        200, stream=upstream, headers={"Content-Type": "text/event-stream"}
                    )
                return httpx.Response(
                    200,
                    json={
                        "choices": [
                            {
                                "message": {"content": next(model_replies)},
                                "finish_reason": "stop",
                            },
                        ],
                    },
                )
            self.assertEqual(str(request.url), "http://sandbox.example/run_code")
            self.assertNotIn("Authorization", request.headers)
            self.assertEqual(data["language"], "python")
            self.assertEqual(data["run_timeout"], 10)
            scripts.append(data)
            result = next(sandbox_replies)
            return httpx.Response(503) if result is None else httpx.Response(200, json=result)

        client = httpx.AsyncClient(transport=httpx.MockTransport(request_handler))
        self.addAsyncCleanup(client.aclose)
        model = OpenAICompatibleModel(
            client, base_url="https://model.example/v1/", model_id="demo-model", api_key="demo-key"
        )
        executor = SandboxFusion(client, base_url="http://sandbox.example") if sandbox else None
        return MathSolverAgent(model, executor), contexts, scripts

    async def test_sandbox_result_enters_final_model_context(self):
        stream = _Stream(_answer())
        agent, contexts, scripts = self.make_agent(stream=stream)
        events = [event async for event in agent.solve(QUESTION)]
        self.assertEqual([e.event for e in events], ["python_start", "python_result", "delta", "done"])
        self.assertEqual(events[2], Delta("答案是 $x=4$。"))
        self.assertEqual(events[-1], Done("stop", "executed"))
        self.assertEqual(scripts[0]["code"], "print(4)")
        self.assertEqual(contexts[0], {"question": QUESTION, "executions": []})
        self.assertEqual(contexts[1]["executions"][0]["result"]["stdout"], "4\n")
        self.assertTrue(stream.closed)

    async def test_repair_uses_previous_code_and_error(self):
        agent, contexts, scripts = self.make_agent(
            code=["```python\nprint(x)\n```", CODE],
            runs=[_execution("", "NameError", exit_code=1), _execution()],
        )
        events = [event async for event in agent.solve(QUESTION)]
        results = [event for event in events if isinstance(event, PythonResult)]
        self.assertEqual([event.attempt for event in results], [1, 2])
        self.assertEqual([event.result.status for event in results], ["failed", "success"])
        self.assertEqual([script["code"] for script in scripts], ["print(x)", "print(4)"])
        repair = contexts[1]["executions"][0]
        self.assertEqual(repair["code"], "print(x)")
        self.assertEqual(repair["result"]["stderr"], "NameError")
        self.assertEqual(len(contexts[2]["executions"]), 2)

    async def test_two_failed_runs_still_stream_answer(self):
        failure = _execution("", "Error", exit_code=1)
        agent, contexts, scripts = self.make_agent(code=[CODE, CODE], runs=[failure, failure])
        events = [event async for event in agent.solve(QUESTION)]
        self.assertEqual(len(scripts), 2)
        self.assertEqual(contexts[-1]["python_status"], "unverified")
        self.assertEqual(events[-1], Done("stop", "unverified"))

    async def test_sandbox_unavailable_falls_back_without_retry(self):
        agent, contexts, scripts = self.make_agent(runs=[None])
        events = [event async for event in agent.solve(QUESTION)]
        self.assertEqual(len(scripts), 1)
        self.assertEqual(contexts[-1]["executions"][0]["result"]["status"], "unavailable")
        self.assertEqual(events[-1], Done("stop", "unverified"))

    async def test_sandbox_timeout_can_be_retried(self):
        timeout = _execution("", exit_code=124)
        timeout["run_result"]["status"] = "TimeLimitExceeded"
        agent, contexts, _ = self.make_agent(code=[CODE, CODE], runs=[timeout, _execution()])
        events = [event async for event in agent.solve(QUESTION)]
        self.assertEqual(contexts[1]["executions"][0]["result"]["status"], "timeout")
        self.assertEqual(events[-1], Done("stop", "executed"))

    async def test_no_sandbox_uses_model_for_answer_only(self):
        agent, contexts, scripts = self.make_agent(sandbox=False)
        events = [event async for event in agent.solve(QUESTION)]
        self.assertEqual([event.event for event in events], ["delta", "done"])
        self.assertEqual(contexts, [{"question": QUESTION, "executions": [], "python_status": "unverified"}])
        self.assertEqual(scripts, [])

    async def test_model_can_skip_execution(self):
        agent, contexts, scripts = self.make_agent(code=["NO_PYTHON"])
        events = [event async for event in agent.solve("你好")]
        self.assertEqual(scripts, [])
        self.assertEqual(contexts[-1]["python_status"], "skipped")
        self.assertEqual(events[-1], Done("stop", "skipped"))

    async def test_incomplete_and_oversized_code_are_never_sent_to_sandbox(self):
        agent, _, scripts = self.make_agent(
            code=["```python\nprint(4)", f"```python\n{'x' * 8193}\n```"]
        )
        events = [event async for event in agent.solve(QUESTION)]
        self.assertEqual(scripts, [])
        self.assertEqual(events[-1], Done("stop", "unverified"))

    async def test_stdout_and_stderr_are_independently_limited(self):
        agent, contexts, _ = self.make_agent(runs=[_execution("解" * 2000, "!" * 5000)])
        events = [event async for event in agent.solve(QUESTION)]
        result = events[1].result
        self.assertLessEqual(len(result.stdout.encode()), 4096)
        self.assertEqual(result.stdout, "解" * 1365)
        self.assertEqual(result.stderr, "!" * 4096)
        self.assertTrue(result.truncated)
        self.assertTrue(contexts[-1]["executions"][0]["result"]["truncated"])

    async def test_disconnect_preserves_delta_and_errors_without_done(self):
        stream = _Stream(_frame("开头") + _frame(reason="stop"))
        agent, _, _ = self.make_agent(stream=stream, sandbox=False)
        async with aclosing(agent.solve(QUESTION)) as events:
            self.assertEqual(await anext(events), Delta("开头"))
            with self.assertRaisesRegex(SolverError, "完成前中断"):
                await anext(events)
        self.assertTrue(stream.closed)

    async def test_output_limit_is_reported_as_length(self):
        stream = _Stream(_frame("部分正文", "length") + b"data: [DONE]\r\n\r\n")
        agent, _, _ = self.make_agent(stream=stream, sandbox=False)
        events = [event async for event in agent.solve(QUESTION)]
        self.assertEqual(events, [Delta("部分正文"), Done("length", "unverified")])

    async def test_cancel_closes_upstream_response(self):
        stream = _Stream(_frame("开头"), block=True)
        agent, _, _ = self.make_agent(stream=stream, sandbox=False)

        async def consume():
            async with aclosing(agent.solve(QUESTION)) as events:
                return [event async for event in events]

        task = asyncio.create_task(consume())
        await asyncio.wait_for(stream.waiting.wait(), timeout=1)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertTrue(stream.closed)

    async def test_total_timeout_closes_upstream_response(self):
        stream = _Stream(_frame("开头"), block=True)
        agent, _, _ = self.make_agent(stream=stream, sandbox=False)
        with patch("math_solver_agent.solver.TOTAL_TIMEOUT", 0.05):
            async with aclosing(agent.solve(QUESTION)) as events:
                self.assertEqual(await anext(events), Delta("开头"))
                with self.assertRaisesRegex(SolverError, "解题超时"):
                    await anext(events)
        self.assertTrue(stream.closed)

    async def test_input_validation_precedes_network_calls(self):
        agent, contexts, scripts = self.make_agent()
        for question in (" \t ", "x" * 2001):
            with self.subTest(length=len(question)), self.assertRaises(SolverError):
                await anext(agent.solve(question))
        self.assertEqual(contexts, [])
        self.assertEqual(scripts, [])
