import asyncio
import json
from collections.abc import AsyncGenerator, AsyncIterator
from dataclasses import dataclass
from typing import Any, Literal
from urllib.parse import urlsplit

import httpx

from .events import Delta, PythonExecutionResult, RunStatus, SolverError

MAX_MODEL_RESPONSE_BYTES = 1024 * 1024
MAX_SANDBOX_RESPONSE_BYTES = 128 * 1024
MAX_OUTPUT_BYTES = 4 * 1024
SANDBOX_RUN_TIMEOUT = 10
SANDBOX_HTTP_TIMEOUT = 15


@dataclass(frozen=True, slots=True)
class ModelEnd:
    reason: Literal["stop", "length"]


def _endpoint(base_url: str, path: str) -> str:
    """把部署配置的基础地址拼成固定接口地址。"""
    base_url = base_url.strip().rstrip("/")
    try:
        url = urlsplit(base_url)
        if (
            url.scheme in {"http", "https"}
            and url.hostname
            and url.username is None
            and url.password is None
            and not url.query
            and not url.fragment
        ):
            return str(httpx.URL(f"{url.geturl()}/{path}"))
    except (ValueError, httpx.InvalidURL):
        pass
    raise SolverError("请配置有效的 HTTP(S) 基础地址，地址中不能包含凭证、查询参数或片段。")


async def _read_json(response: httpx.Response, limit: int) -> dict[str, Any]:
    """限制 JSON 响应大小，只接受对象。"""
    body = bytearray()
    async for chunk in response.aiter_bytes():
        if len(body) + len(chunk) > limit:
            raise ValueError("响应超过大小限制")
        body.extend(chunk)
    data = json.loads(body)
    if not isinstance(data, dict):
        raise ValueError("响应不是 JSON 对象")
    return data


async def _sse_data(response: httpx.Response) -> AsyncIterator[bytes]:
    """按空行分隔事件，兼容 CRLF 和跨网络分片的 UTF-8 文本。"""
    pending = b""
    fields: list[bytes] = []
    received = 0
    async for chunk in response.aiter_bytes():
        received += len(chunk)
        if received > MAX_MODEL_RESPONSE_BYTES:
            raise SolverError("模型流式响应超过大小限制。")
        *lines, pending = (pending + chunk).split(b"\n")
        for line in lines:
            line = line.removesuffix(b"\r")
            if not line:
                if fields:
                    yield b"\n".join(fields)
                    fields.clear()
            elif line.startswith(b"data:"):
                fields.append(line[5:].removeprefix(b" "))


class OpenAICompatibleModel:
    """使用部署者指定的模型处理脚本生成和流式解答。"""

    def __init__(
        self,
        client: httpx.AsyncClient,
        *,
        base_url: str,
        model_id: str,
        api_key: str | None = None,
    ) -> None:
        if not model_id.strip():
            raise SolverError("请配置模型 ID（MATH_MODEL_ID）。")
        self._client = client
        self._endpoint = _endpoint(base_url, "chat/completions")
        self._model_id = model_id.strip()
        self._headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}

    def _request_body(self, prompt: str, context: dict[str, Any], *, stream: bool) -> dict[str, Any]:
        return {
            "model": self._model_id,
            "messages": [
                {"role": "system", "content": prompt},
                {"role": "user", "content": json.dumps(context, ensure_ascii=False)},
            ],
            "stream": stream,
            "max_tokens": 4096,
        }

    async def complete(self, prompt: str, context: dict[str, Any]) -> str:
        try:
            async with self._client.stream(
                "POST",
                self._endpoint,
                headers=self._headers,
                json=self._request_body(prompt, context, stream=False),
                follow_redirects=False,
            ) as response:
                response.raise_for_status()
                data = await _read_json(response, MAX_MODEL_RESPONSE_BYTES)
            if data.get("error"):
                raise SolverError("模型生成失败。")
            choice = data["choices"][0]
            text = choice["message"]["content"]
            if choice.get("finish_reason") == "stop" and isinstance(text, str):
                return text
            return ""
        except httpx.HTTPStatusError as error:
            raise SolverError(f"模型服务返回 HTTP {error.response.status_code}。") from None
        except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError, AttributeError):
            raise SolverError("模型生成请求失败。") from None

    async def stream(
        self, prompt: str, context: dict[str, Any]
    ) -> AsyncGenerator[Delta | ModelEnd, None]:
        """读取正文增量，仅在收到有效结束帧后报告完成。"""
        reason = None
        has_content = False
        try:
            async with self._client.stream(
                "POST",
                self._endpoint,
                headers=self._headers,
                json=self._request_body(prompt, context, stream=True),
                follow_redirects=False,
            ) as response:
                response.raise_for_status()
                if "text/event-stream" not in response.headers.get("content-type", "").lower():
                    raise SolverError("模型未返回 SSE 流式解答。")
                async for data in _sse_data(response):
                    if not data:
                        continue
                    if data == b"[DONE]":
                        if has_content and reason in ("stop", "length"):
                            yield ModelEnd(reason)
                            return
                        raise SolverError("模型未返回完整解答。")

                    chunk = json.loads(data)
                    if chunk.get("error"):
                        raise SolverError("模型生成失败。")
                    choices = chunk.get("choices")
                    if not choices:
                        continue
                    choice = choices[0]
                    reason = choice.get("finish_reason") or reason
                    text = (choice.get("delta") or {}).get("content")
                    if isinstance(text, str) and text:
                        has_content = has_content or bool(text.strip())
                        yield Delta(text)
            raise SolverError("模型连接在解答完成前中断。")
        except httpx.HTTPStatusError as error:
            raise SolverError(f"模型服务返回 HTTP {error.response.status_code}。") from None
        except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError):
            raise SolverError("模型流式请求失败。") from None


def _limit_output(text: str | None) -> tuple[str, bool]:
    """按 UTF-8 字节截断，并丢弃尾部未保留完整的字符。"""
    data = (text or "").encode("utf-8")
    return data[:MAX_OUTPUT_BYTES].decode("utf-8", errors="ignore"), len(data) > MAX_OUTPUT_BYTES


class SandboxFusion:
    """把生成的 Python 交给配置好的外部沙盒。"""

    def __init__(self, client: httpx.AsyncClient, *, base_url: str) -> None:
        self._client = client
        self._endpoint = _endpoint(base_url, "run_code")

    async def run(self, code: str) -> PythonExecutionResult:
        try:
            async with asyncio.timeout(SANDBOX_HTTP_TIMEOUT):
                async with self._client.stream(
                    "POST",
                    self._endpoint,
                    json={"language": "python", "code": code, "run_timeout": SANDBOX_RUN_TIMEOUT},
                    follow_redirects=False,
                    auth=None,
                ) as response:
                    response.raise_for_status()
                    data = await _read_json(response, MAX_SANDBOX_RESPONSE_BYTES)

            sandbox_status = data.get("status")
            run = data.get("run_result")
            if sandbox_status not in ("Success", "Failed") or not isinstance(run, dict):
                return PythonExecutionResult("unavailable", message="Python 沙盒未返回执行结果。")

            stdout, stdout_truncated = _limit_output(run.get("stdout"))
            stderr, stderr_truncated = _limit_output(run.get("stderr"))
            exit_code = run.get("return_code")
            duration = run.get("execution_time")
            duration_ms = (
                round(duration * 1000)
                if isinstance(duration, (int, float)) and 0 <= duration <= SANDBOX_HTTP_TIMEOUT
                else None
            )
            status: RunStatus
            if run.get("status") == "TimeLimitExceeded":
                status, message = "timeout", "Python 执行超时。"
            elif sandbox_status != "Success" or run.get("status") != "Finished" or exit_code != 0:
                status, message = "failed", "Python 执行失败。"
            elif not stdout.strip():
                status, message = "failed", "Python 未输出计算结果。"
            else:
                status, message = "success", ""
            return PythonExecutionResult(
                status=status,
                stdout=stdout,
                stderr=stderr,
                exit_code=exit_code if isinstance(exit_code, int) else None,
                duration_ms=duration_ms,
                truncated=stdout_truncated or stderr_truncated,
                message=message,
            )
        except (TimeoutError, httpx.TimeoutException):
            return PythonExecutionResult("timeout", message="等待 Python 沙盒响应超时。")
        except (httpx.HTTPError, ValueError, AttributeError):
            return PythonExecutionResult("unavailable", message="Python 沙盒暂不可用。")
