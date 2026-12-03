from dataclasses import dataclass
from typing import ClassVar, Literal

PythonStatus = Literal["executed", "unverified", "skipped"]
RunStatus = Literal["success", "failed", "timeout", "unavailable"]


class SolverError(Exception):
    """可展示给用户的解题或配置错误。"""


@dataclass(frozen=True, slots=True)
class PythonExecutionResult:
    status: RunStatus
    stdout: str = ""
    stderr: str = ""
    exit_code: int | None = None
    duration_ms: int | None = None
    truncated: bool = False
    message: str = ""


@dataclass(frozen=True, slots=True)
class PythonStart:
    event: ClassVar[Literal["python_start"]] = "python_start"
    attempt: int
    code: str


@dataclass(frozen=True, slots=True)
class PythonResult:
    event: ClassVar[Literal["python_result"]] = "python_result"
    attempt: int
    result: PythonExecutionResult


@dataclass(frozen=True, slots=True)
class Delta:
    event: ClassVar[Literal["delta"]] = "delta"
    text: str


@dataclass(frozen=True, slots=True)
class Done:
    event: ClassVar[Literal["done"]] = "done"
    reason: Literal["stop", "length"]
    python_status: PythonStatus


SolverEvent = PythonStart | PythonResult | Delta | Done
