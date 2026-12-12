"""Synchronous single-agent tool executor and call-identity context."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import threading
from typing import Any

from evoab.tools.toolkit import ToolOutput, Toolkit

_execution_id: ContextVar[str | None] = ContextVar("tool_execution_id", default=None)
_call: ContextVar[dict[str, str] | None] = ContextVar("tool_call_identity", default=None)


def current_execution_id() -> str | None:
    """Return the executing tool identity, independent of SDK and HTTP IDs."""
    return _execution_id.get()


@contextmanager
def execution_context(execution_id: str):
    """Bind identity while the tool handler runs."""
    token = _execution_id.set(execution_id)
    try:
        yield
    finally:
        _execution_id.reset(token)


def current_call() -> dict[str, str]:
    """Return the active model tool-call correlation fields."""
    return dict(_call.get() or {})


@contextmanager
def call_context(call_id: str, batch_id: str = ""):
    """Bind call_id / batch_id so Toolkit records correlate ToolCall and ToolResult."""
    token = _call.set({"call_id": call_id, "batch_id": batch_id})
    try:
        yield
    finally:
        _call.reset(token)


@dataclass(frozen=True)
class ExecutionResult:
    """Outcome of one synchronous tool call."""

    status: str
    output: ToolOutput | None = None

    @classmethod
    def completed(cls, output: ToolOutput) -> ExecutionResult:
        return cls(status="completed", output=output)

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {"status": self.status}
        if self.output is not None:
            result["output"] = self.output.to_dict()
        return result


class ToolExecutor:
    """Thread-safe synchronous tool executor over one session Toolkit."""

    def __init__(self, toolkit: Toolkit) -> None:
        self._toolkit = toolkit
        self._lock = threading.Lock()
        self._counter = 0

    def get_tool_schemas(self) -> list[dict[str, Any]]:
        return self._toolkit.get_tool_schemas()

    def call(self, name: str, arguments: dict[str, Any]) -> ExecutionResult:
        with self._lock:
            self._counter += 1
            execution_id = f"exec_{self._counter}"
            with execution_context(execution_id):
                output = self._toolkit.execute_tool(name, arguments)
        return ExecutionResult.completed(output)

    def close(self) -> None:
        pass
