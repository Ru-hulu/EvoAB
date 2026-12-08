"""Restricted views of one shared executor.

Several roles of one recipe share the session executor, so resource exclusion,
job records and receipts stay in one place. Each role sees only its own tools
through a :class:`ToolView`; scheduling is unchanged.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import replace
from typing import Any

from evoab.runtime import ExecutionResult, ToolExecutor
from evoab.runtime.correlation import execution_role
from evoab.tools.toolkit import ToolOutput


class ToolView(ToolExecutor):
    """Expose a subset of an executor's tools; every admitted call runs on the shared executor."""

    def __init__(self, executor: ToolExecutor, names: Iterable[str], *,
                 denial: str | None = None, role: str = "",
                 role_run: str | None = None, model_view: Callable[[dict], dict] | None = None):
        self._executor = executor
        self._names = frozenset(names)
        self._denial = denial
        self._role = role
        self._role_run = role_run
        self._model_view = model_view

    @property
    def names(self) -> frozenset[str]:
        return self._names

    def get_tool_schemas(self) -> list[dict[str, Any]]:
        return [spec for spec in self._executor.get_tool_schemas() if spec["name"] in self._names]

    def _admit(self, name: str) -> ExecutionResult | None:
        if name in self._names:
            return None
        message = self._denial or f"Tool {name!r} is not available to this role"
        return ExecutionResult.completed(ToolOutput(success=False, error=message, extra={"no_execution": True}))

    def _present(self, result: ExecutionResult) -> ExecutionResult:
        if self._model_view is None or result.output is None:
            return result
        return replace(result, output=replace(result.output, model_view=self._model_view))

    def call(self, name: str, arguments: dict[str, Any]) -> ExecutionResult:
        with execution_role(self._role, self._role_run):
            return self._present(self._admit(name) or self._executor.call(name, arguments))

    def submit(self, name: str, arguments: dict[str, Any]) -> ExecutionResult:
        with execution_role(self._role, self._role_run):
            return self._present(self._admit(name) or self._executor.submit(name, arguments))

    def job_result(self, job_id: str, timeout: float | None = 0) -> ExecutionResult:
        return self._present(self._executor.job_result(job_id, timeout))

    def cancel_job(self, job_id: str) -> bool:
        return self._executor.cancel_job(job_id)

    @property
    def tool_execution_seq(self) -> int:
        return self._executor.tool_execution_seq

    def add_queue_listener(self, listener) -> None:
        self._executor.add_queue_listener(listener)

    def bind_event_bus(self, bus) -> None:
        self._executor.bind_event_bus(bus)

    def close(self) -> None:
        """The session owns and closes the shared executor."""

    def __getattr__(self, name: str):
        return getattr(self._executor, name)
