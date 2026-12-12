"""Synchronous Python tool client over the session ToolExecutor."""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

from evoab.runtime import ToolExecutor
from evoab.tools.toolkit import ToolOutput


class ToolClient:
    """Discover and invoke only the tools exposed by this session."""

    def __init__(self, executor: ToolExecutor, require_active: Callable[[], None]):
        self._executor = executor
        self._require_active = require_active

    def list(self) -> list[dict[str, Any]]:
        self._require_active()
        return self._executor.get_tool_schemas()

    def call(self, name: str, arguments: dict[str, Any] | None = None, *,
             timeout: float | None = None) -> ToolOutput:
        del timeout
        self._require_active()
        result = self._executor.call(name, dict(arguments or {}))
        assert result.output is not None
        return result.output
