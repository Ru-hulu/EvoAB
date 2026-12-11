"""Agent run result and interruption types."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class AgentResult:
    """Final result from one agent run() call."""

    success: bool = False
    message: str = ""
    error: str | None = None
    provider_error: str | None = None
    cleanup_error: str | None = None
    stop_reason: str | None = None
    turns_used: int = 0
    tool_calls: int = 0
    # Model rounds plus tool invocations, not physical simulator steps.
    steps_used: int = 0
    elapsed_s: float = 0.0
    provider_log_path: str | None = None
    trace_format: str | None = None
    traceback: str | None = None
    usage: dict[str, int] | None = None


class AgentInterrupted(KeyboardInterrupt):
    """Preserve a stopped agent's result while propagating interruption to its caller."""

    def __init__(self, result: AgentResult):
        super().__init__(result.error or "Agent interrupted")
        self.result = result
