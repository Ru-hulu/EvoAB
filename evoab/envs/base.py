"""Minimal lifecycle contracts for one integration run."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict

from evoab.records.artifacts.store import ArtifactStore
from evoab.runtime.episode import EpisodeControl
from evoab.envs.composition import ToolAssembly, ToolModule
from evoab.tools.toolkit import ToolProvider


def _add_no_cli_args(_parser: argparse.ArgumentParser) -> None:
    """Default implementation for integrations without environment-specific arguments."""


def _validate_no_cli_args(_args: Any) -> None:
    """Default integrations impose no additional argument-combination constraints."""


class IntegrationOptions(BaseModel):
    """Typed options for Python callers; integrations extend this schema locally."""

    model_config = ConfigDict(extra="forbid", frozen=True)


@dataclass(frozen=True)
class Suite:
    """A named group of a benchmark's tasks; its task IDs are ``SUITE/TASK``.

    Which suites exist is decided by the benchmark image's task catalog; a
    benchmark declares suites only to order them and say what each one tests.
    """

    name: str
    summary: str = ""


@dataclass
class IntegrationSpec:
    """Static integration configuration and its single session entry point."""

    name: str
    create_session: Callable[[Any], Any]
    add_cli_args: Callable[[argparse.ArgumentParser], None] = _add_no_cli_args
    # Providers this integration can bind to a connected episode.
    tool_modules: tuple[ToolModule, ...] = ()
    # Method used when a run names no recipe (see evoab/methods/).
    default_recipe: str = "tools"
    validate_cli: Callable[[Any], None] = _validate_no_cli_args
    allow_automatic_retry: bool = True
    # Execution mode used when the run does not choose one (see execution.EXECUTION_MODES).
    execution_mode: str = "parallel"
    requires_env_url: bool = True
    deployment_module: str | None = None
    config_model: type[IntegrationOptions] = IntegrationOptions
    # Optional suite descriptions in display order (``evoab benchmarks tasks``); none for flat benchmarks.
    suites: tuple[Suite, ...] = ()


@dataclass(frozen=True)
class IntegrationContext:
    """Runtime information supplied by the harness to an integration."""

    args: Any
    session_dir: Path
    artifacts: ArtifactStore
    tracer: Any
    # Provider factories for this session, including any method-specific action interface.
    tool_modules: tuple[ToolModule, ...]
    control: EpisodeControl = field(default_factory=EpisodeControl)


@dataclass(frozen=True)
class EpisodeOutcome:
    """Official episode outcome after finalization."""

    success: bool | None
    accepted: bool = True
    retryable: bool = False
    failure_category: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.retryable and self.accepted:
            raise ValueError("retryable outcome must not enter the evaluation denominator")


class IntegrationSession(Protocol):
    """Own environment and model connections, toolkits, and the episode lifecycle."""

    @property
    def tool_assembly(self) -> ToolAssembly: ...

    @property
    def tool_providers(self) -> tuple[ToolProvider, ...]: ...

    @property
    def episode(self) -> Any: ...

    def task_succeeded(self) -> bool | None: ...

    @property
    def action_model_name(self) -> str | None: ...

    def start(self) -> None: ...

    def finalize(self, *, agent_result: Any, error: str | None) -> EpisodeOutcome: ...

    def close(self) -> None: ...
