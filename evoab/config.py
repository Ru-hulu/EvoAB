"""Resolve and validate configuration before connecting to any service."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal, get_args

from pydantic import BaseModel, ConfigDict, Field

from evoab.agent.context.prompt import get_prompt_builder

ReasoningEffort = Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"]
REASONING_EFFORTS: tuple[str, ...] = get_args(ReasoningEffort)
ResourceScheduling = Literal["per-resource", "global-serial"]
ExecutionMode = Literal["parallel", "replanning"]


def _nonnegative(value: str) -> int:
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be a nonnegative integer")
    return number


def _positive(value: str) -> int:
    number = _nonnegative(value)
    if number == 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def runtime_env(name, default=None):
    """Read a setting from the product's environment-variable namespace."""
    return os.environ.get("EVOAB_" + name, default)


def check_depth_input(depth: bool | None, description: Any) -> None:
    """Fail when a connected environment disagrees with an explicit depth setting."""
    cameras = getattr(getattr(description, "environment", None), "cameras", None) or ()
    actual = {getattr(camera, "has_depth", None) for camera in cameras} - {None}
    if depth is not None and actual and actual != {depth}:
        raise ValueError(
            f"the run sets depth={str(depth).lower()}, but the environment "
            f"{'provides' if True in actual else 'does not provide'} depth; start it to match"
        )


def resolve_config(args, parser, integration_spec, argv=()):
    """CLI adapter: translate shared validation errors into argparse diagnostics."""
    explicit = {word.split("=", 1)[0] for word in argv if word.startswith("--")}
    try:
        resolved = resolve_settings(args, integration_spec, explicit=explicit)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    return resolved


def resolve_settings(args, integration_spec, *, explicit=(), agent_enabled=True):
    """Resolve one runtime configuration without parsing arguments or exiting."""
    explicit = set(explicit)
    if not getattr(args, "integration", None):
        from evoab.envs import apply_target
        apply_target(args)  # --benchmark/--task -> integration, suite or manifest, native task
    from evoab.agent.loop import NativeAgent

    args.debug = bool(getattr(args, "debug", False))
    args.log_level = "DEBUG" if args.debug else "INFO"
    from evoab.records import default_runs_root
    args.output_dir = str(Path(args.output_dir or default_runs_root()).expanduser())

    # Single-agent tool-calling defaults.
    args.agent_backend = "native" if agent_enabled else None
    args.max_turns = int(getattr(args, "max_turns", 0) or 0)
    if args.max_turns < 0:
        raise ValueError("--max-turns must be nonnegative")
    args.tool_return_mode = "immediate"
    args.resource_scheduling = getattr(args, "resource_scheduling", None) or "per-resource"
    if args.resource_scheduling not in {"per-resource", "global-serial"}:
        raise ValueError(f"--resource-scheduling must be 'per-resource' or 'global-serial', got {args.resource_scheduling!r}")
    args.execution_mode = getattr(args, "execution_mode", None)
    if args.execution_mode is not None and args.execution_mode not in {"parallel", "replanning"}:
        raise ValueError(f"--execution-mode must be 'parallel' or 'replanning', got {args.execution_mode!r}")
    args.depth = getattr(args, "depth", None)
    args.prompt_append = (getattr(args, "prompt_append", None) or "").strip()
    args.initial_observation = bool(getattr(args, "initial_observation", False))
    args.temperature = getattr(args, "temperature", None)
    args.max_tokens = getattr(args, "max_tokens", None)
    raw_extra = getattr(args, "extra_body", None)
    if raw_extra is None:
        raw_extra = runtime_env("EXTRA_BODY")
    if isinstance(raw_extra, str):
        raw_extra = raw_extra.strip()
        if not raw_extra:
            args.extra_body = None
        else:
            try:
                parsed_extra = json.loads(raw_extra)
            except ValueError as exc:
                raise ValueError(f"--extra-body must be valid JSON: {exc}") from exc
            if not isinstance(parsed_extra, dict):
                raise ValueError("--extra-body must be a JSON object")
            args.extra_body = parsed_extra
    elif isinstance(raw_extra, dict):
        args.extra_body = dict(raw_extra) or None
    elif raw_extra is None:
        args.extra_body = None
    else:
        raise ValueError("--extra-body must be a JSON object")

    if not agent_enabled:
        args.model = None
        args.base_url = None
        args.api_key = None
    else:
        args.model = getattr(args, "model", None) or runtime_env("MODEL") or os.environ.get("OPENAI_MODEL")
        args.base_url = getattr(args, "base_url", None) or runtime_env("BASE_URL") or os.environ.get("OPENAI_BASE_URL")
        args.api_key = getattr(args, "api_key", None) or runtime_env("API_KEY") or os.environ.get("OPENAI_API_KEY")
        if not args.model:
            raise ValueError("--model (or EVOAB_MODEL / OPENAI_MODEL) is required")
    if getattr(args, "robot", None) and not args.env_url:
        raise ValueError("Robot runs require an explicit --env-url")
    if getattr(args, "episode_instance_id", None) and not getattr(args, "robot", None):
        raise ValueError("--episode-instance-id requires a robot target")
    # Read environment variables at the entry point; business modules receive resolved values.
    local = getattr(args, "deploy", None) == "local"
    if args.env_url is None and not local:
        args.env_url = runtime_env("ENV_URL")
    if getattr(args, "sam3_url", None) is None:
        args.sam3_url = runtime_env("SAM3_URL")
    from urllib.parse import urlsplit

    if getattr(args, "command", None) == "run":
        args.verifier_url = getattr(args, "verifier_url", None) or runtime_env("VERIFIER_URL")
        raw_verifier_model = (getattr(args, "verifier_model", None) or runtime_env("VERIFIER_MODEL") or "").strip()
        args.verifier_model = None if (not raw_verifier_model or raw_verifier_model.lower() == "none") else raw_verifier_model
        if args.verifier_url and args.verifier_model:
            raise ValueError("--verifier-url and --verifier-model are mutually exclusive")
        timeout = getattr(args, "verifier_timeout_s", 30)
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("--verifier-timeout-s must be positive and finite")
    for name in ("env_url", "sam3_url", "verifier_url", "base_url"):
        value = getattr(args, name, None)
        if value:
            try:
                url = urlsplit(value)
                valid = (
                    url.scheme in {"http", "https", "socket", "tcp", "ws", "wss"}
                    and url.hostname
                    and (url.port is None or url.port > 0)
                )
                if name in {"verifier_url", "base_url"}:
                    valid = valid and url.scheme in {"http", "https"} and not (url.query or url.fragment)
            except ValueError:
                valid = False
            if not valid:
                raise ValueError(
                    f"--{name.replace('_', '-')} must be a valid absolute service URL"
                )
    if args.env_url and urlsplit(args.env_url).scheme not in {"http", "https"}:
        raise ValueError("--env-url must be a prepared episode HTTP(S) URL")
    if getattr(args, "robot", None) and local:
        raise ValueError("Robot runs attach to a prepared service and cannot deploy a container")
    if local and args.env_url:
        raise ValueError("A managed environment and --env-url (including EVOAB_ENV_URL) are mutually exclusive")
    if not args.env_url and not local:
        raise ValueError("--env-url or EVOAB_ENV_URL is required")
    if local:
        from evoab.envs.docker.config import validate_deployment
        validate_deployment(args)
    if agent_enabled:
        NativeAgent.validate_config(args, explicit)
    get_prompt_builder(args.integration)
    integration_spec.validate_cli(args)
    return args


def public_config(args) -> dict:
    from urllib.parse import urlsplit, urlunsplit

    hidden = {"print_config", "validate_config", "api_key"}
    result = {
        k: str(v) if isinstance(v, Path) else v
        for k, v in vars(args).items()
        if k not in hidden and not k.startswith("_")
    }
    # URLs may contain credentials or query tokens; strip them from all configuration output.
    for name, value in result.items():
        if (name.endswith("_url") or name.endswith("_endpoint")) and value:
            parsed = urlsplit(value)
            result[name] = urlunsplit(
                (parsed.scheme, parsed.netloc.rsplit("@", 1)[-1], parsed.path, "", "")
            )
    return result


class AgentConfig(BaseModel):
    """The built-in OpenAI-compatible agent configuration."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    model: str | None = Field(default=None, min_length=1)
    base_url: str | None = None
    api_key: str | None = Field(default=None, repr=False)
    reasoning_effort: ReasoningEffort | None = None
    temperature: float | None = None
    max_tokens: int | None = Field(default=None, gt=0)
    extra_body: dict[str, Any] | None = None


class SessionConfig(BaseModel):
    """One prepared episode. Benchmark-specific options (task, seed, ...) belong to its schema."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    benchmark: str | None = Field(default=None, min_length=1)
    robot: str | None = Field(default=None, min_length=1)
    backend: str | None = Field(default=None, min_length=1)
    env_url: str | None = None
    episode_instance_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{32}$")
    verifier_url: str | None = None
    verifier_model: str | None = Field(default=None, min_length=1)
    verifier_timeout_s: float = Field(default=30, gt=0, allow_inf_nan=False)
    agent: AgentConfig | None = None
    # The benchmark's options, e.g. {"task": "libero_spatial/pick_up_...", "seed": 0}.
    benchmark_options: dict[str, Any] = Field(default_factory=dict, repr=False)
    instruction: str | None = None
    sam3_url: str | None = None
    output_dir: Path | None = None
    episode_timeout_s: int = Field(default=10800, ge=0)
    max_turns: int = Field(default=0, ge=0)
    depth: bool | None = None
    prompt_append: str = ""
    initial_observation: bool = False
    resource_scheduling: ResourceScheduling = "per-resource"
    execution_mode: ExecutionMode | None = None
    debug: bool = False

    def resolve(self):
        """Validate offline and return the internal shared runtime settings."""
        from evoab.envs import apply_target, load_integration, resolve_target

        integration, _ = resolve_target(self.benchmark, self.robot, self.backend)
        spec = load_integration(integration).get_integration_spec()
        if self.robot and self.benchmark_options:
            raise ValueError("benchmark_options requires a benchmark")
        options = spec.config_model.model_validate(self.benchmark_options)
        values = self.model_dump(exclude={"agent", "benchmark_options"})
        values.update({name: getattr(options, name) for name in type(options).model_fields})
        # Tool-only sessions retain transport defaults for shared tool composition,
        # without loading, validating or instantiating an agent client.
        agent = self.agent
        values.update(agent.model_dump() if agent else {
            name: field.get_default() for name, field in AgentConfig.model_fields.items()
            if name != "model"
        })
        values.update(command="run", deploy=None)
        namespace = SimpleNamespace(**values)
        apply_target(namespace)
        explicit = {"--" + name.replace("_", "-") for name in self.model_fields_set}
        if agent:
            explicit.update("--" + name.replace("_", "-") for name in agent.model_fields_set)
        return resolve_settings(namespace, spec, explicit=explicit, agent_enabled=agent is not None)
