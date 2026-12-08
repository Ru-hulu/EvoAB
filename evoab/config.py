"""Resolve and validate configuration before connecting to any service."""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal, get_args

from pydantic import BaseModel, ConfigDict, Field

from evoab.agent.context.prompt import get_prompt_builder

ReasoningEffort = Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"]
REASONING_EFFORTS: tuple[str, ...] = get_args(ReasoningEffort)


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
    # One debug switch: verbose logs and raw model requests; the agent's inputs and tools are unchanged.
    args.debug = bool(getattr(args, "debug", False))
    args.log_level = "DEBUG" if args.debug else "INFO"
    if args.debug:
        args.telemetry = "debug"
    from evoab.records import default_runs_root
    args.output_dir = str(Path(args.output_dir or default_runs_root()).expanduser())
    resolve_recipe(args, integration_spec, explicit=explicit)
    if not agent_enabled:
        args.agent_backend, args.model = None, None
    if agent_enabled:
        if not getattr(args, "model", None):
            raise ValueError(f"--model is required (or pin roles.{args.recipe.loop.entry}.brain.model "
                             f"in method {args.recipe_id!r})")
    if getattr(args, "robot", None) and not args.env_url:
        raise ValueError("Robot runs require an explicit --env-url")
    if getattr(args, "episode_instance_id", None) and not getattr(args, "robot", None):
        raise ValueError("--episode-instance-id requires a robot target")
    # Read environment variables at the entry point; business modules receive resolved values.
    local = getattr(args, "deploy", None) == "local"
    if args.env_url is None and not local:
        args.env_url = runtime_env("ENV_URL")
    for name in (
        "action_model_url",
        "sam3_url",
        "obs_pipeline",
    ):
        if getattr(args, name, None) is None:
            setattr(args, name, runtime_env(name.upper()))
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
    for name in ("env_url", "action_model_url", "sam3_url", "verifier_url"):
        value = getattr(args, name, None)
        if value:
            try:
                url = urlsplit(value)
                valid = (
                    url.scheme in {"http", "https", "socket", "tcp", "ws", "wss"}
                    and url.hostname
                    and (url.port is None or url.port > 0)
                )
                if name == "verifier_url":
                    valid = valid and url.scheme in {"http", "https"} and not (url.query or url.fragment)
            except ValueError:
                valid = False
            if not valid:
                raise ValueError(
                    f"--{name.replace('_', '-')} must be a valid absolute service URL"
                )
    if args.env_url and urlsplit(args.env_url).scheme not in {"http", "https"}:
        raise ValueError("--env-url must be a prepared episode HTTP(S) URL")
    if getattr(args, "robot", None):
        if local:
            raise ValueError("Robot runs attach to a prepared service and cannot deploy a container")
        if args.recipe.loop.episodes.repeat > 1:
            raise ValueError("A prepared robot service provides a single episode")
    if local and args.env_url:
        raise ValueError("A managed environment and --env-url (including EVOAB_ENV_URL) are mutually exclusive")
    if not args.env_url and not local:
        raise ValueError("--env-url or EVOAB_ENV_URL is required")
    if local:
        from evoab.envs.docker.config import validate_deployment
        validate_deployment(args)
    if getattr(args, "obs_pipeline", None):
        from evoab.envs.observation.toolpackage.config import load_pipeline_config

        obs_path = Path(args.obs_pipeline).expanduser().resolve()
        load_pipeline_config(obs_path)
        args.obs_pipeline = str(obs_path)
    if agent_enabled:
        # The built-in agent: --model names a model preset (evoab models).
        NativeAgent.validate_config(args, explicit)
        from evoab.agent.team.roles import validate_roles
        validate_roles(args)
    get_prompt_builder(args.integration)
    integration_spec.validate_cli(args)
    return args


def resolve_recipe(args, integration_spec, *, explicit=()):
    """Load, override and compile the run's method onto ``args`` (no services opened)."""
    from evoab.recipe.compiler import apply_to_args, compile_recipe
    from evoab.recipe.methods import get_method
    from evoab.recipe.schema import parse_assignment, with_overrides

    reference = getattr(args, "recipe", None) or integration_spec.default_recipe
    if not isinstance(reference, str):
        raise ValueError("recipe must name a method id or a recipe file")
    method = get_method(reference)
    overrides = dict(getattr(args, "recipe_overrides", None) or {})
    for text in getattr(args, "set", None) or ():
        path, value = parse_assignment(text)
        overrides[path] = value
    recipe = with_overrides(method.recipe, overrides)
    compiled = compile_recipe(recipe, integration_spec, base_dir=method.root)
    apply_to_args(args, compiled, explicit=set(explicit))
    args.recipe_source = method.source
    args.recipe_overrides = overrides
    episodes = recipe.loop.episodes
    experience = getattr(args, "experience_dir", None)
    if episodes.carry and not experience:
        experience = str(Path(args.output_dir) / "experience" / recipe.id / args.integration)
    args.experience_dir = str(Path(experience).expanduser().resolve()) if experience else None

def public_config(args) -> dict:
    from urllib.parse import urlsplit, urlunsplit

    # Compiled objects are summarized; the full recipe is saved as recipe.json in the run directory.
    hidden = {"print_config", "validate_config", "recipe", "compiled_recipe", "direct_config"}
    result = {
        k: str(v) if isinstance(v, Path) else v
        for k, v in vars(args).items()
        if k not in hidden and not k.startswith("_")
    }
    if getattr(args, "recipe_id", None):
        result["recipe"] = args.recipe_id
        result["roles"] = sorted(args.compiled_recipe.roles)
    if getattr(args, "direct_config", None) is not None:
        from dataclasses import asdict
        result["direct_config"] = asdict(args.direct_config)
    # URLs may contain credentials or query tokens; strip them from all configuration output.
    for name, value in result.items():
        if (name.endswith("_url") or name.endswith("_endpoint")) and value:
            parsed = urlsplit(value)
            result[name] = urlunsplit(
                (parsed.scheme, parsed.netloc.rsplit("@", 1)[-1], parsed.path, "", "")
            )
    return result


class AgentConfig(BaseModel):
    """The built-in agent: a model preset and its reasoning effort."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    model: str | None = Field(default=None, min_length=1)
    reasoning_effort: ReasoningEffort | None = None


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
    action_model_url: str | None = None
    sam3_url: str | None = None
    obs_pipeline: Path | None = None
    output_dir: Path | None = None
    episode_timeout_s: int = Field(default=10800, ge=0)
    # Method id or recipe file; None uses the benchmark's default method.
    recipe: str | None = None
    # Dotted recipe paths or declared parameter names, e.g. {"horizon": "3:10"}.
    recipe_overrides: dict[str, Any] = Field(default_factory=dict)
    experience_dir: Path | None = None
    telemetry: Literal["off", "standard"] = "standard"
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
        # Tool-only sessions retain model transport defaults for shared tool composition,
        # but do not load, validate or instantiate an agent backend.
        agent = self.agent
        values.update(agent.model_dump(exclude={"api_key"}) if agent else {
            name: field.get_default() for name, field in AgentConfig.model_fields.items()
            if name not in {"model", "api_key"}
        })
        values.update(command="run", deploy=None)
        namespace = SimpleNamespace(**values)
        apply_target(namespace)
        explicit = {"--" + name.replace("_", "-") for name in self.model_fields_set}
        if agent:
            explicit.update("--" + name.replace("_", "-") for name in agent.model_fields_set)
        resolved = resolve_settings(namespace, spec, explicit=explicit,
                                    agent_enabled=agent is not None)
        return resolved
