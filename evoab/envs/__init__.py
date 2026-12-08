"""Environment integration registration and session contracts."""

from __future__ import annotations

import importlib
from typing import Any

from evoab.embody import ROBOT_BACKENDS, robot_backend
from evoab.envs.catalog import REGISTRY
from evoab.envs.base import (
    EpisodeOutcome,
    IntegrationContext,
    IntegrationSession,
)

_INTEGRATION_REGISTRY: dict[str, Any] = {}


def load_integration(name: str) -> Any:
    """Load an integration lazily and validate its session entry point."""
    if name not in _INTEGRATION_REGISTRY:
        if name not in ROBOT_BACKENDS and not any(entry.integration == name for entry in REGISTRY):
            raise ValueError(f"Unknown integration {name!r}")
        robot = ROBOT_BACKENDS.get(name)
        module_name = robot.module if robot else f"evoab.envs.{name}"
        try:
            module = importlib.import_module(module_name)
        except ModuleNotFoundError as error:
            if error.name != module_name:
                raise
            raise ValueError(f"Integration {name!r} is not available in this installation") from error
        if not callable(getattr(module, "get_integration_spec", None)):
            raise ValueError(f"Integration {name!r} is not available in this installation")
        spec = module.get_integration_spec()
        if not callable(getattr(spec, "create_session", None)):
            raise AttributeError(f"evoab.envs.{name} does not provide create_session")
        _INTEGRATION_REGISTRY[name] = module
    return _INTEGRATION_REGISTRY[name]


def check_episode_identity(info, integration: str, manifest: str | None = None) -> None:
    if target := ROBOT_BACKENDS.get(integration):
        target.check_identity(info)
    elif info.integration != integration or info.environment.metadata.get("physical_hardware"):
        raise ValueError(f"Expected benchmark {integration}, received {info.integration}")
    if integration == "custom" and manifest != info.metadata.get("benchmark"):
        raise ValueError("Prepared episode belongs to a different custom benchmark")


def probe_episode(integration: str, env_url: str, manifest: str | None = None) -> dict:
    from httpx import RequestError
    from evoab.envs.protocol.client import EnvironmentClient

    from evoab.envs.episode_tools import unavailable_sensor_and_motion_tools

    client = EnvironmentClient(env_url, timeout_s=5)
    try:
        info = client.connect()
        check_episode_identity(info, integration, manifest)
        return {"integration": integration, "episode_id": info.episode_id, "lifecycle": info.lifecycle,
                "episode_instance_id": info.episode_instance_id,
                "unavailable_tools": unavailable_sensor_and_motion_tools(info),
                "instruction": info.metadata.get("instruction", info.task), "task": info.metadata.get("task_id"),
                "suite": info.metadata.get("suite"), "cameras": [cam.name for cam in info.environment.cameras]}
    except RequestError as error:
        raise ValueError("Could not reach the prepared episode service") from error
    finally:
        client.close()


def resolve_benchmark(name: str | None) -> tuple[str, str | None]:
    """Map a benchmark name to its integration package and, for a custom one, its manifest.

    Users name benchmarks: ``libero``, ``libero_pro``, ``calvin`` or a custom
    benchmark registered under ``~/.config/evoab/benchmarks/NAME.toml``. A custom
    benchmark runs through the ``custom`` integration with its name as the manifest.
    """
    if not name:
        raise ValueError("Select a benchmark with --benchmark or a robot with --robot and --backend")
    if name == "custom":
        raise ValueError("Name the custom benchmark itself: --benchmark NAME, registered as "
                         "~/.config/evoab/benchmarks/NAME.toml")
    if any(info.integration == name for info in REGISTRY):
        return name, None
    if target := ROBOT_BACKENDS.get(name):
        raise ValueError(f"Use --robot {target.robot} --backend {target.backend} for this robot")
    from evoab.envs.custom import manifest
    try:
        registered = manifest.path_for(name).is_file()
    except ValueError:
        registered = False
    if registered:
        return "custom", name
    raise ValueError(f"Unknown benchmark {name!r} (see evoab benchmarks list)")


def resolve_target(benchmark: str | None, robot: str | None, backend: str | None) -> tuple[str, str | None]:
    if robot:
        if benchmark:
            raise ValueError("Select exactly one of --benchmark and --robot")
        return robot_backend(robot, backend).integration, None
    if backend:
        raise ValueError("--backend requires --robot")
    return resolve_benchmark(benchmark)


def apply_target(args) -> None:
    """Resolve a robot backend or a benchmark with its manifest, suite and native task.

    Task IDs are what ``evoab benchmarks tasks`` lists: ``libero_spatial/pick_up_...`` for
    benchmarks with suites, the plain name otherwise. One image serves every suite.
    """
    args.integration, args.runtime_profile = resolve_target(
        args.benchmark, getattr(args, "robot", None), getattr(args, "backend", None))
    task = getattr(args, "task", None)
    if args.benchmark and task and "/" in task:
        suite, _, name = task.rpartition("/")
        if args.runtime_profile is not None:
            raise ValueError(f"Custom benchmark {args.benchmark} task IDs have no suite: {task!r}")
        args.runtime_profile, args.task = suite, name


__all__ = [
    "EpisodeOutcome", "IntegrationContext", "IntegrationSession",
    "apply_target", "load_integration", "resolve_benchmark",
]
