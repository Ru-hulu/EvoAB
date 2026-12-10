"""Start ``evoab run`` processes in the background."""

from __future__ import annotations

import os
import re
import secrets
import socket
import sys
import time
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path

from evoab.agent.contracts import AgentLaunch
from evoab.agent.loop import agent_launch
from evoab.apps.workbench import benchmarks, jobs
from evoab.apps.workbench.runs import STUDIO_DIR
from evoab.config import REASONING_EFFORTS
from evoab.embody import ROBOT_BACKENDS


@dataclass(frozen=True)
class LaunchRequest:
    integration: str
    profile: str
    task: str
    model: str
    reasoning_effort: str = "low"
    max_turns: int = 0
    tool_style: str = "full"
    # Evaluation seed, for benchmarks whose tasks declare selectable seeds.
    seed: int | None = None
    env_url: str | None = None
    episode_id: str | None = None
    episode_instance_id: str | None = None
    instruction: str | None = None
    verifier_model: str | None = None


def _normalize_instruction(value: str | None) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError("instruction must be a string")
    cleaned = value.strip()
    if "\x00" in cleaned or len(cleaned) > 8192:
        raise ValueError("instruction must be at most 8192 characters without NUL")
    return cleaned or None


def resolve_selection(request: LaunchRequest) -> tuple[LaunchRequest, AgentLaunch]:
    instruction = _normalize_instruction(request.instruction)
    agent = agent_launch("native")
    if agent is None:
        raise ValueError("Built-in agent is unavailable")
    return replace(request, instruction=instruction), agent


def free_port() -> int:
    """A currently free local port for the run's environment service, so runs can overlap."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _build_command(request: LaunchRequest, agent: AgentLaunch, output_root: Path) -> list[str]:
    target = ROBOT_BACKENDS.get(request.integration)
    if target:
        flags = ["--robot", target.robot, "--backend", target.backend, "--instruction", request.instruction,
                 "--env-url", request.env_url, "--run-id", request.episode_id,
                 "--episode-instance-id", request.episode_instance_id]
    else:
        benchmark = request.profile if request.integration == "custom" else request.integration
        flags = ["--benchmark", benchmark, "--task", request.task, "--env-port", str(free_port())]
        if request.instruction:
            flags.extend(("--instruction", request.instruction))
    command = [
        sys.executable, "-m", "evoab", "run", *flags,
        "--model", request.model,
        "--reasoning-effort", request.reasoning_effort,
        *agent.cli_flags,
    ]
    if request.max_turns:
        command.extend(("--max-turns", str(request.max_turns)))
    if request.tool_style != "full":
        command.extend(("--tool-style", request.tool_style))
    if request.seed is not None:
        command.extend(("--seed", str(request.seed)))
    if request.verifier_model:
        command.extend(("--verifier-model", request.verifier_model))
    return command + ["--output-dir", str(output_root)]


def _check_episode_choice(request: LaunchRequest, task: dict) -> None:
    """A seed must be one the task declares (bool is not an index)."""
    if request.seed is None:
        return
    if isinstance(request.seed, bool) or not isinstance(request.seed, int):
        raise ValueError("seed must be an integer")
    if "seeds" not in task:
        raise ValueError("This task has no selectable evaluation seeds")
    if request.seed not in task["seeds"]:
        raise ValueError(f"seed must be one of {task['seeds']}")


def validate(request: LaunchRequest) -> dict:
    request, agent = resolve_selection(request)
    target = ROBOT_BACKENDS.get(request.integration)
    if target:
        if (not request.env_url or not request.episode_id or not isinstance(request.episode_instance_id, str)
                or not re.fullmatch(r"[0-9a-f]{32}", request.episode_instance_id)):
            raise ValueError("Inspect the prepared episode before launching")
        if request.profile != target.backend or not request.instruction:
            raise ValueError("Select a robot backend and enter an instruction")
        task = {"suite": None, "embodiment": target.robot, "instruction": request.instruction}
    else:
        if request.env_url or request.episode_id or request.episode_instance_id:
            raise ValueError("Managed benchmark launches run in Docker containers; select a catalog task.")
        benchmarks.launch_target(request.integration, request.profile, request.task)
        task = benchmarks.task_info(request.integration, request.profile, request.task)
        if task is None:
            raise ValueError(f"task {request.task!r} is not prepared in {request.integration}/{request.profile}")
    if request.reasoning_effort not in REASONING_EFFORTS:
        raise ValueError(f"reasoning effort must be one of {REASONING_EFFORTS}")
    if isinstance(request.max_turns, bool) or not isinstance(request.max_turns, int) or request.max_turns < 0:
        raise ValueError("max_turns must be a nonnegative integer")
    if request.tool_style not in {"full", "compact"}:
        raise ValueError(f"tool_style must be 'full' or 'compact', got {request.tool_style!r}")
    _check_episode_choice(request, task)
    from evoab.agent.models import catalog

    if not isinstance(request.model, str) or not request.model:
        raise ValueError("A model preset is required")
    if request.verifier_model is not None and (not isinstance(request.verifier_model, str) or not request.verifier_model.strip()):
        raise ValueError("verifier_model must be a non-empty preset name")
    presets = {request.model}
    if request.verifier_model and request.verifier_model.strip().lower() != "none":
        presets.add(request.verifier_model.strip())
    if agent.validate_preset is not None:
        for preset in presets:
            agent.validate_preset(preset)
    else:
        unknown = presets - {p["name"] for p in catalog.presets()}
        if unknown:
            raise ValueError(f"unknown model preset {sorted(unknown)[0]!r}")
    return task


def _mark_hardware_claim(fd: int) -> None:
    """A released physical worker owns this prepared instance, even after an interruption."""
    marker = b"claimed\n"
    try:
        if os.write(fd, marker) != len(marker):
            raise OSError("Incomplete hardware claim write")
        os.fsync(fd)
    except OSError as error:
        state = "present" if os.fstat(fd).st_size else "absent"
        raise OSError(f"Could not persist the hardware claim (local marker {state}): {error}") from error


def launch(request: LaunchRequest, task: dict, runs_root: Path, *, episode_fd: int | None = None) -> str:
    """Start one run in its own process group; return its launch id."""
    launch_id = f"{time.strftime('%Y%m%d-%H%M%S')}_{secrets.token_hex(3)}"
    request, agent = resolve_selection(request)
    target = ROBOT_BACKENDS.get(request.integration)
    env = os.environ.copy()
    env.pop("EVOAB_ENV_URL", None)
    claim = None
    if episode_fd is not None:
        env["_EVOAB_EPISODE_LOCK_FD"] = str(episode_fd)
        if target and target.physical:
            claim = partial(_mark_hardware_claim, episode_fd)
    custom_instruction = bool(
        not target and request.instruction and request.instruction != (task.get("instruction") or "").strip()
    )
    raw_verifier = (request.verifier_model or "").strip()
    env_verifier_model = (env.get("EVOAB_VERIFIER_MODEL") or "").strip()
    opt_out = raw_verifier.lower() == "none" or (not raw_verifier and env_verifier_model.lower() == "none")
    if opt_out:
        env.pop("EVOAB_VERIFIER_MODEL", None)
    auto_verify = (
        not opt_out
        and (target is not None or custom_instruction)
        and not env.get("EVOAB_VERIFIER_URL")
        and not env_verifier_model
    )
    verifier_model = None if opt_out else (raw_verifier or (request.model if auto_verify else None))
    effective_request = replace(
        request if (target or custom_instruction) else replace(request, instruction=None),
        verifier_model=verifier_model,
    )
    jobs.start(
        _build_command(effective_request, agent, runs_root),
        runs_root / STUDIO_DIR / f"{launch_id}.json",
        env=env,
        pass_fds=(episode_fd,) if episode_fd is not None else (),
        before_release=claim,
        launch_id=launch_id,
        output_root=str(runs_root.resolve()),
        integration=request.integration,
        profile=request.profile,
        simulated=not target.physical if target else True,
        benchmark=task.get("suite"),
        instruction=request.instruction or task.get("instruction"),
        default_instruction=None if target else task.get("instruction"),
        custom_instruction=custom_instruction,
        verifier_model=verifier_model,
        embodiment=task.get("embodiment"),
        max_steps=task.get("max_steps"),
        task=request.task,
        model=request.model,
        agent="native",
        reasoning_effort=request.reasoning_effort,
        max_turns=request.max_turns,
        tool_style=request.tool_style,
        seed=request.seed,
    )
    return launch_id
