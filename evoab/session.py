"""Runtime assembly and single-episode SDK and CLI lifecycles."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any
from uuid import uuid4

from evoab.agent.context.prompt import PromptContext, assemble_prompt, get_prompt_builder
from evoab.agent.contracts import AgentInterrupted
from evoab.agent.loop import NativeAgent
from evoab.config import SessionConfig, check_depth_input, runtime_env
from evoab.envs import load_integration
from evoab.envs.base import (
    EpisodeOutcome,
    IntegrationContext,
    IntegrationSession,
)
from evoab.records.artifacts.records import RunResult
from evoab.records.artifacts.run import build_run_result, normalize_run_result
from evoab.records.artifacts.store import ArtifactStore
from evoab.records.artifacts.trajectory import TRAJECTORY, compact_summary, write_start_failure
from evoab.records.events import (
    AgentRunFinished,
    ErrorEvent,
    Event,
    EventLog,
    RunSummary,
    SessionClosed,
    SessionOpened,
)
from evoab.records.logging import get_logger
from evoab.runtime import ToolExecutor
from evoab.runtime.episode import EpisodeControl
from evoab.tools.client import ToolClient
from evoab.tools.toolkit import Toolkit


@dataclass
class SessionAssembly:
    """Shared assembly with environment resources owned by the session."""

    toolkit: Toolkit
    executor: ToolExecutor
    build_prompt: Callable[..., Any]
    integration_session: IntegrationSession
    session_dir: Path
    artifacts: ArtifactStore
    allow_automatic_retry: bool = True
    initial_robot_state: dict[str, Any] | None = None


def _turn_observation_provider(episode):
    """Build a per-turn camera observation provider that caches by state_version and records presented_snapshot_id."""
    if episode is None:
        return None
    environment = getattr(getattr(episode, "description", None), "environment", None)
    cameras = getattr(environment, "cameras", None) or ()
    if not cameras or not callable(getattr(episode, "observation", None)):
        return None
    camera_names = [camera.name for camera in cameras]

    def provide():
        from evoab.tools.presentation import round_physical
        from evoab.tools.scene.perception import image_size, snapshot_images

        snapshot = None
        if getattr(episode, "finished", False) or getattr(getattr(episode, "env", None), "uncertain", False):
            latest = getattr(episode, "latest_snapshot", None)
            if isinstance(latest, dict) and set(camera_names) <= set(latest.get("cameras") or {}):
                snapshot = latest
        else:
            snapshot = episode.observation(camera_names)
        if snapshot is None:
            return None
        episode.presented_snapshot_id = snapshot["snapshot_id"]
        images = snapshot_images(episode.env, snapshot, camera_names, mirror=episode.artifact_mirror)
        cameras_meta = {}
        for image in images:
            cam_entry = (snapshot.get("cameras") or {}).get(image.name) or {}
            cam_info: dict[str, Any] = {}
            if "image_size" in cam_entry:
                cam_info["image_size"] = image_size(cam_entry["image_size"])
            cal = cam_entry.get("calibration")
            if isinstance(cal, dict) and cal.get("status") not in (None, "valid"):
                cam_info["calibration"] = {k: v for k, v in cal.items() if k in ("status", "reason")}
            cameras_meta[image.name] = cam_info
        metadata = round_physical({
            "snapshot_id": snapshot["snapshot_id"],
            "state_version": snapshot["state_version"],
            "step": (snapshot.get("state") or {}).get("native_steps"),
            "cameras": cameras_meta,
        })
        return metadata, images

    return provide


def _snapshot_robot_state(episode, *, source: str) -> dict[str, Any] | None:
    """Capture an embodiment-adaptive robot_state pose snapshot directly from episode.state."""
    raw_state = getattr(episode, "state", None)
    if raw_state is None:
        return None
    if hasattr(raw_state, "model_dump"):
        raw_state = raw_state.model_dump(mode="json")
    if not isinstance(raw_state, dict) or not isinstance(raw_state.get("arms"), dict) or not raw_state["arms"]:
        return None
    from evoab.agent.context.tool_turn import arm_control_frames, format_robot_state_snapshot
    from evoab.tools.presentation import state_for_model

    environment = getattr(getattr(episode, "description", None), "environment", None)
    return format_robot_state_snapshot(
        state_for_model(raw_state),
        arm_control_frames=arm_control_frames(environment),
        source=source,
    )


def assemble_session(args, *, control: EpisodeControl | None = None) -> SessionAssembly:
    """Assemble tools and executor through IntegrationSession without depending on transport details."""
    control = control if control is not None else EpisodeControl()
    session = None
    executor = None
    output_dir = args.output_dir
    session_id = (
        f"{args.integration}_{args.agent_backend or 'tools'}_{int(time.time())}_{uuid4().hex[:8]}"
    )
    session_dir = Path(getattr(args, "_session_dir", None) or Path(output_dir) / session_id).resolve()
    session_dir.mkdir(parents=True, exist_ok=True)
    (session_dir / "scratch").mkdir(exist_ok=True)

    artifacts = ArtifactStore(session_dir)
    try:
        integration_mod = load_integration(args.integration)
        integration_spec = integration_mod.get_integration_spec()
        modules = integration_spec.tool_modules
        session = integration_spec.create_session(
            IntegrationContext(
                args=args,
                session_dir=session_dir,
                artifacts=artifacts,
                tool_modules=modules,
                control=control,
            )
        )
        session.start()
        check_depth_input(getattr(args, "depth", None), getattr(session.episode, "description", None))

        assembly = session.tool_assembly
        args.tool_modules = tuple(bound.module.name for bound in assembly.bindings)

        tools = assembly.tools
        tool_names = frozenset(tool.name for tool in tools)
        prompt_tool_names = tuple(sorted(tool_names))

        toolkit = Toolkit(stop_condition=lambda: control.stopped)
        # Preserve tool order so provider composition does not change model-visible schema order.
        toolkit.register_tools(sorted(tools, key=lambda tool: tool.name))
        executor = ToolExecutor(toolkit)
        schemas = executor.get_tool_schemas()
        (session_dir / "tools.json").write_text(
            json.dumps(schemas, indent=2, allow_nan=False) + "\n"
        )

        # The callback is internal bookkeeping; finish returns only a submission receipt.
        toolkit.set_solved_fn(session.task_succeeded)
        description = getattr(session.episode, "description", None)
        prompt_integration = getattr(description, "integration", args.integration)
        prompt_builder = get_prompt_builder(prompt_integration)
        prompt_context = PromptContext(
            integration_name=prompt_integration,
            task="",
            episode=session.episode,
            session_dir=session_dir,
            initial_observation=args.initial_observation,
            tool_names=prompt_tool_names,
            tool_prompt_resources=tuple(path for bound in assembly.bindings for path in bound.module.runtime_prompts),
        )
        references = session.episode.robot_resources() if hasattr(session.episode, "robot_resources") else []
        if references:
            (session_dir / "robot_resources.json").write_text(
                json.dumps(references, indent=2, allow_nan=False) + "\n")
        initial_images, initial_metadata = (), None
        if args.initial_observation:
            from evoab.tools.scene.perception import snapshot_images, snapshot_metadata
            episode = session.episode
            snapshot = episode.observation()
            initial_images = tuple(snapshot_images(episode.env, snapshot, mirror=episode.artifact_mirror))
            initial_metadata = {
                "state": episode.state.model_dump(mode="json"),
                **snapshot_metadata(snapshot, [image.name for image in initial_images],
                                    mirror=episode.artifact_mirror),
                "image_cameras": [image.name for image in initial_images],
            }
            (session_dir / "initial_observation.json").write_text(
                json.dumps(initial_metadata, indent=2, allow_nan=False) + "\n")

        def build_prompt(task: str):
            context = replace(prompt_context, task=task)
            base_prompt = prompt_builder(context)
            if initial_metadata is not None:
                from evoab.tools.presentation import round_physical, state_for_model
                model_metadata = round_physical({
                    **initial_metadata,
                    "state": state_for_model(initial_metadata["state"]),
                })
                base_prompt = replace(base_prompt, images=initial_images).append(
                    user="Initial RGB observation (images in image_cameras order):\n"
                         + json.dumps(model_metadata, allow_nan=False, separators=(",", ":")),
                )
            for contribution in assembly.contributions_for(tool_names):
                base_prompt = base_prompt.append(
                    system=contribution.system, user=contribution.user, source=contribution.source,
                )
            if getattr(args, "prompt_append", ""):
                base_prompt = base_prompt.append(system=args.prompt_append, source="prompt_append")
            return assemble_prompt(base_prompt, context)

        return SessionAssembly(
            toolkit=toolkit,
            executor=executor,
            build_prompt=build_prompt,
            integration_session=session,
            session_dir=session_dir,
            artifacts=artifacts,
            allow_automatic_retry=integration_spec.allow_automatic_retry,
            initial_robot_state=_snapshot_robot_state(session.episode, source="initial"),
        )
    except BaseException as exc:
        # Stop producers and finish persistence before publishing even a failed startup.
        for resource in (executor, session):
            close_resource(resource)
        artifact_storage = finish_artifacts(artifacts)
        try:
            record = build_run_result(
                args, agent_result=None, error_msg=str(exc), elapsed_s=0.0,
                outcome=EpisodeOutcome(success=None, accepted=False,
                                       failure_category="session_start_failed"),
                artifact_storage=artifact_storage,
            )
            write_start_failure(session_dir, normalize_run_result(session_dir, record))
        except Exception as write_error:
            logger.warning("Failed to record startup failure: %s", write_error)
        raise


def close_resource(resource) -> None:
    if resource is None or not callable(getattr(resource, "close", None)):
        return
    try:
        resource.close()
    except Exception as exc:  # noqa: BLE001 - one close failure must not block remaining cleanup.
        logger.warning("Failed to close run resource: %s", exc)


def finish_artifacts(artifacts: ArtifactStore) -> dict:
    """Finish the sole image writer without changing the official task outcome."""
    error = None
    try:
        artifacts.close()
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        logger.warning("Could not finish artifact storage: %s", error)
    status = artifacts.status()
    if error:
        status["close_error"] = error
    if status["failed"] or status["pending"]:
        logger.warning("Incomplete artifact storage: %s", status)
    return status


logger = get_logger("session")


class Session:
    """Synchronous ownership of one episode, its tools, optional agent and records.

    Use one calling thread per Session. cancel() may be called by another thread
    to request agent cancellation.
    """

    def __init__(self, config: SessionConfig):
        self._initialize(config.resolve())

    def _initialize(self, args):
        self._args = args
        self._assembly = None
        self._agent = None
        self._agent_result = None
        self._agent_started = False
        self._closed = False
        self._started = time.time()
        self._ready_at: float | None = None
        self._agent_started_at: float | None = None
        self._control = EpisodeControl()
        self._tools = None
        self.result: RunResult | None = None
        self.events = EventLog()

    @classmethod
    def _from_resolved(cls, args):
        session = cls.__new__(cls)
        session._initialize(args)
        return session

    @property
    def session_dir(self) -> Path:
        if self._assembly is None:
            raise RuntimeError("Session has not started")
        return self._assembly.session_dir

    @property
    def tools(self) -> ToolClient:
        self._require_active()
        return self._tools

    def _require_active(self):
        if self._closed or self._assembly is None:
            raise RuntimeError("Session is not open")
        if (stop := self._control.stopped) and stop.reason == "timeout":
            raise TimeoutError("Session episode budget exhausted")

    def start(self) -> Session:
        if self._closed:
            raise RuntimeError("Session is closed; create a new Session for a new episode")
        if self._assembly is not None:
            return self
        args = self._args
        self._started = time.time()
        timeout_s = args.episode_timeout_s or None
        if (deadline := getattr(args, "_episode_deadline", None)) is not None:
            self._control.deadline = time.monotonic() + (deadline - time.time())
        elif timeout_s:
            self._control.deadline = time.monotonic() + timeout_s
        try:
            if args.agent_backend is not None:
                self._agent = NativeAgent(
                    model=args.model, control=self._control, role="main",
                    **NativeAgent.config_options(args),
                )
            self._assembly = assemble_session(args, control=self._control)
            assembly = self._assembly
            self.events.open(assembly.session_dir, artifacts=assembly.artifacts)
            assembly.toolkit.set_event_bus(self.events)
            self._tools = ToolClient(assembly.executor, self._require_active)
            if args.instruction is None:
                args.instruction = assembly.integration_session.episode.instruction
            self.events.emit(SessionOpened(integration=args.integration, instruction=args.instruction))
            bind_events = getattr(assembly.integration_session.episode, "bind_events", None)
            if bind_events is not None:
                bind_events(self.events.emit)
            self._ready_at = time.time()
            return self
        except BaseException as error:
            if self._assembly is not None:
                self.finish(error=f"Session startup failed: {error}")
            else:
                self._closed = True
                close_resource(self._agent)
                close_resource(self.events)
            raise

    def run_agent(self) -> RunResult:
        if self._args.agent_backend is None:
            raise ValueError("run_agent requires SessionConfig.agent")
        if self._agent_started:
            raise RuntimeError("This session has already run an agent")
        try:
            self.start()
        except BaseException as error:
            self.finish(error=f"Agent startup failed: {error}")
            raise
        self._agent_started = True
        self._agent_started_at = time.time()
        args, assembly = self._args, self._assembly
        error_msg = None
        try:
            logger.info("Task: %s", args.instruction)
            episode = assembly.integration_session.episode
            environment = None if episode is None else episode.description.environment
            current_robot_state = _snapshot_robot_state(episode, source="initial") or assembly.initial_robot_state
            self._agent_result = _run_agent(
                self._agent,
                prompt=assembly.build_prompt(args.instruction),
                task=args.instruction,
                toolkit=assembly.toolkit,
                executor=assembly.executor,
                max_turns=args.max_turns,
                event_bus=self.events,
                session_dir=assembly.session_dir,
                environment=environment,
                initial_robot_state=assembly.initial_robot_state,
                current_robot_state=current_robot_state,
                observation_provider=_turn_observation_provider(episode),
            )
            _log_agent_result(self._agent_result)
        except KeyboardInterrupt as error:
            self.cancel()
            error_msg = "Interrupted by user (Ctrl-C)"
            if isinstance(error, AgentInterrupted):
                self._agent_result = error.result
            else:
                self.events.emit(AgentRunFinished(success=False, message=error_msg))
            raise
        except Exception as error:
            error_msg = f"Agent crashed: {type(error).__name__}: {error}"
            logger.exception(error_msg)
            self.events.emit(ErrorEvent(message=error_msg))
            self.events.emit(AgentRunFinished(success=False, message=error_msg))
        finally:
            self.finish(error=error_msg)
        return self.result

    def subscribe(self, callback: Callable[[Event], None]) -> None:
        """Observe events; callback failures are recorded without aborting execution."""
        if self._closed:
            raise RuntimeError("Session is closed")
        self.events.subscribe(callback)

    def cancel(self) -> None:
        """Request planner cancellation; this is not a physical emergency stop."""
        self._control.stop("cancelled", "Session cancelled.")

    def finish(self, *, error: str | None = None) -> RunResult | None:
        """Drain work, finalize once, persist and close owned connections."""
        if self._closed:
            return self.result
        self._closed = True
        if self._assembly is None:
            close_resource(self.events)
            return None
        assembly = self._assembly
        try:
            self.result = _finalize_run(
                assembly, self.events, self._args, self._agent_result, error, self._started,
            )
        finally:
            for resource in (self._agent, assembly.integration_session):
                close_resource(resource)
        return self.result

    def close(self) -> None:
        self.finish()

    def __enter__(self) -> Session:
        return self.start()

    def __exit__(self, exc_type, exc, tb):
        self.finish(error=f"{exc_type.__name__}: {exc}" if exc_type else None)


def run_session(config: SessionConfig) -> RunResult:
    """Run one configured agent and return its official episode result."""
    if config.agent is None:
        raise ValueError("run requires SessionConfig.agent; use Session for direct tools")
    with Session(config) as session:
        return session.run_agent()


def run(args) -> None:
    """CLI adapter retaining process deadlines and exit status outside the Python API."""
    if deadline := runtime_env("EPISODE_DEADLINE"):
        args._episode_deadline = float(deadline)
    logger.info("Starting: integration=%s, agent=%s",
                args.integration, args.agent_backend)
    logger.info("Limits: max_turns=%s, timeout=%s, reasoning_effort=%s",
                args.max_turns, args.episode_timeout_s or "none", args.reasoning_effort)
    session = Session._from_resolved(args)
    try:
        session.start()
    except Exception as error:
        logger.error("Integration session startup failed: %s", error)
        raise SystemExit(1) from error
    try:
        result = session.run_agent()
    except KeyboardInterrupt:
        result = session.result
    if result is not None and result.exit_code:
        raise SystemExit(result.exit_code)


def _log_agent_result(result):
    if result.success:
        logger.info(
            "Completed (turns=%d): %s", result.turns_used, result.message[:200]
        )
    else:
        logger.error(
            "Failed (turns=%d): %s",
            result.turns_used,
            (result.error or result.message)[:200],
        )


def _finalize_run(
    assembly,
    events: EventLog,
    args,
    result,
    error_msg,
    started,
) -> RunResult:
    """Close executor, seal the episode, then publish its result."""
    lifecycle_outcome: EpisodeOutcome | None = (
        EpisodeOutcome(
            success=None,
            accepted=False,
            retryable=True,
            failure_category="execution_uncertain",
        )
        if result is not None and result.cleanup_error
        else None
    )
    # Drain background physical actions before reading the official outcome;
    # otherwise terminated would describe an intermediate state.
    try:
        assembly.executor.close()
    except Exception as exc:
        logger.error("Runtime did not finish physical actions: %s", exc)
        lifecycle_outcome = lifecycle_outcome or EpisodeOutcome(
            success=None,
            accepted=False,
            retryable=True,
            failure_category="execution_uncertain",
        )

    # Integration sessions own sealing and outcome reads; finalize before closing resources.
    # Persistent simulators and hardware both require this order, not agent-reported success.
    storage_errors = None
    try:
        finalized = assembly.integration_session.finalize(
            agent_result=result,
            error=error_msg,
        )
        # Keep file errors even when lifecycle policy replaces the evaluation outcome.
        storage_errors = finalized.metadata.get("storage_errors")
        outcome = lifecycle_outcome or finalized
    except Exception as e:  # noqa: BLE001 - persist results and reclaim resources even on failure.
        logger.warning("Integration session finalization failed: %s", e)
        outcome = lifecycle_outcome or EpisodeOutcome(
            success=None,
            accepted=False,
            failure_category="session_finalize_failed",
        )

    provider_error = getattr(result, "provider_error", None)
    if provider_error and lifecycle_outcome is None:
        # Mark provider failures as infrastructure errors; the integration retry policy applies below.
        outcome = EpisodeOutcome(
            success=None,
            accepted=False,
            retryable=True,
            failure_category="provider_transport",
            metadata=outcome.metadata,
        )
    # Physical episodes must not be replayed by provider/lifecycle overrides.
    if not assembly.allow_automatic_retry and outcome.retryable:
        outcome = replace(outcome, retryable=False)
    task_success = outcome.success

    storage_errors = {**(storage_errors or {}), **events.errors} or None
    artifact_storage = finish_artifacts(assembly.artifacts)
    finally_error = None
    finished_at = time.time()
    record = build_run_result(
        args,
        agent_result=result,
        error_msg=error_msg,
        elapsed_s=finished_at - started,
        outcome=outcome,
        storage_errors=storage_errors,
        artifact_storage=artifact_storage,
    )
    record = normalize_run_result(assembly.session_dir, record)
    try:
        events.emit(RunSummary(summary=compact_summary(record)))
        events.emit(SessionClosed(task_success=outcome.success, accepted=outcome.accepted,
                                  failure_category=outcome.failure_category))
    except Exception as error:
        finally_error = error
    finally:
        close_resource(events)
    if events.errors:
        record.setdefault("storage_errors", {}).update(events.errors)
    if events.trajectory_failed:
        finally_error = finally_error or RuntimeError("Trajectory could not be sealed")
    if finally_error:
        logger.error("Failed to seal trajectory: %s", finally_error)
        record.setdefault("storage_errors", {})[TRAJECTORY] = str(finally_error)
    else:
        logger.info("Evaluation result: task_success=%s -> %s", task_success, assembly.session_dir / TRAJECTORY)

    exit_code = _result_exit_code(
        outcome=outcome,
        task_success=task_success,
        agent_result=result,
        error_msg=error_msg,
    )
    if finally_error and not exit_code:
        exit_code = 1
    return RunResult(assembly.session_dir, record, exit_code)


def _result_exit_code(*, outcome, task_success, agent_result, error_msg) -> int:
    """Return 75 for retryable outcomes, 0 for success, and 1 for other failures."""
    if outcome.retryable:
        return 75
    if not outcome.accepted:
        return 1
    if task_success is None:
        ok = not error_msg and (agent_result is None or agent_result.success)
    else:
        ok = task_success and not error_msg
    return 0 if ok else 1


def _run_agent(
    agent,
    *,
    announce_finish=True,
    **request,
):
    """Run the built-in tool-calling agent once."""
    event_bus = request.get("event_bus")
    result = None
    interruption = None
    cleanup_errors = []

    try:
        result = agent.run(**request)
    except AgentInterrupted as error:
        result = error.result
        interruption = error
    finally:
        try:
            agent.close()
        except Exception as exc:
            cleanup_errors.append(f"Agent cleanup failed: {exc}")
    if cleanup_errors:
        result.cleanup_error = "; ".join(cleanup_errors)
        result.error = result.error or result.cleanup_error
        logger.error(result.cleanup_error)
        if event_bus is not None:
            event_bus.emit(ErrorEvent(message=result.cleanup_error))
    task_success = None
    solved = getattr(request.get("toolkit"), "task_succeeded", None)
    if callable(solved):
        try:
            task_success = solved()
        except Exception as exc:
            logger.warning("Failed to read task_success: %s", exc)
    if event_bus is not None and announce_finish:
        event_bus.emit(
            AgentRunFinished(
                success=result.success,
                task_success=task_success,
                turns=result.turns_used,
                steps=result.steps_used,
                tool_calls=result.tool_calls,
                message=result.error or result.message,
                elapsed_s=result.elapsed_s,
            )
        )
    if interruption is not None:
        raise interruption
    return result
