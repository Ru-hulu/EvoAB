"""Runtime assembly and single-episode SDK and CLI lifecycles."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any
from uuid import uuid4

from evoab.agent.context import TOOL_CONTEXT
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
from evoab.records.artifacts.trajectory import TRAJECTORY, compact_summary, read_run_records, write_start_failure
from evoab.records.artifacts.usage import LLM_CALLS_FILE, collect_run_timing, flush_run_calls
from evoab.records.events import AgentRunFinished, ErrorEvent, Event, EventBus, SessionClosed, SessionOpened
from evoab.records.events.core import RunSummary
from evoab.records.events.subscribers import EventJsonlSubscriber, EventSubscriptions
from evoab.records.telemetry import TelemetrySession, create_telemetry
from evoab.records.telemetry.logging import get_logger
from evoab.runtime import ToolExecutor, connect_execution_events, create_executor
from evoab.runtime.episode import EpisodeControl
from evoab.runtime.views import ToolView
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
    telemetry: TelemetrySession
    allow_automatic_retry: bool = True
    entry_executor: ToolExecutor | None = None
    obs_proxy: Any | None = None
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
        from evoab.tools.scene.perception import snapshot_images, snapshot_metadata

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
        metadata = round_physical({
            "snapshot_id": snapshot["snapshot_id"],
            "state_version": snapshot["state_version"],
            "step": (snapshot.get("state") or {}).get("native_steps"),
            "image_cameras": [image.name for image in images],
            **snapshot_metadata(snapshot, [image.name for image in images], mirror=episode.artifact_mirror),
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
    obs_proxy = None
    output_dir = args.output_dir
    session_id = (
        f"{args.integration}_{args.agent_backend or 'tools'}_{int(time.time())}_{uuid4().hex[:8]}"
    )
    session_dir = Path(getattr(args, "_session_dir", None) or Path(output_dir) / session_id).resolve()
    session_dir.mkdir(parents=True, exist_ok=True)
    (session_dir / "scratch").mkdir(exist_ok=True)
    telemetry = create_telemetry(
        session_dir, getattr(args, "telemetry", "off"), component="harness"
    )

    artifacts = ArtifactStore(session_dir)
    try:
        integration_mod = load_integration(args.integration)
        integration_spec = integration_mod.get_integration_spec()
        modules = integration_spec.tool_modules
        if getattr(args, "tools_file", None):
            from evoab.envs.episode_tools import USER_TOOLS_MODULE
            modules = (*modules, USER_TOOLS_MODULE)
        if getattr(args, "obs_pipeline", None) and not getattr(args, "_obs_proxied", False):
            from evoab.envs.observation.toolpackage import ObservationProxyServer, load_pipeline_config

            obs_proxy = ObservationProxyServer(
                upstream_url=args.env_url,
                config=load_pipeline_config(args.obs_pipeline),
                archive_dir=session_dir / "obs_toolpackage",
                accounting_dir=session_dir,
                default_sam3_url=getattr(args, "sam3_url", None),
            )
            obs_proxy.start()
            args._upstream_env_url = args.env_url
            args.env_url = obs_proxy.url
            args._obs_proxied = True
        session = integration_spec.create_session(
            IntegrationContext(
                args=args,
                session_dir=session_dir,
                artifacts=artifacts,
                tracer=telemetry.tracer,
                tool_modules=modules,
                control=control,
            )
        )
        session.start()
        check_depth_input(getattr(args, "depth", None), getattr(session.episode, "description", None))

        assembly = session.tool_assembly
        args.tool_modules = tuple(bound.module.name for bound in assembly.bindings)
        telemetry.annotate(
            integration=args.integration,
            agent_backend=args.agent_backend,
            model=args.model,
            agent_context=TOOL_CONTEXT,
            tool_return_mode=args.tool_return_mode,
            resource_scheduling=args.resource_scheduling,
            tool_modules=args.tool_modules,
        )

        tools = assembly.tools
        policies = assembly.policies
        tool_names = frozenset(tool.name for tool in tools)
        prompt_tool_names = tuple(sorted(tool_names))

        toolkit = Toolkit(stop_condition=lambda: control.stopped)
        # Preserve tool order so provider composition does not change model-visible schema order.
        toolkit.register_tools(sorted(tools, key=lambda tool: tool.name))
        listeners = tuple(listener for provider in assembly.providers for listener in getattr(provider, "listeners", ()))
        execution_mode = getattr(args, "execution_mode", None) or integration_spec.execution_mode
        telemetry.annotate(execution_mode=execution_mode)
        executor = create_executor(
            execution_mode, toolkit, policies, listeners=listeners, tracer=telemetry.tracer,
            tool_return_mode=args.tool_return_mode,
            resource_scheduling=args.resource_scheduling,
        )
        for provider in assembly.providers:
            if hasattr(provider, "bind_executor"):  # tools that call other tools (user @tool functions)
                provider.bind_executor(executor)
        entry_executor: ToolExecutor = executor
        if args.tool_style == "compact":
            from evoab.tools.clean import result_view
            entry_executor = ToolView(executor, tool_names, role="main", model_view=result_view)
        schemas = entry_executor.get_tool_schemas()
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
            style=args.tool_style,
            initial_observation=args.initial_observation,
            tool_return_mode=args.tool_return_mode,
            resource_scheduling=args.resource_scheduling,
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
            if references:
                base_prompt = base_prompt.append(user=(
                    "Robot reference resources (read-only exact paths; use native file tools when needed):\n"
                    + json.dumps(references, allow_nan=False)))
            if initial_metadata is not None:
                from evoab.tools.clean import result_view
                model_metadata = result_view(initial_metadata, initial=True)
                base_prompt = replace(base_prompt, images=initial_images).append(
                    user="Initial RGB observation (images in observation.image_cameras order):\n"
                         + json.dumps(model_metadata, allow_nan=False, separators=(",", ":")),
                )
            for contribution in assembly.contributions_for(tool_names, args.tool_style):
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
            telemetry=telemetry,
            allow_automatic_retry=integration_spec.allow_automatic_retry,
            entry_executor=entry_executor,
            obs_proxy=obs_proxy,
            initial_robot_state=_snapshot_robot_state(session.episode, source="initial"),
        )
    except BaseException as exc:
        # Stop producers and finish persistence before publishing even a failed startup.
        for resource in (executor, session, obs_proxy, telemetry):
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

    Use one calling thread per Session. Background tool jobs share its executor;
    cancel() may be called by another thread to request agent cancellation.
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
        self.events = EventBus()
        self._subscriptions = EventSubscriptions(self.events)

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
            self._subscriptions.add(EventJsonlSubscriber(assembly.session_dir, artifacts=assembly.artifacts))
            assembly.toolkit.set_event_bus(self.events)
            connect_execution_events(assembly.executor, self.events)
            self._tools = ToolClient(assembly.entry_executor, self._require_active)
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
                close_resource(self._subscriptions)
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
            with assembly.telemetry.tracer.span("agent.run", agent_backend=args.agent_backend, model=args.model):
                episode = assembly.integration_session.episode
                environment = None if episode is None else episode.description.environment
                current_robot_state = _snapshot_robot_state(episode, source="initial") or assembly.initial_robot_state
                self._agent_result = _run_agent(
                    self._agent,
                    prompt=assembly.build_prompt(args.instruction),
                    task=args.instruction,
                    toolkit=assembly.toolkit,
                    executor=assembly.entry_executor,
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
        self._subscriptions.add(callback)

    def cancel(self) -> None:
        """Request planner cancellation; this is not a physical emergency stop."""
        self._control.stop("cancelled", "Session cancelled.")

    def finish(self, *, error: str | None = None) -> RunResult | None:
        """Drain work, finalize once, persist and close owned connections."""
        if self._closed:
            return self.result
        self._closed = True
        if self._assembly is None:
            close_resource(self._subscriptions)
            return None
        assembly = self._assembly
        pending_job = None
        try:
            self.result, pending_job = _finalize_run(
                assembly, self._subscriptions, self._args, self._agent_result, error, self._started,
                ready_at=self._ready_at, agent_started_at=self._agent_started_at, bus=self.events,
            )
        finally:
            for resource in (self._agent, assembly.integration_session, assembly.obs_proxy, assembly.telemetry):
                close_resource(resource)
        if pending_job is not None and self.result is not None:
            self.result = _run_post_seal_verification(
                self.result,
                pending_job,
                self._args,
                on_update=lambda updated: setattr(self, "result", updated),
            )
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
    logger.info("Starting: integration=%s, agent=%s, return=%s, scheduling=%s, execution=%s",
                args.integration, args.agent_backend, args.tool_return_mode, args.resource_scheduling,
                getattr(args, "execution_mode", None) or "integration default")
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
    subscriptions,
    args,
    result,
    error_msg,
    started,
    *,
    ready_at: float | None = None,
    agent_started_at: float | None = None,
    bus,
) -> tuple[RunResult, Any]:
    """Drain physical work, seal the episode, then publish its result."""
    finalize_started_at = time.time()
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

    storage_errors = {**(storage_errors or {}), **subscriptions.errors} or None
    try:
        flush_run_calls(assembly.session_dir)
    except OSError as error:
        storage_errors = {**(storage_errors or {}), LLM_CALLS_FILE: str(error)}
    artifact_storage = finish_artifacts(assembly.artifacts)
    finally_error = None
    finished_at = time.time()
    try:
        timing = collect_run_timing(
            assembly.session_dir,
            started_at=started,
            ready_at=ready_at,
            agent_started_at=agent_started_at,
            finalize_started_at=finalize_started_at,
            finished_at=finished_at,
        )
    except Exception as error:  # noqa: BLE001 - timing summary must never block sealing.
        logger.warning("Could not collect run timing: %s", error)
        storage_errors = {**(storage_errors or {}), "timing": f"{type(error).__name__}: {error}"}
        timing = None
    record = build_run_result(
        args,
        agent_result=result,
        error_msg=error_msg,
        elapsed_s=finished_at - started,
        outcome=outcome,
        storage_errors=storage_errors,
        artifact_storage=artifact_storage,
        timing=timing,
    )
    verifier_url = getattr(args, "verifier_url", None)
    verifier_model = getattr(args, "verifier_model", None)
    verify_requested = bool(verifier_url or verifier_model)
    job = None
    if verify_requested:
        from evoab.servers.verifier.contracts import VerificationJob
        candidate = VerificationJob.for_session(assembly.session_dir, uuid4())
        errors = record.get("storage_errors", {})
        unavailable = []
        episode = assembly.integration_session.episode
        if getattr(episode, "outcome", None) is None or "native_outcome" in errors:
            unavailable.append("native_outcome")
        trajectory_failed = any(EventJsonlSubscriber.__name__ in key.split("/") for key in errors)
        if trajectory_failed or "sample_index" in errors or not candidate.trajectory_path.is_file():
            unavailable.append(TRAJECTORY)
        if unavailable:
            record["verification"] = {"status": "incomplete", "missing_inputs": unavailable,
                                      "error": "Execution evidence could not be finalized"}
        else:
            job = candidate
            pending = {"request_id": str(job.request_id), "status": "pending"}
            if verifier_model:
                pending["preset"] = verifier_model
            record["verification"] = pending
    record = normalize_run_result(assembly.session_dir, record)
    try:
        bus.emit(RunSummary(summary=compact_summary(record)))
        bus.emit(SessionClosed(task_success=outcome.success, accepted=outcome.accepted,
                               failure_category=outcome.failure_category))
    except Exception as error:
        finally_error = error
    finally:
        close_resource(subscriptions)
    if subscriptions.errors:
        record.setdefault("storage_errors", {}).update(subscriptions.errors)
    if any(EventJsonlSubscriber.__name__ in key.split("/") for key in subscriptions.errors):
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
    pending_job = job if (job is not None and not finally_error) else None
    if (finally_error or (verify_requested and job is None)) and not exit_code:
        exit_code = 1
    return RunResult(assembly.session_dir, record, exit_code), pending_job


def _run_post_seal_verification(
    run_result: RunResult,
    job,
    args,
    *,
    on_update: Callable[[RunResult], None] | None = None,
) -> RunResult:
    """Run external or in-process verification after episode/container resources are released."""
    session_dir = run_result.session_dir
    record = run_result.record
    exit_code = run_result.exit_code
    verifier_url = getattr(args, "verifier_url", None)
    verifier_model = getattr(args, "verifier_model", None)
    if verifier_url:
        from evoab.servers.verifier.client import submit_verification
        try:
            submit_verification(verifier_url, job, args.verifier_timeout_s)
        except Exception as error:
            # A lost ACK leaves the worker free to finish its append.
            logger.error("Verification completion unconfirmed for %s: %s", job.request_id, error)
            exit_code = exit_code or 1
    elif verifier_model:
        from evoab.servers.verifier.server import process_job
        try:
            process_job(job, session_dir.parent.resolve(), model_preset=verifier_model)
        except BaseException as error:  # noqa: BLE001 - persist failed status even on interrupt so runs never stick pending.
            is_interrupt = not isinstance(error, Exception)
            reason = "Verification interrupted before completion" if is_interrupt else f"Verification failed: {error}"
            logger.error("In-process verification failed for %s: %s", job.request_id, error)
            failed_payload = {
                "request_id": str(job.request_id),
                "status": "failed",
                "backend": "vlm",
                "preset": verifier_model,
                "result": "insufficient_evidence",
                "evidence": [],
                "failure_reason": reason,
                "lesson": "",
            }
            try:
                from evoab.records.artifacts.trajectory import append_verification
                append_verification(job.trajectory_path, failed_payload)
            except (OSError, ValueError) as persist_error:
                logger.error("Could not persist failed verification status for %s: %s", job.request_id, persist_error)
            exit_code = exit_code or 1
            try:
                persisted = read_run_records(session_dir).result
            except (OSError, ValueError):
                persisted = None
            if isinstance(persisted, dict) and (persisted.get("verification") or {}).get("status") == "failed":
                record = persisted
            else:
                record = {**record, "verification": failed_payload}
            updated = RunResult(session_dir, record, exit_code)
            if on_update is not None:
                on_update(updated)
            if is_interrupt:
                raise
            return updated
    try:
        persisted = read_run_records(session_dir).result or {}
        saved = persisted.get("verification")
        if not isinstance(saved, dict) or saved.get("request_id") != str(job.request_id):
            raise ValueError("No matching verification request in the trajectory")
        record = persisted
        if saved.get("status") != "completed":
            raise ValueError("No matching completed verification in the trajectory")
    except (OSError, ValueError) as error:
        logger.error("Incomplete persisted verification: %s", error)
        exit_code = exit_code or 1
    updated = RunResult(session_dir, record, exit_code)
    if on_update is not None:
        on_update(updated)
    return updated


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
