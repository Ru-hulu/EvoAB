"""Runtime assembly and single-episode SDK, CLI and TUI lifecycles."""

from __future__ import annotations

import json
import os
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, BinaryIO
from uuid import uuid4

from evoab.records.artifacts.run import build_run_result, normalize_run_result
from evoab.records.artifacts.records import RunResult
from evoab.records.artifacts.trajectory import TRAJECTORY, compact_summary, read_run_records, write_start_failure
from evoab.records.artifacts.usage import LLM_CALLS_FILE, collect_run_timing, flush_run_calls
from evoab.tools.client import ToolClient
from evoab.config import SessionConfig
from evoab.records.events import SessionOpened, SessionClosed
from evoab.records.events.core import RunSummary
from evoab.records.artifacts.store import ArtifactStore
from evoab.records.events.subscribers import (
    ConsoleSubscriber,
    EventJsonlSubscriber,
    EventSubscriptions,
)
from evoab.config import runtime_env
from evoab.agent.context import TOOL_CONTEXT
from evoab.agent.context.prompt import PromptContext, assemble_prompt, get_prompt_builder
from evoab.records.events import ErrorEvent, EventBus, AgentRunFinished, Event
from evoab.agent.loop import NativeAgent
from evoab.agent.contracts import AgentInterrupted
from evoab.envs import load_integration
from evoab.envs.base import (
    IntegrationSession,
    IntegrationContext,
    EpisodeOutcome,
)
from evoab.runtime import (
    create_executor,
    ToolExecutor,
    connect_execution_events,
)
from evoab.records.telemetry import TelemetrySession, create_telemetry
from evoab.records.telemetry.logging import get_logger
from evoab.tools.toolkit import Toolkit
from evoab.runtime.views import ToolView
from evoab.runtime.episode import EpisodeControl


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
    # What the entry role sees of the shared executor (the executor itself for one-role recipes).
    entry_executor: ToolExecutor | None = None
    role_tools: dict[str, frozenset[str]] = field(default_factory=dict)
    delegation: "RoleDispatch | None" = None
    obs_proxy: Any | None = None
    experience_lock: BinaryIO | None = None
    # The action-chunk tool agent roles call when they also act through action.
    chunk_tool: str | None = None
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


class RoleDispatch:
    """Late binding between delegate tools (assembled first) and the session that runs roles."""

    def __init__(self):
        self._run = None

    def bind(self, run: Callable[[str, str], dict]) -> None:
        self._run = run

    def __call__(self, role: str, instruction: str) -> dict:
        if self._run is None:
            return {"role": role, "error": "Delegation is only available while an agent runs"}
        return self._run(role, instruction)


def _role_view(executor, names, role, *, role_run=None):
    from evoab.tools.clean import result_view
    return ToolView(executor, names, role=role.name, role_run=role_run,
                    model_view=result_view if role.role.style == "compact" else None)


def assemble_session(args, *, control: EpisodeControl | None = None) -> SessionAssembly:
    """Assemble tools and executor through IntegrationSession without depending on transport details."""
    from evoab.agent.memory import experience
    control = control if control is not None else EpisodeControl()
    session = None
    executor = None
    obs_proxy = None
    experience_lock = None
    output_dir = args.output_dir
    session_id = (
        f"{args.integration}_{args.agent_backend or 'tools'}_{int(time.time())}_{uuid4().hex[:8]}"
    )
    session_dir = Path(getattr(args, "_session_dir", None) or Path(output_dir) / session_id).resolve()
    session_dir.mkdir(parents=True, exist_ok=True)
    if receipt := os.environ.get("_EVOAB_SEQUENCE_RECEIPT"):
        Path(receipt).write_text(str(session_dir), encoding="utf-8")
    (session_dir / "scratch").mkdir(exist_ok=True)
    telemetry = create_telemetry(
        session_dir, getattr(args, "telemetry", "off"), component="harness"
    )

    artifacts = ArtifactStore(session_dir)
    try:
        compiled = args.compiled_recipe
        if getattr(args, "experience_dir", None) and args.recipe.loop.episodes.carry:
            experience_lock = experience.reserve(Path(args.experience_dir))
        experience.prepare(args, session_dir)
        (session_dir / "recipe.json").write_text(json.dumps(
            {"id": args.recipe_id, "source": getattr(args, "recipe_source", None),
             "agent_context": TOOL_CONTEXT,
             "overrides": getattr(args, "recipe_overrides", {}),
             "recipe": compiled.recipe.model_dump(mode="json")}, indent=2, allow_nan=False) + "\n")
        multi_role = len(compiled.roles) > 1
        integration_mod = load_integration(args.integration)
        integration_spec = integration_mod.get_integration_spec()
        modules = integration_spec.tool_modules if not compiled.entry.stateless else ()
        if compiled.user_tools:
            from evoab.envs.episode_tools import USER_TOOLS_MODULE
            modules = (*modules, USER_TOOLS_MODULE)
        if any(role.emits_chunks for role in compiled.roles.values()):
            from evoab.agent.act.action.tool import ACTION_MODULE
            modules = (*modules, ACTION_MODULE)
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
        from evoab.recipe.compiler import check_inputs
        check_inputs(args.recipe.inputs, getattr(session.episode, "description", None))

        assembly = session.tool_assembly
        args.tool_modules = tuple(bound.module.name for bound in assembly.bindings)
        args.observation_profile = args.integration if "observation" in args.tool_modules else "none"
        telemetry.annotate(
            integration=args.integration,
            agent_backend=args.agent_backend,
            model=args.model,
            recipe=args.recipe_id,
            act=list(args.act),
            tool_return_mode=args.tool_return_mode,
            resource_scheduling=args.resource_scheduling,
            tool_modules=args.tool_modules,
        )

        tools = assembly.tools
        policies = assembly.policies
        episode_tools = {tool.name for bound in assembly.bindings if bound.module.name != "action" for tool in bound.tools}
        chunk_tool = next((tool.name for bound in assembly.bindings if bound.module.name == "action"
                           for tool in bound.tools), None)
        dispatch = None
        targets = {}
        for role in compiled.roles.values():
            for name in role.role.delegates:
                target = compiled.roles[name]
                from evoab.agent.team.delegation.provider import DelegateTarget
                targets[name] = DelegateTarget(name, target.role.description, target.act, target.stateless)
        if targets:
            from evoab.agent.team.delegation.provider import DelegationTools, tool_policies as delegation_policies
            dispatch = RoleDispatch()
            tools.extend(DelegationTools(targets, dispatch).get_tools())
            policies.update(delegation_policies(targets))

        def visible(role) -> frozenset[str]:
            from evoab.agent.team.delegation.provider import tool_name
            if role.stateless:
                return frozenset()
            names = episode_tools | {tool_name(target) for target in role.role.delegates}
            if role.emits_chunks and chunk_tool:
                names.add(chunk_tool)
            return frozenset(names)

        role_tools = {name: visible(role) for name, role in compiled.roles.items()}
        entry_name = compiled.recipe.loop.entry

        prompt_tool_names = tuple(sorted(role_tools[entry_name]))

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
        entry_executor = executor
        if multi_role or args.tool_style == "compact":
            entry_executor = _role_view(executor, role_tools[entry_name], compiled.entry)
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
            act=args.act,
            task="",
            action_model_name=session.action_model_name,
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

        def build_prompt(task: str, role: str | None = None):
            compiled_role = compiled.roles[role or entry_name]
            is_entry = compiled_role.name == entry_name
            if is_entry:
                context = replace(prompt_context, task=task)
            else:
                context = replace(
                    prompt_context, task=task, act=compiled_role.act, style=compiled_role.role.style,
                    initial_observation=False, session_dir=None,
                    tool_return_mode=args.tool_return_mode,
                    tool_names=tuple(sorted(role_tools[compiled_role.name])))
            base_prompt = prompt_builder(context)
            if references:
                base_prompt = base_prompt.append(user=(
                    "Robot reference resources (read-only exact paths; use native file tools when needed):\n"
                    + json.dumps(references, allow_nan=False)))
            if initial_metadata is not None and is_entry:
                from evoab.tools.clean import result_view
                model_metadata = result_view(initial_metadata, initial=True)
                base_prompt = replace(base_prompt, images=initial_images).append(
                    user="Initial RGB observation (images in observation.image_cameras order):\n"
                         + json.dumps(model_metadata, allow_nan=False, separators=(",", ":")),
                )
            for contribution in assembly.contributions_for(role_tools[compiled_role.name], compiled_role.role.style):
                base_prompt = base_prompt.append(
                    system=contribution.system, user=contribution.user, source=contribution.source,
                )
            if compiled_role.prompt_text and not compiled_role.stateless:
                base_prompt = base_prompt.append(system=compiled_role.prompt_text,
                                                 source=f"recipe:{args.recipe_id}:{compiled_role.name}")
            if is_entry and getattr(args, "programs_dir", None):
                base_prompt = base_prompt.append(system=experience.PROGRAMS_NOTE.format(path=args.programs_dir),
                                                 source="experience:programs")
            prompt = assemble_prompt(base_prompt, context)
            if not is_entry:
                directory = session_dir / "prompts"
                directory.mkdir(exist_ok=True)
                (directory / f"{compiled_role.name}.md").write_text(prompt.flatten(), encoding="utf-8")
            return prompt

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
            role_tools=role_tools,
            delegation=dispatch,
            obs_proxy=obs_proxy,
            experience_lock=experience_lock,
            chunk_tool=chunk_tool,
            initial_robot_state=_snapshot_robot_state(session.episode, source="initial"),
        )
    except BaseException as exc:
        # Stop producers and finish persistence before publishing even a failed startup.
        for resource in (experience_lock, executor, session, obs_proxy, telemetry):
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

    def _initialize(self, args, *, console=False):
        self._args = args
        self._console = console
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
        self._role_runs = 0
        self._role_lock = threading.Lock()
        self.result: RunResult | None = None
        self.events = EventBus()
        self._subscriptions = EventSubscriptions(self.events)

    @classmethod
    def _from_resolved(cls, args, *, console=False):
        session = cls.__new__(cls)
        session._initialize(args, console=console)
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
            entry_role = getattr(getattr(getattr(args, "compiled_recipe", None), "recipe", None), "loop", None)
            entry_role_name = getattr(entry_role, "entry", "main") or "main"
            if args.agent_backend is not None:
                self._agent = NativeAgent(
                    model=args.model, control=self._control, role=entry_role_name,
                    **NativeAgent.config_options(args),
                )
            self._assembly = assemble_session(args, control=self._control)
            assembly = self._assembly
            if self._console:
                self._subscriptions.add(ConsoleSubscriber())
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
            if assembly.delegation is not None:
                assembly.delegation.bind(self._run_role)
            with assembly.telemetry.tracer.span("agent.run", agent_backend=args.agent_backend, model=args.model,
                                                recipe=args.recipe_id, act=",".join(args.act)):
                if args.compiled_recipe.entry.stateless:
                    self._agent_result = _run_direct(self._agent, args, assembly, self.events)
                else:
                    episode = assembly.integration_session.episode
                    environment = None if episode is None else episode.description.environment
                    current_robot_state = _snapshot_robot_state(episode, source="initial") or assembly.initial_robot_state
                    self._agent_result = _run_agent(self._agent, act=args.act, chunk_tool=assembly.chunk_tool,
                        artifacts=assembly.artifacts, tracer=assembly.telemetry.tracer,
                        prompt=assembly.build_prompt(args.instruction), task=args.instruction,
                        toolkit=assembly.toolkit, executor=assembly.entry_executor, max_turns=args.max_turns,
                        event_bus=self.events, session_dir=assembly.session_dir, environment=environment,
                        initial_robot_state=assembly.initial_robot_state, current_robot_state=current_robot_state,
                        observation_provider=_turn_observation_provider(episode))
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

    def _run_role(self, role: str, instruction: str) -> dict:
        """Run another recipe role against this episode; called by its delegate tool."""
        from evoab.agent.team.roles import role_namespace

        args, assembly = self._args, self._assembly
        compiled = args.compiled_recipe.roles[role]
        role_args = role_namespace(args, compiled)
        with self._role_lock:
            self._role_runs += 1
            run_dir = assembly.session_dir / "roles" / f"{self._role_runs:03d}_{role}"
        (run_dir / "scratch").mkdir(parents=True, exist_ok=True)
        started = time.time()
        agent_name = role_args.agent_backend
        agent = NativeAgent(model=role_args.model, control=self._control, role=role, accounting_dir=assembly.session_dir,
                            **NativeAgent.config_options(role_args))
        try:
            with assembly.telemetry.tracer.span("role.run", role=role, agent_backend=agent_name,
                                                model=role_args.model, act=",".join(compiled.act)):
                if compiled.stateless:
                    try:
                        result = agent.run_direct(episode=assembly.integration_session.episode,
                                                  integration=args.integration, instruction=instruction,
                                                  session_dir=run_dir)
                    finally:
                        agent.close()
                else:
                    view = _role_view(assembly.executor, assembly.role_tools[role], compiled, role_run=run_dir.name)
                    episode = assembly.integration_session.episode
                    environment = None if episode is None else episode.description.environment
                    role_current_state = _snapshot_robot_state(episode, source="delegation_start") or assembly.initial_robot_state
                    result = _run_agent(agent, act=compiled.act, chunk_tool=assembly.chunk_tool,
                        artifacts=assembly.artifacts,
                        tracer=assembly.telemetry.tracer, prompt=assembly.build_prompt(instruction, role),
                        task=instruction, toolkit=assembly.toolkit, executor=view,
                        max_turns=compiled.role.max_turns, event_bus=self.events, session_dir=run_dir,
                        environment=environment, initial_robot_state=assembly.initial_robot_state,
                        current_robot_state=role_current_state,
                        observation_provider=_turn_observation_provider(episode), announce_finish=False)
        except Exception as error:  # noqa: BLE001 - a failed sub-run is a report, not a crashed episode.
            logger.exception("Role %s failed", role)
            return {"role": role, "act": list(compiled.act), "error": f"{type(error).__name__}: {error}",
                    "run_dir": str(run_dir), "elapsed_s": round(time.time() - started, 3)}
        finished_at = time.time()
        role_timing = None
        try:
            role_timing = collect_run_timing(
                run_dir, started_at=started, agent_started_at=started,
                finalize_started_at=finished_at, finished_at=finished_at, call_directory=assembly.session_dir, role_run=run_dir.name,
            )
        except Exception as error:  # noqa: BLE001 - accounting must not abort role completion.
            logger.warning("Could not collect role timing for %s: %s", role, error)
        report = {"role": role, "act": list(compiled.act), "success": result.success,
                  "message": result.message[:4000], "error": result.error, "stop_reason": result.stop_reason,
                  "turns": result.turns_used, "tool_calls": result.tool_calls, "steps": result.steps_used,
                  "elapsed_s": round(finished_at - started, 3), "run_dir": str(run_dir)}
        if role_timing is not None:
            report["timing"] = role_timing
        (run_dir / "report.json").write_text(json.dumps(report, indent=2, default=str) + "\n")
        return report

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
            for resource in (assembly.experience_lock, self._agent, assembly.integration_session, assembly.obs_proxy, assembly.telemetry):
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
    """CLI-owned presentation wraps the SDK session without changing its configuration."""
    monitor = None
    state, error = "finished", None
    try:
        if getattr(args, "monitor", False) and not getattr(args, "_monitor_parent", False):
            from evoab.apps.web.runtime import LiveMonitor
            if not getattr(args, "_session_dir", None):
                args._session_dir = str(Path(args.output_dir) / f"{args.integration}_{int(time.time())}_{uuid4().hex[:8]}")
            monitor = LiveMonitor(args, args._session_dir).start()
            if args.env_url:
                monitor.attach(args.env_url)
        _run_cli(args)
    except BaseException as exc:
        state = "cancelled" if isinstance(exc, KeyboardInterrupt) else "error"
        error = str(exc)
        raise
    finally:
        if monitor is not None:
            monitor.close(state, error)


def _run_cli(args) -> None:
    """CLI adapter retaining process deadlines and exit status outside the Python API."""
    if deadline := runtime_env("EPISODE_DEADLINE"):
        args._episode_deadline = float(deadline)
    logger.info("Starting: integration=%s, agent=%s, return=%s, scheduling=%s, execution=%s",
                args.integration, args.agent_backend, args.tool_return_mode, args.resource_scheduling,
                getattr(args, "execution_mode", None) or "integration default")
    logger.info("Limits: max_turns=%s, timeout=%s, reasoning_effort=%s",
                args.max_turns, args.episode_timeout_s or "none", args.reasoning_effort)
    session = Session._from_resolved(args, console=True)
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
    try:
        from evoab.agent.memory import experience
        experience.persist(args, assembly.session_dir, outcome.success)
    except Exception as error:  # noqa: BLE001 - experience is secondary to the official record.
        storage_errors = {**(storage_errors or {}), "experience": str(error)}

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


def _run_direct(agent, args, assembly, event_bus):
    """Run a Direct policy against the episode; no model-visible tools are involved."""
    try:
        result = agent.run_direct(episode=assembly.integration_session.episode, integration=args.integration,
                                  instruction=args.instruction, session_dir=assembly.session_dir)
    finally:
        agent.close()
    solved = getattr(assembly.toolkit, "task_succeeded", None)
    event_bus.emit(AgentRunFinished(success=result.success, task_success=solved() if callable(solved) else None,
                                    turns=result.turns_used, steps=result.steps_used, tool_calls=result.tool_calls,
                                    message=result.error or result.message, elapsed_s=result.elapsed_s))
    return result


def _run_agent(
    agent,
    *,
    artifacts=None,
    act=("tools",),
    chunk_tool=None,
    tracer=None,
    announce_finish=True,
    **request,
):
    """Run the built-in agent once; programs (act: code) reach the robot through run_program."""
    session_dir = request.get("session_dir")
    event_bus = request.get("event_bus")
    code_bridge = None
    result = None
    interruption = None
    cleanup_errors = []

    try:
        if "code" in act:
            from evoab.agent.context.code_as_policy import prepare_code_policy
            from evoab.agent.act.code.bridge import CodePolicyBridge
            from evoab.agent.act.code.runner import ProgramTools

            code_bridge = CodePolicyBridge(request["executor"], event_bus=event_bus)
            code_url = code_bridge.start()
            code_root = Path(session_dir).resolve()
            request["prompt"] = prepare_code_policy(code_bridge.get_tool_schemas(), code_root, request["prompt"])
            env = {"EVOAB_CODE_URL": code_url,
                   "EVOAB_CODE_IMAGES": str(code_root / "images" / "code_as_policy"),
                   # Keep checkout imports available from scratch as well as installed wheels.
                   "PYTHONPATH": os.pathsep.join(filter(None, [
                       str(Path(__file__).resolve().parent.parent), os.environ.get("PYTHONPATH"),
                   ]))}
            direct = request["executor"]
            if "tools" not in act:
                # Without tools, only the chunk tool can stay direct; observations,
                # motion and finish go through programs.
                names = {chunk_tool} if chunk_tool and "action" in act else set()
                direct = ToolView(code_bridge, names,
                    denial="Call robot operations from your programs")
            request["executor"] = ProgramTools(direct, cwd=code_root / "scratch", env=env,
                                               image_dir=code_root / "images" / "code_as_policy")
        result = agent.run(**request)
    except AgentInterrupted as error:
        result = error.result
        interruption = error
    finally:
        if code_bridge is not None:
            code_bridge.revoke()
        try:
            agent.close()
        except Exception as exc:
            cleanup_errors.append(f"Agent cleanup failed: {exc}")
        if code_bridge is not None:
            try:
                code_bridge.close()
            except Exception as exc:
                cleanup_errors.append(f"Code policy cleanup failed: {exc}")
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
