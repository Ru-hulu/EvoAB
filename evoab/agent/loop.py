"""EvoAB's built-in agent, the only agent EvoAB runs.

``--model`` names a model preset from :mod:`evoab.agent.models.catalog`, which owns
provider connections, request APIs, retries and usage accounting. Two loops:

``run``         an agent session over the role's calls: tools, ``run_program``
                (act: code) and the action-chunk tool (act: action next to tools
                or code), with transcript consolidation for long episodes
``run_direct``  act: [action] alone: each inference is one stateless request that
                must return an action chunk (see :mod:`evoab.agent.act.action.runner`)
"""

from __future__ import annotations

import asyncio
import inspect
import json
import time
from functools import partial
from pathlib import Path
from typing import Any

from evoab.agent.contracts import AgentLaunch, AgentResult
from evoab.agent.models.probe import probe_native_preset
from evoab.runtime.correlation import execution_role
from evoab.runtime.episode import EpisodeControl, EpisodeStopped
from evoab.records.artifacts.usage import (
    llm_call_scope,
    normalize_usage,
    sum_usages,
)


def _consolidator(workspace: Path, registry):
    """Transcript consolidator over run-local storage."""
    from nanobot.agent.memory import Consolidator, MemoryStore
    from nanobot.session.manager import SessionManager
    workspace.mkdir(parents=True, exist_ok=True)
    return Consolidator(store=MemoryStore(workspace), sessions=SessionManager(workspace),
                        build_messages=lambda history, current_message=None, **_: list(history),
                        get_tool_definitions=registry.get_definitions)


def _scoped_compaction(fn, *, session_dir: Path | None, role: str, preset: str):
    async def _wrapped(*args, **kwargs):
        with llm_call_scope(session_dir, role=role, phase="compaction", preset=preset):
            result = fn(*args, **kwargs)
            return await result if inspect.isawaitable(result) else result

    return _wrapped


class NativeAgent:
    workbench_launch = AgentLaunch(
        label="EvoAB 内置 Agent",
        description="使用 EvoAB 内置运行时与模型预设。",
        probe_preset=probe_native_preset,
    )

    @classmethod
    def validate_config(cls, args, explicit: set[str]) -> None:
        from evoab.agent.models import catalog
        names = {p["name"] for p in catalog.presets()}
        if args.model not in names:
            raise ValueError(f"--model must name a model preset (evoab models); configured: {', '.join(sorted(names)) or 'none'}")

    @classmethod
    def config_options(cls, args) -> dict[str, Any]:
        return {"reasoning_effort": args.reasoning_effort, "direct": getattr(args, "direct_config", None)}

    def __init__(self, *, model: str, control: EpisodeControl | None = None, reasoning_effort: str | None = None,
                 direct=None, role: str = "main", accounting_dir: Path | None = None):
        self.preset = model
        self.control = control if control is not None else EpisodeControl()
        self.reasoning_effort = reasoning_effort
        self.direct_config = direct
        self.role = role
        self.accounting_dir = accounting_dir

    def close(self) -> None:
        return None

    def run_direct(self, *, episode, integration: str, instruction: str, session_dir: Path,
                   role: str | None = None) -> AgentResult:
        from evoab.agent.act.action.runner import DirectPolicy
        from evoab.agent.models.catalog import ModelClient
        resolved_role = role or self.role
        call_dir = self.accounting_dir or session_dir
        role_run = Path(session_dir).name if self.accounting_dir is not None else None
        started = time.time()
        client = ModelClient(self.preset, reasoning_effort=self.reasoning_effort, control=self.control)
        try:
            policy = DirectPolicy(episode, client, integration=integration, instruction=instruction,
                                  output_dir=session_dir, config=self.direct_config, control=self.control)
            with (execution_role(resolved_role, role_run or ""),
                  llm_call_scope(call_dir, role_run=role_run, role=resolved_role, phase="direct", preset=self.preset)):
                outcome = policy.run()
        finally:
            client.close()
        usage = normalize_usage(outcome.usage, requests=outcome.usage.get("requests", 0))
        return AgentResult(
            success=outcome.error is None and outcome.stop_reason not in {"timeout", "cancelled"},
            message=stop.message if (stop := self.control.stopped) else f"{outcome.calls} inferences, {outcome.steps} control steps",
            error=outcome.error, stop_reason=outcome.stop_reason, turns_used=outcome.calls,
            provider_error=outcome.error if outcome.stop_reason == "provider_error" else None,
            tool_calls=outcome.calls, steps_used=outcome.steps, elapsed_s=time.time() - started,
            trace_format="direct",
            usage=usage)

    def run(self, *, prompt, task: str, toolkit, executor, max_turns: int = 50, event_bus=None,
            session_dir: Path | None = None, role: str | None = None) -> AgentResult:
        """Tool calling with only EvoAB's robot tools registered."""

        from nanobot.agent.runner import AgentRunner, AgentRunResult, AgentRunSpec
        from nanobot.agent.tools.registry import ToolRegistry
        from nanobot.llm_usage.context import llm_usage_source
        from nanobot.utils.llm_runtime import LLMRuntime

        from evoab.agent.calls import ImageInbox, RecordingHook, robot_tools
        from evoab.agent.models.catalog import ModelClient

        resolved_role = role or self.role
        call_dir = self.accounting_dir or session_dir
        role_run = Path(session_dir).name if self.accounting_dir is not None else None
        started = time.time()
        client = ModelClient(self.preset, reasoning_effort=self.reasoning_effort, control=self.control)
        registry = ToolRegistry()
        inbox = ImageInbox()
        root = Path(session_dir or ".") / "agent"
        hook = RecordingHook(root, role=resolved_role, role_run=role_run, control=self.control)
        for tool in robot_tools(executor, inbox, hook=hook):
            registry.register(tool)
        runtime = LLMRuntime.capture(client._provider, client.model, context_window_tokens=200_000,
                                     model_preset=self.preset).with_generation_overrides(
            reasoning_effort=client.reasoning_effort, max_tokens=client.max_tokens)
        user = [{"type": "text", "text": prompt.user}]
        for image in prompt.images:
            from nanobot.utils.helpers import build_image_content_blocks
            user += build_image_content_blocks(image.data, image.mime_type, image.name or "image", image.name or "image")
        messages = ([{"role": "system", "content": prompt.system}] if prompt.system else []) + [{"role": "user", "content": user}]
        consolidator = _consolidator(root / "workspace", registry)
        session_key = f"evoab:{root.parent.name}"
        definitions = registry.get_definitions()
        spec = AgentRunSpec(
            initial_messages=messages, tools=registry, runtime=runtime,
            max_iterations=max_turns or 1000, max_tool_result_chars=16_000, hook=hook,
            finalize_on_max_iterations=False, error_message=None, llm_usage_source="api", session_key=session_key,
            injection_callback=inbox.drain,
            # Summarize the accepted transcript when it outgrows the context window.
            consolidate_history=_scoped_compaction(
                partial(consolidator.summarize_transcript, runtime=runtime, session_key=session_key,
                        tools=definitions, persist=False),
                session_dir=call_dir, role=resolved_role, preset=self.preset,
            ),
            consolidate_provider_compaction=_scoped_compaction(
                partial(consolidator.summarize_provider_compaction, runtime=runtime, session_key=session_key,
                        tools=definitions, persist=False),
                session_dir=call_dir, role=resolved_role, preset=self.preset,
            ))

        async def execute_agent():
            try:
                return await AgentRunner().run(spec)
            except EpisodeStopped as stopped:
                return AgentRunResult(final_content=stopped.stop.message, messages=[], stop_reason=stopped.stop.reason,
                                      tools_used=hook.tools_used, round_usages=hook.round_usages)

        async def go():
            with (execution_role(resolved_role, role_run or ""), llm_usage_source("api"),
                  llm_call_scope(call_dir, role_run=role_run, role=resolved_role, phase="agent", preset=self.preset,
                                 observe_attempt=hook.observe_model_attempt)):
                if role_run is not None or not hasattr(toolkit, "background_jobs"):
                    return await execute_agent(), []
                from evoab.agent.heartbeat import follow_jobs

                run = asyncio.create_task(execute_agent())
                try:
                    emit = event_bus.emit if event_bus is not None else lambda event: None
                    updates = await follow_jobs(run, toolkit.background_jobs, self.control, emit)
                    return await run, updates
                finally:
                    if not run.done():
                        run.cancel()
                        await asyncio.gather(run, return_exceptions=True)

        observer = hook.observe_event
        if event_bus is not None:
            event_bus.subscribe(observer)
        try:
            outcome, updates = client._loop.run_until_complete(go())
        finally:
            if event_bus is not None:
                event_bus.unsubscribe(observer)
            client.close()
        round_usages = getattr(outcome, "round_usages", None) or ()
        usage = sum_usages(round_usages, requests_per_item=1)
        message = outcome.final_content or ""
        if updates:
            results = "\n".join(json.dumps(update, ensure_ascii=False) for update in updates)
            message = "\n\n".join(filter(None, (message, results)))
        return AgentResult(
            success=outcome.error is None and outcome.stop_reason not in {"timeout", "cancelled"},
            message=message, error=outcome.error,
            stop_reason=None if outcome.stop_reason == "completed" else outcome.stop_reason,
            turns_used=len(outcome.round_usages), tool_calls=len(outcome.tools_used),
            steps_used=len(outcome.round_usages) + len(outcome.tools_used), elapsed_s=time.time() - started,
            trace_format="native", usage=usage)


def agent_launch(name: str) -> AgentLaunch | None:
    """Studio's launch settings for the built-in agent; there is no other agent."""
    return NativeAgent.workbench_launch if name == "native" else None


def list_agent_launches() -> dict[str, AgentLaunch]:
    return {"native": NativeAgent.workbench_launch}
