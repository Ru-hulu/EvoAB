"""EvoAB's built-in agent, the only agent EvoAB runs.

``--model`` names a model preset from :mod:`evoab.agent.models.catalog`, which owns
provider connections, request APIs, retries and usage accounting. Two loops:

``run``         an agent session over the role's calls: tools, ``run_program``
                (act: code) and the action-chunk tool (act: action next to tools
                or code), with the latest tool turn in each model request
``run_direct``  act: [action] alone: each inference is one stateless request that
                must return an action chunk (see :mod:`evoab.agent.act.action.runner`)
"""

from __future__ import annotations

import time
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
            session_dir: Path | None = None, role: str | None = None, environment=None,
            initial_robot_state: dict[str, Any] | None = None,
            current_robot_state: dict[str, Any] | None = None,
            observation_provider=None) -> AgentResult:
        """Tool calling with only EvoAB's robot tools registered."""

        from nanobot.agent.runner import AgentRunner, AgentRunResult, AgentRunSpec
        from nanobot.agent.tools.registry import ToolRegistry
        from nanobot.llm_usage.context import llm_usage_source
        from nanobot.utils.llm_runtime import LLMRuntime

        from evoab.agent.calls import ImageInbox, RecordingHook, encode_model_image, robot_tools
        from evoab.agent.context.tool_turn import ToolTurnContext, arm_control_frames, no_history_summary
        from evoab.agent.models.catalog import ModelClient

        resolved_role = role or self.role
        call_dir = self.accounting_dir or session_dir
        role_run = Path(session_dir).name if self.accounting_dir is not None else None
        started = time.time()
        client = ModelClient(self.preset, reasoning_effort=self.reasoning_effort, control=self.control)
        registry = ToolRegistry()
        suppress = frozenset({"move", "set_gripper", "capture_scene"}) if observation_provider is not None else frozenset()
        inbox = ImageInbox(suppress_tools=suppress)
        root = Path(session_dir or ".") / "agent"
        hook = RecordingHook(root, role=resolved_role, role_run=role_run, control=self.control)
        for tool in robot_tools(executor, inbox, hook=hook):
            registry.register(tool)
        runtime = LLMRuntime.capture(client._provider, client.model, context_window_tokens=client.context_window_tokens,
                                     model_preset=self.preset).with_generation_overrides(
            reasoning_effort=client.reasoning_effort, max_tokens=client.max_tokens)
        user = [{"type": "text", "text": prompt.user}]
        for image in prompt.images:
            from nanobot.utils.helpers import build_image_content_blocks
            data, mime = encode_model_image(image.data, image.mime_type)
            user += build_image_content_blocks(data, mime, image.name or "image", image.caption or image.name or "image")
        messages = ([{"role": "system", "content": prompt.system}] if prompt.system else []) + [{"role": "user", "content": user}]
        runner = AgentRunner()
        runner.context_governor = ToolTurnContext(
            messages,
            arm_control_frames=arm_control_frames(environment),
            initial_robot_state=initial_robot_state,
            current_robot_state=current_robot_state,
            observation_provider=observation_provider,
        )
        session_key = f"evoab:{root.parent.name}"
        spec = AgentRunSpec(
            initial_messages=messages, tools=registry, runtime=runtime,
            max_iterations=max_turns or 1000, max_tool_result_chars=16_000, hook=hook,
            finalize_on_max_iterations=False, error_message=None, llm_usage_source="api", session_key=session_key,
            injection_callback=inbox.drain, consolidate_history=no_history_summary)

        async def go():
            with (execution_role(resolved_role, role_run or ""), llm_usage_source("api"),
                  llm_call_scope(call_dir, role_run=role_run, role=resolved_role, phase="agent", preset=self.preset,
                                 observe_attempt=hook.observe_model_attempt)):
                return await runner.run(spec)

        observer = hook.observe_event
        if event_bus is not None:
            event_bus.subscribe(observer)
        try:
            outcome = client._loop.run_until_complete(go())
        except EpisodeStopped as stopped:
            outcome = AgentRunResult(final_content=stopped.stop.message, messages=[], stop_reason=stopped.stop.reason,
                                     tools_used=hook.tools_used, round_usages=hook.round_usages)
        finally:
            if event_bus is not None:
                event_bus.unsubscribe(observer)
            client.close()
        round_usages = getattr(outcome, "round_usages", None) or ()
        usage = sum_usages(round_usages, requests_per_item=1)
        return AgentResult(
            success=outcome.error is None and outcome.stop_reason not in {"timeout", "cancelled"},
            message=outcome.final_content or "", error=outcome.error,
            stop_reason=None if outcome.stop_reason == "completed" else outcome.stop_reason,
            turns_used=len(outcome.round_usages), tool_calls=len(outcome.tools_used),
            steps_used=len(outcome.round_usages) + len(outcome.tools_used), elapsed_s=time.time() - started,
            trace_format="native", usage=usage)


def agent_launch(name: str) -> AgentLaunch | None:
    """Studio's launch settings for the built-in agent; there is no other agent."""
    return NativeAgent.workbench_launch if name == "native" else None


def list_agent_launches() -> dict[str, AgentLaunch]:
    return {"native": NativeAgent.workbench_launch}
