"""EvoAB's native OpenAI-compatible tool-calling agent loop."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any

from evoab.agent.calls import (
    ImageInbox,
    build_image_content_blocks,
    encode_model_image,
    openai_tool_schemas,
    scrub_content,
)
from evoab.agent.client import Completion, OpenAIClient
from evoab.agent.context.tool_turn import (
    ToolTurnContext,
    arm_control_frames,
    extract_turn_history_lines,
    parse_turn_reflection,
)
from evoab.agent.contracts import AgentResult
from evoab.records.artifacts.usage import sum_usages
from evoab.runtime.correlation import call_context, execution_role
from evoab.runtime.episode import EpisodeControl, EpisodeStopped

_MAX_TOOL_RESULT_CHARS = 16_000


def _truncate_result(text: str, limit: int = _MAX_TOOL_RESULT_CHARS) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n... (truncated {len(text) - limit} chars)"


def _assistant_tool_message(completion: Completion) -> dict[str, Any]:
    message: dict[str, Any] = {
        "role": "assistant",
        "content": completion.content or None,
        "tool_calls": [
            {
                "id": tc.id,
                "type": "function",
                "function": {"name": tc.name, "arguments": tc.raw_arguments},
            }
            for tc in completion.tool_calls
        ],
    }
    return message


def _scrub_message(message: dict[str, Any]) -> dict[str, Any]:
    item: dict[str, Any] = {
        "role": message.get("role"),
        "content": scrub_content(message.get("content")),
    }
    if message.get("name"):
        item["name"] = message["name"]
    if message.get("tool_call_id"):
        item["tool_call_id"] = message["tool_call_id"]
    if message.get("tool_calls"):
        item["tool_calls"] = message["tool_calls"]
    return item


def _append_round(path: Path, record: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")


class NativeAgent:
    """Single-loop robotic tool-calling agent backed directly by the OpenAI SDK."""

    @classmethod
    def validate_config(cls, args, explicit: set[str]) -> None:
        del explicit
        if not getattr(args, "model", None):
            raise ValueError("--model (or EVOAB_MODEL / OPENAI_MODEL) is required")

    @classmethod
    def config_options(cls, args) -> dict[str, Any]:
        return {
            "base_url": getattr(args, "base_url", None),
            "api_key": getattr(args, "api_key", None),
            "reasoning_effort": getattr(args, "reasoning_effort", None),
            "temperature": getattr(args, "temperature", None),
            "max_tokens": getattr(args, "max_tokens", None),
            "extra_body": getattr(args, "extra_body", None),
        }

    def __init__(
        self,
        *,
        model: str,
        base_url: str | None = None,
        api_key: str | None = None,
        control: EpisodeControl | None = None,
        reasoning_effort: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        extra_body: dict[str, Any] | None = None,
        role: str = "main",
    ) -> None:
        self.model = model
        self.base_url = base_url
        self.api_key = api_key
        self.control = control if control is not None else EpisodeControl()
        self.reasoning_effort = reasoning_effort
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.extra_body = dict(extra_body) if extra_body else None
        self.role = role

    def close(self) -> None:
        return None

    def _create_client(self) -> OpenAIClient:
        return OpenAIClient(
            self.model,
            base_url=self.base_url,
            api_key=self.api_key,
            reasoning_effort=self.reasoning_effort,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            extra_body=self.extra_body,
            control=self.control,
        )

    def run(
        self,
        *,
        prompt,
        task: str,
        toolkit,
        executor,
        max_turns: int = 50,
        event_bus=None,
        session_dir: Path | None = None,
        role: str | None = None,
        environment=None,
        initial_robot_state: dict[str, Any] | None = None,
        current_robot_state: dict[str, Any] | None = None,
        observation_provider=None,
    ) -> AgentResult:
        """Run the native OpenAI tool-calling loop over EvoAB's registered robot tools."""
        del task, toolkit, event_bus
        resolved_role = role or self.role
        started = time.time()
        root = Path(session_dir or ".") / "agent"
        root.mkdir(parents=True, exist_ok=True)
        rounds_path = root / "rounds.jsonl"

        user_blocks: list[dict[str, Any]] = [{"type": "text", "text": prompt.user}]
        for image in prompt.images:
            data, mime = encode_model_image(image.data, image.mime_type)
            user_blocks += build_image_content_blocks(
                data, mime, image.name or "image", image.caption or image.name or "image",
            )
        initial_messages: list[dict[str, Any]] = (
            [{"role": "system", "content": prompt.system}] if prompt.system else []
        ) + [{"role": "user", "content": user_blocks}]
        messages = list(initial_messages)

        suppress = frozenset({"move", "set_gripper", "capture_scene"}) if observation_provider is not None else frozenset()
        inbox = ImageInbox(suppress_tools=suppress)
        openai_tools = openai_tool_schemas(executor)
        turn_context = ToolTurnContext(
            initial_messages,
            arm_control_frames=arm_control_frames(environment),
            initial_robot_state=initial_robot_state,
            current_robot_state=current_robot_state,
            observation_provider=observation_provider,
        )
        limit = max_turns or 1000
        round_usages: list[dict[str, int]] = []
        tools_used: list[str] = []
        client = self._create_client()

        async def _execute_loop() -> tuple[bool, str, str | None, str | None, str | None]:
            seen = 0
            with execution_role(resolved_role, ""):
                for iteration in range(1, limit + 1):
                    self.control.check()
                    iter_started = time.time()
                    iter_clock = time.perf_counter()

                    pending_images = inbox.drain()
                    window = await turn_context.prepare_messages(messages, pending_image_blocks=pending_images)
                    new_inputs = messages[seen:]
                    seen = len(messages)
                    has_ephemeral = bool(window) and (not messages or window[-1] is not messages[-1])
                    ephemeral_user = scrub_content(window[-1].get("content")) if has_ephemeral else None
                    history_lines = extract_turn_history_lines(messages)
                    context_meta = {
                        "static_prefix": len(initial_messages),
                        "history_entries": len(history_lines),
                        "sent_messages": len(window),
                        "roles": [m.get("role") for m in window],
                    }

                    completion = await client.chat(window, tools=openai_tools)
                    # Never dispatch a physical action if the episode stopped while awaiting the model.
                    self.control.check()

                    if completion.usage:
                        round_usages.append(completion.usage)
                    elif not completion.error:
                        round_usages.append({"requests": 1})

                    if completion.error:
                        _append_round(rounds_path, {
                            "iteration": iteration,
                            "started_at": iter_started,
                            "finished_at": time.time(),
                            "timing": {
                                "round_s": round(max(0.0, time.perf_counter() - iter_clock), 4),
                                "llm_s": completion.latency_s,
                                "tool_s": 0.0,
                            },
                            "context": context_meta,
                            "input": [_scrub_message(m) for m in new_inputs],
                            "ephemeral_user": ephemeral_user,
                            "content": completion.content or None,
                            "reasoning": completion.reasoning or None,
                            "finish_reason": completion.finish_reason,
                            "tool_calls": [],
                            "stop_reason": "error",
                            "error": completion.error,
                            "usage": completion.usage,
                        })
                        return False, "", completion.error, completion.error, "error"

                    if not completion.tool_calls:
                        _append_round(rounds_path, {
                            "iteration": iteration,
                            "started_at": iter_started,
                            "finished_at": time.time(),
                            "timing": {
                                "round_s": round(max(0.0, time.perf_counter() - iter_clock), 4),
                                "llm_s": completion.latency_s,
                                "tool_s": 0.0,
                            },
                            "context": context_meta,
                            "input": [_scrub_message(m) for m in new_inputs],
                            "ephemeral_user": ephemeral_user,
                            "content": completion.content or None,
                            "reasoning": completion.reasoning or None,
                            "finish_reason": completion.finish_reason,
                            "tool_calls": [],
                            "stop_reason": "completed",
                            "error": None,
                            "usage": completion.usage,
                        })
                        return True, completion.content, None, None, None

                    messages.append(_assistant_tool_message(completion))
                    tools_clock = time.perf_counter()
                    recorded_calls: list[dict[str, Any]] = []

                    for tc in completion.tool_calls:
                        if self.control.stopped:
                            break
                        call_started = time.time()
                        call_clock = time.perf_counter()
                        if tc.parse_error:
                            text = json.dumps({"call_ok": False, "error": tc.parse_error, "no_execution": True},
                                              ensure_ascii=False)
                            call_ok = False
                        else:
                            def _run_tool(name=tc.name, arguments=tc.arguments, call_id=tc.id):
                                with call_context(call_id):
                                    return executor.call(name, arguments)

                            exec_result = await asyncio.to_thread(_run_tool)
                            output = exec_result.output
                            if output is None:
                                text = json.dumps(exec_result.to_dict(), ensure_ascii=False)
                                call_ok = True
                            else:
                                text = output.model_json()
                                if output.images:
                                    text += "\n" + inbox.add(tc.name, output.images)
                                call_ok = output.success and not output.error
                        if call_ok:
                            tools_used.append(tc.name)
                        messages.append({
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "name": tc.name,
                            "content": _truncate_result(text),
                        })
                        recorded_calls.append({
                            "id": tc.id,
                            "name": tc.name,
                            "arguments": tc.arguments,
                            "started_at": call_started,
                            "finished_at": time.time(),
                            "duration_s": round(max(0.0, time.perf_counter() - call_clock), 4),
                            "status": "ok" if call_ok else "error",
                        })

                    stop = self.control.stopped
                    end_clock = time.perf_counter()
                    res_note, intent_note = parse_turn_reflection(completion.content)
                    _append_round(rounds_path, {
                        "iteration": iteration,
                        "started_at": iter_started,
                        "finished_at": time.time(),
                        "timing": {
                            "round_s": round(max(0.0, end_clock - iter_clock), 4),
                            "llm_s": completion.latency_s,
                            "tool_s": round(max(0.0, end_clock - tools_clock), 4),
                        },
                        "context": context_meta,
                        "input": [_scrub_message(m) for m in new_inputs],
                        "ephemeral_user": ephemeral_user,
                        "content": completion.content or None,
                        "turn_reflection": {"result": res_note, "intent": intent_note},
                        "reasoning": completion.reasoning or None,
                        "finish_reason": completion.finish_reason,
                        "tool_calls": recorded_calls,
                        "stop_reason": stop.reason if stop else None,
                        "error": None,
                        "usage": completion.usage,
                    })
                    if stop is not None:
                        return stop.reason not in {"timeout", "cancelled"}, stop.message, None, None, stop.reason

                return True, "", None, None, "max_turns"

        loop = asyncio.new_event_loop()
        try:
            success, message, error, provider_error, stop_reason = loop.run_until_complete(_execute_loop())
        except EpisodeStopped as stopped:
            success = stopped.stop.reason not in {"timeout", "cancelled"}
            message = stopped.stop.message
            error = None
            provider_error = None
            stop_reason = stopped.stop.reason
        finally:
            try:
                loop.run_until_complete(client.aclose())
            finally:
                loop.run_until_complete(loop.shutdown_asyncgens())
                loop.close()

        usage = sum_usages(round_usages)
        return AgentResult(
            success=success,
            message=message,
            error=error,
            provider_error=provider_error,
            stop_reason=stop_reason,
            turns_used=len(round_usages),
            tool_calls=len(tools_used),
            steps_used=len(round_usages) + len(tools_used),
            elapsed_s=time.time() - started,
            trace_format="native",
            usage=usage,
        )
