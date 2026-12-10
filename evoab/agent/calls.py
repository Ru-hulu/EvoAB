"""EvoAB robot tools for the agent runtime, and a hook that records every model round."""

from __future__ import annotations

import asyncio
from contextlib import nullcontext
from contextvars import ContextVar
import io
import json
import threading
import time
from pathlib import Path
from typing import Any

from nanobot.agent.hook import AgentHook
from nanobot.agent.tools.base import Tool, ToolResult
from nanobot.utils.helpers import build_image_content_blocks

from evoab.runtime import ExecutionResult, ToolExecutor
from evoab.runtime.episode import EpisodeControl, EpisodeStopped
from evoab.tools.toolkit import ToolOutput
from evoab.runtime.correlation import call_context
from evoab.records.artifacts.usage import interval_duration

_MODEL_IMAGE_JPEG_QUALITY = 85


def encode_model_image(
    data: bytes,
    mime_type: str = "image/png",
    *,
    quality: int = _MODEL_IMAGE_JPEG_QUALITY,
) -> tuple[bytes, str]:
    """Compress opaque RGB PNG bytes to same-resolution JPEG for model transport.

    Keeping the exact original pixel grid preserves pixel-to-calibration alignment
    for ``locate`` while reducing inline base64 payloads ~5-8x so transport
    budgets never trigger lossy dynamic downscaling.
    """
    if mime_type != "image/png" or not data:
        return data, mime_type
    try:
        from PIL import Image

        with Image.open(io.BytesIO(data)) as img:
            if getattr(img, "is_animated", False) is True:
                return data, mime_type
            if "A" in img.getbands() or "transparency" in img.info:
                return data, mime_type
            rgb = img.convert("RGB") if img.mode != "RGB" else img
            buf = io.BytesIO()
            rgb.save(buf, format="JPEG", quality=quality, optimize=True)
            encoded = buf.getvalue()
            if len(encoded) < len(data):
                return encoded, "image/jpeg"
    except Exception:  # noqa: BLE001 - fall back to original bytes on any decode issue.
        pass
    return data, mime_type


class ImageInbox:
    """Images returned by tools, delivered as one user message before the next model request.

    Chat Completions tool messages are text-only; gateways flatten image parts in
    them to base64 text, which the model cannot see and which costs ~100k tokens.
    """

    def __init__(self, *, suppress_tools: frozenset[str] = frozenset()):
        self.pending: list[dict[str, Any]] = []
        self.suppress_tools = suppress_tools

    def add(self, call: str, images) -> str:
        if call in self.suppress_tools:
            return "Current camera images are attached in this turn's current_observation."
        for image in images:
            data, mime = encode_model_image(image.data, image.mime_type)
            self.pending += build_image_content_blocks(data, mime, image.name or "image",
                                                       image.caption or f"(from {call}: {image.name or 'camera'})")
        return f"{len(images)} image(s) from this call are attached in the next user message."

    async def drain(self):
        if not self.pending:
            return None
        blocks, self.pending = self.pending, []
        return [{"role": "user", "content": [{"type": "text", "text": "Images returned by the previous tool calls:"}, *blocks]}]


class RobotTool(Tool):
    """One EvoAB tool; calls go through the session executor (scheduling, resources, events)."""

    def __init__(self, spec: dict[str, Any], executor: ToolExecutor, inbox: ImageInbox,
                 hook: "RecordingHook | None" = None):
        self._spec, self._executor, self._inbox, self._hook = spec, executor, inbox, hook

    @property
    def name(self) -> str:
        return self._spec["name"]

    @property
    def description(self) -> str:
        return self._spec.get("description") or ""

    @property
    def parameters(self) -> dict[str, Any]:
        return self._spec.get("input_schema") or self._spec.get("parameters") or {"type": "object", "properties": {}}

    def _call(self, arguments: dict[str, Any]) -> ExecutionResult:
        if self._hook is not None and (stop := self._hook.control.stopped):
            return ExecutionResult.completed(ToolOutput(success=False, error=stop.message, extra={"no_execution": True}))
        return self._executor.call(self.name, arguments)

    async def execute(self, **kwargs: Any) -> Any:
        started_at = time.time()
        clock = time.perf_counter()
        result = None
        try:
            provider_id = self._hook.call_id if self._hook is not None else None
            with call_context(provider_id) if provider_id else nullcontext():
                result = await asyncio.to_thread(self._call, kwargs)
        finally:
            finished_at = time.time()
            duration_s = round(max(0.0, time.perf_counter() - clock), 4)
            if self._hook is not None:
                self._hook.record_tool_timing(
                    started_at=started_at,
                    finished_at=finished_at,
                    duration_s=duration_s,
                    background_job=result.job_id if result is not None and result.output is None else None,
                )
        output = result.output
        if output is None:
            return json.dumps(result.to_dict(), ensure_ascii=False)
        text = output.model_json()
        if output.images:
            text += "\n" + self._inbox.add(self.name, output.images)
        return text if output.success and not output.error else ToolResult.error(text)


def robot_tools(executor, inbox: ImageInbox, hook: "RecordingHook | None" = None) -> list[RobotTool]:
    return [RobotTool(spec, executor, inbox, hook=hook) for spec in executor.get_tool_schemas()]


def _scrub(content: Any) -> Any:
    if isinstance(content, list):
        return [{"type": "image", "omitted": True} if isinstance(b, dict) and b.get("type") in ("image_url", "image")
                else b for b in content]
    return content


class RecordingHook(AgentHook):
    """Append one record per model round (including LLM vs tool timing) to ``rounds.jsonl``."""

    def __init__(self, root: Path, *, role: str = "main", role_run: str | None = None,
                 control: EpisodeControl | None = None):
        super().__init__()
        self.control = control if control is not None else EpisodeControl()
        self.round_usages = []
        self.tools_used: list[str] = []
        self.root = root
        self.role = role
        self.role_run = role_run or ""
        root.mkdir(parents=True, exist_ok=True)
        self.path = root / "rounds.jsonl"
        self.started = 0.0
        self.seen = 0
        self._iter_clock = 0.0
        self._model_clock: float | None = None
        self._tools_clock: float | None = None
        self._lock = threading.Lock()
        self._call_id: ContextVar[str | None] = ContextVar("agent_tool_call_id", default=None)
        self._tool_timings: dict[str, dict[str, Any]] = {}
        self._queued_exec: dict[str, float] = {}
        self._round_queue_wait_s = 0.0
        self._model_intervals: list[tuple[float, float]] = []

    @property
    def call_id(self) -> str | None:
        return self._call_id.get()

    def observe_model_attempt(self, start: float, duration: float) -> None:
        with self._lock:
            self._model_intervals.append((start, start + duration))

    def observe_event(self, event: Any) -> None:
        """Track scheduler queue wait for tools executed during the active iteration."""
        if type(event).__name__ != "ToolExecution":
            return
        event_role = getattr(event, "role", "") or "main"
        if event_role != (self.role or "main") or getattr(event, "role_run", "") != self.role_run:
            return
        eid = getattr(event, "execution_id", "") or getattr(event, "job_id", "")
        ts = getattr(event, "timestamp_unix_s", None)
        phase = getattr(event, "phase", "")
        if not eid or ts is None:
            return
        with self._lock:
            if phase == "queued":
                self._queued_exec[eid] = float(ts)
            elif phase == "started" and eid in self._queued_exec:
                self._round_queue_wait_s += max(0.0, float(ts) - self._queued_exec.pop(eid))

    async def before_execute_tool(self, context, tool_call, tool, params) -> None:
        # nanobot invokes this in the task which executes this validated call.
        self._call_id.set(tool_call.id)

    def record_tool_timing(self, *, started_at: float, finished_at: float,
                           duration_s: float, background_job: str | None = None) -> None:
        call_id = self._call_id.get()
        if call_id is None:
            return
        self._call_id.set(None)
        with self._lock:
            self._tool_timings[call_id] = ({"execution_id": background_job} if background_job else {
                "started_at": started_at, "finished_at": finished_at, "duration_s": duration_s,
            })

    async def before_iteration(self, context) -> None:
        del context
        self.started = time.time()
        self._iter_clock = time.perf_counter()
        self._model_clock = None
        self._tools_clock = None
        with self._lock:
            self._tool_timings = {}
            self._round_queue_wait_s = 0.0
            self._model_intervals.clear()

    async def before_model_request(self) -> None:
        self.control.check()
        if self._model_clock is None:
            self._model_clock = time.perf_counter()

    async def before_execute_tools(self, context) -> None:
        del context
        self._tools_clock = time.perf_counter()

    async def after_iteration(self, context) -> None:
        if (usage := getattr(context, "usage", None)) is not None:
            self.round_usages.append(usage)
        self.tools_used.extend(event["name"] for event in context.tool_events if event.get("status") == "ok")
        stop = self.control.stopped
        if stop:
            context.stop_reason = stop.reason
        finished_at = time.time()
        end_clock = time.perf_counter()
        round_s = round(max(0.0, end_clock - self._iter_clock), 4)
        model_start = self._model_clock if self._model_clock is not None else self._iter_clock
        if self._tools_clock is not None:
            llm_s = round(max(0.0, self._tools_clock - model_start), 4)
            tool_s = round(max(0.0, end_clock - self._tools_clock), 4)
        else:
            llm_s = round(max(0.0, end_clock - model_start), 4)
            tool_s = 0.0
        with self._lock:
            if self._model_intervals:
                llm_s = round(interval_duration(self._model_intervals), 4)
            pending_timings = dict(self._tool_timings)
            queue_wait_s = round(self._round_queue_wait_s, 4)

        tool_calls: list[dict[str, Any]] = []
        for c in context.tool_calls:
            entry: dict[str, Any] = {"id": c.id, "name": c.name, "arguments": c.arguments}
            entry.update(pending_timings.get(c.id, {}))
            tool_calls.append(entry)

        response = context.response
        new = context.messages[self.seen:]
        self.seen = len(context.messages)
        record = {
            "iteration": context.iteration,
            "started_at": self.started,
            "finished_at": finished_at,
            "timing": {
                "round_s": round_s,
                "llm_s": llm_s,
                "tool_s": tool_s,
                "queue_wait_s": queue_wait_s,
            },
            "input": [{"role": m.get("role"), "name": m.get("name"), "content": _scrub(m.get("content"))} for m in new],
            "content": getattr(response, "content", None),
            "reasoning": getattr(response, "reasoning_content", None),
            "finish_reason": getattr(response, "finish_reason", None),
            "tool_calls": tool_calls,
            "tool_events": context.tool_events,
            "stop_reason": context.stop_reason,
            "error": context.error,
        }
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
        if stop:
            raise EpisodeStopped(stop)
