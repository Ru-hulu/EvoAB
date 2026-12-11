"""Session event records and direct JSONL trajectory writer."""

from __future__ import annotations

import logging
import os
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any, Literal

from evoab.records.artifacts.store import ArtifactStore
from evoab.records.artifacts.trajectory import TRAJECTORY, encode_event

if TYPE_CHECKING:
    from evoab.tools.toolkit import ImageAttachment


@dataclass
class Event:
    timestamp_unix_s: float = field(default_factory=time.time)
    session_id: str = ""
    event_seq: int = 0


@dataclass
class SessionOpened(Event):
    integration: str = ""
    instruction: str = ""


@dataclass(kw_only=True)
class ObservationSampled(Event):
    native_step: int
    captured_at: float
    snapshot_ref: str
    image_paths: dict[str, str]


@dataclass
class SessionClosed(Event):
    task_success: bool | None = None
    accepted: bool = True
    failure_category: str | None = None


@dataclass(kw_only=True)
class NativeOutcome(Event):
    outcome: dict[str, Any]


@dataclass(kw_only=True)
class RunSummary(Event):
    summary: dict[str, Any]


@dataclass
class AgentRunStarted(Event):
    integration: str = ""
    agent_backend: str = ""
    instruction: str = ""
    model: str = ""
    tool_event_source: Literal["agent", "execution"] = "execution"


@dataclass
class AgentRunFinished(Event):
    success: bool = False
    task_success: bool | None = None
    turns: int = 0
    steps: int = 0
    tool_calls: int = 0
    message: str = ""
    elapsed_s: float = 0.0


@dataclass
class AssistantText(Event):
    text: str = ""
    agent_step: int = 0
    turn: int = 0


@dataclass
class ToolQueueSnapshot(Event):
    resources: dict[str, Any] = field(default_factory=dict)


@dataclass
class ToolCall(Event):
    call_id: str = ""
    batch_id: str = ""
    execution_id: str = ""
    tool_name: str = ""
    arguments: dict[str, Any] = field(default_factory=dict)
    source_step: int = 0
    turn: int = 0


@dataclass
class ToolResult(Event):
    call_id: str = ""
    batch_id: str = ""
    execution_id: str = ""
    tool_name: str = ""
    arguments: dict[str, Any] = field(default_factory=dict)
    success: bool = True
    output: Any = None
    images: tuple[ImageAttachment, ...] = field(default_factory=tuple, repr=False)
    tool_execution_seq: int = 0
    turn: int = 0


@dataclass
class ErrorEvent(Event):
    message: str = ""
    source_step: int = 0
    turn: int = 0


@dataclass
class ToolExecution(Event):
    execution_id: str = ""
    call_id: str = ""
    batch_id: str = ""
    job_id: str = ""
    tool_name: str = ""
    arguments: dict[str, Any] = field(default_factory=dict)
    resource: str = ""
    phase: str = ""
    success: bool | None = None
    error: str = ""
    role: str = ""
    role_run: str = ""


def event_to_record(event: Event) -> dict[str, Any]:
    """Convert an Event dataclass into a JSONL-compatible dictionary."""
    record = asdict(event)
    record["timestamp"] = record.pop("timestamp_unix_s")
    if isinstance(event, AssistantText):
        record["step"] = record.pop("agent_step")
    elif isinstance(event, (ToolCall, ErrorEvent)):
        record["step"] = record.pop("source_step")
    elif isinstance(event, ToolResult):
        record["step"] = record.pop("tool_execution_seq")
    if isinstance(event, AgentRunStarted):
        record["task"] = record.pop("instruction")
    if isinstance(event, ToolResult):
        record["images"] = [
            {
                "name": image.name,
                "mime_type": image.mime_type,
                "size_bytes": len(image.data),
                **({"caption": image.caption} if image.caption is not None else {}),
            }
            for image in event.images
        ]
    record["type"] = {
        AgentRunStarted: "SessionStart",
        AgentRunFinished: "SessionEnd",
        ObservationSampled: "observation_sampled",
        NativeOutcome: "native_outcome",
        RunSummary: "run_summary",
    }.get(type(event), type(event).__name__)
    return {
        k: v
        for k, v in record.items()
        if v is not None and v != "" and v != {} and v != []
    }


class EventLog:
    """Thread-safe sequential event logger writing directly to ``trajectory.jsonl``."""

    def __init__(self, session_dir: str | Path | None = None, *, artifacts: ArtifactStore | None = None) -> None:
        self._lock = threading.Lock()
        self._next_seq = 1
        self._file: IO[str] | None = None
        self._path: Path | None = None
        self._artifacts: ArtifactStore | None = None
        self._last_queue_resources: dict[str, Any] | None = None
        self._write_failed = False
        self._listeners: list[Callable[[Event], None]] = []
        self._errors: dict[str, str] = {}
        if session_dir is not None and artifacts is not None:
            self.open(session_dir, artifacts=artifacts)

    def open(self, session_dir: str | Path, *, artifacts: ArtifactStore) -> None:
        directory = Path(session_dir)
        directory.mkdir(parents=True, exist_ok=True)
        with self._lock:
            self._artifacts = artifacts
            self._path = directory / TRAJECTORY
            self._file = open(self._path, "a", buffering=1, encoding="utf-8")

    @property
    def path(self) -> Path | None:
        return self._path

    @property
    def errors(self) -> dict[str, str]:
        with self._lock:
            return dict(self._errors)

    @property
    def trajectory_failed(self) -> bool:
        with self._lock:
            return self._write_failed

    def subscribe(self, callback: Callable[[Event], None]) -> None:
        with self._lock:
            self._listeners.append(callback)

    def unsubscribe(self, callback: Callable[[Event], None]) -> None:
        with self._lock:
            self._listeners = [cb for cb in self._listeners if cb is not callback]

    def _record_error(self, key: str, error: Exception) -> None:
        message = f"{type(error).__name__}: {error}"
        self._errors[key] = message
        logging.getLogger(__name__).warning("Event output failed (%s): %s", key, message)

    def emit(self, event: Event) -> None:
        with self._lock:
            event.event_seq = self._next_seq
            self._next_seq += 1
            if self._file is not None and not self._write_failed:
                try:
                    self._write_event(event)
                except Exception as exc:  # noqa: BLE001 - output failure never replaces physical results.
                    self._write_failed = True
                    self._record_error(TRAJECTORY, exc)
            listeners = list(self._listeners)
        for index, callback in enumerate(listeners):
            try:
                callback(event)
            except Exception as exc:  # noqa: BLE001
                with self._lock:
                    self._record_error(f"listener/{index}/{type(callback).__name__}", exc)

    def _write_event(self, event: Event) -> None:
        assert self._file is not None
        record = event_to_record(event)
        queue_resources = record.get("resources", {}) if isinstance(event, ToolQueueSnapshot) else None
        if queue_resources is not None and queue_resources == self._last_queue_resources:
            return
        if isinstance(event, ToolResult) and event.images:
            if self._artifacts is not None and self._artifacts.retain_images:
                for image, item in zip(event.images, record["images"]):
                    ref = self._artifacts.put_bytes(image.data, image.mime_type)
                    item["artifact_id"] = ref["artifact_id"]
                    item["path"] = self._artifacts.relative_path(ref["artifact_id"])
            else:
                record["images"] = []
        self._file.write(encode_event(record))
        if queue_resources is not None:
            self._last_queue_resources = queue_resources
        if isinstance(event, AgentRunFinished):
            self._file.flush()

    def close(self) -> None:
        with self._lock:
            self._listeners.clear()
            stream, self._file = self._file, None
        if stream is not None:
            try:
                stream.flush()
                os.fsync(stream.fileno())
            except Exception as exc:
                with self._lock:
                    self._write_failed = True
                    self._record_error(f"{TRAJECTORY}/close", exc)
                raise
            finally:
                stream.close()
