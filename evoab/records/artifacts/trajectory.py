"""Read and append the finalized records in a run's trajectory."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from time import time
from typing import BinaryIO, Iterable, Iterator

from .run import read_result_json

TRAJECTORY = "trajectory.jsonl"
OUTCOME_FIELDS = ("task_success", "accepted", "failure_category")
CONFIG_FIELDS = (
    "integration", "agent_backend", "model", "task", "instruction", "tool_modules",
    "max_turns", "episode_timeout_s", "reasoning_effort",
)
EVENT_LABELS = {
    "SessionOpened": "Session Opened",
    "SessionClosed": "Session Closed",
    "SessionStart": "Agent Run Started",
    "SessionEnd": "Agent Run Finished",
    "observation_sampled": "Camera Observation",
    "native_outcome": "Environment Outcome",
    "run_summary": "Run Summary",
    "ErrorEvent": "Error",
}
TOOL_EVENT_DETAILS = {"ToolCall": "Call", "ToolResult": "Receipt"}


@dataclass(frozen=True)
class RunRecords:
    result: dict | None = None
    native_outcome: dict | None = None
    native_event_seq: int | None = None
    sealed_event_seq: int | None = None


def compact_summary(record: dict) -> dict:
    """Persist the run summary without copies of config or SessionClosed fields."""
    config = record["config"]
    return {key: value for key, value in record.items()
            if key not in OUTCOME_FIELDS
            and not (key in CONFIG_FIELDS and key in config and config[key] == value)}


def _event_label(record: dict) -> str:
    kind = record.get("type", "Event")
    if kind in TOOL_EVENT_DETAILS:
        return " · ".join(part for part in ("Tool", record.get("tool_name"), TOOL_EVENT_DETAILS[kind]) if part)
    return EVENT_LABELS.get(kind, kind)


def encode_event(record: dict) -> str:
    """Encode an event with its display label first and valid JSON values."""
    record = {"label": _event_label(record), **record}
    try:
        return json.dumps(record, ensure_ascii=False, default=str, allow_nan=False) + "\n"
    except ValueError:
        normalized = json.loads(json.dumps(record, default=str), parse_constant=str)
        return json.dumps(normalized, ensure_ascii=False, allow_nan=False) + "\n"


def _reverse_lines(stream: BinaryIO) -> Iterator[tuple[int, bytes]]:
    """Yield newline-terminated rows from the tail and their end offsets."""
    position = stream.seek(0, os.SEEK_END)
    end = position
    remainder = b""
    first = True
    while position:
        size = min(position, 64 * 1024)
        position -= size
        stream.seek(position)
        first_line, *lines = (stream.read(size) + remainder).split(b"\n")
        remainder = first_line
        if not lines:
            continue
        if first:
            end -= len(lines.pop())
            first = False
        for line in reversed(lines):
            yield end, line
            end -= len(line) + 1
    if not first:
        yield end, remainder


def _latest_records(stream: BinaryIO) -> Iterator[dict]:
    for _, line in _reverse_lines(stream):
        try:
            event = json.loads(line)
        except (ValueError, UnicodeError):
            continue
        if isinstance(event, dict):
            yield event


def _project(events: Iterable[dict]) -> RunRecords:
    summary = closed = native = None
    for event in events:
        kind = event.get("type")
        if kind == "SessionClosed" and closed is None:
            closed = event
        elif kind == "run_summary" and summary is None:
            summary = event["summary"]
        elif kind == "native_outcome" and native is None:
            native = event
        if summary is not None and closed is not None and native is not None:
            break
    result = None
    if summary is not None and closed is not None:
        config = summary.get("config", {})
        result = {key: config[key] for key in CONFIG_FIELDS if key in config}
        result.update(summary)
        result.update(task_success=closed.get("task_success"), accepted=closed["accepted"],
                      failure_category=closed.get("failure_category"))
    return RunRecords(result, native["outcome"] if native is not None else None,
                      native.get("event_seq") if native is not None else None,
                      closed.get("event_seq") if closed is not None else None)


def _legacy_record(path: Path) -> dict | None:
    try:
        return read_result_json(path)
    except (OSError, ValueError):
        return None


def read_run_records(directory: Path, *, events: list[dict] | None = None) -> RunRecords:
    """Project finalized run data, with read compatibility for old runs."""
    directory = Path(directory)
    if events is None:
        try:
            with (directory / TRAJECTORY).open("rb") as stream:
                records = _project(_latest_records(stream))
        except FileNotFoundError:
            records = RunRecords()
    else:
        records = _project(reversed(events))
    if records.result is not None:
        return records
    return RunRecords(_legacy_record(directory / "result.json"), (
        records.native_outcome if records.native_outcome is not None
        else _legacy_record(directory / "native_outcome.json")
    ), records.native_event_seq, records.sealed_event_seq)


def write_start_failure(directory: Path, record: dict) -> None:
    """Seal an early startup failure before the session event bus exists."""
    with (directory / TRAJECTORY).open("a", encoding="utf-8") as stream:
        stream.write(encode_event({"type": "run_summary", "event_seq": 1, "timestamp": time(),
                                   "summary": compact_summary(record)}))
        stream.write(encode_event({"type": "SessionClosed", "event_seq": 2, "timestamp": time(),
                                   **{key: record[key] for key in OUTCOME_FIELDS}}))
        stream.flush()
        os.fsync(stream.fileno())
