"""Read and append the finalized records in a run's trajectory."""

from __future__ import annotations

import fcntl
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
    "integration", "agent_backend", "model", "task", "instruction", "tool_return_mode",
    "resource_scheduling", "observation_profile", "recipe", "act", "tool_style", "tool_modules",
    "roles", "experience_dir", "max_turns", "episode_timeout_s", "reasoning_effort", "telemetry",
)
EVENT_LABELS = {
    "SessionOpened": "Session Opened",
    "SessionClosed": "Session Closed",
    "SessionStart": "Agent Run Started",
    "SessionEnd": "Agent Run Finished",
    "observation_sampled": "Camera Observation",
    "native_outcome": "Environment Outcome",
    "run_summary": "Run Summary",
    "verification_completed": "Verification Result",
    "verification_accounting_pending": "Verification Call Awaiting Storage",
    "ToolCallBatch": "Tool Call Batch",
    "ToolQueueSnapshot": "Tool Queue Snapshot",
    "BackgroundJobProgress": "Background Job Progress",
    "AssistantText": "Assistant Message",
    "ReasoningSummary": "Reasoning Summary",
    "AgentActivity": "Agent Activity",
    "ModelRequest": "Model Request",
    "ErrorEvent": "Error",
}
TOOL_EVENT_DETAILS = {"ToolCall": "Call", "ToolResult": "Receipt", "ToolExecution": "Execution"}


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
        detail = TOOL_EVENT_DETAILS[kind]
        if kind == "ToolExecution" and (phase := record.get("phase")):
            detail = phase.replace("_", " ").title()
        return " · ".join(part for part in ("Tool", record.get("tool_name"), detail) if part)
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
    summary = closed = native = verified = None
    for event in events:
        kind = event.get("type")
        if kind == "verification_completed" and verified is None:
            verified = event["verification"]
        elif kind == "SessionClosed" and closed is None:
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
        if verified is not None:
            result["verification"] = verified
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


def verification_pending_receipts(directory: Path) -> set[str]:
    """The final verdict can refer to calls whose ledger writes were pending at seal."""
    receipts = set()
    try:
        with (directory / TRAJECTORY).open("rb") as stream:
            for event in _latest_records(stream):
                if event.get("type") == "verification_accounting_pending":
                    receipts.add(event["attempt_id"])
                elif event.get("type") == "verification_completed":
                    receipts.update((event.get("verification") or {}).get("pending_call_ids", ()))
                else:
                    break
    except FileNotFoundError:
        pass
    return receipts


def _append_verification_event(stream, event: dict) -> None:
    """Append a sequenced event after the seal, discarding only a torn tail."""
    last_seq = next(record["event_seq"] for record in _latest_records(stream) if type(record.get("event_seq")) is int)
    end, _ = next(_reverse_lines(stream))
    stream.seek(end)
    stream.truncate()
    stream.write(encode_event({**event, "event_seq": last_seq + 1, "timestamp": time()}).encode("utf-8"))
    stream.flush()
    os.fsync(stream.fileno())


def note_pending_verifier_call(directory: Path, attempt_id: str) -> None:
    """Keep a receipt in the sealed trajectory if writing the token ledger failed."""
    try:
        stream = (directory / TRAJECTORY).open("r+b")
    except FileNotFoundError:
        return
    with stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        last = next(_latest_records(stream), {})
        if last.get("type") in ("SessionClosed", "verification_accounting_pending", "verification_completed"):
            _append_verification_event(stream, {"type": "verification_accounting_pending", "attempt_id": attempt_id})


def append_verification(path: Path, verification: dict) -> None:
    """Append once after the session seal, including when jobs race or retry."""
    with path.open("r+b") as stream:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        records = _project(_latest_records(stream))
        current = (records.result or {}).get("verification", {})
        if current.get("request_id") != verification["request_id"] or records.sealed_event_seq is None:
            raise ValueError("Verification request does not belong to this sealed run")
        if current.get("status") == "completed":
            return
        if current.get("status") != "pending":
            raise ValueError("Run is not awaiting verification")
        _append_verification_event(stream, {"type": "verification_completed", "verification": verification})
