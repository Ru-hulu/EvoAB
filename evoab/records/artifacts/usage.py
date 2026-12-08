"""Normalize and aggregate per-run model token usage and timing across all episode sources."""

from __future__ import annotations

import json
import fcntl
import os
import stat
import threading
from collections import deque
import logging
import math
import time
from collections.abc import Callable, Iterable
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import uuid4
from weakref import WeakValueDictionary

USAGE_KEYS = (
    "requests",
    "input_tokens",
    "cached_input_tokens",
    "cache_write_tokens",
    "uncached_input_tokens",
    "output_tokens",
    "reasoning_tokens",
    "estimated_tokens",
    "total_tokens",
)

LLM_CALLS_FILE = "llm_calls.jsonl"


@dataclass(frozen=True, slots=True)
class LLMCallScope:
    """Run-local attribution attached to physical model call attempts."""

    run_dir: Path
    role_run: str | None = None
    role: str = "main"
    phase: str = "agent"
    preset: str | None = None
    observe_attempt: Callable[[float, float], None] | None = None


_LLM_CALL_SCOPE: ContextVar[LLMCallScope | None] = ContextVar("evoab_llm_call_scope", default=None)
logger = logging.getLogger(__name__)
_DIRECT_ATTEMPT: ContextVar[tuple[int, int] | None] = ContextVar("evoab_direct_attempt", default=None)


@contextmanager
def direct_attempt(inference: int, attempt: int):
    token = _DIRECT_ATTEMPT.set((inference, attempt))
    try:
        yield
    finally:
        _DIRECT_ATTEMPT.reset(token)


def empty_usage() -> dict[str, int]:
    """Return a zeroed canonical usage dictionary with strictly integer fields."""
    return {key: 0 for key in USAGE_KEYS}


def _get(obj: Any, key: str) -> Any:
    if obj is None:
        return None
    if isinstance(obj, dict):
        return obj.get(key)
    return getattr(obj, key, None)


def _first_int(*values: Any) -> int:
    for value in values:
        if value is None or isinstance(value, bool):
            continue
        try:
            return max(0, int(value))
        except (TypeError, ValueError, OverflowError):
            continue
    return 0


def _first_float(*values: Any) -> float | None:
    for value in values:
        if value is None or isinstance(value, bool):
            continue
        try:
            number = float(value)
            if math.isfinite(number):
                return max(0.0, number)
        except (TypeError, ValueError, OverflowError):
            continue
    return None


def reported_reasoning_counts(raw: Any) -> tuple[Any, ...]:
    """Explicit reasoning measurements, in provider field precedence order."""
    return (_get(raw, "reasoning_tokens"), _get(raw, "thinking_tokens"),
            _get(_get(raw, "output_tokens_details"), "reasoning_tokens"),
            _get(_get(raw, "completion_tokens_details"), "reasoning_tokens"))


def normalize_usage(raw: Any, *, requests: int | None = None, invalid: list[str] | None = None) -> dict[str, int]:
    """Convert provider, runtime, or persisted usage payloads into canonical integer counts."""
    measured = False

    def count(*values: Any) -> int:
        nonlocal measured
        for value in values:
            if value is None:
                continue
            try:
                number = int(value)
                if isinstance(value, bool) or number < 0 or (isinstance(value, float) and value != number):
                    raise ValueError
                measured = True
                return number
            except (TypeError, ValueError, OverflowError):
                if invalid is not None:
                    invalid.append("invalid counter")
        return 0

    if raw is None:
        return {**empty_usage(), "requests": count(requests) if requests is not None else 0}
    input_details = _get(raw, "input_tokens_details") or _get(raw, "prompt_tokens_details")
    input_tokens = count(_get(raw, "input_tokens"), _get(raw, "prompt_tokens"))
    output_tokens = count(_get(raw, "output_tokens"), _get(raw, "completion_tokens"))
    cached_tokens = count(
        _get(raw, "cached_input_tokens"),
        _get(raw, "cache_read_tokens"),
        _get(raw, "cache_read_input_tokens"),
        _get(raw, "cached_tokens"),
        _get(raw, "prompt_cache_hit_tokens"),
        _get(input_details, "cached_tokens"),
    )
    cache_write_tokens = count(
        _get(raw, "cache_write_tokens"),
        _get(raw, "cache_creation_input_tokens"),
        _get(input_details, "cache_write_tokens"),
        _get(input_details, "cache_creation_tokens"),
    )
    if cached_tokens + cache_write_tokens > input_tokens:
        input_tokens = cached_tokens + cache_write_tokens
    uncached_input_tokens = max(0, input_tokens - cached_tokens - cache_write_tokens)
    total_tokens = count(_get(raw, "total_tokens")) or (input_tokens + output_tokens)
    reasoning_tokens = count(*reported_reasoning_counts(raw))
    raw_estimated = _get(raw, "estimated_tokens")
    if raw_estimated is not None and not isinstance(raw_estimated, bool):
        estimated_tokens = count(raw_estimated)
    elif _get(raw, "estimated") is True:
        estimated_tokens = total_tokens
    else:
        estimated_tokens = 0
    has_tokens = any((
        input_tokens,
        cached_tokens,
        cache_write_tokens,
        output_tokens,
        reasoning_tokens,
        estimated_tokens,
        total_tokens,
    ))
    if invalid is not None and not measured:
        invalid.append("no token counters reported")
    if requests is not None:
        req_count = count(requests)
    elif (raw_requests := _get(raw, "requests")) is not None and not isinstance(raw_requests, bool):
        req_count = count(raw_requests)
    else:
        req_count = 1 if has_tokens else 0
    return {
        "requests": req_count,
        "input_tokens": input_tokens,
        "cached_input_tokens": cached_tokens,
        "cache_write_tokens": cache_write_tokens,
        "uncached_input_tokens": uncached_input_tokens,
        "output_tokens": output_tokens,
        "reasoning_tokens": reasoning_tokens,
        "estimated_tokens": estimated_tokens,
        "total_tokens": total_tokens,
    }


def add_usage(target: dict[str, int], addition: Any, *, requests: int | None = None) -> dict[str, int]:
    """Accumulate one usage record into ``target`` in place and return ``target``."""
    normalized = normalize_usage(addition, requests=requests)
    for key in USAGE_KEYS:
        target[key] = target.get(key, 0) + normalized[key]
    return target


def sum_usages(items: Iterable[Any], *, requests_per_item: int | None = None) -> dict[str, int]:
    """Sum an iterable of usage payloads into one canonical usage dictionary."""
    totals = empty_usage()
    for item in items:
        add_usage(totals, item, requests=requests_per_item)
    return totals


@contextmanager
def llm_call_scope(
    run_dir: str | Path | None,
    *,
    role: str | None = None,
    phase: str = "agent",
    role_run: str | None = None,
    preset: str | None = None,
    observe_attempt: Callable[[float, float], None] | None = None,
):
    """Bind run-local call attribution so physical provider calls append to ``llm_calls.jsonl``."""
    if run_dir is None:
        yield None
        return
    current = _LLM_CALL_SCOPE.get()
    resolved = LLMCallScope(
        run_dir=Path(run_dir),
        role_run=role_run or (current.role_run if current is not None else None),
        role=role or (current.role if current is not None else "main"),
        phase=phase,
        preset=preset if preset is not None else (current.preset if current is not None else None),
        observe_attempt=observe_attempt or (current.observe_attempt if current and phase == "compaction" else None),
    )
    token = _LLM_CALL_SCOPE.set(resolved)
    try:
        yield resolved
    finally:
        _LLM_CALL_SCOPE.reset(token)
        try:
            flush_run_calls(resolved.run_dir)
        except OSError:
            logger.exception("Could not persist pending provider calls for %s", resolved.run_dir)


def current_llm_call_scope() -> LLMCallScope | None:
    """Return the active run-local LLM call attribution scope, if any."""
    return _LLM_CALL_SCOPE.get()


_pending_calls: dict[Path, deque[bytes]] = {}
_ledger_locks = WeakValueDictionary()
_locks_guard = threading.Lock()


def _run_ledger_lock(path: Path):
    with _locks_guard:
        lock = _ledger_locks.get(path)
        if lock is None:
            lock = _ledger_locks[path] = threading.Lock()
        return lock


def open_call_ledger(path: Path, mode: str, **options):
    """Open only the run's regular ledger, without following a linked file."""
    def open_regular(name, flags):
        fd = os.open(name, flags | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise OSError("Expected a run-local regular call ledger")
            return fd
        except BaseException:
            os.close(fd)
            raise
    return open(path, mode, opener=open_regular, **options)


def append_call_lines(ledger, data: bytes) -> None:
    """Append complete JSONL records under the caller's exclusive lock."""
    if not data:
        return
    start = ledger.seek(0, os.SEEK_END)
    if start:
        ledger.seek(-1, os.SEEK_END)
        if ledger.read(1) != b"\n":
            data = b"\n" + data
    try:
        if ledger.write(data) != len(data):
            raise OSError("Incomplete provider call ledger write")
        ledger.flush()
    except OSError:
        ledger.truncate(start)
        raise


def flush_run_calls(run_dir: Path, row: dict[str, Any] | None = None) -> None:
    """Persist each pending call once. Keep failed appends until the next write or seal."""
    path = run_dir.resolve() / LLM_CALLS_FILE
    with _run_ledger_lock(path):
        if row is not None:
            encoded = (json.dumps(row, ensure_ascii=False, default=str) + "\n").encode("utf-8")
            _pending_calls.setdefault(path, deque()).append(encoded)
        pending = _pending_calls.get(path)
        if not pending:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        with open_call_ledger(path, "a+b", buffering=0) as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            while pending:
                append_call_lines(handle, pending[0])
                pending.popleft()
        del _pending_calls[path]


def pending_verifier_calls(run_dir: Path) -> list[str]:
    """Identify verifier receipts still missing when its verdict is about to be sealed."""
    try:
        flush_run_calls(run_dir)
    except OSError:
        logger.exception("Could not finish persisting verifier calls for %s", run_dir)
    path = run_dir.resolve() / LLM_CALLS_FILE
    with _run_ledger_lock(path):
        pending = _pending_calls.get(path, ())
        return [row["attempt_id"] for line in pending
                if (row := json.loads(line)).get("phase") == "verifier" and row.get("attempt_id")]


def record_run_llm_call(call: Any, *, preset: str | None = None) -> dict[str, Any] | None:
    """Append one physical provider call attempt to the active run's ``llm_calls.jsonl``."""
    scope = _LLM_CALL_SCOPE.get()
    if scope is None:
        return None
    receipt = uuid4().hex if scope.phase == "verifier" else None
    try:
        started_at_ms = _first_int(_get(call, "started_at_ms"))
        duration_ms = _first_int(_get(call, "duration_ms"))
        latency_s = round(duration_ms / 1000.0, 4)
        started_at = round(started_at_ms / 1000.0 if started_at_ms else time.time() - latency_s, 4)
        if scope.observe_attempt is not None:
            scope.observe_attempt(started_at, latency_s)
        raw_usage = _get(call, "usage")
        invalid: list[str] = []
        usage = normalize_usage(raw_usage, requests=1, invalid=invalid)
        ttft_ms = _first_int(_get(raw_usage, "ttft_ms"))
        generation_ms = _first_int(_get(raw_usage, "generation_ms"))
        row: dict[str, Any] = {
            "started_at": started_at,
            "latency_s": latency_s,
            "role": scope.role,
            "phase": scope.phase,
            "role_run": scope.role_run,
            "preset": preset or scope.preset,
            "provider": str(_get(call, "provider") or ""),
            "model": str(_get(call, "model") or ""),
            "finish_reason": str(_get(call, "finish_reason") or ""),
            "stream": bool(_get(call, "stream")),
            "error_status_code": _get(call, "error_status_code"),
            "error_kind": _get(call, "error_kind"),
            "ttft_ms": ttft_ms or None,
            "generation_ms": generation_ms or None,
            "estimated": usage["estimated_tokens"] > 0,
            "usage": usage,
        }
        if (invalid or _get(raw_usage, "accounting_complete") is False or raw_usage is None
                or isinstance(raw_usage, (str, list, int, float))):
            row["accounting_complete"] = False
        if receipt:
            row["attempt_id"] = receipt
        if attempt := _DIRECT_ATTEMPT.get():
            row["inference"], row["attempt"] = attempt
        flush_run_calls(scope.run_dir, row)
        return row
    except OSError:
        logger.exception("Provider call pending for %s", scope.run_dir / LLM_CALLS_FILE)
        if receipt:
            from .trajectory import note_pending_verifier_call
            try:
                note_pending_verifier_call(scope.run_dir, receipt)
            except (OSError, KeyError, TypeError, ValueError):
                logger.exception("Could not persist verifier accounting receipt for %s", scope.run_dir)
        return None



def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except FileNotFoundError:
        return []
    records = []
    for line in lines:
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict):
            records.append(row)
    return records


def read_run_calls(run_dir: Path, *, check_measurements: bool = True) -> tuple[list[dict[str, Any]], bool]:
    """Read usable call records and indicate whether every stored row was usable."""
    complete = True
    try:
        flush_run_calls(run_dir)
    except OSError:
        complete = False
    try:
        ledger = open_call_ledger(run_dir / LLM_CALLS_FILE, "rb")
    except FileNotFoundError:
        return [], complete
    except OSError:
        return [], False
    with ledger:
        fcntl.flock(ledger, fcntl.LOCK_SH)
        records, intact = decode_call_rows(ledger, check_measurements=check_measurements)
    return records, complete and intact


def _valid_ledger_counts(counts: Any) -> bool:
    return (isinstance(counts, dict)
            and any(key in counts for key in USAGE_KEYS if key != "requests")
            and all(type(counts[key]) is int and counts[key] >= 0 for key in USAGE_KEYS if key in counts))


def decode_call_rows(ledger, *, check_measurements: bool = True) -> tuple[list[dict[str, Any]], bool]:
    """Decode validated JSONL rows from a ledger the caller already locked."""
    records = []
    complete = True
    for line in ledger:
        try:
            row = json.loads(line)
        except ValueError:
            row = None
        if (not isinstance(row, dict)
                or not _valid_ledger_counts(row.get("usage"))
                or ("attempt_usage" in row and not _valid_ledger_counts(row["attempt_usage"]))
                or not all(isinstance(row.get(key), str) for key in ("role", "phase"))
                or any(row.get(key) is not None and not isinstance(row[key], str)
                       for key in ("model", "preset", "role_run", "attempt_id"))
                or (row.get("started_at") is not None and
                    (type(row["started_at"]) not in (float, int) or _first_float(row["started_at"]) is None))
                or (("inference" in row or "attempt" in row) and
                    not all(type(row.get(key)) is int for key in ("inference", "attempt")))):
            complete = False
            continue
        if check_measurements and row.get("accounting_complete") is False:
            complete = False
        records.append(row)
    return records, complete


def collect_run_accounting(run_dir: Path) -> dict[str, Any]:
    """Derive current totals from physical attempts, including post-seal verification."""
    total = empty_usage()
    by_role: dict[str, dict[str, int]] = {}
    by_role_preset: dict[str, dict[str, dict[str, int]]] = {}
    by_phase: dict[str, dict[str, int]] = {}
    by_model: dict[str, dict[str, int]] = {}
    by_source: dict[str, dict[str, int]] = {}
    calls, complete = read_run_calls(Path(run_dir))
    from .trajectory import verification_pending_receipts
    try:
        pending = verification_pending_receipts(Path(run_dir))
    except (OSError, KeyError, TypeError, ValueError):
        complete = False
    else:
        if pending:
            complete = complete and pending.issubset({call.get("attempt_id") for call in calls})
    for call in calls:
        if "attempt_usage" in call:
            continue
        role, phase = call["role"], call["phase"]
        source = "roles" if call.get("role_run") else ("agent" if phase == "compaction" else phase)
        usage = call.get("usage")
        add_usage(total, usage)
        add_usage(by_model.setdefault(call.get("model") or "—", empty_usage()), usage)
        presets = by_role_preset.setdefault(role, {})
        add_usage(presets.setdefault(call.get("preset") or "—", empty_usage()), usage)
        for groups, key in ((by_role, role), (by_phase, phase), (by_source, source)):
            add_usage(groups.setdefault(key, empty_usage()), usage)
    return {"usage": total, "usage_by_source": by_source, "usage_complete": complete,
            "usage_recorded": (Path(run_dir) / LLM_CALLS_FILE).is_file(),
            "usage_by_role": by_role, "usage_by_role_preset": by_role_preset,
            "usage_by_phase": by_phase, "usage_by_model": by_model}


def collect_run_usage(run_dir: Path) -> tuple[dict[str, int], dict[str, dict[str, int]]]:
    accounting = collect_run_accounting(run_dir)
    return accounting["usage"], accounting["usage_by_source"]


def interval_duration(intervals: Iterable[tuple[float, float]]) -> float:
    """Elapsed time in the union of completed intervals."""
    valid = sorted((s, e) for s, e in intervals if e > s)
    if not valid:
        return 0.0
    merged: list[list[float]] = [[valid[0][0], valid[0][1]]]
    for start, end in valid[1:]:
        if start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return sum(end - start for start, end in merged)


def add_tool_timing(tools: dict, name: str, calls: int, duration_s: float | None, queue_wait_s: float | None) -> None:
    """Aggregate observed timings, preserving unknown intervals for each named tool."""
    entry = tools.setdefault(name, {"calls": 0, "duration_s": 0.0, "queue_wait_s": 0.0})
    entry["calls"] += calls
    for key, value in (("duration_s", duration_s), ("queue_wait_s", queue_wait_s)):
        if entry[key] is not None:
            entry[key] = entry[key] + value if value is not None else None


def tool_timing_summary(tools: dict) -> dict:
    ordered = sorted(tools.items(), key=lambda kv: (kv[1]["duration_s"] is None, -(kv[1]["duration_s"] or 0), kv[0]))
    by_name = {}
    complete = True
    for name, entry in ordered:
        by_name[name] = rounded = dict(entry)
        for key in ("duration_s", "queue_wait_s"):
            if entry[key] is None:
                complete = False
            else:
                rounded[key] = round(entry[key], 3)
    return {"tools_by_name": by_name, "tool_timing_complete": complete}


def collect_run_timing(
    run_dir: Path,
    *,
    started_at: float | None = None,
    ready_at: float | None = None,
    agent_started_at: float | None = None,
    finalize_started_at: float | None = None,
    finished_at: float | None = None,
    call_directory: Path | None = None,
    role_run: str | None = None,
) -> dict[str, Any]:
    """Compute a structured per-run timing breakdown without requiring ``--telemetry standard``."""
    run_dir = Path(run_dir)
    events = _read_jsonl((call_directory or run_dir) / "trajectory.jsonl")
    if role_run is not None:
        events = [event for event in events if event.get("role_run") == role_run]

    ev_opened = next((_first_float(e.get("timestamp")) for e in events if e.get("type") == "SessionOpened"), None)
    ev_agent_done = next(
        (_first_float(e.get("timestamp")) for e in reversed(events) if e.get("type") == "SessionEnd" and (role_run or not e.get("role_run"))),
        None,
    )
    ev_closed = next(
        (_first_float(e.get("timestamp")) for e in reversed(events) if e.get("type") == "SessionClosed"),
        None,
    )

    t_start = started_at if started_at is not None else ev_opened
    t_work_start = (
        agent_started_at
        if agent_started_at is not None
        else (ready_at if ready_at is not None else ev_opened)
    )
    t_finalize = finalize_started_at if finalize_started_at is not None else ev_agent_done
    t_end = finished_at if finished_at is not None else (ev_closed or t_finalize or t_work_start or t_start)

    # A wall-clock correction cannot move a later lifecycle phase before an earlier one.
    if t_start is not None and t_work_start is not None:
        t_work_start = max(t_start, t_work_start)
    if t_work_start is not None and t_finalize is not None:
        t_finalize = max(t_work_start, t_finalize)
    if t_end is not None:
        t_end = max(t for t in (t_start, t_work_start, t_finalize, t_end) if t is not None)

    startup_s = max(0.0, (t_work_start - t_start)) if (t_start is not None and t_work_start is not None) else 0.0
    if t_work_start is not None and t_finalize is not None and t_finalize >= t_work_start:
        agent_s = max(0.0, t_finalize - t_work_start)
        finalize_s = max(0.0, (t_end - t_finalize)) if t_end is not None else 0.0
    elif t_work_start is not None and t_end is not None:
        agent_s = max(0.0, t_end - t_work_start)
        finalize_s = 0.0
    else:
        agent_s = 0.0
        finalize_s = 0.0
    total_s = max(0.0, (t_end - t_start)) if (t_start is not None and t_end is not None) else (startup_s + agent_s + finalize_s)

    # 1. Model call latency (physical calls preferred, artifact fallbacks when absent).
    llm_intervals: list[tuple[float, float]] = []
    llm_unanchored_s = 0.0
    llm_by_phase: dict[str, float] = {}
    llm_by_role: dict[str, float] = {}
    llm_by_model: dict[str, float] = {}

    def _add_llm(role: str, phase: str, model: str, dur: float | None, start: float | None = None) -> None:
        nonlocal llm_unanchored_s
        if dur is None or dur <= 0:
            return
        llm_by_phase[phase] = llm_by_phase.get(phase, 0.0) + dur
        llm_by_role[role] = llm_by_role.get(role, 0.0) + dur
        llm_by_model[model] = llm_by_model.get(model, 0.0) + dur
        if start is not None and start > 0:
            llm_intervals.append((start, start + dur))
        else:
            llm_unanchored_s += dur

    calls, _ = read_run_calls(call_directory or run_dir)
    for row in calls:
        if row.get("phase") == "verifier" or (role_run is not None and row.get("role_run") != role_run):
            continue
        _add_llm(row["role"], row["phase"], row.get("model") or "—",
                 _first_float(row.get("latency_s")), _first_float(row.get("started_at")))

    llm_s = interval_duration(llm_intervals) + llm_unanchored_s

    # 2. Tool execution & queue wait timing.
    exec_records: dict[str, dict[str, Any]] = {}
    for event in events:
        if event.get("type") != "ToolExecution":
            continue
        eid = str(event.get("execution_id") or event.get("job_id") or event.get("call_id") or "")
        if not eid:
            continue
        rec = exec_records.setdefault(eid, {"name": str(event.get("tool_name") or ""),
            "role_run": event.get("role_run") or "", "call_id": event.get("call_id"),
            "arguments": event.get("arguments") or {}})
        if event.get("tool_name") and not rec["name"]:
            rec["name"] = str(event["tool_name"])
        phase = event.get("phase")
        ts = _first_float(event.get("timestamp"))
        if phase in ("queued", "started", "finished") and ts is not None:
            rec[f"{phase}_at"] = ts

    tools_by_name: dict[str, dict[str, Any]] = {}
    tool_intervals: list[tuple[float, float]] = []
    queue_wait_s = 0.0

    # Include non-executor harness tools (e.g. run_program in code channel) from rounds.jsonl.
    round_paths = [run_dir / "agent" / "rounds.jsonl"]
    roles_dir = run_dir / "roles"
    if roles_dir.is_dir():
        round_paths.extend(sorted(roles_dir.glob("*/agent/rounds.jsonl")))
    unmatched = {}
    for eid, rec in exec_records.items():
        unmatched.setdefault((rec["role_run"], rec["name"]), {})[eid] = rec
    unanchored_tool_s = 0.0
    for rpath in round_paths:
        role_tag = (role_run or "") if rpath.parent.parent == run_dir else rpath.parent.parent.name
        for row in _read_jsonl(rpath):
            for call in row.get("tool_calls") or ():
                if not isinstance(call, dict) or not (name := call.get("name")):
                    continue
                peers = unmatched.get((role_tag, name), {})
                eid = call.get("execution_id")
                start, end = _first_float(call.get("started_at")), _first_float(call.get("finished_at"))
                matches = ([eid] if eid in peers else
                           [key for key, rec in peers.items() if call.get("id") and rec["call_id"] == call["id"]])
                if not matches and start is not None and end is not None:
                    # Earlier recordings lack provider IDs. Match only a single compatible execution.
                    matches = [key for key, rec in peers.items()
                               if not rec["call_id"] and rec["arguments"] == (call.get("arguments") or {})
                               and rec.get("started_at") is not None and rec.get("finished_at") is not None
                               and start - .001 <= rec["started_at"] <= rec["finished_at"] <= end + .001]
                if len(matches) == 1:
                    execution = peers.pop(matches[0])
                    # The synchronous wrapper starts before submission. Its return
                    # can supply an end only when the scheduler observed the start.
                    began = execution.get("started_at")
                    if began is not None and end is not None and end >= began and (start is None or start <= began + .001):
                        execution.setdefault("finished_at", end)
                    continue
                if eid in exec_records:
                    continue
                duration = _first_float(call.get("duration_s"))
                if start is not None and end is not None:
                    duration = max(0.0, end - start)
                if duration is None:
                    continue
                add_tool_timing(tools_by_name, name, 1, duration, 0.0)
                if not name.startswith("delegate_"):
                    if start is None or end is None:
                        unanchored_tool_s += duration
                    else:
                        tool_intervals.append((start, end))

    for rec in exec_records.values():
        name = rec["name"]
        if not name:
            continue
        q_at, s_at, f_at = rec.get("queued_at"), rec.get("started_at"), rec.get("finished_at")
        q_wait = max(0.0, s_at - q_at) if q_at is not None and s_at is not None else None
        duration = max(0.0, f_at - s_at) if s_at is not None and f_at is not None else None
        queue_wait_s += q_wait or 0.0
        add_tool_timing(tools_by_name, name, 1, duration, q_wait)
        if duration and not name.startswith("delegate_"):
            tool_intervals.append((s_at, f_at))

    direct_paths = [run_dir / "direct" / "calls.jsonl"]
    if roles_dir.is_dir():
        direct_paths.extend(sorted(roles_dir.glob("*/direct/calls.jsonl")))
    for path in direct_paths:
        for row in _read_jsonl(path):
            begin = _first_float(row.get("execution_started_at"))
            end = _first_float(row.get("execution_finished_at"))
            if begin is not None and end is not None and end > begin:
                tool_intervals.append((begin, end))

    tools_s = interval_duration(tool_intervals) + unanchored_tool_s

    result: dict[str, Any] = {
        "startup_s": round(startup_s, 3),
        "agent_s": round(agent_s, 3),
        "finalize_s": round(finalize_s, 3),
        "total_s": round(total_s, 3),
        "llm_s": round(llm_s, 3),
        "llm_by_phase": {k: round(v, 3) for k, v in llm_by_phase.items() if v > 0},
        "llm_by_role": {k: round(v, 3) for k, v in llm_by_role.items() if v > 0},
        "llm_by_model": {k: round(v, 3) for k, v in llm_by_model.items() if v > 0},
        "tools_s": round(tools_s, 3),
        "queue_wait_s": round(queue_wait_s, 3),
        **tool_timing_summary(tools_by_name),
    }

    # 3. Optional telemetry span breakdown (--telemetry standard) without requiring telemetry on.
    trace_path = run_dir / "telemetry" / "trace.jsonl"
    env_intervals: list[tuple[float, float]] = []
    perc_intervals: list[tuple[float, float]] = []
    if trace_path.is_file():
        for span in _read_jsonl(trace_path):
            if span.get("kind") != "span":
                continue
            start_ns = _first_int(span.get("start_wall_ns"))
            dur_ns = _first_int(span.get("duration_ns"))
            if not start_ns or not dur_ns:
                continue
            s_sec = start_ns / 1e9
            e_sec = s_sec + dur_ns / 1e9
            name = str(span.get("name") or "")
            attrs = span.get("attributes") if isinstance(span.get("attributes"), dict) else {}
            target = str(attrs.get("url") or attrs.get("path") or "")
            if name == "rpc.client" and "/chat/completions" not in target and "/responses" not in target:
                if "/segment" in target or "sam3" in target:
                    perc_intervals.append((s_sec, e_sec))
                else:
                    env_intervals.append((s_sec, e_sec))
            elif "perception" in name or "sam3" in name or "locate" in name:
                perc_intervals.append((s_sec, e_sec))
        if env_intervals or perc_intervals:
            result["env_rpc_s"] = round(interval_duration(env_intervals), 3)
            result["perception_s"] = round(interval_duration(perc_intervals), 3)

    work_end = t_finalize if t_finalize is not None else t_end
    if t_work_start is not None and work_end is not None:
        covered = interval_duration((max(start, t_work_start), min(end, work_end))
                                    for start, end in (*llm_intervals, *tool_intervals, *env_intervals, *perc_intervals))
        result["other_s"] = round(max(0., agent_s - covered - llm_unanchored_s - unanchored_tool_s), 3)
    return result
