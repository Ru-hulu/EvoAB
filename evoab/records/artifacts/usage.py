"""Normalize and aggregate per-run model token usage across all episode sources."""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

USAGE_KEYS = (
    "requests",
    "input_tokens",
    "cached_input_tokens",
    "output_tokens",
    "reasoning_tokens",
    "total_tokens",
)


def empty_usage() -> dict[str, int]:
    """Return a zeroed canonical usage dictionary."""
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
        except (TypeError, ValueError):
            continue
    return 0


def normalize_usage(raw: Any, *, requests: int | None = None) -> dict[str, int]:
    """Convert provider, runtime, or persisted usage payloads into canonical integer counts."""
    if raw is None:
        return {**empty_usage(), "requests": max(0, int(requests)) if requests is not None else 0}
    input_details = _get(raw, "input_tokens_details") or _get(raw, "prompt_tokens_details")
    output_details = _get(raw, "output_tokens_details") or _get(raw, "completion_tokens_details")
    input_tokens = _first_int(_get(raw, "input_tokens"), _get(raw, "prompt_tokens"))
    output_tokens = _first_int(_get(raw, "output_tokens"), _get(raw, "completion_tokens"))
    cached_tokens = _first_int(
        _get(raw, "cached_input_tokens"),
        _get(raw, "cache_read_tokens"),
        _get(raw, "cache_read_input_tokens"),
        _get(input_details, "cached_tokens"),
    )
    reasoning_tokens = _first_int(
        _get(raw, "reasoning_tokens"),
        _get(raw, "thinking_tokens"),
        _get(output_details, "reasoning_tokens"),
    )
    total_tokens = _first_int(_get(raw, "total_tokens")) or (input_tokens + output_tokens)
    has_tokens = any((input_tokens, cached_tokens, output_tokens, reasoning_tokens, total_tokens))
    if requests is not None:
        req_count = max(0, int(requests))
    elif (raw_requests := _get(raw, "requests")) is not None and not isinstance(raw_requests, bool):
        req_count = _first_int(raw_requests)
    else:
        req_count = 1 if has_tokens else 0
    return {
        "requests": req_count,
        "input_tokens": input_tokens,
        "cached_input_tokens": cached_tokens,
        "output_tokens": output_tokens,
        "reasoning_tokens": reasoning_tokens,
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


def _has_usage(usage: dict[str, int]) -> bool:
    return any(usage.get(key, 0) > 0 for key in USAGE_KEYS)


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []
    records: list[dict[str, Any]] = []
    for line in lines:
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except ValueError:
            continue
        if isinstance(item, dict):
            records.append(item)
    return records


def collect_rounds_usage(path: Path) -> dict[str, int]:
    """Sum token usage from a native agent's ``rounds.jsonl``."""
    totals = empty_usage()
    if not path.is_file():
        return totals
    for row in _read_jsonl(path):
        add_usage(totals, row.get("usage"), requests=1)
    return totals


def _collect_direct_calls(path: Path) -> dict[str, int]:
    """Sum token usage from stateless Direct inferences in ``direct/calls.jsonl``.

    Chunk calls emitted inside an agent session (mixed ``act``) write rows without
    ``attempts``; their model usage lives in ``agent/rounds.jsonl``, avoiding double counts.
    """
    totals = empty_usage()
    if not path.is_file():
        return totals
    for record in _read_jsonl(path):
        attempts = record.get("attempts")
        if not isinstance(attempts, list):
            continue
        for attempt in attempts:
            if isinstance(attempt, dict):
                add_usage(totals, attempt.get("usage"), requests=1)
    return totals


def _collect_roles(run_dir: Path) -> dict[str, int]:
    totals = empty_usage()
    roles_dir = run_dir / "roles"
    if not roles_dir.is_dir():
        return totals
    for role_dir in sorted(roles_dir.iterdir()):
        if not role_dir.is_dir():
            continue
        role_usage = empty_usage()
        add_usage(role_usage, collect_rounds_usage(role_dir / "agent" / "rounds.jsonl"))
        add_usage(role_usage, _collect_direct_calls(role_dir / "direct" / "calls.jsonl"))
        if not _has_usage(role_usage):
            report = _read_json(role_dir / "report.json")
            if report and isinstance(report.get("usage"), dict):
                add_usage(role_usage, report["usage"])
        add_usage(totals, role_usage)
    return totals


def _collect_reviews(run_dir: Path) -> dict[str, int]:
    totals = empty_usage()
    actor_dir = run_dir / "actor_sessions"
    if not actor_dir.is_dir():
        return totals
    for path in sorted(actor_dir.glob("*/*.review-*.json")):
        review = _read_json(path)
        if not review:
            continue
        usage = review.get("usage")
        if isinstance(usage, dict) and (usage or review.get("finish_reason")):
            add_usage(totals, usage, requests=1)
    return totals


def _collect_obs_prompt(run_dir: Path) -> dict[str, int]:
    totals = empty_usage()
    targets = _read_json(run_dir / "obs_toolpackage" / "targets.json")
    if not targets:
        return totals
    prompt_usage = targets.get("prompt_usage")
    if isinstance(prompt_usage, dict):
        normalized = normalize_usage(prompt_usage)
        if _has_usage(normalized):
            add_usage(totals, normalized)
    return totals


def has_native_primary_records(run_dir: Path) -> bool:
    """Return whether ``run_dir`` has primary built-in agent or Direct usage artifacts."""
    return (
        (run_dir / "agent" / "rounds.jsonl").is_file()
        or (run_dir / "direct" / "calls.jsonl").is_file()
    )


def has_native_usage_records(run_dir: Path) -> bool:
    """Return whether ``run_dir`` contains any native-runtime usage artifact paths."""
    return (
        has_native_primary_records(run_dir)
        or (run_dir / "roles").is_dir()
        or (run_dir / "actor_sessions").is_dir()
        or (run_dir / "obs_toolpackage" / "targets.json").is_file()
    )


def collect_run_usage(
    run_dir: Path,
    *,
    fallback_agent_usage: dict[str, int] | None = None,
) -> tuple[dict[str, int], dict[str, dict[str, int]]]:
    """Collect total and per-source token usage for all episode-execution model calls."""
    run_dir = Path(run_dir)
    agent = collect_rounds_usage(run_dir / "agent" / "rounds.jsonl")
    direct = _collect_direct_calls(run_dir / "direct" / "calls.jsonl")
    if not _has_usage(agent) and not _has_usage(direct) and isinstance(fallback_agent_usage, dict):
        fallback = normalize_usage(fallback_agent_usage)
        if _has_usage(fallback):
            agent = fallback
    roles = _collect_roles(run_dir)
    reviewer = _collect_reviews(run_dir)
    obs_prompt = _collect_obs_prompt(run_dir)
    sources = (
        ("agent", agent),
        ("direct", direct),
        ("roles", roles),
        ("reviewer", reviewer),
        ("obs_prompt", obs_prompt),
    )
    by_source = {name: bucket for name, bucket in sources if _has_usage(bucket)}
    totals = sum_usages(by_source.values())
    return totals, by_source
