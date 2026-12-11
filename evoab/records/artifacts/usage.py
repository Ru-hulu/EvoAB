"""Lightweight token usage normalization and summation for run summaries."""

from __future__ import annotations

from collections.abc import Iterable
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
    return {key: 0 for key in USAGE_KEYS}


def _get(obj: Any, key: str) -> Any:
    if obj is None:
        return None
    return obj.get(key) if isinstance(obj, dict) else getattr(obj, key, None)


def _int_value(*values: Any) -> int:
    for value in values:
        if value is None or isinstance(value, bool):
            continue
        try:
            number = int(value)
            if number >= 0:
                return number
        except (TypeError, ValueError, OverflowError):
            continue
    return 0


def normalize_usage(raw: Any, *, requests: int | None = None) -> dict[str, int]:
    """Normalize an OpenAI SDK CompletionUsage or dict into canonical integer counts."""
    if raw is None:
        return {**empty_usage(), "requests": _int_value(requests) if requests is not None else 0}
    input_details = _get(raw, "prompt_tokens_details") or _get(raw, "input_tokens_details")
    output_details = _get(raw, "completion_tokens_details") or _get(raw, "output_tokens_details")
    input_tokens = _int_value(_get(raw, "input_tokens"), _get(raw, "prompt_tokens"))
    output_tokens = _int_value(_get(raw, "output_tokens"), _get(raw, "completion_tokens"))
    cached_tokens = _int_value(
        _get(raw, "cached_input_tokens"),
        _get(raw, "cache_read_tokens"),
        _get(input_details, "cached_tokens"),
    )
    reasoning_tokens = _int_value(
        _get(raw, "reasoning_tokens"),
        _get(output_details, "reasoning_tokens"),
    )
    total_tokens = _int_value(_get(raw, "total_tokens")) or (input_tokens + output_tokens)
    has_tokens = any((input_tokens, cached_tokens, output_tokens, reasoning_tokens, total_tokens))
    req_count = (
        _int_value(requests)
        if requests is not None
        else _int_value(_get(raw, "requests")) or (1 if has_tokens else 0)
    )
    return {
        "requests": req_count,
        "input_tokens": input_tokens,
        "cached_input_tokens": cached_tokens,
        "output_tokens": output_tokens,
        "reasoning_tokens": reasoning_tokens,
        "total_tokens": total_tokens,
    }


def add_usage(target: dict[str, int], addition: Any, *, requests: int | None = None) -> dict[str, int]:
    normalized = normalize_usage(addition, requests=requests)
    for key in USAGE_KEYS:
        target[key] = target.get(key, 0) + normalized[key]
    return target


def sum_usages(items: Iterable[Any], *, requests_per_item: int | None = None) -> dict[str, int]:
    totals = empty_usage()
    for item in items:
        add_usage(totals, item, requests=requests_per_item)
    return totals
