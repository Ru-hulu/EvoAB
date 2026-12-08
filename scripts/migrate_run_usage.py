"""Import archived run accounting into llm_calls.jsonl without modifying sealed records."""
import argparse
import fcntl
import gzip
import json
import sys
import zlib
from collections import defaultdict
from pathlib import Path

from evoab.records.artifacts.trajectory import read_run_records
from evoab.records.artifacts.usage import (
    LLM_CALLS_FILE, append_call_lines, decode_call_rows, empty_usage, normalize_usage, open_call_ledger, sum_usages,
)


def _damaged(directory, path, error, phase="agent", *, role_run=None):
    name = path.relative_to(directory).as_posix()
    print(f"{name}: skipped damaged accounting ({error})", file=sys.stderr)
    return {"phase": phase, "role": "unattributed", "role_run": role_run, "artifact": name,
            "usage": empty_usage(), "accounting_complete": False}


def _q0_usage(path):
    if path.suffix == ".json":
        entry = json.loads(path.read_text(encoding="utf-8"))
        return entry.get("usage"), entry.get("model")
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        text = stream.read()
    if text.lstrip().startswith("{"):
        data = json.loads(text)
        return data.get("usage") or (data.get("response") or {}).get("usage"), data.get("model")
    usage = None
    for line in text.splitlines():
        if line.startswith("data:") and '"usage"' in line:
            event = json.loads(line.removeprefix("data:"))
            usage = event.get("usage") or (event.get("response") or {}).get("usage") or usage
    if not any(line.startswith("data:") for line in text.splitlines()):
        raise ValueError("invalid model response")
    return usage, None


def _source(row):
    if row.get("role_run"):
        return "roles"
    return "agent" if row["phase"] == "compaction" else row["phase"]


def _imported(raw, *, requests=None, **fields):
    invalid = []
    usage = normalize_usage(raw, requests=requests, invalid=invalid)
    row = {"role": "unattributed", **fields, "usage": usage}
    if fields.get("model") is not None and not isinstance(fields["model"], str):
        row.pop("model")
        invalid.append("invalid model identity")
    if not isinstance(raw, dict) or not raw or invalid:
        row["accounting_complete"] = False
    return row


def archived_usage(directory):
    summary = read_run_records(directory).result or {}
    totals = dict(summary.get("usage_by_source") or {})
    if not totals and summary.get("usage", {}).get("requests"):
        totals["unattributed"] = summary["usage"]
    verification = (summary.get("verification") or {}).get("usage")
    if verification and verification.get("requests"):
        totals["verifier"] = verification
    for phase, raw in totals.items():
        if isinstance(raw, dict) and raw.get("requests"):
            yield _imported(raw, phase=phase, origin="sealed")

    paths = [directory / "direct/calls.jsonl", *sorted(directory.glob("roles/*/direct/calls.jsonl"))]
    for path in paths:
        if not path.is_file():
            continue
        role_run = path.parent.parent.name if path != paths[0] else None
        try:
            with path.open("rb") as calls:
                for line in calls:
                    try:
                        call = json.loads(line)
                        # Hybrid action blocks use the Agent model and carry no Direct attempts.
                        if isinstance(call, dict) and "attempts" not in call:
                            continue
                        if not isinstance(call, dict) or type(call.get("index")) is not int or not isinstance(call.get("attempts"), list):
                            raise ValueError("invalid Direct inference")
                        for attempt in call["attempts"]:
                            if not isinstance(attempt, dict) or type(attempt.get("attempt")) is not int:
                                yield _damaged(directory, path, "invalid Direct attempt", "direct", role_run=role_run)
                                continue
                            if "usage" in attempt:
                                yield _imported(attempt["usage"], requests=1, phase="direct", role="unattributed" if role_run else "main",
                                                role_run=role_run, inference=call["index"], attempt=attempt["attempt"])
                    except (ValueError, TypeError) as error:
                        yield _damaged(directory, path, error, "direct", role_run=role_run)
        except OSError as error:
            yield _damaged(directory, path, error, "direct", role_run=role_run)

    if any(totals.get(key, {}).get("requests") for key in ("agent", "unattributed")):
        return
    paths = sorted(directory.glob("q0/sessions/*/api/*/attempt_*/meta.json"))
    if not paths:
        paths = sorted(directory.glob("*_responses/exchange_*/response.body.gz"))
    for path in paths:
        try:
            raw, model = _q0_usage(path)
            yield _imported(raw, requests=1, phase="agent", model=model)
        except (OSError, EOFError, ValueError, TypeError, AttributeError, zlib.error) as error:
            yield _damaged(directory, path, error)


def _balance(phase, sources, covered):
    """Fill only a compatible difference. A partial, contradictory archive stays visible."""
    known = sum_usages(row["usage"] for row in covered)
    original = sum_usages(row["usage"] for row in sources)
    incomplete = any(row.get("accounting_complete") is False for row in sources)
    row = {"phase": phase, "role": "unattributed", "origin": "archived"}
    if incomplete:
        row["accounting_complete"] = False
    delta = {key: value - known[key] for key, value in original.items()}
    if all(value <= 0 for value in delta.values()):
        if incomplete and not any(item.get("accounting_complete") is False for item in covered):
            return [{**row, "usage": empty_usage()}]
        return []
    if delta["requests"] > 0 and all(value >= 0 for value in delta.values()) and normalize_usage(delta) == delta:
        return [{**row, "usage": delta}]
    if any(item.get("accounting_complete") is False for item in covered):
        return []
    return [{**row, "usage": empty_usage(), "accounting_complete": False}]


def _attempt_key(row):
    return row.get("role_run"), row.get("inference"), row.get("attempt")


def _restore_attempts(phase, attempts, covered, *, aggregate_exists=False):
    """Match archived attempts against only their own source and invocation."""
    keys = {_attempt_key(row) for row in covered if "inference" in row}
    unkeyed = any(row["usage"].get("requests") and "inference" not in row for row in covered)
    new = []
    for row in attempts:
        if "inference" in row:
            key = _attempt_key(row)
            if key in keys:
                continue
            keys.add(key)
            if unkeyed or aggregate_exists:
                new.append({**row, "origin": "archived", "attempt_usage": row["usage"], "usage": empty_usage()})
                continue
        elif unkeyed or aggregate_exists:
            continue
        new.append({**row, "origin": "archived"})
    if not aggregate_exists:
        missing = _balance(phase, attempts, covered + new)
        for row in missing:
            row["role_run"] = attempts[0].get("role_run")
        new.extend(missing)
    return new


def migrate(directory: Path) -> int:
    by_phase = defaultdict(list)
    for row in archived_usage(directory):
        by_phase[_source(row)].append(row)
    if not by_phase:
        return 0
    with open_call_ledger(directory / LLM_CALLS_FILE, "a+b", buffering=0) as ledger:
        fcntl.flock(ledger, fcntl.LOCK_EX)
        ledger.seek(0)
        existing, _ = decode_call_rows(ledger)
        rows = []
        damaged = {r.get("artifact") for r in existing}
        # A legacy whole-run total includes more specific sources imported first.
        for phase in sorted(by_phase, key=lambda key: key == "unattributed"):
            covered = [r for r in (*existing, *rows) if _source(r) == phase or (phase == "unattributed" and _source(r) != "verifier")]
            available = []
            for row in by_phase[phase]:
                if "artifact" not in row:
                    available.append(row)
                elif row["artifact"] not in damaged:
                    rows.append({**row, "origin": "archived"})
                    damaged.add(row["artifact"])
            sealed = [r for r in available if r.get("origin") == "sealed"]
            attempts = [r for r in available if r.get("origin") != "sealed"]
            whole_run = phase != "unattributed" and any(
                _source(r) == "unattributed" and r.get("origin") == "archived" and r["usage"].get("requests")
                for r in existing)
            role_total = phase == "roles" and any(
                r["phase"] == "roles" and not r.get("role_run") and r.get("origin") == "archived"
                and r["usage"].get("requests") for r in covered)
            groups = defaultdict(list)
            for row in attempts:
                groups[row["phase"], row.get("role_run")].append(row)
            restored = []
            for (attempt_phase, role_run), group in groups.items():
                peers = [r for r in covered if r.get("role_run") == role_run and (
                    r["phase"] == attempt_phase or (attempt_phase == "agent" and r["phase"] == "compaction"))]
                restored.extend(_restore_attempts(attempt_phase, group, peers, aggregate_exists=whole_run or role_total))
            rows.extend(restored)
            aggregate = sealed or (attempts if role_total else [])
            if aggregate and not whole_run:
                rows.extend(_balance(phase, aggregate, covered + restored))
        append_call_lines(ledger, b"".join((json.dumps(row) + "\n").encode() for row in rows))
        return len(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    for run_dir in parser.parse_args().runs:
        print(f"{run_dir}: imported {migrate(run_dir)} accounting records")
