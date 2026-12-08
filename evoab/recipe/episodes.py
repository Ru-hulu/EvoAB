"""Run the episodes of a method that repeats (``loop.episodes.repeat > 1``).

Each episode is an ordinary ``evoab run`` child process with its own environment
reset and run directory; the shared experience directory carries programs forward. The sequence stops early on success when the recipe asks and
persists aggregated token usage and timing in ``sequence_summary.json``.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4
from typing import Any

from evoab.records.artifacts.run import write_json_atomic
from evoab.records.artifacts.trajectory import read_run_records
from evoab.records.artifacts.usage import (
    LLM_CALLS_FILE,
    add_tool_timing,
    add_usage,
    collect_run_accounting,
    collect_run_timing,
    empty_usage,
    normalize_usage,
    tool_timing_summary,
)

SEQUENCE_SUMMARY = "sequence_summary.json"
_TIMING_SUM_KEYS = ("startup_s", "agent_s", "finalize_s", "total_s", "llm_s", "tools_s", "queue_wait_s")


def _summarize_episode_dir(run_dir: Path, *, index: int, exit_code: int) -> dict[str, Any]:
    result = read_run_records(run_dir).result or {}
    accounting = collect_run_accounting(run_dir)
    timing = result.get("timing") if isinstance(result.get("timing"), dict) else collect_run_timing(run_dir)
    return {
        "episode_index": index,
        "run_id": run_dir.name,
        "run_dir": str(run_dir),
        "exit_code": exit_code,
        "task_success": result.get("task_success"),
        "steps": result.get("steps"),
        "elapsed_s": result.get("elapsed_s"),
        "usage": accounting["usage"],
        "usage_recorded": accounting["usage_recorded"],
        "usage_complete": (accounting["usage_recorded"] and accounting["usage_complete"]
                           and LLM_CALLS_FILE not in (result.get("storage_errors") or {})),
        "timing": timing,
    }


def build_sequence_summary(
    *,
    recipe_id: str | None,
    repeat_budget: int,
    stop_on_success: bool,
    started_at: float,
    finished_at: float,
    episode_records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Aggregate token usage, timing, and outcomes across repeated episodes."""
    total_usage = empty_usage()
    timing_totals = {key: 0.0 for key in _TIMING_SUM_KEYS}
    llm_groups = {key: {} for key in ("llm_by_role", "llm_by_phase", "llm_by_model")}
    tools_by_name: dict[str, dict[str, Any]] = {}
    for ep in episode_records:
        ep_usage = normalize_usage(ep.get("usage"))
        add_usage(total_usage, ep_usage, requests=ep_usage["requests"])
        ep_timing = ep.get("timing") if isinstance(ep.get("timing"), dict) else {}
        for key in _TIMING_SUM_KEYS:
            timing_totals[key] += float(ep_timing.get(key) or 0.0)
        for key, totals in llm_groups.items():
            for label, duration in (ep_timing.get(key) or {}).items():
                totals[label] = totals.get(label, 0.0) + duration
        for key in ("other_s", "env_rpc_s", "perception_s"):
            if key in ep_timing:
                timing_totals[key] = timing_totals.get(key, 0.0) + ep_timing[key]
        for tname, tinfo in (ep_timing.get("tools_by_name") or {}).items():
            if not isinstance(tinfo, dict):
                continue
            add_tool_timing(tools_by_name, tname, int(tinfo.get("calls") or 0),
                            tinfo.get("duration_s"), tinfo.get("queue_wait_s"))
    successes = sum(1 for ep in episode_records if ep.get("task_success") is True)
    return {
        "recipe": recipe_id,
        "repeat_budget": repeat_budget,
        "stop_on_success": stop_on_success,
        "episodes_run": len(episode_records),
        "success_count": successes,
        "task_success": successes > 0,
        "started_at": started_at,
        "finished_at": finished_at,
        "sequence_elapsed_s": round(max(0.0, finished_at - started_at), 3),
        "usage": total_usage,
        "usage_recorded": any(ep.get("usage_recorded") for ep in episode_records),
        "usage_complete": all(ep.get("usage_recorded") and ep.get("usage_complete") for ep in episode_records),
        "timing": {
            **{key: round(val, 3) for key, val in timing_totals.items()},
            **{key: {label: round(duration, 3) for label, duration in totals.items()}
               for key, totals in llm_groups.items() if totals},
            **tool_timing_summary(tools_by_name),
        },
        "episodes": episode_records,
    }


def _persist_sequence_summary(summary: dict[str, Any], *, output_dir: Path, experience_dir: str | None) -> None:
    targets = [output_dir / SEQUENCE_SUMMARY]
    if experience_dir:
        exp_path = Path(experience_dir).resolve() / SEQUENCE_SUMMARY
        if exp_path != targets[0].resolve():
            targets.append(exp_path)
    for target in targets:
        try:
            write_json_atomic(target, summary, trailing_newline=True)
        except OSError:
            continue


def run_sequence(argv: list[str], args) -> int:
    episodes = args.recipe.loop.episodes
    output_dir = Path(getattr(args, "output_dir", None) or "outputs").resolve()
    summary_dir = output_dir / ".sequences" / uuid4().hex
    started_at = time.time()
    episode_records: list[dict[str, Any]] = []
    code = 1
    try:
        for index in range(episodes.repeat):
            ep_started = time.time()
            command = [sys.executable, "-m", "evoab", *argv, "--set", "loop.episodes.repeat=1"]
            if args.experience_dir:
                command += ["--experience-dir", args.experience_dir]
            print(f"[evoab] episode {index + 1}/{episodes.repeat} of {args.recipe_id}", file=sys.stderr, flush=True)
            ep_dir = None
            read_error = None
            summary = None
            with TemporaryDirectory() as directory:
                receipt = Path(directory) / "episode"
                try:
                    code = subprocess.call(command, env={**os.environ, "_EVOAB_SEQUENCE_RECEIPT": str(receipt)})
                except KeyboardInterrupt:
                    code = 130
                try:
                    if receipt.is_file():
                        ep_dir = Path(receipt.read_text(encoding="utf-8"))
                        summary = _summarize_episode_dir(ep_dir, index=index + 1, exit_code=code)
                except OSError as error:
                    read_error = str(error)
                    print(f"[evoab] Could not read episode {index + 1} accounting: {error}", file=sys.stderr)
            episode_records.append(summary or {
                "episode_index": index + 1, "run_id": ep_dir.name if ep_dir else None,
                "run_dir": str(ep_dir) if ep_dir else None, "exit_code": code,
                "task_success": True if code == 0 and not read_error else None, "steps": None,
                "elapsed_s": round(max(0.0, time.time() - ep_started), 3),
                "usage": empty_usage(), "usage_recorded": False, "usage_complete": False,
                "timing": {}, **({"read_error": read_error} if read_error else {}),
            })
            if code == 0 and episodes.stop_on_success:
                break
            if code not in (0, 1, 75):
                # A crash or interruption is not a learning outcome; stop the sequence.
                break
    finally:
        if episode_records:
            summary = build_sequence_summary(
                recipe_id=getattr(args, "recipe_id", None),
                repeat_budget=episodes.repeat,
                stop_on_success=bool(episodes.stop_on_success),
                started_at=started_at,
                finished_at=time.time(),
                episode_records=episode_records,
            )
            try:
                write_json_atomic(summary_dir / SEQUENCE_SUMMARY, summary, trailing_newline=True)
            except OSError as error:
                print(f"[evoab] Could not write sequence summary in {summary_dir}: {error}", file=sys.stderr)
            _persist_sequence_summary(
                summary,
                output_dir=output_dir,
                experience_dir=getattr(args, "experience_dir", None),
            )
    return code
