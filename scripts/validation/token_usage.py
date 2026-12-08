#!/usr/bin/env python3
"""Offline checks for fine-grained token usage and per-step timing accounting."""

from __future__ import annotations

import asyncio
import io
import json
import os
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evoab.agent.act.action.runner import DirectConfig, DirectPolicy
from evoab.agent.act.code.runner import ProgramTools
from evoab.agent.contracts import AgentResult
from evoab.apps.workbench import Workbench
from evoab.apps.workbench.cli import main as workbench_main
from evoab.apps.workbench.runs import collect_usage, summarize_run, usage_totals
from evoab.apps.workbench.trace import _usage as trace_usage, build_trace
from evoab.envs.observation.toolpackage.config import (
    AutoPromptConfig,
    ObservationPipelineConfig,
    TargetsConfig,
)
from evoab.envs.observation.toolpackage.pipeline import ObservationPipeline
from evoab.envs.observation.toolpackage.prompts import resolve_targets, resolve_targets_with_metadata
from evoab.recipe.episodes import SEQUENCE_SUMMARY, run_sequence
from evoab.records.artifacts.records import RunRecord, RunResult
from evoab.records.artifacts.run import build_run_result
from evoab.records.artifacts.trajectory import TRAJECTORY, encode_event
from evoab.records.artifacts.usage import (
    LLM_CALLS_FILE,
    USAGE_KEYS,
    add_usage,
    collect_run_accounting,
    collect_run_timing,
    collect_run_usage,
    empty_usage,
    llm_call_scope,
    normalize_usage,
    record_run_llm_call,
    sum_usages,
)
from evoab.records.events.core import EventBus, ToolExecution
from evoab.runtime.serial import SerialToolExecutor
from evoab.servers.verifier.model import evaluate as evaluate_verifier
from evoab.tools.toolkit import ToolDef, ToolOutput, Toolkit


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _record(run_dir, role, phase, usage, *, role_run=None, start=100, duration=0.1):
    with llm_call_scope(run_dir, role=role, phase=phase, role_run=role_run):
        record_run_llm_call({"usage": usage, "started_at_ms": int(start * 1000), "duration_ms": int(duration * 1000)})


def _write_sealed_run(
    run_dir: Path,
    *,
    usage: dict | None = None,
    timing: dict | None = None,
    model: str = "test-model",
    task_success: bool = True,
) -> None:
    summary: dict = {
        "config": {"integration": "calvin", "agent_backend": "native", "model": model, "task": "open_drawer"},
        "elapsed_s": 12.3,
        "agent_finished": True,
        "stop_reason": None,
        "turns_used": 2,
    }
    if usage is not None:
        _record(run_dir, "main", "agent", usage)
    if timing is not None:
        summary["timing"] = timing
    with (run_dir / TRAJECTORY).open("w", encoding="utf-8") as handle:
        handle.write(encode_event({"type": "run_summary", "event_seq": 1, "timestamp": 100.0, "summary": summary}))
        handle.write(encode_event({
            "type": "SessionClosed", "event_seq": 2, "timestamp": 101.0,
            "task_success": task_success, "accepted": True, "failure_category": None,
        }))


class UsageHelpersTests(unittest.TestCase):
    def test_normalize_and_sum_across_provider_shapes_and_unattributed_totals(self):
        openai_raw = {
            "prompt_tokens": 1200,
            "completion_tokens": 300,
            "prompt_tokens_details": {"cached_tokens": 400, "cache_write_tokens": 100},
            "completion_tokens_details": {"reasoning_tokens": 120},
            "total_tokens": 1500,
        }
        # A provider total can include tool or other usage with no reported breakdown.
        nanobot_unattributed = SimpleNamespace(
            input_tokens=500,
            output_tokens=100,
            cache_read_tokens=200,
            cache_write_tokens=50,
            estimated_tokens=0,
            total_tokens=690,
        )
        estimated_obj = SimpleNamespace(
            input_tokens=80,
            output_tokens=20,
            cache_read_tokens=None,
            cache_write_tokens=None,
            estimated_tokens=100,
            total_tokens=100,
        )
        n1 = normalize_usage(openai_raw)
        n2 = normalize_usage(nanobot_unattributed)
        n3 = normalize_usage(estimated_obj)
        self.assertEqual(n1, {
            "requests": 1,
            "input_tokens": 1200,
            "cached_input_tokens": 400,
            "cache_write_tokens": 100,
            "uncached_input_tokens": 700,
            "output_tokens": 300,
            "reasoning_tokens": 120,
            "estimated_tokens": 0,
            "total_tokens": 1500,
        })
        self.assertEqual(n2, {
            "requests": 1,
            "input_tokens": 500,
            "cached_input_tokens": 200,
            "cache_write_tokens": 50,
            "uncached_input_tokens": 250,
            "output_tokens": 100,
            "reasoning_tokens": 0,
            "estimated_tokens": 0,
            "total_tokens": 690,
        })
        self.assertEqual(n3["estimated_tokens"], 100)
        self.assertEqual(n3["uncached_input_tokens"], 80)

        total = sum_usages([openai_raw, nanobot_unattributed, estimated_obj])
        self.assertEqual(total, {
            "requests": 3,
            "input_tokens": 1780,
            "cached_input_tokens": 600,
            "cache_write_tokens": 150,
            "uncached_input_tokens": 1030,
            "output_tokens": 420,
            "reasoning_tokens": 120,
            "estimated_tokens": 100,
            "total_tokens": 2290,
        })
        # Strictly integer values (never bool) for runs.py _add() compatibility.
        for val in total.values():
            self.assertIs(type(val), int)

        zero = normalize_usage({"requests": 0, "input_tokens": 0, "output_tokens": 0})
        self.assertEqual(zero, empty_usage())
        self.assertEqual(normalize_usage({"input_tokens": True, "output_tokens": False}), empty_usage())

    def test_trace_usage_reads_fine_grained_fields(self):
        parsed = trace_usage({
            "usage": {
                "input_tokens": 100,
                "cached_input_tokens": 20,
                "cache_write_tokens": 10,
                "output_tokens": 50,
                "reasoning_tokens": 25,
                "total_tokens": 175,
            }
        })
        self.assertEqual(parsed, {
            "input": 100,
            "cached": 20,
            "cache_write": 10,
            "uncached": 70,
            "output": 50,
            "reasoning": 25,
            "estimated": 0,
            "total": 175,
        })


class PhysicalLLMCallLedgerTests(unittest.TestCase):
    def test_llm_call_scope_captures_retries_compaction_roles_reviewer_and_includes_verifier(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run_ledger"
            run_dir.mkdir()

            def _fake_call(
                *,
                inp: int,
                out: int,
                total: int | None = None,
                cache_read: int = 0,
                cache_write: int = 0,
                duration_ms: int = 400,
                started_at_ms: int = 1_700_000_000_000,
                finish_reason: str = "stop",
                error_status_code: int | None = None,
                error_kind: str | None = None,
            ):
                usage = SimpleNamespace(
                    input_tokens=inp,
                    output_tokens=out,
                    total_tokens=total or (inp + out),
                    cache_read_tokens=cache_read,
                    cache_write_tokens=cache_write,
                    estimated_tokens=0,
                    ttft_ms=80,
                    generation_ms=duration_ms - 80,
                )
                return SimpleNamespace(
                    started_at_ms=started_at_ms,
                    duration_ms=duration_ms,
                    provider="openai",
                    model="gpt-test",
                    stream=True,
                    finish_reason=finish_reason,
                    error_status_code=error_status_code,
                    error_kind=error_kind,
                    usage=usage,
                )

            async def _exercise():
                with llm_call_scope(run_dir, role="main", phase="agent", preset="p-main"):
                    # Attempt 1 failed; the second response includes an unclassified token difference.
                    record_run_llm_call(
                        _fake_call(inp=0, out=0, total=0, duration_ms=150, started_at_ms=1_000_000,
                                   finish_reason="error", error_status_code=429, error_kind="rate_limit")
                    )
                    record_run_llm_call(
                        _fake_call(inp=1000, out=100, total=1140, cache_read=300, cache_write=100,
                                   duration_ms=600, started_at_ms=1_000_200, finish_reason="tool_calls")
                    )
                    # Compaction nested inside main agent scope preserves role="main" and sets phase="compaction".
                    with llm_call_scope(run_dir, role="main", phase="compaction", preset="p-main"):
                        record_run_llm_call(
                            _fake_call(inp=2000, out=150, total=2150, cache_read=1500,
                                       duration_ms=500, started_at_ms=1_001_000)
                        )

            asyncio.run(_exercise())

            # Also write rounds.jsonl to verify llm_calls.jsonl takes precedence without double counting.
            _write_jsonl(run_dir / "agent" / "rounds.jsonl", [
                {"iteration": 1, "started_at": 1000.0, "finished_at": 1000.9,
                 "usage": {"input_tokens": 1000, "output_tokens": 100, "total_tokens": 1140}},
            ])

            # A delegated role shares the episode call log.
            role_dir = run_dir / "roles" / "001_controller"
            with llm_call_scope(run_dir, role_run=role_dir.name, role="controller", phase="direct", preset="p-ctrl"):
                record_run_llm_call(
                    _fake_call(inp=400, out=50, total=450, cache_read=100,
                               duration_ms=300, started_at_ms=1_002_000)
                )

            # Reviewer call on root run_dir.
            with llm_call_scope(run_dir, role="reviewer", phase="reviewer", preset="p-rev"):
                record_run_llm_call(
                    _fake_call(inp=600, out=40, total=655, cache_read=200,
                               duration_ms=250, started_at_ms=1_003_000)
                )

            # Post-seal verifier costs appear in the same log and have their own phase.
            with llm_call_scope(run_dir, role="verifier", phase="verifier", preset="p-ver"):
                record_run_llm_call(
                    _fake_call(inp=900, out=80, total=980, duration_ms=400, started_at_ms=1_005_000)
                )

            acc = collect_run_accounting(run_dir)
            self.assertEqual(acc["usage"]["requests"], 6)
            self.assertEqual(acc["usage"]["input_tokens"], 1000 + 2000 + 400 + 600 + 900)
            self.assertEqual(acc["usage"]["cached_input_tokens"], 300 + 1500 + 100 + 200)
            self.assertEqual(acc["usage"]["cache_write_tokens"], 100)
            self.assertEqual(acc["usage"]["uncached_input_tokens"], (1000 - 400) + (2000 - 1500) + (400 - 100) + (600 - 200) + 900)
            self.assertEqual(acc["usage"]["reasoning_tokens"], 0)
            self.assertEqual(acc["usage"]["total_tokens"], 1140 + 2150 + 450 + 655 + 980)

            self.assertEqual(set(acc["usage_by_phase"]), {"agent", "compaction", "direct", "reviewer", "verifier"})
            self.assertEqual(acc["usage_by_phase"]["agent"]["requests"], 2)
            self.assertEqual(acc["usage_by_phase"]["compaction"]["total_tokens"], 2150)
            self.assertEqual(acc["usage_by_role"]["main"]["total_tokens"], 1140 + 2150)
            self.assertEqual(acc["usage_by_role"]["controller"]["total_tokens"], 450)
            self.assertEqual(acc["usage_by_role"]["reviewer"]["total_tokens"], 655)
            self.assertIn("p-main", acc["usage_by_role_preset"]["main"])


class PerStepTimingAndHookTests(unittest.TestCase):
    def test_program_tools_records_duration_and_timing_avoids_nested_double_count(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            images = root / "images"
            images.mkdir()
            tools = ProgramTools(SerialToolExecutor(Toolkit()), cwd=root, env={}, image_dir=images)
            out = tools.call("run_program", {"code": "import time; time.sleep(0.02); print('done')"}).output
            assert out is not None
            self.assertTrue(out.success)
            self.assertNotIn("duration_s", json.loads(out.model_json()))

            # Simulate code-mode run_dir where run_program [10.0, 12.0] wraps nested move [10.4, 11.2].
            run_dir = root / "code_run"
            run_dir.mkdir()
            _record(run_dir, "main", "agent", {}, start=9.6, duration=0.4)
            with (run_dir / TRAJECTORY).open("w", encoding="utf-8") as h:
                h.write(encode_event({"type": "SessionOpened", "event_seq": 1, "timestamp": 9.5}))
                h.write(encode_event({"type": "ToolExecution", "event_seq": 2, "timestamp": 10.35,
                                      "execution_id": "e1", "tool_name": "move", "phase": "queued"}))
                h.write(encode_event({"type": "ToolExecution", "event_seq": 3, "timestamp": 10.40,
                                      "execution_id": "e1", "tool_name": "move", "phase": "started"}))
                h.write(encode_event({"type": "ToolExecution", "event_seq": 4, "timestamp": 11.20,
                                      "execution_id": "e1", "tool_name": "move", "phase": "finished", "success": True}))
                h.write(encode_event({"type": "SessionClosed", "event_seq": 5, "timestamp": 12.5,
                                      "task_success": True, "accepted": True}))
            _write_jsonl(run_dir / "agent" / "rounds.jsonl", [{
                "iteration": 1,
                "started_at": 9.6,
                "finished_at": 12.0,
                "timing": {"round_s": 2.4, "llm_s": 0.4, "tool_s": 2.0, "queue_wait_s": 0.05},
                "tool_calls": [{
                    "id": "c1", "name": "run_program", "arguments": {"code": "robot.move()"},
                    "started_at": 10.0, "finished_at": 12.0, "duration_s": 2.0,
                }],
                "usage": {"input_tokens": 300, "output_tokens": 50, "total_tokens": 350},
            }])

            timing = collect_run_timing(
                run_dir, started_at=9.0, agent_started_at=9.5, finalize_started_at=12.1, finished_at=12.5,
            )
            self.assertAlmostEqual(timing["startup_s"], 0.5, places=2)
            self.assertAlmostEqual(timing["agent_s"], 2.6, places=2)
            self.assertAlmostEqual(timing["finalize_s"], 0.4, places=2)
            self.assertAlmostEqual(timing["llm_s"], 0.4, places=2)
            # Merged [10.0, 12.0] and [10.4, 11.2] -> 2.0s (NOT 2.8s!).
            self.assertAlmostEqual(timing["tools_s"], 2.0, places=2)
            self.assertAlmostEqual(timing["queue_wait_s"], 0.05, places=2)
            self.assertAlmostEqual(timing["tools_by_name"]["run_program"]["duration_s"], 2.0, places=2)
            self.assertAlmostEqual(timing["tools_by_name"]["move"]["duration_s"], 0.8, places=2)

            # Trace attaches nested move under run_program as a script call.
            tr = build_trace(run_dir)
            self.assertEqual(len(tr["rounds"]), 1)
            self.assertEqual(tr["rounds"][0]["timing"]["llm_s"], 0.4)
            self.assertEqual(len(tr["calls"]), 1)
            self.assertEqual(tr["calls"][0]["executor"], "script")
            self.assertEqual(len(tr["calls"][0]["nested"]), 1)
            self.assertEqual(tr["calls"][0]["nested"][0]["name"], "move")

    def test_recording_hook_measures_llm_tool_and_queue_wait(self):
        import types
        try:
            from evoab.agent.calls import ImageInbox, RecordingHook, RobotTool
        except ImportError:
            hook_mod = types.ModuleType("nanobot.agent.hook")
            hook_mod.AgentHook = type("AgentHook", (), {"__init__": lambda self, reraise=False: None})
            base_mod = types.ModuleType("nanobot.agent.tools.base")
            base_mod.Tool = type("Tool", (), {})
            base_mod.ToolResult = type("ToolResult", (), {"error": staticmethod(lambda text: text)})
            help_mod = types.ModuleType("nanobot.utils.helpers")
            help_mod.build_image_content_blocks = lambda data, mime, name, label: [{"type": "image", "name": name}]
            with patch.dict(sys.modules, {
                "nanobot": types.ModuleType("nanobot"),
                "nanobot.agent": types.ModuleType("nanobot.agent"),
                "nanobot.agent.hook": hook_mod,
                "nanobot.agent.tools": types.ModuleType("nanobot.agent.tools"),
                "nanobot.agent.tools.base": base_mod,
                "nanobot.utils": types.ModuleType("nanobot.utils"),
                "nanobot.utils.helpers": help_mod,
            }):
                sys.modules.pop("evoab.agent.calls", None)
                from evoab.agent.calls import ImageInbox, RecordingHook, RobotTool
                sys.modules.pop("evoab.agent.calls", None)
        with tempfile.TemporaryDirectory() as tmp:
            hook = RecordingHook(Path(tmp), role="main")
            bus = EventBus()
            bus.subscribe(hook.observe_event)

            tk = Toolkit()
            tk.register_tools([ToolDef(
                name="slow_move",
                spec={"name": "slow_move", "description": "test tool", "input_schema": {"type": "object", "properties": {}}},
                handler=lambda: (time.sleep(0.02), ToolOutput(success=True, extra={"ok": True}))[1],
            )])
            executor = SerialToolExecutor(tk)
            executor.bind_event_bus(bus)
            tool = RobotTool(executor.get_tool_schemas()[0], executor, ImageInbox(), hook=hook)

            async def _sim_round():
                ctx = SimpleNamespace(
                    iteration=1,
                    messages=[{"role": "user", "content": "go"}],
                    response=SimpleNamespace(content="moving", reasoning_content=None, finish_reason="tool_calls"),
                    usage=SimpleNamespace(
                        input_tokens=200, output_tokens=30, total_tokens=245,
                        cache_read_tokens=50, cache_write_tokens=20, estimated_tokens=0,
                    ),
                    tool_calls=[SimpleNamespace(id="rejected", name="slow_move", arguments={"invalid": True}),
                                SimpleNamespace(id="tc1", name="slow_move", arguments={})],
                    tool_events=[{"name": "slow_move", "status": "ok"}],
                    stop_reason=None,
                    error=None,
                )
                await hook.before_iteration(ctx)
                await hook.before_model_request()
                await asyncio.sleep(0.015)
                await hook.before_execute_tools(ctx)
                # Inject synthetic 10ms queue wait before started.
                bus.emit(ToolExecution(timestamp_unix_s=100.00, execution_id="q1", tool_name="slow_move", phase="queued", role="main"))
                bus.emit(ToolExecution(timestamp_unix_s=100.01, execution_id="q1", tool_name="slow_move", phase="started", role="main"))
                await hook.before_execute_tool(ctx, ctx.tool_calls[1], tool, {})
                await tool.execute()
                await hook.after_iteration(ctx)

            asyncio.run(_sim_round())
            rows = [json.loads(line) for line in hook.path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(rows), 1)
            row = rows[0]
            self.assertGreaterEqual(row["timing"]["llm_s"], 0.01)
            self.assertGreaterEqual(row["timing"]["tool_s"], 0.015)
            self.assertGreaterEqual(row["timing"]["queue_wait_s"], 0.009)
            self.assertNotIn("usage", row)
            self.assertNotIn("duration_s", row["tool_calls"][0])
            self.assertGreaterEqual(row["tool_calls"][1]["duration_s"], 0.015)


class PerRunAggregationTests(unittest.TestCase):
    def test_native_agent_mixed_mode_no_double_count_and_invalidates_stale_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "calvin_native_1000_abcd1234"
            run_dir.mkdir()
            _write_jsonl(run_dir / "agent" / "rounds.jsonl", [
                {"iteration": 1, "usage": {"input_tokens": 1000, "cached_input_tokens": 300, "cache_write_tokens": 50,
                                           "output_tokens": 120, "reasoning_tokens": 30, "total_tokens": 1120}},
                {"iteration": 2, "usage": {"input_tokens": 1500, "cached_input_tokens": 800,
                                           "output_tokens": 80, "reasoning_tokens": 10, "total_tokens": 1580}},
            ])
            _write_jsonl(run_dir / "direct" / "calls.jsonl", [
                {"index": 1, "start_step": 0, "tool": "emit_eef_actions", "targets": [[0, 0, 0, 1, 0, 0, 0, 0]], "executed": [{"row": 0, "step": 1}]},
            ])
            for row in (run_dir / "agent/rounds.jsonl").read_text().splitlines():
                _record(run_dir, "main", "agent", json.loads(row)["usage"])
            # Historic cache and round usage must never override the current log.
            _write_sealed_run(run_dir, usage=None)
            (run_dir / "studio_usage.json").write_text(json.dumps({
                "schema_version": 2, "requests": 1, "input_tokens": 100, "total_tokens": 110,
            }), encoding="utf-8")

            totals, by_source = collect_run_usage(run_dir)
            self.assertEqual(list(by_source), ["agent"])
            expected = {
                "requests": 2,
                "input_tokens": 2500,
                "cached_input_tokens": 1100,
                "cache_write_tokens": 50,
                "uncached_input_tokens": 1350,
                "output_tokens": 200,
                "reasoning_tokens": 40,
                "estimated_tokens": 0,
                "total_tokens": 2700,
            }
            self.assertEqual(totals, expected)
            self.assertEqual(collect_usage(run_dir), expected)

            summary = summarize_run(run_dir)
            assert summary is not None
            self.assertEqual(summary["usage"], expected)
            agg = usage_totals([summary])
            self.assertEqual(agg["overall"]["total_tokens"], 2700)
            self.assertEqual(agg["overall"]["cache_write_tokens"], 50)
            self.assertEqual(agg["overall"]["requests"], 2)

    def test_all_sources_and_workbench_cli_show_and_trace(self):
        with tempfile.TemporaryDirectory() as tmp:
            runs_root = Path(tmp)
            run_dir = runs_root / "calvin_native_1000_feedbeef"
            run_dir.mkdir()
            _write_jsonl(run_dir / "agent" / "rounds.jsonl", [
                {
                    "iteration": 1,
                    "started_at": 100.0,
                    "finished_at": 102.0,
                    "timing": {"round_s": 2.0, "llm_s": 0.6, "tool_s": 1.4, "queue_wait_s": 0.05},
                    "input": [{"role": "user", "content": "open drawer"}],
                    "content": "Calling move",
                    "tool_calls": [{"id": "c1", "name": "move", "arguments": {}, "started_at": 100.6, "finished_at": 102.0, "duration_s": 1.4}],
                    "usage": {"input_tokens": 400, "cached_input_tokens": 50, "cache_write_tokens": 25, "output_tokens": 60, "total_tokens": 470},
                },
            ])
            _record(run_dir, "main", "agent", {"input_tokens": 400, "cached_input_tokens": 50,
                    "cache_write_tokens": 25, "output_tokens": 60, "total_tokens": 470}, duration=0.6)
            _record(run_dir, "worker", "agent", {"input_tokens": 200, "output_tokens": 40}, role_run="001_worker")
            _record(run_dir, "ctrl", "direct", {"input_tokens": 150, "output_tokens": 30}, role_run="002_ctrl")
            _record(run_dir, "ctrl", "direct", {"input_tokens": 160, "output_tokens": 35}, role_run="002_ctrl")
            _record(run_dir, "mock", "agent", {"input_tokens": 100, "output_tokens": 20,
                    "reasoning_tokens": 5}, role_run="003_mock")
            _record(run_dir, "reviewer", "reviewer", {"input_tokens": 300, "output_tokens": 50, "reasoning_tokens": 10})
            _record(run_dir, "obs_prompt", "obs_prompt", {"input_tokens": 250, "output_tokens": 45})

            acc = collect_run_accounting(run_dir)
            timing = collect_run_timing(run_dir, started_at=99.5, agent_started_at=100.0, finalize_started_at=103.0, finished_at=103.2)
            self.assertEqual(set(acc["usage_by_source"]), {"agent", "roles", "reviewer", "obs_prompt"})
            self.assertEqual(acc["usage"]["requests"], 7)
            self.assertEqual(acc["usage"]["cache_write_tokens"], 25)
            self.assertEqual(acc["usage"]["reasoning_tokens"], 5 + 10)  # Only the mock and reviewer explicitly report reasoning.
            self.assertEqual(acc["usage"]["total_tokens"], 470 + 240 + 180 + 195 + 120 + 350 + 295)

            _write_sealed_run(run_dir, timing=timing)
            bench = Workbench(runs_root)
            found = bench.find_run("feedbeef")
            self.assertEqual(found["timing"]["llm_s"], timing["llm_s"])

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc1 = workbench_main(["runs", "show", "--runs-root", str(runs_root), "feedbeef"])
                rc2 = workbench_main(["runs", "trace", "--runs-root", str(runs_root), "feedbeef"])
            self.assertEqual((rc1, rc2), (0, 0))
            out_text = buf.getvalue()
            self.assertIn("cache_write", out_text)
            self.assertIn("usage_by_phase", out_text)
            self.assertIn("timing", out_text)
            self.assertIn("(llm 0.6s, tool 1.4s)", out_text)

    def test_build_run_result_and_run_result_properties(self):
        args = SimpleNamespace(
            integration="calvin", agent_backend="native", model="preset-a", task="open_drawer",
            instruction="open drawer", max_turns=10, episode_timeout_s=60, reasoning_effort="low",
            telemetry="off",
        )
        outcome = SimpleNamespace(success=True, accepted=True, retryable=False, failure_category=None, metadata={})
        agent_res = AgentResult(success=True, message="done", turns_used=1, usage={"requests": 1, "input_tokens": 10, "output_tokens": 5, "total_tokens": 15})
        usage = normalize_usage(agent_res.usage)
        timing = {"startup_s": 0.1, "agent_s": 0.8, "finalize_s": 0.1, "total_s": 1.0, "llm_s": 0.5, "tools_s": 0.3, "queue_wait_s": 0.0, "tools_by_name": {}}
        rec = build_run_result(
            args, agent_result=agent_res, error_msg=None, elapsed_s=1.0, outcome=outcome,
            timing=timing,
        )
        self.assertNotIn("usage", rec)
        with tempfile.TemporaryDirectory() as tmp:
            _record(Path(tmp), "main", "agent", usage)
            rr = RunResult(Path(tmp), rec, 0)
            self.assertEqual(rr.usage["total_tokens"], 15)
        self.assertEqual(rr.timing["llm_s"], 0.5)


class DirectPolicyObsVerifierAndSequenceTests(unittest.TestCase):
    def test_direct_policy_tracks_fine_grained_tokens(self):
        with tempfile.TemporaryDirectory() as tmp:
            from PIL import Image
            from evoab.envs.protocol.contracts import (
                ArmControlCapabilities, ArmDescription, CameraDescription, EnvironmentDescription,
            )
            desc = EnvironmentDescription(
                arms=[ArmDescription(
                    name="arm", control_frame="grasp", grasp_site_description="grasp",
                    rotation_radius_m=0.1, joint_names=["j1", "j2"],
                    control=ArmControlCapabilities(commands=["joints"], gripper="continuous"),
                )],
                cameras=[CameraDescription(name="front", has_depth=False, has_calibration=False)],
                control_frequency_hz=10.0, max_episode_steps=2,
            )
            img = Path(tmp) / "f.png"
            Image.new("RGB", (8, 8)).save(img)

            class _Env:
                def capture(self, req):
                    del req
                    return {
                        "state_version": 0, "captured_at": 1.0,
                        "cameras": {"front": {}},
                        "state": {"native_steps": 0, "ended": False, "arms": {
                            "arm": {"control_pose": {"position": [0, 0, 0], "quaternion": [1, 0, 0, 0]},
                                    "joints": [0.0, 0.0], "gripper": 1.0, "gripper_command": 1.0}
                        }},
                    }

                def step(self, req):
                    del req
                    ep.state.state_version += 1
                    ep.state.native_steps += 1
                    ep.state.ended = True
                    return SimpleNamespace(execution_status="completed", feedback={}, snapshot=None, state=ep.state)

            ep = SimpleNamespace(
                description=SimpleNamespace(environment=desc),
                env=_Env(),
                state=SimpleNamespace(state_version=0, native_steps=0, ended=False),
                latest_snapshot=None,
                image_paths=lambda snap: {"front": str(img)},
                accept_primitive=lambda reply: None,
            )

            class _Model:
                def describe(self):
                    return {"preset": "p", "model": "m"}

                def complete(self, messages, tools=None, tool_choice=None):
                    del messages, tools, tool_choice
                    reply = SimpleNamespace(
                        content="", reasoning="", finish_reason="tool_calls", error=None,
                        started_at=1.0, latency_s=0.12,
                        tool_calls=[{"name": "emit_joint_actions", "arguments": {"actions": [[0.01, 0.01, 0.0]], "note": "ok"}}],
                        usage={"input_tokens": 500, "cached_input_tokens": 200, "cache_write_tokens": 40,
                               "output_tokens": 60, "reasoning_tokens": 25, "total_tokens": 560},
                    )
                    record_run_llm_call({"usage": reply.usage, "started_at_ms": 1000, "duration_ms": 120})
                    return reply

            policy = DirectPolicy(
                ep, _Model(), integration="calvin", instruction="test", output_dir=Path(tmp),
                config=DirectConfig(representation="joint_abs", min_horizon=1, max_horizon=2, history_length=1, history_stride=1, max_calls=1),
            )
            with llm_call_scope(Path(tmp), role="main", phase="direct"):
                outcome = policy.run()
            self.assertEqual(outcome.usage["cache_write_tokens"], 40)
            self.assertEqual(outcome.usage["uncached_input_tokens"], 260)
            totals, by_source = collect_run_usage(Path(tmp))
            self.assertEqual(totals, outcome.usage)
            self.assertEqual(list(by_source), ["direct"])
            timing = collect_run_timing(Path(tmp))
            self.assertAlmostEqual(timing["llm_s"], 0.12, places=2)

    def test_obs_toolpackage_and_verifier_and_sequence_summary(self):
        class _FakeResp:
            def raise_for_status(self):
                return None

            def json(self):
                return {
                    "choices": [{"message": {"content": json.dumps({"targets": [{"label": "cup", "prompt": "blue cup"}]})}}],
                    "usage": {
                        "prompt_tokens": 800,
                        "completion_tokens": 45,
                        "prompt_tokens_details": {"cached_tokens": 120, "cache_write_tokens": 30},
                        "completion_tokens_details": {"reasoning_tokens": 15},
                        "total_tokens": 845,
                    },
                }

        cfg = AutoPromptConfig(
            enabled=True, strategy="vlm", vlm_base_url="http://127.0.0.1:9999/v1",
            vlm_model="vlm-test", vlm_api_key_env="TEST_OBS_VLM_KEY", include_first_frame=False,
        )
        with patch.dict(os.environ, {"TEST_OBS_VLM_KEY": "secret"}), \
             patch("evoab.envs.observation.toolpackage.prompts.httpx.post", return_value=_FakeResp()):
            targets, meta = resolve_targets_with_metadata(
                task="pick_cup", instruction="Pick up the blue cup",
                targets_config=TargetsConfig(), auto_prompt=cfg,
            )
            self.assertEqual([t.prompt for t in targets], ["blue cup"])
            self.assertEqual(meta["cache_write_tokens"], 30)
            self.assertEqual(meta["uncached_input_tokens"], 650)
            self.assertEqual([t.prompt for t in resolve_targets(
                task="pick_cup", instruction="Pick up the blue cup",
                targets_config=TargetsConfig(), auto_prompt=cfg,
            )], ["blue cup"])

            with tempfile.TemporaryDirectory() as tmp:
                run_dir = Path(tmp)
                pipeline = ObservationPipeline(
                    ObservationPipelineConfig(auto_prompt=cfg, plugins=[]),
                    archive_dir=run_dir / "obs_toolpackage", accounting_dir=run_dir,
                    processors=[],
                )
                try:
                    pipeline.ensure_targets("pick_cup", "Pick up the blue cup")
                    pipeline.set_targets([{"label": "mug", "prompt": "blue mug"}])
                finally:
                    pipeline.close()
                totals, _ = collect_run_usage(run_dir)
                self.assertEqual(totals["total_tokens"], 845)
                self.assertEqual(totals["cache_write_tokens"], 30)

        # Verifier batch usage + latency_s
        skipped = evaluate_verifier(
            "verifier-preset", {}, {}, [], [], max_camera_groups=4, images_per_request=12, native_event_seq=1,
        )
        self.assertNotIn("usage", skipped)
        self.assertEqual(skipped["latency_s"], 0.0)

        with tempfile.TemporaryDirectory() as tmp:
            from PIL import Image
            p1, p2 = Path(tmp) / "a.png", Path(tmp) / "b.png"
            Image.new("RGB", (4, 4)).save(p1)
            Image.new("RGB", (4, 4)).save(p2)
            samples = [
                {"event_seq": 2, "snapshot_ref": "s1", "native_step": 0, "image_paths": {"front": p1}},
                {"event_seq": 3, "snapshot_ref": "s2", "native_step": 8, "image_paths": {"front": p2}},
            ]
            replies = iter([
                SimpleNamespace(
                    error=None, latency_s=0.35,
                    content=json.dumps({"observations": "arm moved", "evidence": [2]}),
                    usage={"input_tokens": 900, "cached_input_tokens": 100, "output_tokens": 70, "reasoning_tokens": 20, "total_tokens": 970},
                ),
                SimpleNamespace(
                    error=None, latency_s=0.45,
                    content=json.dumps({"result": "success", "evidence": [2, 3], "failure_reason": "No failure observed.", "lesson": "Completed cleanly."}),
                    usage={"input_tokens": 1100, "cached_input_tokens": 200, "output_tokens": 90, "reasoning_tokens": 30, "total_tokens": 1190},
                ),
            ])

            class _FakeClient:
                model = "vlm-verifier"

                def __init__(self, preset):
                    self.preset = preset

                def complete(self, messages):
                    del messages
                    reply = next(replies)
                    record_run_llm_call({"usage": reply.usage, "duration_ms": int(1000 * reply.latency_s)})
                    return reply

                def close(self):
                    return None

            with patch("evoab.servers.verifier.model.ModelClient", _FakeClient):
                verdict = evaluate_verifier(
                    "verifier-preset", {"task": "open_drawer"}, {"task_success": True},
                    [], samples, max_camera_groups=1, images_per_request=1, native_event_seq=10, run_dir=Path(tmp),
                )
            self.assertAlmostEqual(verdict["latency_s"], 0.8, places=2)
            self.assertNotIn("usage", verdict)
            self.assertEqual(collect_run_accounting(Path(tmp))["usage_by_phase"]["verifier"]["total_tokens"], 2160)

        # Multi-episode sequence_summary.json rollup
        with tempfile.TemporaryDirectory() as tmp:
            out_root = Path(tmp) / "runs"
            exp_root = Path(tmp) / "exp"
            out_root.mkdir()
            exp_root.mkdir()
            ep_idx = 0

            def _fake_call(cmd, *, env):
                del cmd
                nonlocal ep_idx
                ep_idx += 1
                ep_dir = out_root / f"calvin_native_{1000 + ep_idx}_ep{ep_idx}"
                ep_dir.mkdir()
                (out_root / f"unrelated_{ep_idx}").mkdir()
                Path(env["_EVOAB_SEQUENCE_RECEIPT"]).write_text(str(ep_dir))
                _write_sealed_run(
                    ep_dir,
                    usage=normalize_usage({"input_tokens": 300 * ep_idx, "output_tokens": 50, "total_tokens": 300 * ep_idx + 50}),
                    timing={"startup_s": 0.2, "agent_s": 1.5, "finalize_s": 0.1, "total_s": 1.8, "llm_s": 0.6,
                            "tools_s": 0.9, "queue_wait_s": 0.02,
                            "tools_by_name": {"move": {"calls": 2, "duration_s": 0.9, "queue_wait_s": 0.02}}},
                    task_success=(ep_idx == 2),
                )
                return 1 if ep_idx == 1 else 0

            seq_args = SimpleNamespace(
                recipe_id="code_iterate",
                output_dir=str(out_root),
                experience_dir=str(exp_root),
                recipe=SimpleNamespace(loop=SimpleNamespace(episodes=SimpleNamespace(repeat=3, stop_on_success=True))),
            )
            with patch("evoab.recipe.episodes.subprocess.call", side_effect=_fake_call):
                code = run_sequence(["run", "--benchmark", "calvin"], seq_args)
            self.assertEqual(code, 0)
            seq = json.loads((exp_root / SEQUENCE_SUMMARY).read_text(encoding="utf-8"))
            self.assertTrue((out_root / SEQUENCE_SUMMARY).is_file())
            self.assertEqual(seq["episodes_run"], 2)  # stopped early on episode 2 success
            self.assertEqual(seq["success_count"], 1)
            self.assertEqual(seq["usage"]["requests"], 2)
            self.assertEqual(seq["usage"]["total_tokens"], 350 + 650)
            self.assertAlmostEqual(seq["timing"]["llm_s"], 1.2, places=2)
            self.assertEqual(seq["timing"]["tools_by_name"]["move"]["calls"], 4)


class SessionFinalizeUsageAndTimingTests(unittest.TestCase):
    def test_session_finalize_persists_entry_delegated_usage_and_sdk_tool_timing(self):
        from scripts.validation.recipe_composition import assembled, config, delegation_recipe
        from evoab.agent.loop import NativeAgent
        from evoab.records.events.subscribers import EventJsonlSubscriber
        from evoab.runtime import connect_execution_events
        from evoab.session import Session
        from evoab.tools.client import ToolClient

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = root / "run_001"
            recipe_path = root / "delegation.yaml"
            recipe_path.write_text(json.dumps(delegation_recipe().model_dump(mode="json")), encoding="utf-8")

            def fake_run_direct(agent, *, episode, integration, instruction, session_dir):
                del episode, integration, instruction
                self.assertEqual(agent.role, "controller")
                _record(agent.accounting_dir, agent.role, "direct", {"input_tokens": 300, "output_tokens": 40},
                        role_run=Path(session_dir).name, start=101, duration=0.3)
                _write_jsonl(Path(session_dir) / "direct" / "calls.jsonl", [
                    {"index": 1, "attempts": [
                        {"attempt": 1, "latency_s": 0.25,
                         "usage": {"input_tokens": 300, "cached_input_tokens": 50, "output_tokens": 40, "reasoning_tokens": 10, "total_tokens": 340}},
                    ]},
                ])
                return AgentResult(
                    success=True, message="moved", turns_used=1, steps_used=1,
                    usage={"requests": 1, "input_tokens": 300, "cached_input_tokens": 50, "output_tokens": 40, "reasoning_tokens": 10, "total_tokens": 340},
                )

            with assembled(config(recipe=str(recipe_path)), run_dir) as (assembly, *_), \
                    patch.object(NativeAgent, "run_direct", fake_run_direct), \
                    patch.object(NativeAgent, "validate_config", classmethod(lambda cls, args, explicit: None)):
                args = assembly.integration_session.args
                args.agent_backend, args.model = "native", "preset-a"
                session = Session._from_resolved(args)
                session._assembly = assembly
                session._ready_at = session._started + 0.05
                session._subscriptions.add(EventJsonlSubscriber(assembly.session_dir, artifacts=assembly.artifacts))
                assembly.toolkit.set_event_bus(session.events)
                connect_execution_events(assembly.executor, session.events)
                session._tools = ToolClient(assembly.executor, session._require_active)

                # Exercise a direct Python SDK tool call on the session as well!
                tool_names = assembly.toolkit.get_tool_names()
                if "get_robot_status" in tool_names:
                    session.tools.call("get_robot_status")

                _write_jsonl(assembly.session_dir / "agent" / "rounds.jsonl", [
                    {"iteration": 1, "started_at": 100.0, "finished_at": 100.5,
                     "timing": {"round_s": 0.5, "llm_s": 0.3, "tool_s": 0.2, "queue_wait_s": 0.0},
                     "usage": {"input_tokens": 700, "cached_input_tokens": 100, "cache_write_tokens": 20,
                               "output_tokens": 80, "reasoning_tokens": 20, "total_tokens": 780}},
                ])
                _record(assembly.session_dir, "planner", "agent", {"input_tokens": 700, "cache_write_tokens": 20,
                        "output_tokens": 80}, duration=0.3)
                role_report = session._run_role("controller", "reach cup")
                self.assertNotIn("usage", role_report)
                self.assertIn("timing", role_report)
                session._agent_result = AgentResult(success=True, message="done", turns_used=1)
                result = session.finish()
                assert result is not None
                self.assertEqual(result.usage["total_tokens"], 1120)
                self.assertEqual(result.usage["cache_write_tokens"], 20)
                self.assertEqual(collect_run_accounting(assembly.session_dir)["usage_by_role"]["planner"]["total_tokens"], 780)
                self.assertEqual(collect_run_accounting(assembly.session_dir)["usage_by_role"]["controller"]["total_tokens"], 340)
                self.assertEqual(collect_run_accounting(assembly.session_dir)["usage_by_phase"]["agent"]["total_tokens"], 780)
                self.assertEqual(collect_run_accounting(assembly.session_dir)["usage_by_phase"]["direct"]["total_tokens"], 340)
                self.assertGreaterEqual(result.timing["llm_s"], 0.5)
                if "get_robot_status" in tool_names:
                    self.assertIn("get_robot_status", result.timing["tools_by_name"])
                reopened = RunRecord.open(assembly.session_dir)
                self.assertEqual(reopened.result["timing"], result.timing)

    def test_legacy_q0_with_obs_rule_and_malformed_artifacts_and_vlm_hybrid_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "legacy_q0"
            meta_path = run_dir / "q0" / "sessions" / "s1" / "api" / "r1" / "attempt_0" / "meta.json"
            meta_path.parent.mkdir(parents=True)
            meta_path.write_text(json.dumps({
                "usage": {"prompt_tokens": 400, "completion_tokens": 50, "total_tokens": 450},
            }), encoding="utf-8")
            obs_dir = run_dir / "obs_toolpackage"
            obs_dir.mkdir()
            (obs_dir / "targets.json").write_text(json.dumps({
                "prompt_usage": {"strategy": "rule", **empty_usage()}, "targets": [],
            }), encoding="utf-8")
            self.assertEqual(collect_usage(run_dir), empty_usage())

            _write_jsonl(run_dir / "direct" / "calls.jsonl", [{"index": 1, "attempts": 123}])
            totals, _ = collect_run_usage(run_dir)
            self.assertEqual(totals, empty_usage())

        class _BadJsonResp:
            def raise_for_status(self):
                return None

            def json(self):
                return {
                    "choices": [{"message": {"content": "not-json"}}],
                    "usage": {"prompt_tokens": 310, "completion_tokens": 12, "total_tokens": 322},
                }

        cfg = AutoPromptConfig(
            enabled=True, strategy="hybrid", vlm_base_url="http://127.0.0.1:9999/v1",
            vlm_model="vlm-test", vlm_api_key_env="TEST_OBS_VLM_KEY", include_first_frame=False,
        )
        with patch.dict(os.environ, {"TEST_OBS_VLM_KEY": "secret"}), \
             patch("evoab.envs.observation.toolpackage.prompts.httpx.post", return_value=_BadJsonResp()):
            targets, meta = resolve_targets_with_metadata(
                task="pick_cup", instruction="Pick up the blue cup",
                targets_config=TargetsConfig(), auto_prompt=cfg,
            )
            self.assertTrue(any("blue cup" in t.prompt for t in targets))
            self.assertEqual(meta["strategy"], "hybrid_rule_fallback")
            self.assertEqual(meta["requests"], 1)
            self.assertEqual(meta["total_tokens"], 322)

            # Strict strategy="vlm" preserves spent usage in pipeline & targets.json while keeping _targets=None for retry.
            strict_cfg = AutoPromptConfig(
                enabled=True, strategy="vlm", vlm_base_url="http://127.0.0.1:9999/v1",
                vlm_model="vlm-test", vlm_api_key_env="TEST_OBS_VLM_KEY", include_first_frame=False,
            )
            with tempfile.TemporaryDirectory() as tmp2:
                strict_dir = Path(tmp2)
                pipeline = ObservationPipeline(
                    ObservationPipelineConfig(auto_prompt=strict_cfg, plugins=[]),
                    archive_dir=strict_dir / "obs_toolpackage", accounting_dir=strict_dir,
                    processors=[],
                )
                try:
                    with self.assertRaises(ValueError):
                        pipeline.ensure_targets("pick_cup", "Pick up the blue cup")
                    self.assertFalse(pipeline.status()["targets_resolved"])
                    self.assertNotIn("prompt_usage", pipeline.status())
                    totals, _ = collect_run_usage(strict_dir)
                    self.assertEqual(totals["total_tokens"], 322)
                    self.assertEqual(totals["requests"], 1)
                finally:
                    pipeline.close()


class AccountingReviewTests(unittest.TestCase):
    def test_persistent_write_failure_preserves_results_exceptions_and_readable_calls(self):
        from evoab.records.artifacts.usage import open_call_ledger

        def readonly(path, mode, **options):
            if mode == "a+b":
                raise PermissionError("test ledger is read-only")
            return open_call_ledger(path, mode, **options)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _record(root, "main", "agent", {"total_tokens": 4})
            with patch("evoab.records.artifacts.usage.open_call_ledger", readonly), self.assertLogs(level="ERROR"):
                with llm_call_scope(root, role="verifier", phase="verifier"):
                    record_run_llm_call({"usage": {"total_tokens": 7}})
                with self.assertRaisesRegex(ValueError, "original error"), llm_call_scope(root):
                    raise ValueError("original error")
                partial = collect_run_accounting(root)
                self.assertEqual(partial["usage"]["total_tokens"], 4)
                self.assertFalse(partial["usage_complete"])
            for _ in range(2):
                restored = collect_run_accounting(root)
                self.assertTrue(restored["usage_complete"])
                self.assertEqual(restored["usage"]["total_tokens"], 11)

    def test_migration_accounts_for_partial_ledger_without_final_newline(self):
        from scripts.migrate_run_usage import migrate
        from evoab.recipe.episodes import _summarize_episode_dir, build_sequence_summary

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for index, tokens in enumerate((18, 24)):
                path = root / f"q0/sessions/s/api/a/attempt_{index}/meta.json"
                path.parent.mkdir(parents=True)
                path.write_text(json.dumps({"usage": {"total_tokens": tokens}}))
            ledger = root / LLM_CALLS_FILE
            ledger.write_text(json.dumps({"role": "main", "phase": "agent", "model": "M",
                                          "usage": {"requests": 1, "total_tokens": 18}}))
            self.assertEqual((migrate(root), migrate(root)), (1, 0))
            with ledger.open("a") as out:
                out.write('{"role":"main","phase":"agent","usage":{"total_tokens":"unknown"}}\n')
            info = collect_run_accounting(root)
            self.assertEqual((info["usage"]["requests"], info["usage"]["total_tokens"], info["usage"]["reasoning_tokens"]), (2, 42, 0))
            self.assertEqual({key: usage["total_tokens"] for key, usage in info["usage_by_model"].items()},
                             {"M": 18, "—": 24})
            episode = _summarize_episode_dir(root, index=1, exit_code=0)
            summary = build_sequence_summary(recipe_id="one", repeat_budget=1, stop_on_success=False,
                                             started_at=1., finished_at=2., episode_records=[episode])
            self.assertFalse(episode["usage_complete"])
            self.assertFalse(summary["usage_complete"])
            self.assertTrue(summary["usage_recorded"])
            totals = usage_totals([{**info, "status": "success", "model": "entry-preset"}])
            self.assertEqual({item["key"]: item["total_tokens"] for item in totals["by_model"]}, {"M": 18, "—": 24})
            self.assertEqual(totals["overall"]["runs"], 1)

    def test_delegation_and_independent_same_name_executions(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _write_jsonl(root / TRAJECTORY, [
                {"type": "ToolExecution", "execution_id": eid, "call_id": eid, "tool_name": name,
                 "phase": phase, "timestamp": at}
                for eid, name, start, end in (("a", "move", 1, 2), ("b", "delegate_worker", 3, 7))
                for phase, at in (("started", start), ("finished", end))
            ])
            _write_jsonl(root / "agent/rounds.jsonl", [{"timing": {"tool_s": 5}, "tool_calls": [
                {"id": "a", "name": "move", "duration_s": 1},
                {"id": "b", "name": "delegate_worker", "duration_s": 4}]}])
            self.assertEqual(collect_run_timing(root)["tools_s"], 1)
            _write_jsonl(root / "roles/one/agent/rounds.jsonl", [{"tool_calls": [
                {"id": "c", "name": "move", "started_at": 4., "finished_at": 6.}]}])
            timing = collect_run_timing(root)
            self.assertEqual(timing["tools_by_name"]["move"]["calls"], 2)
            self.assertEqual(timing["tools_s"], 3)

    def test_round_counts_physical_compaction_before_primary_request(self):
        from evoab.agent.calls import RecordingHook
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            hook = RecordingHook(root / "agent")
            context = SimpleNamespace(iteration=1, tool_calls=[], messages=[], response=None,
                                      tool_events=[], stop_reason=None, error=None)
            async def run_round():
                await hook.before_iteration(context)
                with llm_call_scope(root, observe_attempt=hook.observe_model_attempt):
                    with llm_call_scope(root, phase="compaction"):
                        record_run_llm_call({"model": "M", "started_at_ms": 100_000, "duration_ms": 2000})
                    await hook.before_model_request()
                    record_run_llm_call({"model": "N", "started_at_ms": 102_000, "duration_ms": 1000})
                await hook.after_iteration(context)
            asyncio.run(run_round())
            self.assertEqual(json.loads(hook.path.read_text())["timing"]["llm_s"], 3)
            timing = collect_run_timing(root, started_at=99, agent_started_at=100,
                                        finalize_started_at=104, finished_at=105)
            self.assertEqual(timing["llm_by_model"], {"M": 2., "N": 1.})
            self.assertEqual(timing["other_s"], 1.)

    def test_failed_write_recovers_once_and_models_stay_distinct(self):
        with tempfile.TemporaryDirectory() as directory:
            run_dir = Path(directory)
            from evoab.records.artifacts.usage import open_call_ledger
            original = open_call_ledger
            failed = False

            def open_file(path, *args, **kwargs):
                nonlocal failed
                if args and args[0] == "a+b" and not failed:
                    failed = True
                    raise OSError("temporary write failure")
                return original(path, *args, **kwargs)

            with patch("evoab.records.artifacts.usage.open_call_ledger", open_file), llm_call_scope(run_dir, role="planner"):
                for model, tokens in (("first", 4), ("second", 9)):
                    record_run_llm_call({"model": model, "usage": {"total_tokens": tokens}})
            accounting = collect_run_accounting(run_dir)
            self.assertTrue(failed)
            self.assertEqual(accounting["usage"]["requests"], 2)
            self.assertEqual([v["total_tokens"] for v in accounting["usage_by_model"].values()], [4, 9])
            self.assertEqual(len((run_dir / LLM_CALLS_FILE).read_text().splitlines()), 2)

    def test_damaged_accounting_rows_mark_only_that_run_incomplete(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _record(root, "planner", "agent", {"total_tokens": 8}, start=1)
            with (root / LLM_CALLS_FILE).open("a") as ledger:
                ledger.write('{"phase": "agent"}\n{broken JSON\n')
            accounting = collect_run_accounting(root)
            self.assertFalse(accounting["usage_complete"])
            self.assertEqual(accounting["usage"]["total_tokens"], 8)
            self.assertFalse(collect_run_accounting(root / "older")["usage_recorded"])

    def test_import_archived_attempts_beside_a_verifier_only_ledger(self):
        from scripts.migrate_run_usage import migrate

        with tempfile.TemporaryDirectory() as directory:
            run_dir = Path(directory)
            attempt = run_dir / "q0/sessions/s/api/a/attempt_0/meta.json"
            attempt.parent.mkdir(parents=True)
            attempt.write_text(json.dumps({"usage": {"total_tokens": 18}}), encoding="utf-8")
            _record(run_dir, "verifier", "verifier", {"total_tokens": 3})
            self.assertEqual(migrate(run_dir), 1)
            self.assertEqual(migrate(run_dir), 0)
            accounting = collect_run_accounting(run_dir)
            self.assertEqual(accounting["usage"]["total_tokens"], 21)
            self.assertEqual(accounting["usage"]["requests"], 2)
            self.assertEqual(accounting["usage_by_model"]["—"]["total_tokens"], 21)

    def test_replay_uses_unique_parent_intervals_and_real_background_time(self):
        from evoab.apps.workbench.trace import _native_timeline

        with tempfile.TemporaryDirectory() as directory:
            run_dir = Path(directory)
            _write_jsonl(run_dir / "agent/rounds.jsonl", [
                {"started_at": 100, "finished_at": 110, "tool_calls": [
                    {"name": "run_program", "started_at": 102, "finished_at": 104},
                    {"name": "run_program", "started_at": 105, "finished_at": 109},
                    {"name": "capture", "execution_id": "background"}]},
                {"started_at": 110.01, "finished_at": 115, "tool_calls": []},
            ])
            _record(run_dir, "main", "agent", {"total_tokens": 3}, start=101)
            _record(run_dir, "main", "agent", {"total_tokens": 5}, start=110.02)
            events = {"nested": {"name": "move", "started_at": 106, "finished_at": 107},
                      "background": {"name": "capture", "queued_at": 108, "started_at": 112, "finished_at": 114}}
            rounds, calls = _native_timeline(run_dir, "m", events, [])
            self.assertEqual([len(row["attempts"]) for row in rounds], [1, 1])
            self.assertEqual(calls[0]["nested"], [])
            self.assertEqual(calls[1]["nested"][0]["transport_id"], "nested")
            self.assertEqual((calls[2]["queue_wait_s"], calls[2]["duration_s"]), (4, 2))

    def test_replay_details_agree_with_ledger_and_direct_intervals(self):
        from evoab.apps.workbench import direct_trace
        from evoab.apps.workbench.trace import round_detail

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _write_jsonl(root / "agent/rounds.jsonl", [
                {"started_at": 7, "finished_at": 10}, {"started_at": 10, "finished_at": 12}])
            _record(root, "main", "agent", {"total_tokens": 7}, start=8)
            _record(root, "main", "agent", {"total_tokens": 9}, start=10.02)
            self.assertEqual(round_detail(root, 0)["meta"]["usage"]["total_tokens"], 7)
            self.assertEqual(round_detail(root, 1)["meta"]["usage"]["total_tokens"], 9)
            (root / "request.json").write_text("{}", encoding="utf-8")
            _write_jsonl(root / "direct/calls.jsonl", [{"index": 1, "request": "request.json",
                         "attempts": [{"attempt": 1}], "execution_started_at": 3, "execution_finished_at": 9}])
            with (root / LLM_CALLS_FILE).open("a") as ledger:
                ledger.write(json.dumps({"phase": "direct", "role": "main", "inference": 1, "attempt": 1,
                                         "usage": {"requests": 1, "total_tokens": 13}}) + "\n")
            detail = direct_trace.call_detail(root, 1)
            self.assertEqual(detail["attempts"][0]["usage"]["total_tokens"], 13)
            sub = root / "roles/002_worker"
            _write_jsonl(sub / "direct/calls.jsonl", [{"execution_started_at": 7, "execution_finished_at": 13}])
            _write_jsonl(root / TRAJECTORY, [{"type": "ToolExecution", "execution_id": "nested", "tool_name": "chunk",
                    "phase": phase, "timestamp": stamp} for phase, stamp in (("started", 4), ("finished", 8))])
            timing = collect_run_timing(root, started_at=100, agent_started_at=102, finalize_started_at=108, finished_at=103)
            self.assertEqual(timing["tools_s"], 10)
            self.assertEqual(timing["total_s"], timing["startup_s"] + timing["agent_s"] + timing["finalize_s"])
            self.assertEqual(collect_run_timing(sub, call_directory=root, role_run=sub.name)["tools_s"], 6)

    def test_sequence_returns_child_status_when_unique_directory_is_unwritable(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / ".sequences").write_text("occupied", encoding="utf-8")
            args = SimpleNamespace(output_dir=root, recipe_id="one", experience_dir=None,
                                   recipe=SimpleNamespace(loop=SimpleNamespace(
                                       episodes=SimpleNamespace(repeat=1, stop_on_success=False))))
            with patch("evoab.recipe.episodes.subprocess.call", return_value=75):
                self.assertEqual(run_sequence([], args), 75)
            self.assertEqual(json.loads((root / SEQUENCE_SUMMARY).read_text())["episodes"][0]["exit_code"], 75)

    def test_role_invocation_and_unscheduled_repeated_tools(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            role = root / "roles/001_worker"
            events = [{"type": "ToolExecution", "execution_id": tag, "tool_name": "move",
                       "role": "worker", "role_run": tag, "phase": phase, "timestamp": stamp}
                      for tag in ("001_worker", "002_worker")
                      for phase, stamp in (("queued", 4), ("started", 7), ("finished", 9))]
            _write_jsonl(root / TRAJECTORY, events)
            _write_jsonl(role / "agent/rounds.jsonl", [{"tool_calls": [
                {"name": "run_program", "started_at": 1, "finished_at": 2, "duration_s": 1},
                {"name": "inspect", "started_at": 2, "finished_at": 3, "duration_s": 1},
                {"name": "inspect", "started_at": 9, "finished_at": 13, "duration_s": 4}]}])
            timing = collect_run_timing(role, call_directory=root, role_run=role.name)
            self.assertEqual(timing["queue_wait_s"], 3)
            self.assertEqual(timing["tools_by_name"]["move"]["calls"], 1)
            self.assertEqual(timing["tools_by_name"]["inspect"]["calls"], 2)
            self.assertEqual(timing["tools_by_name"]["inspect"]["duration_s"], 5)

    def test_sequence_keeps_interrupted_episode_and_continues_after_a_read_error(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = SimpleNamespace(output_dir=root, recipe_id="series", experience_dir=None,
                                   recipe=SimpleNamespace(loop=SimpleNamespace(
                                       episodes=SimpleNamespace(repeat=3, stop_on_success=False))))
            first, second = root / "first", root / "second"
            _record(second, "main", "agent", {"total_tokens": 29})
            first.mkdir()
            attempts = iter((first, second))

            def launch(command, *, env):
                run_dir = next(attempts)
                Path(env["_EVOAB_SEQUENCE_RECEIPT"]).write_text(str(run_dir), encoding="utf-8")
                if run_dir == second:
                    raise KeyboardInterrupt
                return 1

            from evoab.recipe import episodes
            summarize = episodes._summarize_episode_dir
            def read_episode(run_dir, **kwargs):
                if run_dir == first:
                    raise PermissionError("unreadable episode")
                return summarize(run_dir, **kwargs)

            with patch.object(episodes.subprocess, "call", launch), patch.object(episodes, "_summarize_episode_dir", read_episode):
                self.assertEqual(run_sequence([], args), 130)
            summary = json.loads((root / SEQUENCE_SUMMARY).read_text())
            self.assertEqual(summary["usage"]["total_tokens"], 29)
            self.assertEqual(summary["episodes_run"], 2)
            self.assertEqual(summary["episodes"][0]["run_id"], "first")
            self.assertIn("read_error", summary["episodes"][0])
            self.assertIsNone(summary["episodes"][1]["task_success"])


class ArchiveAndProviderTests(unittest.TestCase):
    def test_reasoning_field_precedence_with_explicit_zero(self):
        from evoab.agent.models.provider import _OpenAIProvider
        counters = {"prompt_tokens": 100, "completion_tokens": 30}
        for extra, expected in (({"reasoning_tokens": 20}, 20), ({"thinking_tokens": 13}, 13),
                                ({"reasoning_tokens": 0, "completion_tokens_details": {"reasoning_tokens": 18}}, 0),
                                ({"total_tokens": 160}, None)):
            with self.subTest(extra=extra):
                usage = _OpenAIProvider._extract_usage({"usage": {**counters, **extra}})
                self.assertEqual(getattr(usage, "reasoning_tokens", None), expected)

    def test_named_fallback_preserves_global_estimates_and_run_measurements(self):
        import httpx
        from nanobot.config.schema import Config
        from nanobot.providers.openai_compat_provider import OpenAICompatProvider
        from openai import AsyncOpenAI
        from evoab.agent.models.catalog import ModelClient
        from evoab.records.artifacts.usage import read_run_calls
        wire = {"api_key": "fixture", "api_base": "http://fixture.invalid/v1",
                "api": {"supported_apis": ["chat_completions"]}}
        cfg = Config.model_validate({"agents": {"defaults": {"fallback_models": ["backup"]}},
            "providers": {"entry-wire": wire, "backup-wire": wire}, "model_presets": {
                "primary": {"model": "entry-model", "provider": "entry-wire"},
                "backup": {"model": "backup-model", "provider": "backup-wire"}}})
        measured = iter(({}, {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}))

        async def reply(request):
            model = json.loads(request.content)["model"]
            if model == "entry-model":
                return httpx.Response(401, json={"error": {"code": "invalid_api_key", "message": "fixture"}})
            return httpx.Response(200, json={"model": model, "id": "test", "created": 1, "object": "chat.completion",
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}],
                "usage": next(measured)})

        sdk = AsyncOpenAI(api_key="fixture", base_url="http://fixture.invalid/v1", max_retries=0,
                          http_client=httpx.AsyncClient(transport=httpx.MockTransport(reply)))
        async def fixture_client(provider):
            return sdk

        with tempfile.TemporaryDirectory() as directory, patch("evoab.agent.models.catalog.load_config", return_value=cfg), \
                patch.object(OpenAICompatProvider, "_ensure_client", fixture_client), \
                patch("nanobot.utils.helpers.estimate_prompt_tokens_chain", return_value=(11, "fixture")), \
                patch("nanobot.utils.helpers.estimate_message_tokens", return_value=4), \
                patch("nanobot.llm_usage.service.record_llm_call") as global_store:
            root = Path(directory)
            client = ModelClient("primary")
            try:
                with llm_call_scope(root):
                    for expected in (15, 0):
                        completion = client.complete([{"role": "user", "content": "fixture"}])
                        self.assertEqual((completion.content, completion.usage["total_tokens"]), ("ok", expected))
            finally:
                client._loop.run_until_complete(sdk.close())
                client.close()
            global_success = [entry.args[0] for entry in global_store.call_args_list if entry.args[0].finish_reason == "stop"]
            self.assertEqual([c.usage.estimated_tokens for c in global_success], [15, 15])
            rows, _ = read_run_calls(root)
            successes = [r for r in rows if r["finish_reason"] == "stop"]
            self.assertEqual([(r["usage"]["total_tokens"], r["estimated"], r.get("accounting_complete", True))
                              for r in successes], [(15, True, False), (0, False, True)])
            self.assertEqual([(r["preset"], r["provider"], r["model"]) for r in successes],
                             [("primary", "backup-wire", "backup-model")] * 2)
            info = collect_run_accounting(root)
            self.assertEqual(info["usage_by_role_preset"]["main"]["primary"]["requests"], 4)
            self.assertEqual(info["usage_by_model"]["backup-model"]["total_tokens"], 15)

    def test_partial_native_rounds_and_unknown_ledger_counts(self):
        from evoab.apps.workbench.trace import round_detail
        from evoab.records.artifacts.usage import read_run_calls
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _write_jsonl(root / "agent/rounds.jsonl", [{"started_at": 0, "finished_at": 3},
                                                       {"started_at": 3, "finished_at": 6}])
            self.assertFalse(build_trace(root)["rounds"][0]["usage_complete"])
            _record(root, "main", "agent", {"total_tokens": 8}, start=1)
            _record(root, "main", "agent", {}, start=2)
            _record(root, "main", "agent", {"total_tokens": 0}, start=4)
            rounds = build_trace(root)["rounds"]
            self.assertEqual([(r["usage"]["total"], r["usage_complete"]) for r in rounds], [(8, False), (0, True)])
            self.assertEqual([round_detail(root, i)["meta"]["usage_complete"] for i in (0, 1)], [False, True])
            with (root / LLM_CALLS_FILE).open("a") as stream:
                for counts in ({}, {"unrelated": 0}, {"requests": 1}):
                    stream.write(json.dumps({"role": "main", "phase": "agent", "usage": counts}) + "\n")
            rows, intact = read_run_calls(root, check_measurements=False)
            self.assertEqual((len(rows), intact), (3, False))
            self.assertFalse(round_detail(root, 1)["meta"]["usage_complete"])
            self.assertEqual([r["usage_complete"] for r in build_trace(root)["rounds"]], [False, False])

    def test_queue_and_execution_intervals_survive_incomplete_scheduling(self):
        from evoab.apps.workbench.cli import _tool_time
        from evoab.apps.workbench.trace import _native_timeline
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            calls = [{"name": "run_program", "started_at": 103, "finished_at": 109},
                     {"name": "capture", "execution_id": "background"},
                     {"name": "inspect", "id": "provider", "started_at": 110, "finished_at": 112}]
            _write_jsonl(root / "agent/rounds.jsonl", [{"started_at": 100, "finished_at": 113, "tool_calls": calls}])
            events = {"inside": {"name": "move", "queued_at": 102, "started_at": 107, "finished_at": 108},
                      "alone": {"name": "scan", "queued_at": 104, "started_at": 109.5, "finished_at": 110}}
            _, replay = _native_timeline(root, "fixture", events, [])
            self.assertEqual(_tool_time(replay[0]["nested"][0]), "1.00s (queue 5.00s)")
            self.assertEqual(_tool_time(replay[-1]), "0.50s (queue 5.50s)")
            _write_jsonl(root / TRAJECTORY, [
                {"type": "ToolExecution", "execution_id": eid, "call_id": cid, "tool_name": name,
                 "phase": phase, "timestamp": at}
                for eid, cid, name, stamps in (("job", "provider", "inspect", (("queued", 109), ("started", 110))),
                                               ("background", "", "capture", (("queued", 100), ("started", 113))))
                for phase, at in stamps])
            timing = collect_run_timing(root)
            self.assertEqual(timing["tools_by_name"]["inspect"], {"calls": 1, "queue_wait_s": 1, "duration_s": 2})
            self.assertIsNone(timing["tools_by_name"]["capture"]["duration_s"])
            self.assertEqual(timing["tools_s"], 8)

    def test_missing_scheduler_start_cannot_be_reconstructed_from_submission(self):
        from evoab.apps.workbench.trace import _native_timeline
        from evoab.recipe.episodes import build_sequence_summary
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _write_jsonl(root / "agent/rounds.jsonl", [{
                "started_at": 99, "finished_at": 107, "tool_calls": [
                    {"name": "inspect", "id": "tool1", "started_at": 100, "finished_at": 106}]}])
            _write_jsonl(root / TRAJECTORY, [
                {"type": "ToolExecution", "execution_id": "job", "call_id": "tool1", "tool_name": "inspect",
                 "phase": phase, "timestamp": at} for phase, at in (("queued", 101), ("finished", 106))])
            timing = collect_run_timing(root)
            self.assertEqual(timing["tools_by_name"]["inspect"], {"calls": 1, "duration_s": None, "queue_wait_s": None})
            self.assertEqual((timing["tools_s"], timing["tool_timing_complete"]), (0, False))
            seq = build_sequence_summary(recipe_id="fixture", repeat_budget=1, stop_on_success=False,
                started_at=99, finished_at=107, episode_records=[{"timing": timing}])
            self.assertEqual(seq["timing"]["tools_by_name"], timing["tools_by_name"])
            self.assertFalse(seq["timing"]["tool_timing_complete"])
            _, calls = _native_timeline(root, "fixture", {"job": {"name": "inspect", "queued_at": 101,
                                                                 "finished_at": 106}}, [])
            self.assertEqual([calls[0][key] for key in ("started_at", "duration_s", "queue_wait_s")], [None, None, None])

    def test_verifier_only_archive_does_not_certify_native_rounds(self):
        from evoab.apps.workbench.trace import round_detail
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _write_jsonl(root / "agent/rounds.jsonl", [{"started_at": 1, "finished_at": 4, "usage": {"total_tokens": 20}}])
            _record(root, "verifier", "verifier", {"total_tokens": 5}, start=6)
            self.assertFalse(build_trace(root)["rounds"][0]["usage_complete"])
            self.assertFalse(round_detail(root, 0)["meta"]["usage_complete"])
            _record(root, "main", "agent", {"total_tokens": 0}, start=2)
            self.assertTrue(round_detail(root, 0)["meta"]["usage_complete"])

    def test_migration_retains_partial_sealed_measurements(self):
        from scripts.migrate_run_usage import migrate
        for existing in (False, True):
            with self.subTest(existing=existing), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                (root / "result.json").write_text(json.dumps({"usage_by_source": {"agent": {
                    "requests": 1, "input_tokens": 10, "output_tokens": 7, "total_tokens": "unknown"}}}))
                if existing:
                    _record(root, "main", "agent", {"input_tokens": 10, "output_tokens": 7})
                self.assertEqual((migrate(root), migrate(root)), (1, 0))
                info = collect_run_accounting(root)
                self.assertEqual((info["usage"]["requests"], info["usage"]["total_tokens"], info["usage_complete"]),
                                 (1, 17, False))

    def test_old_action_blocks_and_unmeasured_direct_requests(self):
        from contextlib import redirect_stderr
        from scripts.migrate_run_usage import migrate
        from evoab.records.artifacts.usage import read_run_calls
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "direct/calls.jsonl"
            blocks = [{"actions": [[0, 1]]}, {"index": 1, "attempts": [
                {"attempt": 1, "usage": {}}, {"attempt": 2, "usage": {"total_tokens": 15}}]}]
            _write_jsonl(path, blocks)
            self.assertEqual((migrate(root), migrate(root)), (2, 0))
            info = collect_run_accounting(root)
            self.assertEqual((info["usage"]["requests"], info["usage"]["total_tokens"], info["usage_complete"]), (2, 15, False))
            rows, intact = read_run_calls(root, check_measurements=False)
            self.assertTrue(intact)
            self.assertEqual([(r["attempt"], r.get("accounting_complete", True)) for r in rows], [(1, False), (2, True)])
            _write_jsonl(path, blocks + [{"index": 2, "attempts": None}])
            stderr = io.StringIO()
            with redirect_stderr(stderr):
                self.assertEqual((migrate(root), migrate(root)), (1, 0))
            self.assertIn("invalid Direct inference", stderr.getvalue())

    def test_unrelated_run_can_persist_while_another_ledger_is_locked(self):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Event
        from evoab.records.artifacts import usage
        with tempfile.TemporaryDirectory() as directory, ThreadPoolExecutor(max_workers=2) as pool:
            first, other = Path(directory).resolve() / "first", Path(directory).resolve() / "other"
            entered, release = Event(), Event()
            append = usage.append_call_lines

            def held_append(ledger, data):
                if Path(ledger.name).parent == first:
                    entered.set()
                    self.assertTrue(release.wait(5))
                append(ledger, data)

            with patch.object(usage, "append_call_lines", held_append):
                one = pool.submit(_record, first, "main", "agent", {"total_tokens": 3})
                try:
                    self.assertTrue(entered.wait(2))
                    pool.submit(_record, other, "main", "agent", {"total_tokens": 6}).result(timeout=2)
                    self.assertEqual(collect_run_accounting(other)["usage"]["total_tokens"], 6)
                finally:
                    release.set()
                one.result(timeout=2)

    def test_model_client_wire_reasoning_and_streamed_observer(self):
        import httpx
        from nanobot.config.schema import Config
        from openai import AsyncOpenAI
        from evoab.agent.models.catalog import ModelClient
        from evoab.records.artifacts.usage import read_run_calls

        raw_usage = {"prompt_tokens": 10, "completion_tokens": 30, "total_tokens": 48,
                     "completion_tokens_details": {"reasoning_tokens": 25}}
        completions = {"id": "offline", "object": "chat.completion", "created": 1, "model": "fixture"}
        def respond(request):
            data = json.loads(request.content)
            if not data.get("stream"):
                choice = {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}
                return httpx.Response(200, json={**completions, "usage": raw_usage, "choices": [choice]})
            chunk = {**completions, "object": "chat.completion.chunk"}
            chunks = [{**chunk, "choices": [{"index": 0, "delta": {"content": "ok"}, "finish_reason": "stop"}]},
                      {**chunk, "choices": [], "usage": raw_usage}]
            return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content="".join(
                f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n")

        cfg = Config.model_validate({"providers": {"wire": {"api_key": "fixture", "api_base": "http://fixture.invalid/v1",
            "api": {"supported_apis": ["chat_completions"], "preferred_api": "chat_completions"}}},
            "model_presets": {"p": {"model": "fixture", "provider": "wire"}}})
        sdk = AsyncOpenAI(api_key="fixture", base_url="http://fixture.invalid/v1",
                          http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)))
        messages = [{"role": "user", "content": "test"}]
        with tempfile.TemporaryDirectory() as name, patch("evoab.agent.models.catalog.load_config", return_value=cfg), \
                patch("nanobot.llm_usage.service.record_llm_call") as observed:
            root = Path(name)
            client = ModelClient("p")
            try:
                client._provider._client = sdk
                with llm_call_scope(root):
                    self.assertEqual(client.complete(messages).usage["reasoning_tokens"], 25)
                    reply = client._loop.run_until_complete(client._provider.chat_stream_with_retry(messages=messages))
                    self.assertEqual(reply.usage.reasoning_tokens, 25)
                    raw_usage.pop("completion_tokens_details")
                    self.assertEqual(client.complete(messages).usage["reasoning_tokens"], 0)
            finally:
                client.close()
            self.assertEqual(observed.call_count, 3)
            calls, intact = read_run_calls(root)
            self.assertTrue(intact)
            self.assertEqual([(r["stream"], r["usage"]["reasoning_tokens"]) for r in calls],
                             [(False, 25), (True, 25), (False, 0)])
            self.assertEqual(collect_run_accounting(root)["usage"]["total_tokens"], 144)

    def test_responses_reasoning_passes_through_both_sdk_observers(self):
        import httpx
        from nanobot.config.schema import Config
        from openai import AsyncOpenAI
        from evoab.agent.models.catalog import ModelClient
        from evoab.records.artifacts.usage import read_run_calls
        cfg = Config.model_validate({"providers": {"wire": {"api_key": "fixture", "api_base": "http://fixture.invalid/v1",
            "api": {"supported_apis": ["responses"], "preferred_api": "responses"}}},
            "model_presets": {"p": {"model": "fixture", "provider": "wire"}}})
        def respond(request):
            assert request.url.path.endswith("/responses")
            response = {"id": "resp_test", "object": "response", "created_at": 1, "model": "fixture", "status": "completed",
                        "output": [], "usage": {"input_tokens": 10, "output_tokens": 30, "total_tokens": 48,
                                               "output_tokens_details": {"reasoning_tokens": 25}}}
            if not json.loads(request.content).get("stream"):
                return httpx.Response(200, json=response)
            event = {"type": "response.completed", "sequence_number": 1, "response": response}
            return httpx.Response(200, headers={"Content-Type":"text/event-stream"},
                                  content="event: response.completed\ndata: " + json.dumps(event) + "\n\n")
        sdk = AsyncOpenAI(api_key="fixture", base_url="http://fixture.invalid/v1",
                          http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)))
        with tempfile.TemporaryDirectory() as name, patch("evoab.agent.models.catalog.load_config", return_value=cfg), \
                patch("nanobot.llm_usage.service.record_llm_call"):
            root = Path(name)
            client = ModelClient("p")
            client._provider._client = sdk
            try:
                messages = [{"role": "user", "content": "test"}]
                with llm_call_scope(root):
                    self.assertEqual(client.complete(messages).usage["reasoning_tokens"], 25)
                    reply = client._loop.run_until_complete(client._provider.chat_stream_with_retry(messages=messages))
                    self.assertEqual(reply.usage.reasoning_tokens, 25)
            finally:
                client.close()
            self.assertTrue(sdk.is_closed())
            self.assertEqual([r["usage"]["reasoning_tokens"] for r in read_run_calls(root)[0]], [25, 25])

    def test_reviewer_from_delegated_tool_execution(self):
        from unittest.mock import Mock
        from evoab.runtime.correlation import execution_role
        from evoab.tools.hybrid.contracts import HybridCapabilities, Proposal
        from evoab.tools.hybrid.observations import ObservationInputs
        from evoab.tools.hybrid.runner import ActorRunner
        from evoab.tools.hybrid.reviewer import ChunkReviewer
        from evoab.records.artifacts.usage import read_run_calls
        reviewer = ChunkReviewer(enabled=False, model="fixture", prompt_path="", validator=lambda decision, *_: decision)
        reviewer.enabled = True
        def reply(*args, **kwargs):
            record_run_llm_call({"usage": {"total_tokens": 13}, "started_at_ms": 1000, "duration_ms": 500})
            return SimpleNamespace(error=False, finish_reason="tool_calls", tool_calls=[
                {"name": "submit_review", "arguments": {"mode": "stop", "continuation": "done"}}])
        reviewer._client = Mock(complete=reply)
        with tempfile.TemporaryDirectory() as name, patch("evoab.tools.hybrid.reviewer.decision_schema", return_value={}):
            root = Path(name)
            episode = SimpleNamespace(output=root, instruction="fixture", latest_feedback=None, recent_observations=[],
                task_requirements=None, storage_errors={}, require_active=lambda: None, state=SimpleNamespace(state_version=1, ended=False),
                env=SimpleNamespace(uncertain=False, capture=lambda _: {"state_version": 1}))
            model_info = SimpleNamespace(model="fixture", model_id="fixture", runtime="fixture", model_config_name="fixture",
                                         profile=SimpleNamespace(model_dump=lambda **_: {}))
            prediction = SimpleNamespace(sequence=1, checkpoint_sha256="", prediction=SimpleNamespace(model_dump=lambda **_: {"kind":"fixture"}))
            actor = SimpleNamespace(info=model_info, predict=lambda _: prediction)
            binding = SimpleNamespace(action_horizon=1, capabilities=HybridCapabilities(("arm",), {}, default_actions=1, max_actions=1),
                encode_observation=lambda *_: {}, validate_scope=lambda *_: {}, preview=lambda *_: {}, review_context=lambda *_: {},
                decode_prediction=lambda *_: Proposal([], 1, {}, {}, [], []))
            with execution_role("worker", "worker-7"), patch.object(ObservationInputs, "capture", return_value=ObservationInputs({}, {})):
                result = ActorRunner(episode, actor=actor, binding=binding, reviewer=reviewer).run("fixture", ["arm"])
            self.assertIsNone(result["error"])
            self.assertFalse(result["execution_started"])
            self.assertEqual(read_run_calls(root)[0][0]["role_run"], "worker-7")
            self.assertEqual(collect_run_timing(root, role_run="worker-7")["llm_s"], .5)

    def test_endpoint_fallback_and_malformed_provider_breakdowns(self):
        import httpx
        from nanobot.config.schema import Config
        from openai import AsyncOpenAI
        from evoab.agent.models.catalog import ModelClient
        from evoab.records.artifacts.usage import read_run_calls
        cfg = Config.model_validate({"providers": {"wire": {"api_key": "fixture", "api_base": "http://fixture.invalid/v1",
            "api": {"supported_apis": ["responses", "chat_completions"], "preferred_api": "responses"}}},
            "model_presets": {"p": {"model": "fixture", "provider": "wire"}}})
        sent = []
        raw = {"prompt_tokens": 100, "completion_tokens": "unavailable", "prompt_tokens_details": {
            "cached_tokens": 80, "cache_write_tokens": 5}}
        class ErrorBody(httpx.AsyncByteStream):
            async def __aiter__(self):
                await asyncio.sleep(.025)
                yield b'{"error":{"code":"unsupported_parameter","param":"max_output_tokens","message":"unsupported parameter"}}'

        async def wait_before_next_send(request):
            if request.url.path.endswith("/chat/completions"):
                await asyncio.sleep(.025)

        async def reply(request):
            sent.append(request.url.path)
            await asyncio.sleep(.012)
            if request.url.path.endswith("/responses"):
                return httpx.Response(400, headers={"content-type": "application/json"}, stream=ErrorBody())
            return httpx.Response(200, json={"id": "test", "created": 1, "object": "chat.completion", "model": "fixture",
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}],
                "usage": raw})
        sdk = AsyncOpenAI(api_key="fixture", base_url="http://fixture.invalid/v1",
                          http_client=httpx.AsyncClient(transport=httpx.MockTransport(reply),
                                                       event_hooks={"request": [wait_before_next_send]}))
        with tempfile.TemporaryDirectory() as name, patch("evoab.agent.models.catalog.load_config", return_value=cfg), \
                patch("nanobot.llm_usage.service.record_llm_call") as global_store:
            root = Path(name)
            client = ModelClient("p")
            client._provider._client = sdk
            try:
                messages = [{"role": "user", "content": "test"}]
                with llm_call_scope(root):
                    self.assertEqual(client.complete(messages).content, "ok")
                self.assertEqual(sent, ["/v1/responses", "/v1/chat/completions"])
                self.assertEqual(global_store.call_count, 1)
                logical = global_store.call_args.args[0]
                self.assertEqual(logical.finish_reason, "stop")
                rows, intact = read_run_calls(root)
                self.assertFalse(intact)
                self.assertEqual([r["finish_reason"] for r in rows], ["error","stop"])
                self.assertEqual(rows[0]["error_status_code"], 400)
                self.assertTrue(all(r["latency_s"] >= .01 for r in rows))
                self.assertGreaterEqual(rows[0]["latency_s"], .035)
                self.assertGreaterEqual(logical.duration_ms - sum(r["latency_s"] * 1000 for r in rows), 20)
                self.assertGreater(rows[1]["started_at"], rows[0]["started_at"])
                self.assertEqual([rows[1]["usage"][k] for k in ("input_tokens","cached_input_tokens","cache_write_tokens","uncached_input_tokens")],
                                 [100, 80, 5, 15])
            finally:
                client.close()

            standalone = ModelClient("p")
            standalone._provider._client = AsyncOpenAI(api_key="fixture", base_url="http://fixture.invalid/v1",
                http_client=httpx.AsyncClient(transport=httpx.MockTransport(reply)))
            try:
                self.assertEqual(standalone.complete(messages).content, "ok")
                self.assertEqual(sent[2:], ["/v1/responses", "/v1/chat/completions"])
                self.assertEqual([entry.args[0].finish_reason for entry in global_store.call_args_list], ["stop", "stop"])
                self.assertEqual(len(read_run_calls(root)[0]), 2)
            finally:
                standalone.close()

        from evoab.agent.models.provider import _OpenAIProvider
        for usage, total, valid in (({"prompt_tokens": 10, "completion_tokens": 7, "total_tokens": "unknown"}, 17, False),
                                     ({"prompt_tokens": 10, "completion_tokens": 7}, 17, True),
                                     ({"prompt_tokens": 0, "completion_tokens": 0}, 0, True), ({}, 0, False)):
            parsed = _OpenAIProvider._extract_usage({"usage": usage})
            self.assertEqual((parsed.total_tokens, getattr(parsed, "accounting_complete", True)), (total, valid))
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            for raw in ({}, {"unrelated": 0}, {"total_tokens": 0}):
                _record(root, "main", "obs_prompt", raw)
            rows, _ = read_run_calls(root)
            self.assertEqual([r.get("accounting_complete", True) for r in rows], [False, False, True])
            self.assertEqual(collect_run_accounting(root)["usage"]["requests"], 3)

    def test_independent_role_attempts_and_invalid_archived_model(self):
        from scripts.migrate_run_usage import migrate
        from evoab.apps.workbench.direct_trace import build
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            _record(root, "worker", "agent", {"total_tokens": 100}, role_run="001_worker")
            role = root / "roles/002_worker"
            _write_jsonl(role / "direct/calls.jsonl", [{"index": 1, "attempts": [{"attempt": 1, "usage": {"total_tokens": 15}}]}])
            meta = root / "q0/sessions/s/api/a/attempt_0/meta.json"
            meta.parent.mkdir(parents=True)
            meta.write_text('{"model":17,"usage":{"total_tokens":18}}')
            self.assertEqual((migrate(root), migrate(root)), (2, 0))
            info = collect_run_accounting(root)
            self.assertFalse(info["usage_complete"])
            self.assertEqual(info["usage_by_source"]["roles"]["total_tokens"], 115)
            self.assertEqual(info["usage"]["total_tokens"], 133)
            self.assertEqual(build(role)["calls"][0]["usage"]["total_tokens"], 15)
            with (root / LLM_CALLS_FILE).open("ab") as stream:
                stream.write(b'{"phase":')
            self.assertIsNone(build(role)["calls"][0]["usage"])
            self.assertEqual(collect_run_accounting(root)["usage"]["total_tokens"], 133)

    def test_verifier_receipt_survives_loss_of_its_process_before_the_verdict(self):
        from evoab.records.artifacts.trajectory import append_verification
        from evoab.records.artifacts.usage import open_call_ledger
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            _record(root, "main", "agent", {"total_tokens": 8})
            _write_jsonl(root / TRAJECTORY, [{"type": "run_summary", "event_seq": 1,
                "summary": {"config": {}, "verification": {"request_id": "v", "status": "pending"}}},
                {"type": "SessionClosed", "event_seq": 2, "accepted": True}])
            def storage(path, mode, **options):
                if mode == "a+b":
                    raise PermissionError("ledger offline")
                return open_call_ledger(path, mode, **options)
            with patch("evoab.records.artifacts.usage.open_call_ledger", side_effect=storage), self.assertLogs(level="ERROR"):
                _record(root, "verifier", "verifier", {"total_tokens": 6})
            with patch("evoab.records.artifacts.usage._pending_calls", {}):
                self.assertFalse(collect_run_accounting(root)["usage_complete"])
                append_verification(root / TRAJECTORY, {"request_id": "v", "status": "completed"})
                self.assertFalse(collect_run_accounting(root)["usage_complete"])
            rows = [json.loads(line) for line in (root / TRAJECTORY).read_text().splitlines()]
            self.assertEqual([r["event_seq"] for r in rows], [1, 2, 3, 4])
            self.assertEqual(rows[-2]["type"], "verification_accounting_pending")
            self.assertNotIn("usage", rows[-2])
            self.assertTrue(collect_run_accounting(root)["usage_complete"])
            with patch("evoab.records.artifacts.trajectory.verification_pending_receipts", side_effect=PermissionError("trajectory offline")):
                partial = collect_run_accounting(root)
            self.assertEqual(partial["usage"]["total_tokens"], 14)
            self.assertFalse(partial["usage_complete"])

    def test_one_bad_counter_keeps_the_vlm_prediction(self):
        response = SimpleNamespace(raise_for_status=lambda: None, json=lambda: {
            "choices": [{"message": {"content": '{"targets":["blue cup"]}'}}],
            "usage": {"prompt_tokens": json.loads("1e309"), "completion_tokens": 7}})
        cfg = AutoPromptConfig(enabled=True, strategy="vlm", vlm_base_url="http://fixture.invalid/v1",
                               vlm_model="test", vlm_api_key_env="TEST_OBS_KEY", include_first_frame=False)
        with tempfile.TemporaryDirectory() as name, patch.dict(os.environ, {"TEST_OBS_KEY": "offline"}), \
                patch("evoab.envs.observation.toolpackage.prompts.httpx.post", return_value=response):
            root = Path(name)
            pipeline = ObservationPipeline(ObservationPipelineConfig(auto_prompt=cfg, plugins=[]),
                                           accounting_dir=root, processors=[])
            try:
                self.assertEqual([t.prompt for t in pipeline.ensure_targets("test", "test")], ["blue cup"])
            finally:
                pipeline.close()
            info = collect_run_accounting(root)
            self.assertFalse(info["usage_complete"])
            self.assertEqual((info["usage"]["requests"], info["usage"]["output_tokens"]), (1, 7))

    def test_partial_artifacts_and_truncated_ledger_migrate_independently(self):
        from contextlib import redirect_stderr
        from scripts.migrate_run_usage import migrate
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            for index, data in enumerate(("{", '{"usage":{"total_tokens":18}}', '{"usage":{"total_tokens":24}}')):
                path = root / f"q0/sessions/s/api/a/attempt_{index}/meta.json"
                path.parent.mkdir(parents=True)
                path.write_text(data)
            _record(root, "main", "agent", {"total_tokens": 18})
            path = root / LLM_CALLS_FILE
            with path.open("ab") as out:
                out.write(b'{"usage":')
            errors = io.StringIO()
            with redirect_stderr(errors):
                self.assertEqual((migrate(root), migrate(root)), (2, 0))
            self.assertIn("attempt_0/meta.json", errors.getvalue())
            self.assertIn(b'{"usage":\n', path.read_bytes())
            info = collect_run_accounting(root)
            self.assertFalse(info["usage_complete"])
            self.assertEqual((info["usage"]["requests"], info["usage"]["total_tokens"]), (2, 42))

    def test_direct_archive_retains_attempt_ids_without_duplicate_totals(self):
        from evoab.apps.workbench.direct_trace import build
        from scripts.migrate_run_usage import migrate
        for already_migrated in (False, True):
            with self.subTest(already_migrated=already_migrated), tempfile.TemporaryDirectory() as name:
                root = Path(name)
                _write_jsonl(root / "direct/calls.jsonl", [{"index": 1, "attempts": [
                    {"attempt": 1, "usage": {"total_tokens": 15}}, {"attempt": 2}]}])
                (root / "result.json").write_text(json.dumps({"usage_by_source": {"direct": {"requests": 1, "total_tokens": 15}}}))
                if already_migrated:
                    _write_jsonl(root / LLM_CALLS_FILE, [{"phase": "direct", "role": "unattributed",
                                                          "usage": {"requests": 1, "total_tokens": 15}, "origin": "archived"}])
                self.assertIsNone(build(root)["calls"][0]["attempts"][0]["usage"])
                self.assertEqual((migrate(root), migrate(root)), (1, 0))
                trace = build(root)
                self.assertEqual(trace["calls"][0]["attempts"][0]["usage"]["total_tokens"], 15)
                self.assertIsNone(trace["calls"][0]["attempts"][1]["usage"])
                self.assertIsNone(trace["totals"]["total_tokens"])
                self.assertEqual(collect_run_accounting(root)["usage"]["total_tokens"], 15)

    def test_interrupted_session_end_and_pending_verifier_receipts(self):
        from evoab.records.artifacts.usage import pending_verifier_calls
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            _write_jsonl(root / TRAJECTORY, [{"type": "SessionOpened", "timestamp": 100},
                                             {"type": "SessionEnd", "timestamp": 108}])
            self.assertEqual(collect_run_timing(root)["agent_s"], 8)
            self.assertEqual(collect_run_timing(root, finalize_started_at=106)["agent_s"], 6)
            with patch("evoab.records.artifacts.usage.open_call_ledger", side_effect=OSError("disk full")), \
                    self.assertLogs(level="ERROR"):
                _record(root, "verifier", "verifier", {"total_tokens": 9})
                receipts = pending_verifier_calls(root)
                self.assertEqual(len(receipts), 1)
            with (root / TRAJECTORY).open("a") as out:
                out.write(json.dumps({"type": "verification_completed", "verification": {"pending_call_ids": receipts}}) + "\n")
            # Another process sees the durable verdict before the original process can retry.
            with patch("evoab.records.artifacts.usage._pending_calls", {}):
                self.assertFalse(collect_run_accounting(root)["usage_complete"])
            info = collect_run_accounting(root)
            self.assertTrue(info["usage_complete"])
            self.assertEqual(info["usage"]["total_tokens"], 9)

    def test_model_client_default_sdk_transport_handles_httpx2_and_endpoint_fallback(self):
        """Exercise the real unmocked nanobot + AsyncOpenAI client (httpx and httpx2) over local HTTP."""
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        import threading
        from nanobot.config.schema import Config
        from openai import DefaultAsyncHttpxClient
        from evoab.agent.models.catalog import ModelClient
        from evoab.records.artifacts.usage import read_run_calls

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                return

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length) or b"{}")
                if self.path.rstrip("/").endswith("/responses"):
                    body = json.dumps({"error": {"message": "responses unsupported"}}).encode()
                    self.send_response(404)
                    self.send_header("Content-Type", "application/json")
                elif payload.get("stream"):
                    chunks = [
                        {"id": "chatcmpl-stream-1", "object": "chat.completion.chunk", "created": 1,
                         "model": "stub-model", "choices": [{"index": 0, "delta": {"content": "ok"}, "finish_reason": None}]},
                        {"id": "chatcmpl-stream-1", "object": "chat.completion.chunk", "created": 1,
                         "model": "stub-model", "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                         "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30,
                                   "completion_tokens_details": {"reasoning_tokens": 17}}},
                    ]
                    body = ("".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n").encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                else:
                    body = json.dumps({
                        "id": "chatcmpl-local-1",
                        "object": "chat.completion",
                        "created": 1,
                        "model": "stub-model",
                        "choices": [{"index": 0, "finish_reason": "stop",
                                     "message": {"role": "assistant", "content": "ok"}}],
                        "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30,
                                  "completion_tokens_details": {"reasoning_tokens": 17}},
                    }).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        clean_env = {k: v for k, v in os.environ.items()
                     if k.lower() not in {"http_proxy", "https_proxy", "all_proxy"}}
        try:
            cfg = Config.model_validate({
                "providers": {
                    "custom-local": {
                        "api_key": "test-key",
                        "api_base": f"http://127.0.0.1:{port}/v1",
                        "api": {"supported_apis": ["responses", "chat_completions"], "preferred_api": "responses"},
                    },
                },
                "model_presets": {
                    "local-stub": {"provider": "custom-local", "model": "stub-model", "max_tokens": 64},
                },
            })
            # Exercise both nanobot's cloud default (http_client=None -> AsyncOpenAI DefaultAsyncHttpxClient,
            # which uses httpx2 on openai>=3) and nanobot's local httpx.AsyncClient path.
            for is_local in (False, True):
                with self.subTest(is_local=is_local), tempfile.TemporaryDirectory() as name, \
                        patch.dict(os.environ, clean_env, clear=True), \
                        patch("evoab.agent.models.catalog.load_config", return_value=cfg), \
                        patch("nanobot.llm_usage.service.record_llm_call"):
                    root = Path(name)
                    client = ModelClient("local-stub")
                    client._provider._is_local = is_local
                    try:
                        with llm_call_scope(root, role="main", phase="direct", preset="local-stub"):
                            comp = client.complete([{"role": "user", "content": "ping"}])
                            streamed = client._loop.run_until_complete(
                                client._provider.chat_stream_with_retry(
                                    messages=[{"role": "user", "content": "ping"}],
                                    model="stub-model",
                                    max_tokens=64,
                                )
                            )
                        if not is_local:
                            self.assertIsInstance(client._provider._client._client, DefaultAsyncHttpxClient)
                    finally:
                        client.close()
                    self.assertIsNone(comp.error)
                    self.assertEqual((comp.finish_reason, comp.content), ("stop", "ok"))
                    self.assertEqual((streamed.finish_reason, streamed.content), ("stop", "ok"))
                    calls, intact = read_run_calls(root, check_measurements=False)
                    self.assertTrue(intact)
                    self.assertEqual(len(calls), 4)
                    self.assertEqual((calls[0]["error_kind"], calls[0]["error_status_code"]), ("endpoint_fallback", 404))
                    self.assertEqual((calls[1]["finish_reason"], calls[1]["stream"]), ("stop", False))
                    self.assertTrue(calls[1].get("accounting_complete", True))
                    self.assertEqual(calls[1]["usage"]["reasoning_tokens"], 17)
                    self.assertEqual(calls[1]["usage"]["total_tokens"], 30)
                    self.assertEqual((calls[2]["error_kind"], calls[2]["error_status_code"]), ("endpoint_fallback", 404))
                    self.assertEqual((calls[3]["finish_reason"], calls[3]["stream"]), ("stop", True))
                    self.assertTrue(calls[3].get("accounting_complete", True))
                    self.assertEqual(calls[3]["usage"]["reasoning_tokens"], 17)
                    self.assertEqual(calls[3]["usage"]["total_tokens"], 30)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
