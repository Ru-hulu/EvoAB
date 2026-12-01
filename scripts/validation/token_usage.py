#!/usr/bin/env python3
"""Offline checks for automatic per-run token usage accounting."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evoab.agent.act.action.runner import DirectConfig, DirectPolicy
from evoab.agent.contracts import AgentResult
from evoab.apps.workbench.runs import USAGE_CACHE, collect_usage, summarize_run, usage_totals
from evoab.apps.workbench.trace import _usage as trace_usage
from evoab.envs.observation.toolpackage.config import (
    AutoPromptConfig,
    ObservationPipelineConfig,
    TargetsConfig,
)
from evoab.envs.observation.toolpackage.pipeline import ObservationPipeline
from evoab.envs.observation.toolpackage.prompts import resolve_targets, resolve_targets_with_metadata
from evoab.records.artifacts.records import RunRecord, RunResult
from evoab.records.artifacts.run import build_run_result
from evoab.records.artifacts.trajectory import TRAJECTORY, encode_event
from evoab.records.artifacts.usage import (
    USAGE_KEYS,
    add_usage,
    collect_run_usage,
    empty_usage,
    normalize_usage,
    sum_usages,
)
from evoab.servers.verifier.model import evaluate as evaluate_verifier


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _write_sealed_run(run_dir: Path, *, usage: dict | None = None, model: str = "test-model") -> None:
    summary = {
        "config": {"integration": "calvin", "agent_backend": "native", "model": model, "task": "open_drawer"},
        "elapsed_s": 12.3,
        "agent_finished": True,
        "stop_reason": None,
        "turns_used": 2,
    }
    if usage is not None:
        summary["usage"] = usage
    with (run_dir / TRAJECTORY).open("w", encoding="utf-8") as handle:
        handle.write(encode_event({"type": "run_summary", "event_seq": 1, "timestamp": 100.0, "summary": summary}))
        handle.write(encode_event({
            "type": "SessionClosed", "event_seq": 2, "timestamp": 101.0,
            "task_success": True, "accepted": True, "failure_category": None,
        }))


class UsageHelpersTests(unittest.TestCase):
    def test_normalize_and_sum_across_provider_shapes(self):
        openai_raw = {
            "prompt_tokens": 1200,
            "completion_tokens": 300,
            "prompt_tokens_details": {"cached_tokens": 400},
            "completion_tokens_details": {"reasoning_tokens": 120},
            "total_tokens": 1500,
        }
        nanobot_obj = SimpleNamespace(
            input_tokens=500,
            output_tokens=100,
            cache_read_tokens=200,
            reasoning_tokens=40,
            total_tokens=600,
        )
        n1 = normalize_usage(openai_raw)
        n2 = normalize_usage(nanobot_obj)
        self.assertEqual(n1, {
            "requests": 1, "input_tokens": 1200, "cached_input_tokens": 400,
            "output_tokens": 300, "reasoning_tokens": 120, "total_tokens": 1500,
        })
        self.assertEqual(n2, {
            "requests": 1, "input_tokens": 500, "cached_input_tokens": 200,
            "output_tokens": 100, "reasoning_tokens": 40, "total_tokens": 600,
        })
        total = sum_usages([openai_raw, nanobot_obj])
        self.assertEqual(total, {
            "requests": 2, "input_tokens": 1700, "cached_input_tokens": 600,
            "output_tokens": 400, "reasoning_tokens": 160, "total_tokens": 2100,
        })
        zero = normalize_usage({"requests": 0, "input_tokens": 0, "output_tokens": 0})
        self.assertEqual(zero, empty_usage())
        # Booleans must never be treated as integer token counts.
        self.assertEqual(normalize_usage({"input_tokens": True, "output_tokens": False}), empty_usage())

    def test_trace_usage_reads_top_level_reasoning_tokens(self):
        parsed = trace_usage({
            "usage": {
                "input_tokens": 100,
                "cached_input_tokens": 20,
                "output_tokens": 50,
                "reasoning_tokens": 15,
                "total_tokens": 150,
            }
        })
        self.assertEqual(parsed, {"input": 100, "cached": 20, "output": 50, "reasoning": 15, "total": 150})


class PerRunAggregationTests(unittest.TestCase):
    def test_native_agent_mixed_mode_no_double_count_and_invalidates_stale_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "calvin_native_1000_abcd1234"
            run_dir.mkdir()
            # Mixed [tools, action]: agent/rounds.jsonl holds model calls; direct/calls.jsonl has no attempts.
            _write_jsonl(run_dir / "agent" / "rounds.jsonl", [
                {"iteration": 1, "usage": {"input_tokens": 1000, "cached_input_tokens": 300, "output_tokens": 120, "reasoning_tokens": 30, "total_tokens": 1120}},
                {"iteration": 2, "usage": {"input_tokens": 1500, "cached_input_tokens": 800, "output_tokens": 80, "reasoning_tokens": 10, "total_tokens": 1580}},
            ])
            _write_jsonl(run_dir / "direct" / "calls.jsonl", [
                {"index": 1, "start_step": 0, "tool": "emit_eef_actions", "targets": [[0, 0, 0, 1, 0, 0, 0, 0]], "executed": [{"row": 0, "step": 1}]},
            ])
            # Simulate an old pre-fix run sealed without run_summary.usage and with an unversioned non-zero studio_usage.json cache.
            _write_sealed_run(run_dir, usage=None)
            (run_dir / USAGE_CACHE).write_text(json.dumps({
                "requests": 1, "input_tokens": 100, "cached_input_tokens": 0,
                "output_tokens": 10, "reasoning_tokens": 0, "total_tokens": 110,
            }), encoding="utf-8")

            totals, by_source = collect_run_usage(run_dir)
            self.assertEqual(list(by_source), ["agent"])
            self.assertEqual(totals, {
                "requests": 2, "input_tokens": 2500, "cached_input_tokens": 1100,
                "output_tokens": 200, "reasoning_tokens": 40, "total_tokens": 2700,
            })
            self.assertEqual(collect_usage(run_dir), totals)

            summary = summarize_run(run_dir)
            assert summary is not None
            self.assertEqual(summary["usage"], totals)
            agg = usage_totals([summary])
            self.assertEqual(agg["overall"]["total_tokens"], 2700)
            self.assertEqual(agg["overall"]["requests"], 2)

    def test_all_sources_aggregated_cleanly(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run_multi"
            run_dir.mkdir()
            # 1. Entry native agent
            _write_jsonl(run_dir / "agent" / "rounds.jsonl", [
                {"iteration": 1, "usage": {"input_tokens": 400, "cached_input_tokens": 50, "output_tokens": 60, "total_tokens": 460}},
            ])
            # 2. Delegated roles: one native agent, one stateless direct, one report-only fallback
            _write_jsonl(run_dir / "roles" / "001_worker" / "agent" / "rounds.jsonl", [
                {"iteration": 1, "usage": {"input_tokens": 200, "output_tokens": 40, "total_tokens": 240}},
            ])
            _write_jsonl(run_dir / "roles" / "002_ctrl" / "direct" / "calls.jsonl", [
                {"index": 1, "attempts": [
                    {"attempt": 1, "usage": {"input_tokens": 150, "cached_input_tokens": 25, "output_tokens": 30, "total_tokens": 180}},
                    {"attempt": 2, "usage": {"input_tokens": 160, "cached_input_tokens": 25, "output_tokens": 35, "total_tokens": 195}},
                ]},
            ])
            report_dir = run_dir / "roles" / "003_mock"
            report_dir.mkdir(parents=True)
            (report_dir / "report.json").write_text(json.dumps({
                "role": "mock",
                "usage": {"requests": 1, "input_tokens": 100, "cached_input_tokens": 0, "output_tokens": 20, "reasoning_tokens": 5, "total_tokens": 120},
            }), encoding="utf-8")
            # 3. VLA ChunkReviewer
            review_dir = run_dir / "actor_sessions" / "sess1"
            review_dir.mkdir(parents=True)
            (review_dir / "00.review-00.json").write_text(json.dumps({
                "finish_reason": "tool_calls",
                "usage": {"input_tokens": 300, "cached_input_tokens": 100, "output_tokens": 50, "reasoning_tokens": 10, "total_tokens": 350},
            }), encoding="utf-8")
            # 4. Observation ToolPackage VLM auto-prompt
            obs_dir = run_dir / "obs_toolpackage"
            obs_dir.mkdir(parents=True)
            (obs_dir / "targets.json").write_text(json.dumps({
                "prompt_usage": {
                    "strategy": "vlm", "model": "vlm-x", "requests": 1,
                    "input_tokens": 250, "cached_input_tokens": 0, "output_tokens": 45,
                    "reasoning_tokens": 0, "total_tokens": 295,
                },
                "targets": [],
            }), encoding="utf-8")

            totals, by_source = collect_run_usage(run_dir)
            self.assertEqual(set(by_source), {"agent", "roles", "reviewer", "obs_prompt"})
            self.assertEqual(by_source["roles"]["requests"], 4)
            self.assertEqual(by_source["roles"]["total_tokens"], 240 + 180 + 195 + 120)
            self.assertEqual(totals, {
                "requests": 1 + 4 + 1 + 1,
                "input_tokens": 400 + 200 + 150 + 160 + 100 + 300 + 250,
                "cached_input_tokens": 50 + 25 + 25 + 100,
                "output_tokens": 60 + 40 + 30 + 35 + 20 + 50 + 45,
                "reasoning_tokens": 5 + 10,
                "total_tokens": 460 + 240 + 180 + 195 + 120 + 350 + 295,
            })

            # Finalized run_summary takes precedence in summarize_run without needing to rescan.
            _write_sealed_run(run_dir, usage=totals)
            summary = summarize_run(run_dir)
            assert summary is not None
            self.assertEqual(summary["usage"], totals)
            record = RunRecord.open(run_dir)
            self.assertEqual(record.result["usage"], totals)

    def test_build_run_result_and_run_result_usage_property(self):
        args = SimpleNamespace(
            integration="calvin", agent_backend="native", model="preset-a", task="open_drawer",
            instruction="open drawer", max_turns=10, episode_timeout_s=60, reasoning_effort="low",
            telemetry="off",
        )
        outcome = SimpleNamespace(success=True, accepted=True, retryable=False, failure_category=None, metadata={})
        agent_res = AgentResult(success=True, message="done", turns_used=1, usage={"requests": 1, "input_tokens": 10, "output_tokens": 5, "total_tokens": 15})
        usage = normalize_usage(agent_res.usage)
        rec = build_run_result(
            args, agent_result=agent_res, error_msg=None, elapsed_s=1.0, outcome=outcome,
            usage=usage, usage_by_source={"agent": usage},
        )
        self.assertEqual(set(rec["usage"]), set(USAGE_KEYS))
        self.assertEqual(rec["usage"]["total_tokens"], 15)
        self.assertEqual(rec["usage_by_source"]["agent"]["total_tokens"], 15)
        rr = RunResult(Path("."), rec, 0)
        self.assertEqual(rr.usage["total_tokens"], 15)


class DirectPolicyAndObsAndVerifierUsageTests(unittest.TestCase):
    def test_direct_policy_tracks_cached_and_reasoning_tokens(self):
        with tempfile.TemporaryDirectory() as tmp:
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
            from PIL import Image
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
                    return SimpleNamespace(
                        execution_status="completed", feedback={}, snapshot=None,
                        state=ep.state,
                    )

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
                    return SimpleNamespace(
                        content="", reasoning="", finish_reason="tool_calls", error=None,
                        started_at=1.0, latency_s=0.1,
                        tool_calls=[{"name": "emit_joint_actions", "arguments": {"actions": [[0.01, 0.01, 0.0]], "note": "ok"}}],
                        usage={"input_tokens": 500, "cached_input_tokens": 200, "output_tokens": 60, "reasoning_tokens": 25, "total_tokens": 560},
                    )

            policy = DirectPolicy(
                ep, _Model(), integration="calvin", instruction="test", output_dir=Path(tmp),
                config=DirectConfig(representation="joint_abs", min_horizon=1, max_horizon=2, history_length=1, history_stride=1, max_calls=1),
            )
            outcome = policy.run()
            self.assertEqual(outcome.usage, {
                "requests": 1, "input_tokens": 500, "cached_input_tokens": 200,
                "output_tokens": 60, "reasoning_tokens": 25, "total_tokens": 560,
            })
            totals, by_source = collect_run_usage(Path(tmp))
            self.assertEqual(totals, outcome.usage)
            self.assertEqual(list(by_source), ["direct"])

    def test_obs_toolpackage_vlm_prompt_usage_recorded_and_collected(self):
        class _FakeResp:
            def raise_for_status(self):
                return None

            def json(self):
                return {
                    "choices": [{"message": {"content": json.dumps({"targets": [{"label": "cup", "prompt": "blue cup"}]})}}],
                    "usage": {
                        "prompt_tokens": 800,
                        "completion_tokens": 45,
                        "prompt_tokens_details": {"cached_tokens": 120},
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
            self.assertEqual(meta["strategy"], "vlm")
            self.assertEqual(meta["requests"], 1)
            self.assertEqual(meta["input_tokens"], 800)
            self.assertEqual(meta["cached_input_tokens"], 120)
            self.assertEqual(meta["output_tokens"], 45)
            self.assertEqual(meta["reasoning_tokens"], 15)
            self.assertEqual(meta["total_tokens"], 845)

            # Existing resolve_targets() remains backwards compatible.
            compat = resolve_targets(
                task="pick_cup", instruction="Pick up the blue cup",
                targets_config=TargetsConfig(), auto_prompt=cfg,
            )
            self.assertEqual([t.prompt for t in compat], ["blue cup"])

            with tempfile.TemporaryDirectory() as tmp:
                run_dir = Path(tmp)
                pipeline = ObservationPipeline(
                    ObservationPipelineConfig(auto_prompt=cfg, plugins=[]),
                    archive_dir=run_dir / "obs_toolpackage",
                    processors=[],
                )
                try:
                    pipeline.ensure_targets("pick_cup", "Pick up the blue cup")
                    self.assertEqual(pipeline.status()["prompt_usage"]["total_tokens"], 845)
                    # Runtime target override must preserve recorded prompt usage.
                    pipeline.set_targets([{"label": "mug", "prompt": "blue mug"}])
                    persisted = json.loads((run_dir / "obs_toolpackage" / "targets.json").read_text(encoding="utf-8"))
                    self.assertEqual(persisted["prompt_usage"]["total_tokens"], 845)
                finally:
                    pipeline.close()
                totals, by_source = collect_run_usage(run_dir)
                self.assertEqual(list(by_source), ["obs_prompt"])
                self.assertEqual(totals["total_tokens"], 845)
                self.assertEqual(totals["cached_input_tokens"], 120)
                self.assertEqual(totals["reasoning_tokens"], 15)

    def test_verifier_records_batch_usage_and_skipped_zero_usage(self):
        skipped = evaluate_verifier(
            "verifier-preset", {}, {}, [], [], max_camera_groups=4, images_per_request=12, native_event_seq=1,
        )
        self.assertEqual(skipped["backend"], "skipped")
        self.assertEqual(skipped["usage"], empty_usage())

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
                    error=None,
                    content=json.dumps({"observations": "arm moved", "evidence": [2]}),
                    usage={"input_tokens": 900, "cached_input_tokens": 100, "output_tokens": 70, "reasoning_tokens": 20, "total_tokens": 970},
                ),
                SimpleNamespace(
                    error=None,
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
                    return next(replies)

                def close(self):
                    return None

            with patch("evoab.servers.verifier.model.ModelClient", _FakeClient):
                verdict = evaluate_verifier(
                    "verifier-preset", {"task": "open_drawer"}, {"task_success": True},
                    [], samples, max_camera_groups=1, images_per_request=1, native_event_seq=10,
                )
            self.assertEqual(verdict["backend"], "vlm")
            self.assertEqual(verdict["image_batches"], 2)
            self.assertEqual(verdict["usage"], {
                "requests": 2, "input_tokens": 2000, "cached_input_tokens": 300,
                "output_tokens": 160, "reasoning_tokens": 50, "total_tokens": 2160,
            })


class SessionFinalizeUsageTests(unittest.TestCase):
    def test_session_finalize_persists_entry_and_delegated_usage_in_trajectory(self):
        from scripts.validation.recipe_composition import assembled, config, delegation_recipe
        from evoab.agent.loop import NativeAgent
        from evoab.records.events.subscribers import EventJsonlSubscriber
        from evoab.session import Session

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = root / "run_001"
            recipe_path = root / "delegation.yaml"
            recipe_path.write_text(json.dumps(delegation_recipe().model_dump(mode="json")), encoding="utf-8")

            def fake_run_direct(agent, *, episode, integration, instruction, session_dir):
                del agent, episode, integration, instruction
                _write_jsonl(Path(session_dir) / "direct" / "calls.jsonl", [
                    {"index": 1, "attempts": [
                        {"attempt": 1, "usage": {"input_tokens": 300, "cached_input_tokens": 50, "output_tokens": 40, "reasoning_tokens": 10, "total_tokens": 340}},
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
                session._subscriptions.add(EventJsonlSubscriber(assembly.session_dir, artifacts=assembly.artifacts))
                # Entry agent wrote one round, then delegated to controller.
                _write_jsonl(assembly.session_dir / "agent" / "rounds.jsonl", [
                    {"iteration": 1, "usage": {"input_tokens": 700, "cached_input_tokens": 100, "output_tokens": 80, "reasoning_tokens": 20, "total_tokens": 780}},
                ])
                role_report = session._run_role("controller", "reach cup")
                self.assertEqual(role_report["usage"]["total_tokens"], 340)
                session._agent_result = AgentResult(success=True, message="done", turns_used=1)
                result = session.finish()
                assert result is not None
                expected = {
                    "requests": 2, "input_tokens": 1000, "cached_input_tokens": 150,
                    "output_tokens": 120, "reasoning_tokens": 30, "total_tokens": 1120,
                }
                self.assertEqual(result.usage, expected)
                self.assertEqual(result.record["usage_by_source"]["agent"]["total_tokens"], 780)
                self.assertEqual(result.record["usage_by_source"]["roles"]["total_tokens"], 340)
                reopened = RunRecord.open(assembly.session_dir)
                self.assertEqual(reopened.result["usage"], expected)
                summary = summarize_run(assembly.session_dir)
                assert summary is not None
                self.assertEqual(summary["usage"], expected)

    def test_legacy_q0_with_obs_rule_and_malformed_artifacts_and_vlm_hybrid_fallback(self):
        # 1. Legacy q0 run that also has rule-based obs_toolpackage/targets.json must still read q0 meta.json.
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
            self.assertEqual(collect_usage(run_dir)["total_tokens"], 450)
            self.assertEqual(collect_usage(run_dir)["requests"], 1)

            # Corrupted non-list attempts in direct/calls.jsonl must not crash collect_run_usage.
            _write_jsonl(run_dir / "direct" / "calls.jsonl", [{"index": 1, "attempts": 123}])
            totals, _ = collect_run_usage(run_dir)
            self.assertEqual(totals, empty_usage())

        # 2. Hybrid VLM auto-prompt returning malformed JSON after HTTP 200 retains spent token usage on rule fallback.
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
                    archive_dir=strict_dir / "obs_toolpackage",
                    processors=[],
                )
                try:
                    with self.assertRaises(ValueError):
                        pipeline.ensure_targets("pick_cup", "Pick up the blue cup")
                    self.assertFalse(pipeline.status()["targets_resolved"])
                    self.assertEqual(pipeline.status()["prompt_usage"]["total_tokens"], 322)
                    totals, _ = collect_run_usage(strict_dir)
                    self.assertEqual(totals["total_tokens"], 322)
                    self.assertEqual(totals["requests"], 1)
                finally:
                    pipeline.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
