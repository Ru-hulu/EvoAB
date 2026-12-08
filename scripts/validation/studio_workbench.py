"""Offline checks for Studio v2 custom instructions, sampled trace frames and static assets."""
from __future__ import annotations

import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

from evoab.apps.workbench import cli as wb_cli
from evoab.apps.workbench import direct_trace, launcher, runs, service, trace


class StudioWorkbenchTests(unittest.TestCase):
    def test_managed_benchmark_custom_instruction_validation_and_command(self):
        task = {
            "task": "libero_spatial/pick_bowl",
            "suite": "libero_spatial",
            "embodiment": "Panda",
            "instruction": "Pick up the black bowl and place it on the plate",
            "max_steps": 220,
        }
        fake_method = {
            "id": "tools",
            "label": "Tools",
            "agent": "native",
            "fixed_effort": None,
            "act": ["tools"],
            "roles": ["main"],
            "stateless": False,
            "agents": [{"id": "native"}],
        }
        fake_agent = SimpleNamespace(
            cli_flags=(),
            options=(),
            validate_preset=None,
            probe_preset=None,
        )

        req_custom = launcher.LaunchRequest(
            integration="libero",
            profile="default",
            task=task["task"],
            model="demo-preset",
            instruction="  Move the black bowl 8 cm right of the plate  ",
        )
        with (
            patch.object(launcher, "methods", return_value=(fake_method,)),
            patch.object(launcher, "agent_launch", return_value=fake_agent),
            patch.object(launcher.benchmarks, "launch_target", return_value=("libero_spatial", "pick_bowl")),
            patch.object(launcher.benchmarks, "task_info", return_value=task),
            patch.object(launcher, "resolve_run_recipe", return_value=SimpleNamespace(entry=SimpleNamespace(brain=SimpleNamespace(model_preset=None)), roles={})),
            patch("evoab.agent.models.catalog.presets", return_value=[{"name": "demo-preset"}]),
        ):
            resolved = launcher.validate(req_custom)
            self.assertEqual(resolved["task"], task["task"])

            # Still reject external episode fields on managed benchmarks.
            with self.assertRaisesRegex(ValueError, "managed Docker containers"):
                launcher.validate(launcher.LaunchRequest(
                    integration="libero", profile="default", task=task["task"],
                    model="demo-preset", env_url="http://127.0.0.1:9999",
                ))

            # Reject NUL byte or overly long instruction.
            with self.assertRaisesRegex(ValueError, "8192"):
                launcher.validate(launcher.LaunchRequest(
                    integration="libero", profile="default", task=task["task"],
                    model="demo-preset", instruction="bad\x00instruction",
                ))

            # Verify launch() passes --instruction for custom instructions and omits it for default.
            captured = []
            clean_env = {k: v for k, v in os.environ.items() if k not in ("EVOAB_VERIFIER_URL", "EVOAB_VERIFIER_MODEL")}
            with TemporaryDirectory() as tmp, patch.dict(os.environ, clean_env, clear=True):
                root = Path(tmp)
                with patch.object(launcher.jobs, "start", side_effect=lambda cmd, rec, **kw: captured.append((cmd, kw)) or 1):
                    launcher.launch(req_custom, task, root)
                    req_default = launcher.LaunchRequest(
                        integration="libero", profile="default", task=task["task"],
                        model="demo-preset", instruction=task["instruction"],
                    )
                    launcher.launch(req_default, task, root)
                    req_opt_out = launcher.LaunchRequest(
                        integration="libero", profile="default", task=task["task"],
                        model="demo-preset", instruction="Move the black bowl 8 cm right of the plate",
                        verifier_model="none",
                    )
                    # validate() must accept verifier_model="none" as an opt-out sentinel.
                    launcher.validate(req_opt_out)
                    with patch.dict(os.environ, {
                        "EVOAB_VERIFIER_MODEL": "judge-preset",
                        "EVOAB_VERIFIER_URL": "http://127.0.0.1:9998",
                    }):
                        launcher.launch(req_opt_out, task, root)

            cmd_custom, meta_custom = captured[0]
            self.assertIn("--instruction", cmd_custom)
            self.assertEqual(cmd_custom[cmd_custom.index("--instruction") + 1], "Move the black bowl 8 cm right of the plate")
            self.assertIn("--verifier-model", cmd_custom)
            self.assertEqual(cmd_custom[cmd_custom.index("--verifier-model") + 1], "demo-preset")
            self.assertTrue(meta_custom["custom_instruction"])
            self.assertEqual(meta_custom["verifier_model"], "demo-preset")
            self.assertEqual(meta_custom["default_instruction"], task["instruction"])
            self.assertEqual(meta_custom["instruction"], "Move the black bowl 8 cm right of the plate")

            cmd_default, meta_default = captured[1]
            self.assertNotIn("--instruction", cmd_default)
            self.assertNotIn("--verifier-model", cmd_default)
            self.assertFalse(meta_default["custom_instruction"])
            self.assertIsNone(meta_default["verifier_model"])

            cmd_opt_out, meta_opt_out = captured[2]
            self.assertIn("--instruction", cmd_opt_out)
            self.assertNotIn("--verifier-model", cmd_opt_out)
            self.assertTrue(meta_opt_out["custom_instruction"])
            self.assertIsNone(meta_opt_out["verifier_model"])
            self.assertNotIn("EVOAB_VERIFIER_MODEL", meta_opt_out["env"])
            self.assertEqual(meta_opt_out["env"].get("EVOAB_VERIFIER_URL"), "http://127.0.0.1:9998")

    def test_workbench_cli_launch_accepts_instruction(self):
        parser = wb_cli.build_parser()
        args = parser.parse_args([
            "runs", "launch",
            "--benchmark", "libero",
            "--task", "libero_spatial/pick_bowl",
            "--instruction", "Place the bowl on the right side",
        ])
        self.assertEqual(args.instruction, "Place the bowl on the right side")

    def test_custom_instruction_benchmark_run_summarizes_as_unverified(self):
        with TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "libero_1796000000_abcd1234"
            run_dir.mkdir(parents=True)
            (run_dir / "result.json").write_text(json.dumps({
                "integration": "libero",
                "task_id": "libero_spatial/pick_bowl",
                "suite": "libero_spatial",
                "instruction": "Move the black bowl right of the plate",
                "task_success": None,
                "accepted": True,
                "elapsed_s": 28.4,
                "steps": 16,
                "episode_identity": {
                    "task": "Pick up the black bowl and place it on the plate",
                    "metadata": {"instruction": "Pick up the black bowl and place it on the plate"},
                },
            }), encoding="utf-8")
            (run_dir / "trajectory.jsonl").write_text(json.dumps({
                "type": "native_outcome",
                "outcome": {"task_success": None, "scene_outcome": {"task_success": False}, "native_steps": 16},
            }) + "\n", encoding="utf-8")

            summary = runs.summarize_run(run_dir)
            self.assertIsNotNone(summary)
            self.assertEqual(summary["status"], "unverified")
            self.assertTrue(summary["custom_instruction"])
            self.assertEqual(summary["default_instruction"], "Pick up the black bowl and place it on the plate")
            self.assertEqual(summary["instruction"], "Move the black bowl right of the plate")

    def test_sampled_images_and_telemetry_in_direct_and_agent_traces(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            # 1) Direct run with stride-sampled images (direct/frames.jsonl has empty images).
            d_run = root / "libero_pro_1796000001_11112222"
            (d_run / "direct").mkdir(parents=True)
            (d_run / "environment" / "images").mkdir(parents=True)
            img_a = d_run / "environment" / "images" / "agentview_0.png"
            img_w = d_run / "environment" / "images" / "wrist_0.png"
            Image.new("RGB", (32, 32), (20, 40, 60)).save(img_a)
            Image.new("RGB", (32, 32), (60, 40, 20)).save(img_w)
            (d_run / "direct" / "policy.json").write_text(json.dumps({
                "instruction": "Custom direct task",
                "control_hz": 20.0,
                "max_episode_steps": 220,
                "cameras": ["agentview", "wrist"],
            }), encoding="utf-8")
            (d_run / "deployment.json").write_text(json.dumps({
                "image": "evoab/libero-pro:env-abc123",
                "runtime": "libero_pro",
            }), encoding="utf-8")
            (d_run / "direct" / "frames.jsonl").write_text(
                json.dumps({"step": 0, "captured_at": 100.0, "proprio": {"ee_pos": [0.1, 0.2, 0.3], "gripper_closure": 0.0}, "images": {}}) + "\n"
                + json.dumps({"step": 1, "captured_at": 100.05, "proprio": {"ee_pos": [0.11, 0.2, 0.3], "gripper_closure": 0.1}, "images": {}}) + "\n",
                encoding="utf-8",
            )
            (d_run / "trajectory.jsonl").write_text(json.dumps({
                "type": "observation_sampled",
                "native_step": 0,
                "captured_at": 100.0,
                "snapshot_ref": str(d_run / "environment" / "artifacts" / "snap_0.json"),
                "image_paths": {
                    # Real managed runs record absolute paths in observation_sampled; trace must normalize them.
                    "agentview": str(img_a),
                    "wrist": "environment/images/wrist_0.png",
                },
            }) + "\n", encoding="utf-8")

            d_trace = direct_trace.build(d_run)
            self.assertEqual(d_trace["frames"][0]["images"]["agentview"], "environment/images/agentview_0.png")
            self.assertEqual(d_trace["frames"][1]["images"], {})
            self.assertEqual(d_trace["deployment"]["image"], "evoab/libero-pro:env-abc123")
            self.assertIn("reasoning_tokens", d_trace["totals"])
            self.assertIn("cached_input_tokens", d_trace["totals"])
            self.assertEqual(trace.run_file(d_run, "environment/images/agentview_0.png"), img_a)
            with self.assertRaises(PermissionError):
                trace.run_file(d_run, "../secret.png")

            # 2) Agent run with sampled frames & snapshot proprioception (no monitor_frames.jsonl).
            a_run = root / "libero_1796000002_33334444"
            (a_run / "environment" / "images").mkdir(parents=True)
            (a_run / "environment" / "artifacts").mkdir(parents=True)
            a_img = a_run / "environment" / "images" / "cam_0.png"
            Image.new("RGB", (32, 32), (10, 90, 20)).save(a_img)
            (a_run / "environment" / "artifacts" / "snap_0.json").write_text(json.dumps({
                "state": {"arms": {"default": {"control_pose": {"position": [0.2, -0.1, 0.85]}, "gripper": 0.9}}},
            }), encoding="utf-8")
            (a_run / "result.json").write_text(json.dumps({
                "instruction": "Custom agent task",
                "episode_identity": {
                    "task": "Default agent task",
                    "environment": {"control_frequency_hz": 20.0},
                },
            }), encoding="utf-8")
            (a_run / "monitor.json").write_text(json.dumps({
                "started_at": 200.0,
                "instruction": "Stale monitor instruction",
                "default_instruction": "Default agent task",
            }), encoding="utf-8")
            (a_run / "trajectory.jsonl").write_text(json.dumps({
                "type": "observation_sampled",
                "native_step": 0,
                "captured_at": 201.0,
                "snapshot_ref": "environment/artifacts/snap_0.json",
                "image_paths": {"agentview": "environment/images/cam_0.png"},
            }) + "\n", encoding="utf-8")

            a_trace = trace.build_trace(a_run)
            self.assertEqual(a_trace["instruction"], "Custom agent task")
            self.assertEqual(a_trace["default_instruction"], "Default agent task")
            self.assertEqual(a_trace["control_hz"], 20.0)
            self.assertEqual(len(a_trace["frames"]), 1)
            self.assertEqual(a_trace["frames"][0]["cameras"]["agentview"], "environment/images/cam_0.png")
            self.assertEqual(a_trace["frames"][0]["arms"]["default"]["position"], [0.2, -0.1, 0.85])

    def test_workbench_runs_memoizes_and_tolerates_catalog_errors(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for idx in ("11111111", "22222222"):
                run_dir = root / f"libero_179600000{idx[0]}_{idx}"
                run_dir.mkdir(parents=True)
                (run_dir / "result.json").write_text(json.dumps({
                    "integration": "libero",
                    "config": {"integration": "libero", "runtime_profile": "default"},
                    "task_id": "libero_spatial/pick_bowl",
                    "task_success": True,
                }), encoding="utf-8")

            # Run that already has both instruction and default_instruction should skip catalog lookup.
            complete_dir = root / "libero_1796000003_33333333"
            complete_dir.mkdir(parents=True)
            (complete_dir / "result.json").write_text(json.dumps({
                "integration": "libero",
                "config": {"integration": "libero", "runtime_profile": "default"},
                "task_id": "libero_spatial/other_task",
                "instruction": "Custom task",
                "task_success": None,
                "episode_identity": {"task": "Default task"},
            }), encoding="utf-8")

            wb = service.Workbench(root)
            calls: list[tuple[str, str, str]] = []

            def fake_task_info(integration: str, profile: str, task: str):
                calls.append((integration, profile, task))
                return {"instruction": "Pick up the bowl"}

            with patch.object(service.benchmarks, "task_info", side_effect=fake_task_info):
                listed = wb.runs()
            self.assertEqual(calls, [("libero", "default", "libero_spatial/pick_bowl")])
            by_short = {r["short_id"]: r for r in listed}
            self.assertEqual(by_short["11111111"]["instruction"], "Pick up the bowl")
            self.assertEqual(by_short["22222222"]["default_instruction"], "Pick up the bowl")

            with patch.object(service.benchmarks, "task_info", side_effect=RuntimeError("catalog offline")):
                degraded = wb.runs()
            self.assertEqual(len(degraded), 3)

    def test_prepared_episode_finalize_forwards_custom_benchmark_instruction(self):
        from evoab.envs.prepared_episode import Episode
        from evoab.runtime.episode import EpisodeControl

        seen: list[str | None] = []

        class _FakeEnv:
            uncertain = False

            def __init__(self):
                self.control = EpisodeControl()

            def attach_artifact_store(self, artifacts):
                return SimpleNamespace(mirror_ref=lambda _: None)

            def record(self, idx):
                return {"state": {"native_steps": 0, "state_version": 0, "ended": False, "arms": {}}}

            def finish(self, req, *, summary=""):
                seen.append(req.instruction)
                return {"outcome": {"task_success": None if req.instruction else False, "native_steps": 4}}

        desc = SimpleNamespace(
            integration="libero",
            task="Default task",
            metadata={"instruction": "Default task"},
            capabilities=(),
            environment=SimpleNamespace(metadata={}, max_episode_steps=220, cameras=()),
        )
        with TemporaryDirectory() as tmp:
            artifacts = SimpleNamespace(retain_images=True)
            ep_default = Episode(_FakeEnv(), desc, Path(tmp), artifacts=artifacts)
            ep_default.finalize(reason="agent_finished")

            ep_custom = Episode(_FakeEnv(), desc, Path(tmp), artifacts=artifacts)
            ep_custom.instruction = "Move bowl to the left"
            ep_custom.finalize(reason="agent_finished")

        self.assertEqual(seen, [None, "Move bowl to the left"])

    def test_independent_vlm_verifier_and_workbench_projection(self):
        from evoab.servers.verifier.model import evaluate as evaluate_verifier

        with TemporaryDirectory() as tmp:
            run_dir = Path(tmp).resolve() / "libero_1796000099_feed1234"
            (run_dir / "environment" / "images").mkdir(parents=True)
            img = run_dir / "environment" / "images" / "agentview_12.png"
            Image.new("RGB", (32, 32), (80, 120, 160)).save(img)

            sent_payloads: list[str] = []

            class _FakeClient:
                model = "vlm-judge"

                def __init__(self, preset):
                    self.preset = preset

                def complete(self, messages):
                    sent_payloads.append(messages[1]["content"][0]["text"])
                    return SimpleNamespace(
                        error=None,
                        latency_s=0.4,
                        content='```json\n{"result":"success","evidence":[4],"failure_reason":"Bowl is visibly moved left of plate.","lesson":"Visual check confirmed final placement."}\n```',
                    )

                def close(self):
                    return None

            samples = [{"event_seq": 4, "snapshot_ref": "snap_12.json", "native_step": 12, "image_paths": {"agentview": img}}]
            native = {"task_success": None, "scene_outcome": {"task_success": False}, "native_steps": 12}
            with patch("evoab.servers.verifier.model.ModelClient", _FakeClient):
                verdict = evaluate_verifier(
                    "judge-preset",
                    {"instruction": "Move bowl left of plate", "episode_identity": {"task": "Default task"}},
                    native,
                    [],
                    samples,
                    max_camera_groups=4,
                    images_per_request=12,
                    native_event_seq=6,
                    run_dir=run_dir,
                )
            self.assertEqual(verdict["result"], "success")
            self.assertEqual(verdict["verdict_source"], "vlm")
            self.assertEqual(verdict["backend"], "vlm")
            self.assertEqual(verdict["evidence"], [{"event_seq": 4, "snapshot_ref": "snap_12.json"}])
            self.assertNotIn("scene_outcome", sent_payloads[0])

            # Confirm VLM success payloads with null failure_reason / lesson are accepted cleanly.
            from evoab.servers.verifier.model import IndependentVerdict
            parsed_null = IndependentVerdict.model_validate_json(
                '{"result":"success","evidence":[4],"failure_reason":null,"lesson":null}'
            )
            self.assertEqual(parsed_null.failure_reason, "No failure observed.")
            self.assertEqual(parsed_null.lesson, "")
            with self.assertRaises(ValueError):
                IndependentVerdict.model_validate_json(
                    '{"result":"failure","evidence":[4],"failure_reason":null,"lesson":"try again"}'
                )

            # Persist trajectory with verification_completed and confirm Workbench projects VLM verdict & step link.
            events = [
                {
                    "type": "observation_sampled",
                    "event_seq": 4,
                    "native_step": 12,
                    "captured_at": 300.0,
                    "snapshot_ref": "snap_12.json",
                    "image_paths": {"agentview": str(img)},
                },
                {"type": "native_outcome", "event_seq": 6, "outcome": native},
                {
                    "type": "run_summary",
                    "event_seq": 7,
                    "summary": {
                        "integration": "libero",
                        "task_id": "libero_spatial/pick_bowl",
                        "instruction": "Move bowl left of plate",
                        "episode_identity": {"task": "Default task"},
                        "verification": {"request_id": "req-1", "status": "pending"},
                    },
                },
                {"type": "SessionClosed", "event_seq": 8, "task_success": None, "accepted": True, "failure_category": None},
                {
                    "type": "verification_completed",
                    "event_seq": 9,
                    "verification": {**verdict, "request_id": "req-1", "status": "completed"},
                },
            ]
            (run_dir / "trajectory.jsonl").write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")

            summary = runs.summarize_run(run_dir)
            self.assertIsNotNone(summary)
            self.assertEqual(summary["status"], "success")
            self.assertEqual(summary["verdict_source"], "vlm")
            self.assertTrue(summary["custom_instruction"])
            self.assertEqual(summary["verification"]["result"], "success")

            tr = trace.build_trace(run_dir)
            self.assertEqual(tr["ending"]["verification"]["evidence"][0]["native_step"], 12)
            self.assertEqual(tr["frames"][0]["event_seq"], 4)

    def test_interrupted_status_verifying_state_and_native_instruction_precedence(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()

            # 1) User-interrupted run reports status="interrupted" while preserving VLM verdict_source.
            int_dir = root / "libero_1796000101_aaaa1111"
            int_dir.mkdir(parents=True)
            int_summary = {
                "integration": "libero",
                "task_id": "libero_spatial/pick_bowl",
                "instruction": "Lift gripper 10cm",
                "error": "Interrupted by user (Ctrl-C)",
                "episode_identity": {"task": "Default task"},
                "verification": {"request_id": "r1", "status": "pending"},
            }
            (int_dir / "trajectory.jsonl").write_text("\n".join(json.dumps(e) for e in [
                {"type": "run_summary", "event_seq": 1, "summary": int_summary},
                {"type": "SessionClosed", "event_seq": 2, "task_success": None, "accepted": False},
                {"type": "verification_completed", "event_seq": 3, "verification": {
                    "request_id": "r1", "status": "completed", "backend": "vlm",
                    "verdict_source": "vlm", "result": "failure",
                }},
            ]) + "\n", encoding="utf-8")
            s_int = runs.summarize_run(int_dir)
            self.assertEqual(s_int["status"], "interrupted")
            self.assertEqual(s_int["verdict_source"], "vlm")
            self.assertFalse(s_int["verifying"])

            # 2) Pending verification with alive launch shows verifying=True & status="running"; dead launch does not.
            pend_dir = root / "calvin_1796000102_bbbb2222"
            pend_dir.mkdir(parents=True)
            pend_summary = {
                "integration": "calvin",
                "task_id": "open_drawer",
                "instruction": "Custom calvin task",
                "episode_identity": {"task": "Open the drawer"},
                "verification": {"request_id": "r2", "status": "pending"},
            }
            (pend_dir / "trajectory.jsonl").write_text("\n".join(json.dumps(e) for e in [
                {"type": "run_summary", "event_seq": 1, "summary": pend_summary},
                {"type": "SessionClosed", "event_seq": 2, "task_success": None, "accepted": True},
            ]) + "\n", encoding="utf-8")
            s_alive = runs.summarize_run(pend_dir, launch={"alive": True, "id": "job-1"})
            self.assertTrue(s_alive["verifying"])
            self.assertEqual(s_alive["status"], "running")
            s_dead = runs.summarize_run(pend_dir, launch={"alive": False, "id": "job-1"})
            self.assertFalse(s_dead["verifying"])
            self.assertEqual(s_dead["status"], "unverified")

            # 3) Authoritative container native instruction prevents false custom_instruction on LIBERO-10 prefixes.
            l10_dir = root / "libero_pro_1796000103_cccc3333"
            l10_dir.mkdir(parents=True)
            (l10_dir / "result.json").write_text(json.dumps({
                "integration": "libero_pro",
                "task_id": "libero_10/KITCHEN_SCENE6_put_the_yellow_and_white_mug_in_the_microwave_and_close_it",
                "instruction": "put the yellow and white mug in the microwave and close it",
                "task_success": False,
                "accepted": True,
                "episode_identity": {
                    "task": "put the yellow and white mug in the microwave and close it",
                    "metadata": {"instruction": "put the yellow and white mug in the microwave and close it"},
                },
            }), encoding="utf-8")
            (l10_dir / "monitor.json").write_text(json.dumps({
                "default_instruction": "KITCHEN SCENE6 put the yellow and white mug in the microwave and close it",
            }), encoding="utf-8")
            s_l10 = runs.summarize_run(l10_dir, launch={
                "default_instruction": "KITCHEN SCENE6 put the yellow and white mug in the microwave and close it",
                "custom_instruction": False,
            })
            self.assertFalse(s_l10["custom_instruction"])
            self.assertEqual(
                s_l10["default_instruction"],
                "put the yellow and white mug in the microwave and close it",
            )
            tr_l10 = trace.build_trace(l10_dir)
            self.assertEqual(
                tr_l10["default_instruction"],
                "put the yellow and white mug in the microwave and close it",
            )

            # 4) Nested finish inside run_program formats the inner finish status/summary instead of script args.
            ending = trace._ending(
                l10_dir,
                {"task_success": True},
                {"native_steps": 4},
                [{"index": 0, "calls": [], "complete": True}],
                [{
                    "round": 0,
                    "name": "run_program",
                    "arguments": {"script": "finish(status='success', summary='Done')"},
                    "nested": [{"name": "finish", "arguments": {"status": "success", "summary": "Placed bowl cleanly"}}],
                }],
                220,
                [],
            )
            self.assertTrue(any("Placed bowl cleanly" in line and "成功" in line for line in ending["chain"]))

            # 5) Interrupted in-process verification updates session result to failed/exit_code=1 before re-raising.
            from uuid import uuid4
            from evoab.servers.verifier.contracts import VerificationJob
            from evoab.session import RunResult, _run_post_seal_verification

            intr_dir = root / "libero_1796000104_dddd4444"
            intr_dir.mkdir(parents=True)
            req_id = uuid4()
            (intr_dir / "trajectory.jsonl").write_text("\n".join(json.dumps(e) for e in [
                {"type": "run_summary", "event_seq": 1, "summary": {
                    "integration": "libero",
                    "verification": {"request_id": str(req_id), "status": "pending", "preset": "judge"},
                }},
                {"type": "SessionClosed", "event_seq": 2, "task_success": None, "accepted": True},
            ]) + "\n", encoding="utf-8")
            job = VerificationJob.for_session(intr_dir, req_id)
            initial = RunResult(intr_dir, {"verification": {"request_id": str(req_id), "status": "pending"}}, 0)
            updates: list[RunResult] = []
            with (
                patch("evoab.servers.verifier.server.process_job", side_effect=KeyboardInterrupt()),
                self.assertRaises(KeyboardInterrupt),
            ):
                _run_post_seal_verification(
                    initial,
                    job,
                    SimpleNamespace(verifier_url=None, verifier_model="judge", verifier_timeout_s=30),
                    on_update=updates.append,
                )
            self.assertEqual(len(updates), 1)
            self.assertEqual(updates[0].exit_code, 1)
            self.assertEqual(updates[0].record["verification"]["status"], "failed")

            # 6) Failed in-process verification whose append_verification raises OSError keeps failed fallback (not pending).
            fail_dir = root / "libero_1796000105_eeee5555"
            fail_dir.mkdir(parents=True)
            req_id2 = uuid4()
            (fail_dir / "trajectory.jsonl").write_text("\n".join(json.dumps(e) for e in [
                {"type": "run_summary", "event_seq": 1, "summary": {
                    "integration": "libero",
                    "verification": {"request_id": str(req_id2), "status": "pending", "preset": "judge"},
                }},
                {"type": "SessionClosed", "event_seq": 2, "task_success": None, "accepted": True},
            ]) + "\n", encoding="utf-8")
            job2 = VerificationJob.for_session(fail_dir, req_id2)
            initial2 = RunResult(fail_dir, {"verification": {"request_id": str(req_id2), "status": "pending"}}, 0)
            with (
                patch("evoab.servers.verifier.server.process_job", side_effect=RuntimeError("boom")),
                patch("evoab.records.artifacts.trajectory.append_verification", side_effect=OSError("disk full")),
            ):
                res2 = _run_post_seal_verification(
                    initial2,
                    job2,
                    SimpleNamespace(verifier_url=None, verifier_model="judge", verifier_timeout_s=30),
                )
            self.assertEqual(res2.exit_code, 1)
            self.assertEqual(res2.record["verification"]["status"], "failed")

    def test_studio_serves_v2_shell_and_static_assets(self):
        from fastapi.testclient import TestClient
        from evoab.apps.studio.server import create_app

        with TemporaryDirectory() as tmp:
            app = create_app(Path(tmp))
            with TestClient(app) as client:
                home = client.get("/")
                self.assertEqual(home.status_code, 200)
                for asset in ("studio.css", "steps.js", "stage.js", "app.js"):
                    self.assertIn(f"/static/{asset}?v=", home.text)
                    res = client.get(f"/static/{asset}")
                    self.assertEqual(res.status_code, 200, asset)
                self.assertEqual(client.get("/static/layout.css").status_code, 200)


if __name__ == "__main__":
    unittest.main()
