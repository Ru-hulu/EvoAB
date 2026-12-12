"""Verify the tool-turn window at the HTTP boundary and through episode replay."""
from __future__ import annotations

import asyncio
import json
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import httpx
from openai import AsyncOpenAI

from episode_stop import EpisodeWire, FINISH, MOVE
from tool_composition import config
from evoab import AgentConfig, Session
from evoab.agent.client import OpenAIClient
from evoab.agent.context.tool_turn import (
    build_turn_messages,
    extract_turn_history_lines,
    format_robot_state_snapshot,
    latest_located_objects,
    latest_robot_state,
    parse_turn_reflection,
)
from evoab.envs.protocol.client import EnvironmentClient
from evoab.tools.scene.provider import tool_specs


def tool_response(*calls, content=None):
    tool_calls = [
        {
            "id": key,
            "type": "function",
            "function": {"name": name, "arguments": json.dumps(args)},
        }
        for key, (name, args) in calls
    ]
    payload = {
        "id": f"chatcmpl_{calls[0][0]}",
        "object": "chat.completion",
        "created": 1700000000,
        "model": "fixture",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": content, "tool_calls": tool_calls},
            "finish_reason": "tool_calls",
        }],
        "usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110},
    }
    return httpx.Response(200, json=payload)


class ToolContextTests(unittest.TestCase):
    def test_preserves_initial_reference_latest_turn_and_pending_recovery(self):
        task = {"role": "user", "content": [{"type": "text", "text": "Return to this pose"},
                                            {"type": "image_url", "image_url": {"url": "reference"}}]}
        initial = [task]
        correction = {"role": "user", "content": "Correct the tool arguments"}
        self.assertEqual(build_turn_messages(initial, [task, correction]), [task, correction])
        action = {"role": "assistant", "tool_calls": [{"id": "latest"}], "content": "Check the pose"}
        receipt = {"role": "tool", "tool_call_id": "latest", "content": "pose"}
        old = {"role": "assistant", "tool_calls": [{"id": "previous"}]}
        before = [task, old, {"role": "tool", "tool_call_id": "previous"}, action, receipt, correction]
        built = build_turn_messages(initial, before)
        self.assertEqual(built[0], task)
        self.assertEqual(built[1], {"role": "user", "content": "Turn history (intent and outcome analysis):\nT1 Intent: Check the pose"})
        self.assertEqual(built[2:], [action, receipt, correction])
        self.assertEqual(len(before), 6)

    def test_robot_state_embodiments_monotonic_update_and_persistence(self):
        task = {"role": "user", "content": "Pick up the mint green scissors by 10 cm."}
        initial = [task]
        # Absent before any state-bearing tool succeeds.
        self.assertIsNone(latest_robot_state(initial))
        self.assertEqual(build_turn_messages(initial, initial), initial)

        # Dual-arm X5 after move at step 12.
        move_receipt = {
            "role": "tool",
            "tool_call_id": "c1",
            "name": "move",
            "content": json.dumps({
                "call_ok": True,
                "state": {
                    "arms": {
                        "left": {
                            "control_pose": {"position": [-0.3, -0.2, 0.92], "quaternion": [0.707, 0.0, 0.0, 0.707]},
                            "joints": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                            "gripper": 1.0,
                            "gripper_command": 1.0,
                            "metadata": {"gripper_opening_m": 0.08881, "T_world_from_root": [[1, 0, 0, 0]]},
                        },
                        "right": {
                            "control_pose": {"position": [0.39, -0.02, 0.81], "quaternion": [0.64, -0.36, 0.44, 0.52]},
                            "joints": [-0.2, 1.9, 1.4, -0.6, 0.0, 0.0],
                            "gripper": 0.52,
                            "gripper_command": 0.59,
                            "metadata": {"gripper_opening_m": 0.04624},
                        },
                    },
                    "native_steps": 12,
                    "state_version": 12,
                    "ended": False,
                },
            }) + "\n2 image(s) from this call are attached in the next user message.",
        }
        # Historical view_env_state(step=0) must NOT roll back state_version 12.
        old_view_receipt = {
            "role": "tool",
            "tool_call_id": "c2",
            "name": "view_env_state",
            "content": json.dumps({
                "call_ok": True,
                "state": {
                    "arms": {
                        "left": {"control_pose": {"position": [-0.3, -0.2, 0.92], "quaternion": [0.707, 0, 0, 0.707]},
                                 "joints": [0.0] * 6, "gripper": 1.0, "gripper_command": 1.0, "metadata": {}},
                        "right": {"control_pose": {"position": [0.3, -0.2, 0.92], "quaternion": [0.707, 0, 0, 0.707]},
                                  "joints": [0.0] * 6, "gripper": 1.0, "gripper_command": 1.0, "metadata": {}},
                    },
                    "native_steps": 0,
                    "state_version": 0,
                    "ended": False,
                },
            }),
        }
        # Non-state locate turn + failed tool call must keep the step-12 robot_state slot.
        locate_call = {"role": "assistant", "tool_calls": [{"id": "c3"}]}
        locate_receipt = {
            "role": "tool",
            "tool_call_id": "c3",
            "name": "locate",
            "content": json.dumps({"call_ok": True, "method": "pixels", "geometry": {"valid_count": 4}}),
        }
        failed_view = {
            "role": "tool",
            "tool_call_id": "c4",
            "name": "view_env_state",
            "content": json.dumps({"call_ok": False, "error": "Requested cameras must be distinct"}),
        }
        frames = {"left": "x5_grasp_site", "right": "x5_grasp_site"}
        transcript = [
            task,
            {"role": "assistant", "tool_calls": [{"id": "c1"}]}, move_receipt,
            {"role": "assistant", "tool_calls": [{"id": "c2"}]}, old_view_receipt,
            locate_call, locate_receipt, failed_view,
        ]
        window = build_turn_messages(initial, transcript, arm_control_frames=frames)
        # initial [task] + latest tool batch [locate_call, locate_receipt, failed_view] + trailing ephemeral user
        self.assertEqual(len(window), 5)
        self.assertEqual(window[:4], [task, locate_call, locate_receipt, failed_view])
        rs = json.loads(window[-1]["content"][0]["text"])["robot_state"]
        self.assertEqual(set(rs), {"initial_pose", "now_pose"})
        init_pose, slot = rs["initial_pose"], rs["now_pose"]
        self.assertNotIn("frame", init_pose)
        self.assertEqual((init_pose["step"], init_pose["state_version"], init_pose["source"]), (0, 0, "view_env_state"))
        self.assertNotIn("frame", slot)
        self.assertEqual(slot["step"], 12)
        self.assertEqual(slot["state_version"], 12)
        self.assertEqual(slot["source"], "move")
        self.assertNotIn("base", slot)
        self.assertNotIn("torso", slot)
        self.assertEqual(slot["arms"]["right"]["control_frame"], "x5_grasp_site")
        self.assertEqual(slot["arms"]["right"]["pose"]["position_m"], [0.39, -0.02, 0.81])
        self.assertEqual(slot["arms"]["right"]["gripper"]["opening_m"], 0.04624)
        self.assertNotIn("T_world_from_root", slot["arms"]["left"])

        # Delegated mid-episode role starts with Episode Step-0 initial_pose and live Step-12 now_pose.
        step0 = format_robot_state_snapshot(
            {
                "arms": {"right": {"control_pose": {"position": [0.3, -0.2, 0.92], "quaternion": [1, 0, 0, 0]}, "joints": [0.0] * 6, "gripper": 1.0}},
                "native_steps": 0, "state_version": 0,
            },
            arm_control_frames={"right": "x5_grasp_site"},
            source="initial",
        )
        step12 = format_robot_state_snapshot(
            {
                "arms": {"right": {"control_pose": {"position": [0.39, -0.02, 0.81], "quaternion": [1, 0, 0, 0]}, "joints": [0.1] * 6, "gripper": 0.5}},
                "native_steps": 12, "state_version": 12,
            },
            arm_control_frames={"right": "x5_grasp_site"},
            source="delegation_start",
        )
        deleg_window = build_turn_messages(initial, initial, initial_robot_state=step0, current_robot_state=step12)
        deleg_rs = json.loads(deleg_window[-1]["content"][0]["text"])["robot_state"]
        self.assertEqual(deleg_rs["initial_pose"]["step"], 0)
        self.assertEqual(deleg_rs["initial_pose"]["source"], "initial")
        self.assertEqual(deleg_rs["now_pose"]["step"], 12)
        self.assertEqual(deleg_rs["now_pose"]["source"], "delegation_start")

        # Single-arm embodiment without joints or opening_m omits empty optional fields.
        single_arm = [{
            "role": "tool", "tool_call_id": "s1", "name": "view_env_state",
            "content": json.dumps({
                "call_ok": True,
                "state": {
                    "arms": {"arm": {
                        "control_pose": {"position": [0.1, 0.2, 0.3], "quaternion": [1.0, 0.0, 0.0, 0.0]},
                        "joints": [], "gripper": 0.8, "gripper_command": 0.8, "metadata": {},
                    }},
                    "native_steps": 3, "state_version": 3,
                },
            }),
        }]
        single_state = latest_robot_state(single_arm, arm_control_frames={"arm": "gripper_center"})["now_pose"]
        self.assertEqual(list(single_state["arms"]), ["arm"])
        self.assertNotIn("joints_rad", single_state["arms"]["arm"])
        self.assertNotIn("opening_m", single_state["arms"]["arm"]["gripper"])
        self.assertNotIn("base", single_state)
        self.assertNotIn("torso", single_state)

        # Mobile humanoid embodiment with base, torso, and live get_robot_status.
        humanoid = [{
            "role": "tool", "tool_call_id": "h1", "name": "get_robot_status",
            "content": json.dumps({
                "call_ok": True,
                "measured_at": 123.45,
                "arms": {
                    "left": {
                        "control_frame": "left_grasp_site",
                        "control_pose": {"position": [-0.2, 0.3, 1.0], "quaternion": [1.0, 0.0, 0.0, 0.0]},
                        "joint_angles_rad": {"j1": 0.1, "j2": -0.2},
                        "gripper_opening": 0.9,
                    },
                },
                "base": {"x_m": 0.5, "y_m": -0.1, "yaw_rad": 0.25},
                "torso": {"lift_m": 0.15, "pitch_rad": 0.05, "yaw_rad": 0.0},
            }),
        }]
        humanoid_state = latest_robot_state(humanoid)["now_pose"]
        self.assertEqual(humanoid_state["source"], "get_robot_status")
        self.assertEqual(humanoid_state["measured_at"], 123.45)
        self.assertEqual(humanoid_state["arms"]["left"]["joints_rad"], [0.1, -0.2])
        self.assertEqual(humanoid_state["base"], {"x_m": 0.5, "y_m": -0.1, "yaw_rad": 0.25})
        self.assertEqual(humanoid_state["torso"], {"lift_m": 0.15, "pitch_rad": 0.05, "yaw_rad": 0.0})

    def test_located_objects_add_update_anti_rollback_and_schema(self):
        # Schema exposes both target and batched targets with reuse guidance.
        pixels_only = next(s for s in tool_specs(["head"], segmentation_enabled=False) if s.name == "locate")
        self.assertIn("target", pixels_only.input_schema["properties"])
        self.assertIn("targets", pixels_only.input_schema["properties"])
        self.assertIn("reuse", pixels_only.input_schema["properties"]["target"]["description"].lower())
        with_seg = next(s for s in tool_specs(["head"], segmentation_enabled=True) if s.name == "locate")
        self.assertIn("target", with_seg.input_schema["properties"])
        self.assertNotIn("target", with_seg.input_schema["required"])

        task = {"role": "user", "content": "Pick up the mint green scissors by 10 cm."}
        self.assertEqual(latest_located_objects([task]), {})

        # First locate adds object A ("mint green scissors").
        first_scissors = {
            "role": "tool", "tool_call_id": "l1", "name": "locate",
            "content": json.dumps({
                "call_ok": True, "method": "pixels", "camera": "right_wrist",
                "target": "Mint Green Scissors", "snapshot_id": "snap-0", "state_version": 0,
                "geometry": {
                    "valid_count": 2,
                    "points_xyz": [[0.39, -0.05, 0.777], [0.396, -0.018, 0.775]],
                    "median_xyz": [0.393, -0.034, 0.776],
                    "bounds_xyz": {"low": [0.39, -0.05, 0.775], "high": [0.396, -0.018, 0.777]},
                    "z_percentiles": {"low": 0.775, "median": 0.776, "high": 0.777},
                },
            }) + "\n1 image(s) from this call are attached in the next user message.",
        }
        # Locate object B ("baseball") via triangulate.
        baseball = {
            "role": "tool", "tool_call_id": "l2", "name": "locate",
            "content": json.dumps({
                "call_ok": True, "method": "triangulate",
                "target": "baseball", "snapshot_id": "snap-0", "state_version": 0,
                "observations": [{"camera": "head", "pixel": {"x_px": 20, "y_px": 10}},
                                 {"camera": "right_wrist", "pixel": {"x_px": 40, "y_px": 30}}],
                "geometry": {"valid": True, "point_xyz": [0.15, 0.02, 0.80]},
            }),
        }
        # Second locate for object A at step 12 updates A in place (case/spacing normalized).
        updated_scissors = {
            "role": "tool", "tool_call_id": "l3", "name": "locate",
            "content": json.dumps({
                "call_ok": True, "method": "pixels", "camera": "right_wrist",
                "target": "  mint   green scissors ", "snapshot_id": "snap-12", "state_version": 12,
                "geometry": {
                    "valid_count": 1,
                    "points_xyz": [[0.394, -0.021, 0.875]],
                    "median_xyz": [0.394, -0.021, 0.875],
                },
            }),
        }
        # Stale step-0 re-locate for A and unmatched segment must NOT overwrite step-12 A.
        stale_scissors = {
            "role": "tool", "tool_call_id": "l4", "name": "locate",
            "content": json.dumps({
                "call_ok": True, "method": "pixels", "camera": "head",
                "target": "mint green scissors", "snapshot_id": "snap-0", "state_version": 0,
                "geometry": {"valid_count": 1, "points_xyz": [[0.0, 0.0, 0.0]], "median_xyz": [0.0, 0.0, 0.0]},
            }),
        }
        unmatched_scissors = {
            "role": "tool", "tool_call_id": "l5", "name": "locate",
            "content": json.dumps({
                "call_ok": True, "method": "segment", "camera": "head",
                "target": "mint green scissors", "snapshot_id": "snap-15", "state_version": 15,
                "found": False, "score": 0.05, "reason": "below_threshold",
            }),
        }
        # 2D-only segment adds object C ("tabletop") using prompt fallback when target omitted.
        segment_2d = {
            "role": "tool", "tool_call_id": "l6", "name": "locate",
            "content": json.dumps({
                "call_ok": True, "method": "segment", "camera": "head",
                "prompt": "red cap", "snapshot_id": "snap-12", "state_version": 12,
                "found": True, "score": 0.91, "box": [10, 20, 80, 90],
            }),
        }
        # Move turn verifies robot_state + located_objects coexist in the single maintained slot.
        move_receipt = {
            "role": "tool", "tool_call_id": "m1", "name": "move",
            "content": json.dumps({
                "call_ok": True,
                "state": {
                    "arms": {"arm": {
                        "control_pose": {"position": [0.39, -0.02, 0.81], "quaternion": [1.0, 0.0, 0.0, 0.0]},
                        "joints": [0.1, 0.2], "gripper": 0.5, "gripper_command": 0.5, "metadata": {},
                    }},
                    "native_steps": 12, "state_version": 12,
                },
            }),
        }
        transcript = [
            task,
            {"role": "assistant", "tool_calls": [{"id": "l1"}]}, first_scissors,
            {"role": "assistant", "tool_calls": [{"id": "l2"}]}, baseball,
            {"role": "assistant", "tool_calls": [{"id": "l3"}]}, updated_scissors,
            {"role": "assistant", "tool_calls": [{"id": "l4"}]}, stale_scissors,
            {"role": "assistant", "tool_calls": [{"id": "l5"}]}, unmatched_scissors,
            {"role": "assistant", "tool_calls": [{"id": "l6"}]}, segment_2d,
            {"role": "assistant", "tool_calls": [{"id": "m1"}]}, move_receipt,
        ]
        window = build_turn_messages([task], transcript, arm_control_frames={"arm": "gripper_center"})
        self.assertEqual(len(window), 4)
        self.assertEqual(window[0], task)
        maintained = json.loads(window[-1]["content"][0]["text"])
        self.assertIn("robot_state", maintained)
        self.assertIn("located_objects", maintained)
        objs = maintained["located_objects"]
        self.assertEqual(set(objs), {"mint green scissors", "baseball", "red cap"})
        # Object A was updated in place to step 12, compact (no snapshot_id/bounds_m/points_m).
        self.assertEqual(objs["mint green scissors"]["state_version"], 12)
        self.assertEqual(objs["mint green scissors"]["position_m"], [0.394, -0.021, 0.875])
        self.assertNotIn("snapshot_id", objs["mint green scissors"])
        self.assertNotIn("bounds_m", objs["mint green scissors"])
        self.assertNotIn("points_m", objs["mint green scissors"])
        # Object B preserved intact.
        self.assertEqual(objs["baseball"]["cameras"], ["head", "right_wrist"])
        self.assertEqual(objs["baseball"]["position_m"], [0.15, 0.02, 0.80])
        # Object C (2D-only segment) preserved with box_xyxy.
        self.assertEqual(objs["red cap"]["box_xyxy"], [10, 20, 80, 90])

        # Unversioned locate payload must NEVER overwrite an already-versioned key.
        unversioned = {
            "role": "tool", "tool_call_id": "l7", "name": "locate",
            "content": json.dumps({
                "call_ok": True, "method": "pixels", "camera": "head",
                "target": "mint green scissors", "snapshot_id": "snap-old",
                "geometry": {"valid_count": 1, "points_xyz": [[9.0, 9.0, 9.0]], "median_xyz": [9.0, 9.0, 9.0]},
            }),
        }
        objs_guarded = latest_located_objects([*transcript, unversioned])
        self.assertEqual(objs_guarded["mint green scissors"]["state_version"], 12)
        self.assertEqual(objs_guarded["mint green scissors"]["position_m"], [0.394, -0.021, 0.875])

    def test_mixed_get_robot_status_anti_rollback(self):
        from types import SimpleNamespace
        from evoab.envs.protocol.contracts import EnvironmentState, StateMeasurement
        from evoab.tools.scene.provider import SceneTools
        from tool_composition import Environment

        raw_v5 = {
            "call_ok": True, "state_version": 5, "image_state_version": 5, "captured_at": 10.0,
            "state": {
                "arms": {"right": {
                    "control_pose": {"position": [0.35, -0.05, 0.85], "quaternion": [1.0, 0.0, 0.0, 0.0]},
                    "joints": [0.1, 0.2, 0.3], "gripper": 0.6, "gripper_command": 0.5,
                    "metadata": {"gripper_opening_m": 0.052},
                }},
                "native_steps": 5, "state_version": 5,
            },
        }
        raw_v0 = {
            "call_ok": True, "state_version": 0, "image_state_version": 0, "captured_at": 1.0,
            "state": {
                "arms": {"right": {
                    "control_pose": {"position": [0.0, 0.0, 0.0], "quaternion": [1.0, 0.0, 0.0, 0.0]},
                    "joints": [0.0, 0.0, 0.0], "gripper": 1.0, "gripper_command": 1.0,
                    "metadata": {"gripper_opening_m": 0.088},
                }},
                "native_steps": 0, "state_version": 0,
            },
        }
        rs = latest_robot_state(
            [
                {"role": "tool", "tool_call_id": "m5", "name": "move", "content": json.dumps(raw_v5)},
                {"role": "tool", "tool_call_id": "v0", "name": "view_env_state", "content": json.dumps(raw_v0)},
            ],
            arm_control_frames={"right": "base_link"},
        )
        state = rs["now_pose"]
        self.assertEqual(rs["initial_pose"]["state_version"], 0)
        self.assertNotIn("frame", state)
        self.assertEqual(state["state_version"], 5)
        self.assertEqual(state["arms"]["right"]["control_frame"], "base_link")
        self.assertEqual(state["arms"]["right"]["pose"]["position_m"], [0.35, -0.05, 0.85])
        self.assertEqual(state["arms"]["right"]["pose"]["rpy_rad"], [0.0, 0.0, 0.0])
        self.assertNotIn("quaternion_wxyz", state["arms"]["right"]["pose"])
        self.assertEqual(state["arms"]["right"]["gripper"]["opening_m"], 0.052)

        fixture = Environment("libero")
        initial_state = EnvironmentState.model_validate({**fixture.initial["state"], "state_version": 9, "native_steps": 9})
        measurement = StateMeasurement(state=initial_state, measured_at=200.5)
        episode = SimpleNamespace(
            description=fixture.info,
            env=SimpleNamespace(measure_state=lambda: measurement),
            artifact_mirror=None, robot_resources=lambda: {},
            invoke=lambda name, handler, kwargs: handler(**kwargs),
        )
        status_out = SceneTools(episode).get_robot_status()
        self.assertEqual(status_out.extra["state_version"], 9)
        self.assertEqual(status_out.extra["step"], 9)

        old_view = {
            "role": "tool", "tool_call_id": "v0", "name": "view_env_state",
            "content": json.dumps({
                "call_ok": True,
                "state": {
                    "arms": {"arm": {"control_pose": {"position": [0, 0, 0], "quaternion": [1, 0, 0, 0]}, "joints": [0.0]}},
                    "native_steps": 0, "state_version": 0,
                },
            }),
        }
        status_msg = {"role": "tool", "tool_call_id": "s9", "name": "get_robot_status", "content": status_out.model_json()}
        merged = latest_robot_state([status_msg, old_view])["now_pose"]
        self.assertEqual(merged["state_version"], 9)
        self.assertEqual(merged["source"], "get_robot_status")

        older_status = {
            "role": "tool", "tool_call_id": "s9_old", "name": "get_robot_status",
            "content": json.dumps({**status_out.extra, "call_ok": True, "measured_at": 150.0}),
        }
        self.assertEqual(latest_robot_state([status_msg, older_status])["now_pose"]["measured_at"], 200.5)

        legacy_status = {
            "role": "tool", "tool_call_id": "s_legacy", "name": "get_robot_status",
            "content": json.dumps({
                "call_ok": True, "measured_at": 300.0,
                "arms": {"arm": {"control_pose": {"position": [0.4, 0.1, 0.9], "quaternion": [1, 0, 0, 0]}}},
            }),
        }
        merged_legacy = latest_robot_state([legacy_status, old_view])["now_pose"]
        self.assertEqual(merged_legacy["source"], "get_robot_status")
        self.assertEqual(merged_legacy["measured_at"], 300.0)

    def test_locate_tool_echoes_target_into_located_objects(self):
        import io
        from types import SimpleNamespace
        import numpy as np
        from PIL import Image
        from evoab.envs.protocol.contracts import CameraDescription, EnvironmentDescription, RequestRejected
        from evoab.records.artifacts.mirror import RemoteArtifactMirror
        from evoab.records.artifacts.store import ArtifactStore
        from evoab.tools.scene.perception import locate as run_locate

        store = ArtifactStore(root=None)
        self.addCleanup(store.close)
        png = io.BytesIO()
        Image.new("RGB", (4, 4), color=(10, 200, 120)).save(png, format="PNG")
        rgb_ref = store.put_bytes(png.getvalue(), "image/png")
        depth_buf = io.BytesIO()
        np.save(depth_buf, np.full((4, 4), 0.5, dtype=np.float32))
        depth_ref = store.put_bytes(depth_buf.getvalue(), "application/x-npy")
        cam_entry = {
            "rgb": rgb_ref,
            "depth_m": depth_ref,
            "intrinsic_K": [[100.0, 0.0, 2.0], [0.0, 100.0, 2.0], [0.0, 0.0, 1.0]],
            "T_world_from_optical": np.eye(4).tolist(),
            "calibration": {"status": "valid"},
        }
        manifest = {
            "snapshot_id": "snap-e2e",
            "state_version": 7,
            "cameras": {"head": cam_entry, "wrist": cam_entry},
        }
        env_client = SimpleNamespace(
            snapshot=lambda sid: manifest,
            artifact_bytes=lambda aid: store.read_bytes(aid),
        )
        desc = SimpleNamespace(
            environment=EnvironmentDescription(
                arms=[{"name": "arm", "control_frame": "grasp_site", "grasp_site_description": "tip", "rotation_radius_m": 0.0}],
                cameras=[
                    CameraDescription(name="head", has_depth=True, has_calibration=True),
                    CameraDescription(name="wrist", has_depth=True, has_calibration=True),
                ],
                control_frequency_hz=20, max_episode_steps=10,
            ),
        )
        episode = SimpleNamespace(
            description=desc,
            env=env_client,
            artifacts=store,
            artifact_mirror=RemoteArtifactMirror(env_client, store),
        )
        fake_perception = SimpleNamespace()
        # Even with segmentation enabled, pixels and triangulate require target.
        with self.assertRaises(RequestRejected):
            run_locate(episode, perception=fake_perception, method="pixels", snapshot_id="snap-e2e",
                       camera="head", points=[{"x_px": 2, "y_px": 2}])
        with self.assertRaises(RequestRejected):
            run_locate(episode, perception=fake_perception, method="triangulate", snapshot_id="snap-e2e",
                       observations=[{"camera": "head", "pixel": {"x_px": 2, "y_px": 2}},
                                     {"camera": "wrist", "pixel": {"x_px": 2, "y_px": 2}}])
        out = run_locate(
            episode, perception=fake_perception, method="pixels", snapshot_id="snap-e2e",
            camera="head", target="mint green scissors", points=[{"x_px": 2, "y_px": 2}],
        )
        self.assertEqual(out.extra["target"], "mint green scissors")
        tool_msg = {"role": "tool", "tool_call_id": "e2e", "name": "locate", "content": out.model_json()}
        objs = latest_located_objects([tool_msg])
        self.assertEqual(list(objs), ["mint green scissors"])
        self.assertEqual(objs["mint green scissors"]["state_version"], 7)
        self.assertEqual(objs["mint green scissors"]["position_m"], [0.0, 0.0, 0.5])

    def test_wire_maintained_slots_persist_across_multiple_compacted_turns(self):
        import io
        import numpy as np

        replies = iter((
            tool_response(("cap0", ("capture_scene", {}))),
            tool_response(("loc_a", ("locate", {"method": "pixels", "snapshot_id": "0", "camera": "front",
                                                "target": "object a", "points": [{"x_px": 2, "y_px": 2}]}))),
            tool_response(("mv1", MOVE)),
            tool_response(("mv2", MOVE)),
            tool_response(("bad1", ("move", {"max_steps": "invalid"}))),
            tool_response(("bad2", ("move", {"max_steps": "invalid"}))),
            tool_response(("end", FINISH)),
        ))
        sent = []

        async def respond(request):
            self.assertEqual(request.url.path, "/v1/chat/completions")
            sent.append(json.loads(request.content))
            return next(replies)

        with ExitStack() as stack:
            root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
            wire = EpisodeWire()
            stack.callback(wire.artifacts.close)
            wire.info.environment.cameras[0].has_calibration = True
            wire.info.environment.cameras[0].has_depth = True
            depth_buf = io.BytesIO()
            np.save(depth_buf, np.full((8, 8), 0.5, dtype=np.float32))
            depth_ref = wire.artifacts.put_bytes(depth_buf.getvalue(), "application/x-npy")
            wire.initial["cameras"]["front"].update(
                depth_m=depth_ref,
                intrinsic_K=[[100.0, 0.0, 4.0], [0.0, 100.0, 4.0], [0.0, 0.0, 1.0]],
                T_world_from_optical=np.eye(4).tolist(),
                calibration={"status": "valid"},
            )
            wire.initial["manifest"] = wire.artifacts.put_json(wire.initial)

            def wire_request(method, path, body=None, **kwargs):
                if path == "snapshots/0":
                    return json.dumps(wire.initial).encode()
                return wire.request(method, path, body=body, **kwargs)

            sdk = AsyncOpenAI(api_key="fixture", base_url="http://fixture.invalid/v1", max_retries=0,
                              http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)))
            stack.enter_context(patch.object(EnvironmentClient, "_request", side_effect=wire_request))
            stack.enter_context(patch.object(OpenAIClient, "_ensure_sdk", return_value=sdk))
            session = Session(config(agent=AgentConfig(model="fixture", base_url="http://fixture.invalid/v1", api_key="fixture"),
                                     output_dir=root))
            stack.callback(session.close)
            run = session.start().run_agent()
            self.assertEqual(run.record["stop_reason"], "completion_claimed")
            self.assertEqual(len(sent), 7)

            def maintained_slots(body):
                found = []
                for item in body["messages"]:
                    content = item.get("content")
                    blocks = [content] if isinstance(content, str) else [
                        b.get("text") for b in content if isinstance(b, dict)
                    ] if isinstance(content, list) else []
                    for text in blocks:
                        if isinstance(text, str) and (text.startswith('{"robot_state":') or text.startswith('{"located_objects":')):
                            found.append(json.loads(text))
                return found

            # Every request after R2 (even 5 turns after locate and 2 consecutive failed moves!)
            # must carry exactly ONE maintained block in the trailing ephemeral user message,
            # while the static [system, user0] prefix stays byte-for-byte identical and older turns are dropped.
            for idx in range(2, 7):
                slots = maintained_slots(sent[idx])
                self.assertEqual(len(slots), 1, f"request {idx + 1} expected 1 maintained slot, got {len(slots)}")
                self.assertIn("robot_state", slots[0])
                self.assertIn("object a", slots[0].get("located_objects", {}))
            # Static prefix [system, user0] is byte-for-byte invariant across all 7 turns,
            # and every turn keeps at most 1 assistant tool-call batch (no multi-turn history growth).
            static_prefix = sent[0]["messages"][:2]
            for idx, body in enumerate(sent):
                self.assertEqual(body["messages"][:2], static_prefix, f"static prefix changed on request {idx + 1}")
                assistants = [m for m in body["messages"] if m.get("role") == "assistant"]
                self.assertLessEqual(len(assistants), 1, f"request {idx + 1} retained multiple assistant turns")
                for msg in body["messages"][:-1]:
                    content = msg.get("content")
                    if isinstance(content, list):
                        self.assertFalse(
                            any(b.get("type") == "image_url" for b in content if isinstance(b, dict)),
                            f"request {idx + 1} leaked an image before the trailing user message",
                        )
                # Trailing ephemeral message carries compact current_observation without raw calibration matrices.
                tail_text = json.dumps(body["messages"][-1]["content"])
                self.assertIn("current_observation", tail_text)
                self.assertNotIn("intrinsic_K", tail_text)
                self.assertNotIn("T_world_from_optical", tail_text)
            # Final request (after 2 moves + 2 consecutive failed moves) still has Step-0 initial_pose, step=2 now_pose, and object a.
            final_slot = maintained_slots(sent[6])[0]
            self.assertEqual(final_slot["robot_state"]["initial_pose"]["state_version"], 0)
            self.assertEqual(final_slot["robot_state"]["initial_pose"]["source"], "initial")
            self.assertEqual(final_slot["robot_state"]["now_pose"]["state_version"], 2)
            self.assertEqual(final_slot["located_objects"]["object a"]["position_m"], [-0.01, -0.01, 0.5])

    def test_wire_retry_multi_tool_images_and_replay(self):
        capture = ("capture_scene", {})
        replies = iter((
            tool_response(("first", MOVE)),
            httpx.ReadTimeout("fixture timeout"),
            tool_response(("left", capture), ("right", capture)),
            tool_response(("bad", ("move", {"max_steps": "invalid"}))),
            tool_response(("end", FINISH)),
        ))
        sent = []

        async def respond(request):
            self.assertEqual(request.url.path, "/v1/chat/completions")
            sent.append(json.loads(request.content))
            reply = next(replies)
            if isinstance(reply, Exception):
                raise reply
            return reply

        with ExitStack() as stack:
            root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
            wire = EpisodeWire()
            stack.callback(wire.artifacts.close)
            sdk = AsyncOpenAI(api_key="fixture", base_url="http://fixture.invalid/v1", max_retries=1,
                              http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)))
            stack.enter_context(patch.object(EnvironmentClient, "_request", side_effect=wire.request))
            stack.enter_context(patch.object(OpenAIClient, "_ensure_sdk", return_value=sdk))
            session = Session(config(agent=AgentConfig(model="fixture", base_url="http://fixture.invalid/v1", api_key="fixture"),
                                     output_dir=root))
            stack.callback(session.close)
            run = session.start().run_agent()

            self.assertEqual((len(wire.steps), len(wire.finishes), run.record["stop_reason"]),
                             (1, 1, "completion_claimed"))
            self.assertEqual(len(sent), 5)
            first, timeout, retry, batch, last = sent
            self.assertEqual(timeout, retry)

            def robot_states(body):
                found = []
                for item in body["messages"]:
                    content = item.get("content")
                    if isinstance(content, str) and content.startswith('{"robot_state":'):
                        found.append(json.loads(content)["robot_state"])
                    elif isinstance(content, list):
                        for block in content:
                            text = block.get("text")
                            if isinstance(text, str) and text.startswith('{"robot_state":'):
                                found.append(json.loads(text)["robot_state"])
                return found

            # Initial request has no legacy Initial measured state, and ALREADY carries required robot_state (initial_pose + now_pose at Step 0).
            self.assertNotIn("Initial measured state:", json.dumps(first))
            self.assertEqual(len(robot_states(first)), 1)
            self.assertEqual(set(robot_states(first)[0]), {"initial_pose", "now_pose"})
            self.assertEqual(robot_states(first)[0]["initial_pose"]["source"], "initial")
            self.assertEqual(robot_states(first)[0]["initial_pose"]["state_version"], 0)
            self.assertEqual(robot_states(first)[0]["now_pose"]["state_version"], 0)
            # After move, retry matches byte-for-byte, keeps Step-0 initial_pose, and updates now_pose to step 1.
            self.assertEqual(len(robot_states(retry)), 1)
            self.assertEqual(robot_states(retry)[0]["initial_pose"]["state_version"], 0)
            self.assertEqual(robot_states(retry)[0]["initial_pose"]["source"], "initial")
            self.assertEqual(robot_states(retry)[0]["now_pose"]["source"], "move")
            self.assertEqual(robot_states(retry)[0]["now_pose"]["state_version"], 1)
            self.assertIn("control_frame", robot_states(retry)[0]["now_pose"]["arms"]["arm"])
            # After capture_scene batch, now_pose updates in place (still single slot, initial_pose pinned).
            self.assertEqual(len(robot_states(batch)), 1)
            self.assertEqual(robot_states(batch)[0]["initial_pose"]["source"], "initial")
            self.assertEqual(robot_states(batch)[0]["now_pose"]["source"], "capture_scene")
            self.assertEqual(robot_states(batch)[0]["now_pose"]["state_version"], 1)
            # After failed move, previous valid robot_state (initial_pose + now_pose) is preserved.
            self.assertEqual(robot_states(last), robot_states(batch))

            for body, expected_ids in zip(
                sent,
                ([], ["first"], ["first"], ["left", "right"], ["bad"]),
                strict=True,
            ):
                assistant_ids = [
                    tc["id"] for item in body["messages"] if item.get("role") == "assistant"
                    for tc in (item.get("tool_calls") or [])
                ]
                tool_ids = [item["tool_call_id"] for item in body["messages"] if item.get("role") == "tool"]
                self.assertEqual(assistant_ids, expected_ids)
                self.assertEqual(tool_ids, expected_ids)

            def images(body):
                return [block for item in body["messages"] if isinstance(item.get("content"), list)
                        for block in item["content"] if block.get("type") == "image_url"]

            # Automatic per-turn current_observation attaches 1 camera view on every turn (capture_scene images suppressed).
            self.assertEqual(len(images(first)), 1)
            self.assertEqual(len(images(batch)), 1)
            self.assertEqual(len(images(last)), 1)
            rows = [json.loads(line) for line in (run.session_dir / "agent/rounds.jsonl").read_text().splitlines()]
            self.assertEqual(len(rows), 4)
            self.assertEqual([c["name"] for row in rows for c in row["tool_calls"]],
                             ["move", "capture_scene", "capture_scene", "move", "finish"])
            self.assertEqual([len(row["tool_calls"]) for row in rows], [1, 2, 1, 1])

    def test_encode_model_image_transcodes_opaque_png_and_preserves_resolution(self):
        import io
        import numpy as np
        from PIL import Image
        from evoab.agent.calls import ImageInbox, encode_model_image
        from evoab.tools.toolkit import ImageAttachment

        rng = np.random.default_rng(7)
        rgb_buf = io.BytesIO()
        Image.fromarray(rng.integers(0, 255, (128, 128, 3), dtype=np.uint8)).save(rgb_buf, format="PNG")
        enc, mime = encode_model_image(rgb_buf.getvalue(), "image/png")
        self.assertEqual(mime, "image/jpeg")
        self.assertLess(len(enc), len(rgb_buf.getvalue()))
        with Image.open(io.BytesIO(enc)) as decoded:
            self.assertEqual(decoded.size, (128, 128))

        rgba_buf = io.BytesIO()
        Image.new("RGBA", (16, 16), (10, 20, 30, 128)).save(rgba_buf, format="PNG")
        rgba_out, rgba_mime = encode_model_image(rgba_buf.getvalue(), "image/png")
        self.assertEqual((rgba_out, rgba_mime), (rgba_buf.getvalue(), "image/png"))

        inbox = ImageInbox()
        inbox.add("capture_scene", [ImageAttachment(rgb_buf.getvalue(), mime_type="image/png", name="head")])
        drained = inbox.drain()
        urls = [b["image_url"]["url"] for b in drained if b.get("type") == "image_url"]
        self.assertEqual(len(urls), 1)
        self.assertTrue(urls[0].startswith("data:image/jpeg;base64,"))

    def test_lean_context_contracts(self):
        from evoab.agent.context.prompt import environment_for_model
        from evoab.envs.protocol.contracts import ArmDescription, CameraDescription, EnvironmentDescription
        from evoab.tools.presentation import feedback_for_model, state_for_model

        desc = EnvironmentDescription(
            arms=[
                ArmDescription(name="left", control_frame="grasp", grasp_site_description="shared grasp desc", rotation_radius_m=0.14933744187242529),
                ArmDescription(name="right", control_frame="grasp", grasp_site_description="shared grasp desc", rotation_radius_m=0.14933744187242529),
            ],
            cameras=[CameraDescription(name="head", role="scene", has_depth=True, has_calibration=True)],
            control_frequency_hz=25.0,
            max_episode_steps=800,
            metadata={
                "artifacts": {"robot_calibration": {"sha256": "abc"}},
                "robot_resources": [{"name": "robot_manual"}],
                "layout_sha256": "deadbeef",
                "physics_per_tick": 10,
                "image_recording_stride": 10,
                "workspace_bounds": [[-1.0, -0.8, 0.5], [1.0, 0.8, 1.3]],
                "gripper_opening_models": {
                    "left": {"min_opening_m": 0.00081, "max_opening_m": 0.08881, "command_offset_m": -0.019},
                    "right": {"min_opening_m": 0.00081, "max_opening_m": 0.08881, "command_offset_m": -0.019},
                },
            },
        )
        env_json = json.loads(environment_for_model(desc))
        self.assertEqual(env_json["grasp_site_description"], "shared grasp desc")
        self.assertNotIn("grasp_site_description", env_json["arms"][0])
        self.assertEqual(env_json["arms"][0]["gripper_opening_range_m"], [0.00081, 0.08881])
        for stripped in ("artifacts", "robot_resources", "layout_sha256", "physics_per_tick", "image_recording_stride", "max_episode_steps"):
            self.assertNotIn(stripped, env_json)

        fb = feedback_for_model({
            "targets_reached": False, "stop_reason": "planning_rejected", "steps_executed": 0,
            "ik_statistics": {"solver_calls": 99}, "motion_parameters": {"max_step_m": 0.04},
            "arms": {"left": {
                "pose_reached": False,
                "actual_pose": [0.1, 0.2, 0.3, 0.0, 1.57, 0.0],
                "execution_target_pose": [0.15, 0.2, 0.3, 0.0, 1.57, 0.0],
                "execution_target_quaternion": [0.70711, 0.0, 0.70711, 0.0],
            }},
            "goal_recovery": {
                "arm": "left", "found": False,
                "pose": {"position": [0.1, 0.2, 0.3], "quaternion": [0.70710678, 0.0, 0.0, 0.70710678]},
                "trigger": {"reason": "ik_candidate_rejected", "arms": {"left": {"recovery": {"seed_budget": 128}}}},
                "diagnostics": {"reason": "no_feasible_goal", "constraint_evaluations": 4795,
                                "nearest_feasible_pose": {
                                    "pose": [0.1, 0.2, 0.3, 0.0, 1.57, 0.0],
                                    "quaternion_wxyz": [0.70711, 0.0, 0.70711, 0.0],
                                }},
            },
            "stop_evidence": {"reason": "ik_candidate_rejected", "arm": "left",
                              "nearest_feasible_pose": {"pose": [0.1, 0.2, 0.3, 0.0, 1.57, 0.0]}},
        })
        self.assertNotIn("ik_statistics", fb)
        self.assertNotIn("motion_parameters", fb)
        self.assertNotIn("constraint_evaluations", json.dumps(fb))
        self.assertEqual(fb["arms"]["left"]["execution_target_pose"], [0.15, 0.2, 0.3, 0.0, 1.57, 0.0])
        self.assertNotIn("execution_target_quaternion", fb["arms"]["left"])
        self.assertEqual(fb["goal_recovery"]["pose"], [0.1, 0.2, 0.3, 0.0, 0.0, 1.5708])
        self.assertEqual(fb["goal_recovery"]["nearest_feasible_pose"]["pose"], [0.1, 0.2, 0.3, 0.0, 1.57, 0.0])
        self.assertNotIn("quaternion_wxyz", fb["goal_recovery"]["nearest_feasible_pose"])
        self.assertNotIn("nearest_feasible_pose", fb["stop_evidence"])

        st = state_for_model({
            "arms": {"left": {"control_pose": {"position": [0.0, 0.0, 0.0], "quaternion": [0.70710678, 0.0, 0.0, 0.70710678]},
                              "joints": [0.0], "gripper": 1.0, "gripper_command": 1.0,
                              "metadata": {"gripper_opening_m": 0.088, "T_world_from_root": [[1, 0, 0, 0]]}}},
            "metadata": {},
        })
        self.assertNotIn("T_world_from_root", st["arms"]["left"]["metadata"])
        self.assertEqual(st["arms"]["left"]["control_pose"], {"position_m": [0.0, 0.0, 0.0], "rpy_rad": [0.0, 0.0, 1.5708]})
        self.assertNotIn("quaternion", json.dumps(st["arms"]["left"]["control_pose"]))

        # Recency cap keeps the 12 newest distinct keys when a model invents too many names.
        many = [
            {"role": "tool", "tool_call_id": f"c{i}", "name": "locate", "content": json.dumps({
                "call_ok": True, "method": "pixels", "camera": "head", "target": f"obj_{i}", "state_version": i,
                "geometry": {"valid_count": 1, "median_xyz": [float(i), 0.0, 0.5]},
            })}
            for i in range(15)
        ]
        capped = latest_located_objects(many)
        self.assertEqual(len(capped), 12)
        self.assertEqual(list(capped.keys())[0], "obj_3")
        self.assertEqual(list(capped.keys())[-1], "obj_14")

    def test_streaming_client_with_extra_body_and_cached_usage(self):
        captured: list[dict] = []
        sse_lines = [
            'data: {"id":"c1","object":"chat.completion.chunk","created":1,"model":"qwen4-max","choices":[{"index":0,"delta":{"role":"assistant","reasoning_content":"Think "},"finish_reason":null}]}',
            'data: {"id":"c1","object":"chat.completion.chunk","created":1,"model":"qwen4-max","choices":[{"index":0,"delta":{"reasoning_content":"step.","content":"Calling move.","tool_calls":[{"index":0,"id":"tc_1","type":"function","function":{"name":"move","arguments":"{\\"arm\\":"}}]},"finish_reason":null}]}',
            'data: {"id":"c1","object":"chat.completion.chunk","created":1,"model":"qwen4-max","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":" \\"left\\"}"}}]},"finish_reason":"tool_calls"}]}',
            'data: {"id":"c1","object":"chat.completion.chunk","created":1,"model":"qwen4-max","choices":[],"usage":{"prompt_tokens":4000,"completion_tokens":80,"total_tokens":4080,"prompt_tokens_details":{"cached_tokens":3200},"completion_tokens_details":{"reasoning_tokens":50}}}',
            "data: [DONE]",
        ]
        sse_body = ("\n\n".join(sse_lines) + "\n\n").encode("utf-8")

        async def respond(request):
            captured.append(json.loads(request.content))
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse_body)

        async def _run():
            sdk = AsyncOpenAI(
                api_key="fixture",
                base_url="http://fixture.invalid/v1",
                max_retries=0,
                http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)),
            )
            client = OpenAIClient(
                "qwen4-max",
                base_url="http://fixture.invalid/v1",
                api_key="fixture",
                extra_body={"enable_thinking": True},
            )
            client._sdk = sdk
            try:
                return await client.chat([{"role": "user", "content": "hi"}])
            finally:
                await client.aclose()

        completion = asyncio.run(_run())
        self.assertIsNone(completion.error)
        self.assertEqual(completion.reasoning, "Think step.")
        self.assertEqual(completion.content, "Calling move.")
        self.assertEqual(completion.finish_reason, "tool_calls")
        self.assertEqual(len(completion.tool_calls), 1)
        self.assertEqual(completion.tool_calls[0].id, "tc_1")
        self.assertEqual(completion.tool_calls[0].name, "move")
        self.assertEqual(completion.tool_calls[0].arguments, {"arm": "left"})
        self.assertEqual(completion.usage["input_tokens"], 4000)
        self.assertEqual(completion.usage["cached_input_tokens"], 3200)
        self.assertEqual(completion.usage["reasoning_tokens"], 50)
        self.assertTrue(captured[0]["enable_thinking"])
        self.assertTrue(captured[0]["stream"])
        self.assertEqual(captured[0]["stream_options"], {"include_usage": True})

    def test_turn_intent_and_result_history_ordering_cap_and_wire_prefix(self):
        # Unit checks: labeled Result + Intent, reversed order, bold markdown, plain fallback, and 100-word cap.
        self.assertEqual(
            parse_turn_reflection("Result: Grasp missed the rim.\nIntent: Re-locate the bowl rim."),
            ("Grasp missed the rim.", "Re-locate the bowl rim."),
        )
        self.assertEqual(
            parse_turn_reflection("**Intent:** Move above bowl.\n**Outcome:** Bowl stayed centered."),
            ("Bowl stayed centered.", "Move above bowl."),
        )
        self.assertEqual(parse_turn_reflection("Locate all three bowls first."), (None, "Locate all three bowls first."))
        long_text = "Intent: " + " ".join(f"w{i}" for i in range(130))
        _, capped_intent = parse_turn_reflection(long_text)
        self.assertTrue(capped_intent.endswith("..."))
        self.assertEqual(len(capped_intent.split()), 100)

        # End-to-end wire check across 3 turns verifying chronological RT0, RR0, RT1, RR1, RT2 and append-only prefix.
        replies = iter((
            tool_response(("m0", MOVE), content="Intent: Approach the cup from above."),
            tool_response(("m1", MOVE), content="Result: Arm reached above the cup cleanly.\nIntent: Descend to grasp height."),
            tool_response(("end", FINISH), content="Result: Grasp height reached and cup lifted.\nIntent: Finish the task."),
        ))
        sent = []

        async def respond(request):
            sent.append(json.loads(request.content))
            return next(replies)

        with ExitStack() as stack:
            root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
            wire = EpisodeWire()
            stack.callback(wire.artifacts.close)
            sdk = AsyncOpenAI(
                api_key="fixture",
                base_url="http://fixture.invalid/v1",
                max_retries=0,
                http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)),
            )
            stack.enter_context(patch.object(EnvironmentClient, "_request", side_effect=wire.request))
            stack.enter_context(patch.object(OpenAIClient, "_ensure_sdk", return_value=sdk))
            session = Session(config(
                agent=AgentConfig(model="fixture", base_url="http://fixture.invalid/v1", api_key="fixture"),
                output_dir=root,
            ))
            stack.callback(session.close)
            run = session.start().run_agent()
            self.assertEqual(run.record["stop_reason"], "completion_claimed")
            self.assertEqual(len(sent), 3)

            # Turn 0 has no Turn history message yet; system prompt contains the Result/Intent rule.
            self.assertIn("Result:", sent[0]["messages"][0]["content"])
            self.assertIn("Intent:", sent[0]["messages"][0]["content"])
            self.assertFalse(any(
                isinstance(m.get("content"), str) and m["content"].startswith("Turn history")
                for m in sent[0]["messages"]
            ))

            # Turn 1 has msg[2] = Turn history with T0 Intent only.
            h1 = sent[1]["messages"][2]["content"]
            self.assertEqual(
                h1,
                "Turn history (intent and outcome analysis):\nT0 Intent: Approach the cup from above.",
            )

            # Turn 2 has msg[2] = Turn history with T0 Intent, T0 Result, T1 Intent,
            # and h1 is an exact byte-for-byte prefix of h2 for KV prefix caching.
            h2 = sent[2]["messages"][2]["content"]
            self.assertEqual(
                h2,
                "Turn history (intent and outcome analysis):\n"
                "T0 Intent: Approach the cup from above.\n"
                "T0 Result: Arm reached above the cup cleanly.\n"
                "T1 Intent: Descend to grasp height.",
            )
            self.assertTrue(h2.startswith(h1))
            # Single-turn sliding window still holds only 1 assistant turn per request.
            self.assertEqual(sum(1 for m in sent[2]["messages"] if m.get("role") == "assistant"), 1)

            # rounds.jsonl persists parsed turn_reflection for each turn.
            rows = [json.loads(line) for line in (run.session_dir / "agent/rounds.jsonl").read_text().splitlines()]
            self.assertEqual(rows[0]["turn_reflection"], {"result": None, "intent": "Approach the cup from above."})
            self.assertEqual(rows[1]["turn_reflection"], {
                "result": "Arm reached above the cup cleanly.",
                "intent": "Descend to grasp height.",
            })

    def test_default_motion_step_and_pre_narrow_note(self):
        from evoab.tools.gripper.contracts import MotionParameters, MoveRequest
        from evoab.tools.gripper.provider import GripperTools, tool_specs

        self.assertEqual(MotionParameters().max_step_m, 0.02)
        req = MoveRequest(targets=[{"arm": "left", "pose": [0.0, 0.0, 0.8, 0.0, 1.5, 0.0]}])
        self.assertEqual(req.max_steps, 30)
        req_long = MoveRequest(targets=[{"arm": "left", "pose": [0.0, 0.0, 0.8, 0.0, 1.5, 0.0]}], max_steps=60)
        self.assertEqual(req_long.max_steps, 60)

        specs = {spec.name: spec for spec in tool_specs(["left"])}
        self.assertEqual(specs["move"].input_schema["properties"]["max_steps"]["maximum"], 60)
        self.assertIn("0.02m", specs["move"].description)

        notes = GripperTools.prompt_contributions.fget(None)[0].system
        self.assertIn("pre-narrow `gripper_opening_m`", notes)
        self.assertIn("finger blade thickness", notes)


if __name__ == "__main__":
    unittest.main()
