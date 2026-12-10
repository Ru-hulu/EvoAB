"""Offline CPU validation for OpenArm per-side gripper polarity, feedforward clamping, and IK constraints."""

from __future__ import annotations

import math
from pathlib import Path
import sys
import tempfile
import time
import types
import unittest
from unittest.mock import patch

from evoab.embody.openarm.dora_driver import OpenArmDoraConfig, OpenArmDoraDriver
from evoab.embody.openarm.kinematics import _check_path, _solve_side
from evoab.embody.runtime import ArmStepTarget, DriverStepCommand
from evoab.envs.protocol.contracts import Pose


class OpenArmDoraArmControlTest(unittest.TestCase):
    def test_per_side_gripper_polarity_and_default_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = OpenArmDoraConfig(
                stage_dir=Path(tmp),
                sides=("left", "right"),
                gripper_closed_rad=0.0,
                gripper_open_rad=-math.pi / 4,
                left_gripper_open_rad=math.pi / 4,
                right_gripper_open_rad=-math.pi / 4,
            )
            driver = OpenArmDoraDriver(cfg)

            self.assertAlmostEqual(driver.rad_from_opening(1.0, "left"), math.pi / 4, places=6)
            self.assertAlmostEqual(driver.rad_from_opening(1.0, "right"), -math.pi / 4, places=6)
            self.assertAlmostEqual(driver.opening_from_rad(math.pi / 8, "left"), 0.5, places=6)
            self.assertAlmostEqual(driver.opening_from_rad(-math.pi / 8, "right"), 0.5, places=6)

            default_driver = OpenArmDoraDriver(OpenArmDoraConfig(stage_dir=Path(tmp)))
            self.assertAlmostEqual(default_driver.rad_from_opening(1.0, "left"), -math.pi / 4, places=6)
            self.assertAlmostEqual(default_driver.rad_from_opening(1.0, "right"), -math.pi / 4, places=6)

    def test_gravity_feedforward_and_step_slew_clamping(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = OpenArmDoraConfig(
                stage_dir=Path(tmp),
                sides=("left",),
                left_gripper_open_rad=math.pi / 4,
                max_joint_step_rad=0.08,
                max_gripper_step_rad=0.25,
                gravity_feedforward_max_rad=0.05,
                settle_timeout_s=0.2,
                control_period_s=0.05,
            )
            driver = OpenArmDoraDriver(cfg)
            now = time.time()

            before_report = {
                "updated_at": now,
                "control_epoch": "ep-1",
                "mode": "holding",
                "powered": True,
                "bus": {"link_running": True, "healthy": True},
                "positions": [0.0] * 8,
                "command_positions": [0.20, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                "velocities": [0.0] * 8,
            }
            after_report = {**before_report, "updated_at": now + 1.0}
            before_sample = driver._parse_reports({"left": before_report})
            after_sample = driver._parse_reports({"left": after_report})
            self.assertEqual(before_sample.arms["left"].metadata["command_joints"][0], 0.20)

            sent_docs: list[dict] = []
            cmd = DriverStepCommand(frame_id="arm_origin",
                arms={"left": ArmStepTarget(joints=[0.04, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], gripper=1.0)}
            )
            with (
                patch.object(driver, "read_state", side_effect=lambda fresh=True: before_sample if fresh else after_sample),
                patch.object(driver, "_write_move_doc", side_effect=sent_docs.append),
                patch.object(driver, "_read_receipt_for", return_value=None),
                patch.object(driver, "_is_settled", return_value=(True, True)),
            ):
                receipt = driver.execute_step(cmd)

            self.assertTrue(receipt.accepted)
            self.assertEqual(len(sent_docs), 1)
            sent = sent_docs[0]["targets"]["left"]
            # 0.04 + clamped_ff(0.05) = 0.09 -> slew-clamped to 0.08 * 0.95 = 0.076 rad.
            self.assertAlmostEqual(sent[0], 0.076, places=5)
            # Gripper step clamped to 0.25 * 0.95 = 0.2375 rad.
            self.assertAlmostEqual(sent[7], 0.2375, places=5)


class OpenArmKinematicsConstraintsTest(unittest.TestCase):
    def test_solve_side_and_check_path_forward_ik_constraints(self) -> None:
        captured_configs: list[object] = []

        class FakeIKConstraints:
            def __init__(self, singularity_ratio_stop: float, singularity_ratio_slow: float) -> None:
                self.singularity_ratio_stop = singularity_ratio_stop
                self.singularity_ratio_slow = singularity_ratio_slow

        def fake_step(side: str, joints: list[float], target: tuple[float, ...], config=None) -> list[float]:
            captured_configs.append(config)
            q = list(joints)
            for i in range(3):
                q[i] = 0.5 * q[i] + 0.5 * target[i]
            return q

        def fake_fk(side: str, joints: list[float]) -> list[float]:
            return [joints[0], joints[1], joints[2], 1.0, 0.0, 0.0, 0.0]

        fake_mod = types.ModuleType("robot_runtime.openarm_ik")
        fake_mod.IKConstraints = FakeIKConstraints
        fake_mod.step = fake_step
        fake_mod.fk = fake_fk
        fake_pkg = types.ModuleType("robot_runtime")
        fake_pkg.openarm_ik = fake_mod

        class NoCollision:
            def check_segment(self, _a, _b):
                return None

        target = Pose(position=(0.2, 0.1, -0.1), quaternion=(1.0, 0.0, 0.0, 0.0))
        with patch.dict(sys.modules, {"robot_runtime": fake_pkg, "robot_runtime.openarm_ik": fake_mod}):
            sol = _solve_side("left", [0.0] * 7, target)
            self.assertEqual(len(sol), 7)
            self.assertAlmostEqual(captured_configs[-1].singularity_ratio_stop, 0.005)
            self.assertAlmostEqual(captured_configs[-1].singularity_ratio_slow, 0.02)

            failure = _check_path("left", [0.0] * 7, [target], NoCollision())
            self.assertIsNone(failure)


if __name__ == "__main__":
    unittest.main()
