"""Offline unit tests for OpenArm 2.0 FW-mini mobile base integration on the uniform runtime."""

from __future__ import annotations

import math
import time
import unittest

from evoab.embody.openarm.chassis import OpenArmChassisConfig, OpenArmMobileEpisodeAdapter
from evoab.embody.openarm.fw_mini_can import BaseOdometry, BmsFeedback, CtrlFeedback, IoFeedback
from evoab.embody.runtime.contracts import (
    ArmSample,
    ArmTopology,
    ControllerHealth,
    DriverReceipt,
    RobotSample,
    RobotTopology,
)
from evoab.envs.protocol.contracts import (
    ArmControlCapabilities,
    BaseCommand,
    BodyPathCheckRequest,
    Pose,
    RequestRejected,
)


class _FakeDriver:
    def describe(self) -> RobotTopology:
        return RobotTopology(
            arms=[
                ArmTopology(
                    name="left",
                    control_frame="arm_origin",
                    grasp_site_description="openarm_left_ee_base_link (wrist)",
                    rotation_radius_m=0.05,
                    joint_names=[f"openarm_left_joint{i}" for i in range(1, 8)],
                    control=ArmControlCapabilities(commands=["pose"]),
                    pose_native=True,
                )
            ],
            control_frequency_hz=10.0,
            max_episode_steps=100,
            physical_hardware=True,
        )

    def read_state(self, *, fresh: bool = False) -> RobotSample:
        return RobotSample(
            arms={"left": ArmSample(joints=[0.0] * 7, pose=Pose(position=[0.1, 0.1, 0.0], quaternion=[1, 0, 0, 0]), gripper=0.0)},
            measured_at=time.time(),
            health=ControllerHealth(ready=True),
        )

    def execute_step(self, cmd) -> DriverReceipt:
        return DriverReceipt(dispatched=True, accepted=True, sample=self.read_state())

    def hold_or_stop(self) -> bool:
        return True

    def close(self) -> None:
        pass


class _FakeBus:
    def __init__(self) -> None:
        self.x = self.y = self.yaw = 0.0
        self.vx = self.vy = self.wz = 0.0
        self.park_calls = 0

    def read_odometry(self):
        return (
            BaseOdometry(pose=(self.x, self.y, self.yaw), body_velocity=(self.vx, self.vy, self.wz)),
            CtrlFeedback(gear=1, vx_mps=self.vx, vy_mps=self.vy, wz_radps=self.wz, received_monotonic=time.monotonic()),
            0.01,
        )

    def read_io_feedback(self):
        return IoFeedback(False, False, False, False, True, time.monotonic()), 0.01

    def read_bms_feedback(self):
        return BmsFeedback(voltage_v=27.5, current_a=-1.0, remaining_capacity_ah=10.0, received_monotonic=time.monotonic()), 55, 0.01

    def check_motion_ready(self) -> str | None:
        return None

    def send_velocity_period(self, vx: float, vy: float, wz: float, duration_s: float) -> BaseOdometry:
        self.vx, self.vy, self.wz = vx, vy, wz
        self.x += vx * math.cos(self.yaw) * duration_s
        self.y += vx * math.sin(self.yaw) * duration_s
        self.yaw += wz * duration_s
        return self.read_odometry()[0]

    def park(self, repeats: int = 5) -> None:
        self.vx = self.vy = self.wz = 0.0
        self.park_calls += 1

    def close(self) -> None:
        self.park()


class OpenArmMobileHardwareTests(unittest.TestCase):
    def test_closed_loop_drive_geofence_and_return_to_origin(self) -> None:
        bus = _FakeBus()
        cfg = OpenArmChassisConfig(
            can_interface="can0",
            max_step_travel_m=0.25,
            max_episode_travel_m=0.40,
            control_period_s=0.05,
        )
        adapter = OpenArmMobileEpisodeAdapter(
            _FakeDriver(),
            chassis_bus=bus,
            chassis_config=cfg,
            episode_id="ep-mobile-test",
            task="mobile_test",
            instruction="move base",
            allow_motion=True,
            verify_fk_on_init=False,
        )
        try:
            state = adapter.read_state()
            self.assertIn("base_odometry", state.metadata)
            self.assertEqual(state.metadata["chassis_bms"]["battery_voltage_v"], 27.5)

            r1 = adapter.step_body(BaseCommand(forward_m=0.06))
            self.assertTrue(r1.accepted and r1.stop_confirmed)
            self.assertLessEqual(abs(bus.x - 0.06), cfg.position_tolerance_m)

            bus.x = 0.35
            with self.assertRaises(RequestRejected):
                adapter.step_body(BaseCommand(forward_m=0.10))

            r2 = adapter.step_body(BaseCommand(forward_m=-0.10))
            self.assertTrue(r2.accepted)
            self.assertLessEqual(abs(bus.x - 0.25), cfg.position_tolerance_m)

            meas = adapter.measure_state()
            self.assertIsNone(adapter.check_body_path(BodyPathCheckRequest(command=BaseCommand(forward_m=0.05), start=meas)))
            self.assertIsNotNone(adapter.check_body_path(BodyPathCheckRequest(command=BaseCommand(forward_m=0.20), start=meas)))
        finally:
            adapter.close()


if __name__ == "__main__":
    unittest.main()
