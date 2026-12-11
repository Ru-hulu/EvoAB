"""CPU validation for the uniform embodiment runtime, OpenArm Dora driver, and R1 Lite migration."""

from __future__ import annotations

import base64
import io
import json
import math
from pathlib import Path
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from evoab.embody import ROBOT_BACKENDS, robot_backend
from evoab.embody.openarm.dora_driver import OpenArmDoraConfig, OpenArmDoraDriver
from evoab.embody.openarm.hardware_server import OpenArmHardwareConfig, build_openarm_hardware_adapter
from evoab.embody.r1_lite.adapter import DispatchRefused, HardwareConfig, R1LiteHardware
from evoab.embody.runtime import (
    ArmSample,
    ArmTopology,
    ControllerHealth,
    DriverPathCommand,
    DriverReceipt,
    DriverStepCommand,
    RobotEpisodeAdapter,
    RobotSample,
    RobotTopology,
    Workspace,
)
from evoab.envs import load_integration
from evoab.envs.prepared_episode import Episode
from evoab.envs.protocol.client import EnvironmentClient
from evoab.envs.protocol.owner import OwnedAdapter
from evoab.envs.protocol.routes import build_router
from evoab.servers.hosting import create_app
from evoab.tools.gripper.provider import GripperTools
from evoab.envs.protocol.contracts import (
    ArmCommand,
    ArmControlCapabilities,
    CameraDescription,
    EpisodeInfo,
    FinishRequest,
    HoldTarget,
    Pose,
    PoseCommand,
    PosePathCheckRequest,
    PosePathFailure,
    RequestRejected,
    StateMeasurement,
)
from evoab.envs.protocol.service import EnvironmentService
from evoab.envs.protocol.snapshots import CameraFrame
from evoab.records.artifacts.store import ArtifactStore
from evoab.tools.gripper.contracts import MoveRequest, MoveTarget
from evoab.tools.gripper.motion import MotionExecutor

# Minimal 1x1 valid PNG bytes for R1 Lite compressed camera tests.
PNG_1X1 = base64.b64encode(
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02\x00\x00\x00\x90wS\xde"
    b"\x00\x00\x00\x0cIDATx\x9cc\xf8\xcf\xc0\x00\x00\x03\x01\x01\x00\x18\xdd\x8d\xb0\x00\x00\x00\x00IEND\xaeB`\x82"
).decode("ascii")


class LinearKinematics:
    """Deterministic 7-DOF FK/IK fixture mapping joints[:3] linearly to XYZ."""

    def __init__(self, sides=("left", "right"), *, collision_x: float | None = None):
        self.sides = tuple(sides)
        self.collision_x = collision_x
        self.base_y = {"left": 0.2, "right": -0.2}

    def fk(self, joints: dict[str, list[float]]) -> dict[str, Pose]:
        out = {}
        for side in self.sides:
            q = joints[side]
            out[side] = Pose(
                position=(0.3 + q[0], self.base_y[side] + q[1], 0.4 + q[2]),
                quaternion=(1.0, 0.0, 0.0, 0.0),
            )
        return out

    def solve_step(self, joints: dict[str, list[float]], targets: dict[str, Pose]) -> dict[str, list[float]]:
        solved = {}
        for side, pose in targets.items():
            q = list(joints[side])
            q[0] = pose.position[0] - 0.3
            q[1] = pose.position[1] - self.base_y[side]
            q[2] = pose.position[2] - 0.4
            solved[side] = q
        return solved

    def check_joint_pose_path(
        self, joints: dict[str, list[float]], waypoints: list[dict[str, Pose]],
    ) -> PosePathFailure | None:
        for index, point in enumerate(waypoints):
            for side in self.sides:
                pose = point[side]
                if pose.position[0] > 2.0:
                    return PosePathFailure(arm=side, waypoint_index=index, reason="ik_no_solution")
                if self.collision_x is not None and pose.position[0] >= self.collision_x:
                    return PosePathFailure(
                        arm=side,
                        waypoint_index=index,
                        reason="self_collision",
                        collision_links=(f"{side}_link3", f"{side}_link5"),
                        collision_clearance_m=-0.004,
                        segment_fraction=0.5,
                    )
        return None


class FakeCameraDriver:
    def __init__(self):
        self.closed = False
        self.capture_calls = 0

    def describe(self) -> list[CameraDescription]:
        return [CameraDescription(name="scene", role="scene", has_depth=False, has_calibration=False)]

    def capture(self, cameras: list[str] | None = None) -> tuple[float, dict[str, CameraFrame]]:
        self.capture_calls += 1
        rgb = np.zeros((24, 32, 3), dtype=np.uint8)
        return time.time(), {"scene": CameraFrame(rgb=rgb)}

    def close(self) -> None:
        self.closed = True


class FakeJointDriver:
    """In-memory joint-native System 0 driver supporting both physical and simulated policies."""

    def __init__(
        self,
        *,
        physical_hardware: bool = True,
        motion_execution: str = "stepwise",
        max_step_m: float = 0.04,
    ) -> None:
        self.physical_hardware = physical_hardware
        self.motion_execution = motion_execution
        self.max_step_m = max_step_m
        self.joints = {"left": [0.0] * 7, "right": [0.0] * 7}
        self.grippers = {"left": 1.0, "right": 1.0}
        self.health = ControllerHealth(ready=True)
        self.sample_age_s = 0.0
        self.next_error: Exception | None = None
        self.hold_calls = 0
        self.closed = False
        self.executed: list[DriverStepCommand | DriverPathCommand] = []

    def describe(self) -> RobotTopology:
        return RobotTopology(
            arms=[
                ArmTopology(
                    name=side,
                    control_frame="arm_origin",
                    grasp_site_description=f"{side}_wrist",
                    rotation_radius_m=0.1,
                    joint_names=[f"{side}_j{i}" for i in range(1, 8)],
                    control=ArmControlCapabilities(commands=["pose", "joints"]),
                    pose_native=False,
                )
                for side in ("left", "right")
            ],
            control_frequency_hz=10.0,
            max_episode_steps=50,
            physical_hardware=self.physical_hardware,
            motion_execution=self.motion_execution,
            max_step_m=self.max_step_m,
            max_step_rad=0.3,
            max_joint_step_rad=0.2,
            motion_parameters={
                "max_step_m": self.max_step_m,
                "position_tolerance_m": 0.005,
                "orientation_tolerance_rad": 0.05,
            },
            metadata={"normalized_opening_tolerance": 0.05},
        )

    def read_state(self, *, fresh: bool = False) -> RobotSample:
        return RobotSample(
            arms={
                side: ArmSample(joints=list(self.joints[side]), gripper=self.grippers[side])
                for side in ("left", "right")
            },
            measured_at=time.time() - self.sample_age_s,
            health=self.health,
        )

    def execute_step(self, command: DriverStepCommand) -> DriverReceipt:
        self.executed.append(command)
        if self.next_error is not None:
            err, self.next_error = self.next_error, None
            raise err
        for side, target in command.arms.items():
            assert target.joints is not None
            self.joints[side] = list(target.joints)
            self.grippers[side] = target.gripper
        return DriverReceipt(
            dispatched=True,
            accepted=True,
            sample=self.read_state(fresh=True),
            stop_confirmed=True,
        )

    def execute_path(self, command: DriverPathCommand) -> DriverReceipt:
        self.executed.append(command)
        final = command.waypoints[-1]
        for side, target in final.arms.items():
            if target.joints is not None:
                self.joints[side] = list(target.joints)
            elif target.pose is not None:
                self.joints[side][0] = target.pose.position[0] - 0.3
                self.joints[side][1] = target.pose.position[1] - (0.2 if side == "left" else -0.2)
                self.joints[side][2] = target.pose.position[2] - 0.4
            self.grippers[side] = target.gripper
        return DriverReceipt(
            dispatched=True,
            accepted=True,
            sample=self.read_state(fresh=True),
            stop_confirmed=True,
        )

    def hold_or_stop(self) -> bool:
        self.hold_calls += 1
        return True

    def close(self) -> None:
        self.closed = True


class MockDoraFollower:
    """Simulates OpenArm's 100 Hz Dora holding/following loop against a temp stage_dir."""

    def __init__(self, stage_dir: Path, *, epoch: str = "epoch-test-1", bus_healthy: bool = True) -> None:
        self.stage_dir = stage_dir
        self.status_dir = stage_dir / "status"
        self.status_dir.mkdir(parents=True, exist_ok=True)
        self.epoch = epoch
        self.bus_healthy = bus_healthy
        self.positions = {"left": [0.0] * 8, "right": [0.0] * 8}
        self.targets = {"left": [0.0] * 8, "right": [0.0] * 8}
        self.velocities = {"left": [0.0] * 8, "right": [0.0] * 8}
        self.mode = {"left": "holding", "right": "holding"}
        self.last_seq: int | None = None
        self.hold_seen = False
        self.reject_next: str | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._write_status()

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)

    def _write_status(self) -> None:
        now = time.time()
        for side in ("left", "right"):
            payload = {
                "side": side,
                "updated_at": now,
                "control_epoch": self.epoch,
                "mode": self.mode[side],
                "powered": True,
                "fault": "",
                "feedback_fresh": True,
                "bus": {
                    "bus_off": 0,
                    "error_passive": 0 if self.bus_healthy else 1,
                    "healthy": self.bus_healthy,
                    "link_running": True,
                },
                "positions": list(self.positions[side]),
                "velocities": list(self.velocities[side]),
            }
            tmp = self.status_dir / f".arm-{side}-status.tmp"
            tmp.write_text(json.dumps(payload), encoding="utf-8")
            tmp.replace(self.status_dir / f"arm-{side}-status.json")

    def _run(self) -> None:
        dt = 0.01
        max_vel = 0.4  # rad/s
        while not self._stop.is_set():
            move_path = self.stage_dir / "agent_move.json"
            if move_path.is_file():
                try:
                    doc = json.loads(move_path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    doc = None
                if isinstance(doc, dict) and doc.get("seq") != self.last_seq:
                    self.last_seq = doc.get("seq")
                    if doc.get("mode") == "hold":
                        self.hold_seen = True
                        for side in ("left", "right"):
                            self.targets[side] = list(self.positions[side])
                            self.mode[side] = "holding"
                    elif self.reject_next is not None:
                        reason, self.reject_next = self.reject_next, None
                        receipt = {"seq": self.last_seq, "accepted": False, "dispatched": False, "error": reason}
                        tmp = self.stage_dir / ".agent_move_receipt.tmp"
                        tmp.write_text(json.dumps(receipt), encoding="utf-8")
                        tmp.replace(self.stage_dir / "agent_move_receipt.json")
                    elif isinstance(doc.get("targets"), dict):
                        for side, vals in doc["targets"].items():
                            self.targets[side] = [float(v) for v in vals]
                            self.mode[side] = "following"
            for side in ("left", "right"):
                moving = False
                for i in range(8):
                    diff = self.targets[side][i] - self.positions[side][i]
                    step = max(-max_vel * dt, min(max_vel * dt, diff))
                    self.positions[side][i] += step
                    self.velocities[side][i] = step / dt
                    if abs(diff) > 1e-4:
                        moving = True
                if not moving:
                    self.mode[side] = "holding"
            self._write_status()
            time.sleep(dt)


class FakeR1Transport:
    def __init__(self) -> None:
        self.poses = {
            "left": Pose(position=(0.3, 0.2, 0.4), quaternion=(1.0, 0.0, 0.0, 0.0)),
            "right": Pose(position=(0.3, -0.2, 0.4), quaternion=(1.0, 0.0, 0.0, 0.0)),
        }
        self.grippers_mm = {"left": 100.0, "right": 100.0}
        self.next_error: Exception | None = None
        self.step_payloads: list[dict] = []
        self.closed = False

    def request(self, operation: str, **payload) -> dict:
        if operation == "read_cameras":
            return {
                "captured_at": time.time(),
                "images": {name: PNG_1X1 for name in payload["cameras"]},
            }
        if operation == "read":
            data = {
                "captured_at": time.time(),
                "arms": {
                    side: {
                        "pose": self.poses[side].model_dump(mode="json"),
                        "frame_id": "base_link",
                        "joints": [0.0] * 6,
                        "gripper_mm": self.grippers_mm[side],
                    }
                    for side in ("left", "right")
                },
            }
            if payload.get("cameras"):
                data["images"] = {name: PNG_1X1 for name in payload["cameras"]}
            return data
        if operation == "step":
            self.step_payloads.append(payload)
            if self.next_error is not None:
                err, self.next_error = self.next_error, None
                raise err
            for side, target in payload["targets"].items():
                self.poses[side] = Pose.model_validate(target["pose"])
                if target["send_gripper"]:
                    self.grippers_mm[side] = 100.0 * target["gripper"]
            return self.request("read", cameras=[], fresh=True)
        raise ValueError(f"Unexpected operation {operation}")

    def close(self) -> None:
        self.closed = True


class UniformRobotRuntimeTests(unittest.TestCase):
    def test_stepwise_move_hold_and_feasibility_over_environment_service(self):
        driver = FakeJointDriver(physical_hardware=True, max_step_m=0.04)
        cameras = FakeCameraDriver()
        kinematics = LinearKinematics(collision_x=0.45)
        adapter = RobotEpisodeAdapter(
            driver,
            episode_id="ep-uniform-1",
            task="reach_left",
            instruction="Lift the left wrist.",
            kinematics=kinematics,
            cameras=cameras,
            workspace={"left": Workspace(lower_m=(0.1, 0.0, 0.2), upper_m=(0.6, 0.5, 0.7))},
            feedback_max_age_s=0.5,
        )

        with tempfile.TemporaryDirectory() as td:
            artifacts = ArtifactStore(Path(td))
            info = EpisodeInfo(
                episode_id="ep-uniform-1",
                task="Lift the left wrist.",
                integration="openarm",
                environment=adapter.description,
                capabilities=["pose", "published_observations"],
            )
            service = EnvironmentService(adapter, info, artifacts)
            service.initialize()
            try:
                caps = set(service.info().capabilities)
                self.assertTrue({"pose", "hold_current_pose", "live_robot_state", "pose_path_ik"} <= caps)

                # Read-only feasibility check detects collision without moving state_version.
                start_meas = service.measure_state()
                before_version = start_meas.state.state_version
                blocked = Pose(position=(0.46, 0.2, 0.4), quaternion=(1.0, 0.0, 0.0, 0.0))
                right_hold = start_meas.state.arms["right"].control_pose
                check = adapter.check_pose_path(
                    PosePathCheckRequest(start=start_meas, waypoints=[{"left": blocked, "right": right_hold}])
                )
                self.assertIsNotNone(check)
                self.assertEqual(check.reason, "self_collision")
                self.assertEqual(adapter.read_state().state_version, before_version)

                # MotionExecutor.move on left arm only holds right arm and reaches goal cleanly.
                backend = SimpleNamespace(
                    description=adapter.description,
                    supports_pose_hold=True,
                    read_state=adapter.read_state,
                    step_pose=adapter.step_pose,
                )
                feedback = MotionExecutor(backend).move(
                    MoveRequest(targets=[MoveTarget(arm="left", pose=(0.38, 0.2, 0.44, 0.0, 0.0, 0.0))])
                )
                self.assertTrue(feedback["pose_reached"])
                self.assertEqual(feedback["stop_reason"], "pose_reached")
                self.assertEqual(feedback["steps_executed"], 3)
                # Right arm remained stationary throughout.
                self.assertAlmostEqual(adapter.read_state().arms["right"].control_pose.position[0], 0.3)

                obs = adapter.capture()
                self.assertIn("scene", obs.cameras)
                self.assertGreaterEqual(cameras.capture_calls, 2)
            finally:
                service.close()
        self.assertGreaterEqual(driver.hold_calls, 1)
        self.assertTrue(driver.closed)
        self.assertTrue(cameras.closed)

    def test_safety_preflight_dispatch_refused_and_fault_latch(self):
        driver = FakeJointDriver(physical_hardware=True, max_step_m=0.04)
        adapter = RobotEpisodeAdapter(
            driver,
            episode_id="ep-safety",
            task="safety",
            instruction="Test safety gates.",
            kinematics=LinearKinematics(),
            workspace={"left": Workspace(lower_m=(0.2, 0.0, 0.2), upper_m=(0.4, 0.4, 0.6))},
            feedback_max_age_s=0.2,
        )
        valid_cmd = PoseCommand(
            solver="native",
            arms={
                "left": ArmCommand(pose=Pose(position=(0.32, 0.2, 0.4), quaternion=(1.0, 0.0, 0.0, 0.0)), gripper=1.0),
                "right": HoldTarget(hold_current=True),
            },
        )

        # 1. Workspace violation is rejected before dispatch.
        out_of_box = PoseCommand(
            solver="native",
            arms={
                "left": ArmCommand(pose=Pose(position=(0.45, 0.2, 0.4), quaternion=(1.0, 0.0, 0.0, 0.0)), gripper=1.0),
                "right": HoldTarget(hold_current=True),
            },
        )
        with self.assertRaises(RequestRejected):
            adapter.step_pose(out_of_box)

        # 2. Stale feedback is rejected before dispatch.
        driver.sample_age_s = 1.0
        with self.assertRaises(RequestRejected):
            adapter.step_pose(valid_cmd)
        driver.sample_age_s = 0.0

        # 3. Unhealthy controller is rejected before dispatch.
        driver.health = ControllerHealth(ready=False, fault="bus unhealthy")
        with self.assertRaises(RequestRejected):
            adapter.step_pose(valid_cmd)
        driver.health = ControllerHealth(ready=True)

        # 4. DispatchRefused leaves episode active.
        driver.next_error = DispatchRefused("rejected before bus write")
        with self.assertRaises(RequestRejected):
            adapter.step_pose(valid_cmd)
        self.assertFalse(adapter.ended)
        self.assertEqual(adapter.read_state().state_version, 0)

        # 5. Subsequent valid command succeeds.
        receipt = adapter.step_pose(valid_cmd)
        self.assertTrue(receipt.accepted)
        self.assertTrue(receipt.stop_confirmed)
        self.assertIn("held_poses_at_dispatch", receipt.diagnostics)

        # 6. Transport exception mid-dispatch latches fault and requires operator recovery.
        driver.next_error = RuntimeError("IPC pipe broken")
        fault_receipt = adapter.step_pose(valid_cmd)
        self.assertFalse(fault_receipt.accepted)
        self.assertEqual(fault_receipt.execution_outcome, "unknown")
        self.assertFalse(fault_receipt.stop_confirmed)
        self.assertTrue(fault_receipt.requires_operator_recovery)
        self.assertTrue(adapter.ended)
        self.assertGreaterEqual(driver.hold_calls, 1)
        with self.assertRaises(RequestRejected):
            adapter.step_pose(valid_cmd)
        outcome = adapter.finish("faulted")
        self.assertIsNone(outcome["task_success"])
        self.assertTrue(outcome["requires_operator_recovery"])
        adapter.close()

    def test_openarm_dora_driver_settle_loop_prevents_false_stall_and_checks_bus_health(self):
        with tempfile.TemporaryDirectory() as td:
            stage = Path(td)
            follower = MockDoraFollower(stage, bus_healthy=True)
            follower.start()
            try:
                cfg = OpenArmHardwareConfig(
                    arms=OpenArmDoraConfig(
                        stage_dir=stage,
                        sides=("left", "right"),
                        control_period_s=0.06,
                        settle_timeout_s=1.0,
                        poll_interval_s=0.01,
                        max_step_m=0.03,
                        max_joint_step_rad=0.08,
                        position_tolerance_m=0.008,
                    )
                )
                adapter = build_openarm_hardware_adapter(
                    cfg,
                    episode_id="ep-openarm-dora",
                    task="openarm_reach",
                    instruction="Raise left wrist by 5 cm.",
                    allow_motion=True,
                    kinematics=LinearKinematics(),
                )
                backend = SimpleNamespace(
                    description=adapter.description,
                    supports_pose_hold=True,
                    read_state=adapter.read_state,
                    step_pose=adapter.step_pose,
                )
                # Multi-step move waits for real follower convergence instead of stalling.
                feedback = MotionExecutor(backend).move(
                    MoveRequest(targets=[MoveTarget(arm="left", pose=(0.35, 0.2, 0.45, 0.0, 0.0, 0.0))])
                )
                self.assertTrue(feedback["pose_reached"], feedback)
                self.assertEqual(feedback["stop_reason"], "pose_reached")
                self.assertGreaterEqual(feedback["steps_executed"], 2)
                actual_left = adapter.read_state().arms["left"].control_pose.position
                self.assertAlmostEqual(actual_left[0], 0.35, delta=0.01)
                self.assertAlmostEqual(actual_left[2], 0.45, delta=0.01)

                # Explicit operator receipt rejection does not latch a hardware fault.
                follower.reject_next = "operator paused"
                with self.assertRaises(RequestRejected):
                    adapter.step_pose(
                        PoseCommand(
                            solver="native",
                            arms={
                                "left": ArmCommand(
                                    pose=Pose(position=(0.36, 0.2, 0.45), quaternion=(1.0, 0.0, 0.0, 0.0)),
                                    gripper=0.0,
                                ),
                                "right": HoldTarget(hold_current=True),
                            },
                        )
                    )
                self.assertFalse(adapter.ended)

                # Unhealthy CAN bus (e.g. error_passive=1) blocks dispatch cleanly before writing.
                follower.bus_healthy = False
                time.sleep(0.05)
                with self.assertRaises(RequestRejected) as ctx:
                    adapter.step_pose(
                        PoseCommand(
                            solver="native",
                            arms={
                                "left": ArmCommand(
                                    pose=Pose(position=(0.36, 0.2, 0.45), quaternion=(1.0, 0.0, 0.0, 0.0)),
                                    gripper=0.0,
                                ),
                                "right": HoldTarget(hold_current=True),
                            },
                        )
                    )
                self.assertIn("bus unhealthy", str(ctx.exception))

                # Finish and close publish a hold command.
                adapter.finish("done")
                time.sleep(0.05)
                self.assertTrue(follower.hold_seen)
                adapter.close()
            finally:
                follower.stop()

    def test_r1_lite_hardware_migrated_to_uniform_runtime(self):
        transport = FakeR1Transport()
        camera_transport = FakeR1Transport()
        config = HardwareConfig(sdk_version="test-1.0", frame_id="base_link")
        adapter = R1LiteHardware(
            transport,
            config,
            episode_id="ep-r1",
            task="tabletop",
            instruction="Move left arm.",
            camera_transport=camera_transport,
        )
        self.assertTrue(hasattr(adapter, "capture_cameras"))
        self.assertTrue(adapter.description.metadata["physical_hardware"])
        backend = SimpleNamespace(
            description=adapter.description,
            supports_pose_hold=True,
            read_state=adapter.read_state,
            step_pose=adapter.step_pose,
        )
        feedback = MotionExecutor(backend).move(
            MoveRequest(targets=[MoveTarget(arm="left", pose=(0.38, 0.2, 0.4, 0.0, 0.0, 0.0))])
        )
        self.assertTrue(feedback["pose_reached"])
        self.assertGreaterEqual(len(transport.step_payloads), 2)

        obs = adapter.capture()
        self.assertIn("scene", obs.cameras)
        self.assertEqual(obs.cameras["scene"].dimensions, (1, 1))

        # DispatchRefused keeps episode active; unknown runtime error latches fault.
        transport.next_error = DispatchRefused("subscriber missing")
        with self.assertRaises(RequestRejected):
            adapter.step_pose(
                PoseCommand(
                    solver="native",
                    arms={
                        "left": ArmCommand(
                            pose=Pose(position=(0.34, 0.2, 0.4), quaternion=(1.0, 0.0, 0.0, 0.0)),
                            gripper=1.0,
                        ),
                        "right": HoldTarget(hold_current=True),
                    },
                )
            )
        self.assertFalse(adapter.ended)

        outcome = adapter.finish("completed")
        self.assertIsNone(outcome["task_success"])
        adapter.close()
        self.assertTrue(transport.closed)
        self.assertTrue(camera_transport.closed)

    def test_simulation_parity_wholepath_and_task_evaluator(self):
        class GoalEvaluator:
            def identity(self):
                return "Move left arm to x=0.40.", {"benchmark": "sim_fixture", "task_id": "reach_x"}

            def evaluate(self, sample: RobotSample, *, steps: int, reason: str, status: str | None):
                reached = abs(sample.arms["left"].joints[0] - 0.10) < 1e-3
                return {"task_success": reached, "native_steps": steps, "reason": reason}

        driver = FakeJointDriver(physical_hardware=False, motion_execution="wholepath")
        adapter = RobotEpisodeAdapter(
            driver,
            episode_id="ep-sim",
            task="reach_x",
            instruction="ignored",
            kinematics=LinearKinematics(),
            evaluator=GoalEvaluator(),
        )
        self.assertFalse(adapter.description.metadata["physical_hardware"])
        self.assertEqual(adapter.description.metadata["motion_execution"], "wholepath")
        self.assertTrue(hasattr(adapter, "step_path"))
        backend = SimpleNamespace(
            description=adapter.description,
            supports_pose_hold=True,
            read_state=adapter.read_state,
            step_path=adapter.step_path,
        )
        feedback = MotionExecutor(backend).move(
            MoveRequest(targets=[MoveTarget(arm="left", pose=(0.40, 0.2, 0.4, 0.0, 0.0, 0.0))])
        )
        self.assertEqual(feedback["execution"], "wholepath")
        self.assertTrue(feedback["pose_reached"])
        outcome = adapter.finish("reached")
        self.assertTrue(outcome["task_success"])
        adapter.close()

    def test_backend_registry_and_hardware_integration_specs(self):
        self.assertIn("openarm", ROBOT_BACKENDS)
        self.assertIn("openarm_gazebo", ROBOT_BACKENDS)
        self.assertIn("r1_lite", ROBOT_BACKENDS)
        self.assertIn("r1_lite_mujoco", ROBOT_BACKENDS)
        self.assertTrue(robot_backend("openarm", "hardware").physical)
        self.assertFalse(robot_backend("openarm", "gazebo").physical)

        for name in ("openarm", "r1_lite"):
            spec = load_integration(name).get_integration_spec()
            self.assertFalse(spec.allow_automatic_retry)
            bad_args = SimpleNamespace(
                deploy=True,
                sam3_url=None,
                run_id=None,
                task=None,
                model=None,
            )
            with self.assertRaises(ValueError):
                spec.validate_cli(bad_args)

    def test_end_to_end_http_v4_client_and_gripper_tools(self):
        import socket
        import uvicorn

        driver = FakeJointDriver(physical_hardware=True, max_step_m=0.04)
        cameras = FakeCameraDriver()
        kinematics = LinearKinematics(collision_x=0.50)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            service_artifacts = ArtifactStore(root / "service")
            client_artifacts = ArtifactStore(root / "client")
            owned = OwnedAdapter(
                lambda: RobotEpisodeAdapter(
                    driver,
                    episode_id="ep-http-e2e",
                    task="reach_left",
                    instruction="Move left wrist to x=0.38.",
                    kinematics=kinematics,
                    cameras=cameras,
                    feedback_max_age_s=0.5,
                )
            )
            info = EpisodeInfo(
                episode_id="ep-http-e2e",
                task="Move left wrist to x=0.38.",
                integration="openarm",
                environment=owned.description,
                capabilities=["pose", "published_observations"],
            )
            service = EnvironmentService(owned, info, service_artifacts)
            service.initialize()
            app = create_app(build_router(service))
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
            server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
            thread = threading.Thread(target=server.run, daemon=True)
            thread.start()
            for _ in range(100):
                if server.started:
                    break
                time.sleep(0.02)
            self.assertTrue(server.started)

            env_client = EnvironmentClient(f"http://127.0.0.1:{port}", timeout_s=10)
            try:
                connected = env_client.connect()
                self.assertEqual(connected.integration, "openarm")
                self.assertIn("pose_path_ik", connected.capabilities)
                self.assertIn("hold_current_pose", connected.capabilities)
                self.assertIn("live_robot_state", connected.capabilities)

                episode = Episode(env_client, connected, root / "run", artifacts=client_artifacts)
                tools = GripperTools(episode)
                self.assertIn("move", tools.names)
                self.assertIn("check_move_feasibility", tools.names)

                # 1. check_move_feasibility detects collision over HTTP v4 without executing.
                bad = tools.check_move_feasibility(
                    targets=[{"arm": "left", "pose": [0.52, 0.2, 0.4, 0.0, 0.0, 0.0]}]
                )
                self.assertFalse(bad.extra["kinematically_feasible"])
                self.assertEqual(bad.extra["failure"]["reason"], "self_collision")
                self.assertEqual(episode.state.native_steps, 0)

                # 2. check_move_feasibility approves reachable goal.
                good = tools.check_move_feasibility(
                    targets=[{"arm": "left", "pose": [0.38, 0.2, 0.4, 0.0, 0.0, 0.0]}]
                )
                self.assertTrue(good.extra["kinematically_feasible"])

                # 3. move executes over HTTP v4, reaches goal, confirms stop, and omits redundant camera calibration.
                result = tools.move(targets=[{"arm": "left", "pose": [0.38, 0.2, 0.4, 0.0, 0.0, 0.0]}])
                self.assertTrue(result.success)
                self.assertTrue(result.extra["feedback"]["pose_reached"])
                self.assertEqual(result.extra["feedback"]["stop_reason"], "pose_reached")
                self.assertTrue(result.action.complete)
                self.assertTrue(result.action.stopped)
                self.assertNotIn("camera_calibration", result.extra)
                self.assertEqual(result.images, [])
                self.assertEqual(episode.state.native_steps, 2)

                # 4. finish over HTTP v4 parks/holds hardware and returns task_success=None.
                reply = env_client.finish(FinishRequest(reason="completed"))
                self.assertIsNone(reply["outcome"]["task_success"])
                self.assertGreaterEqual(driver.hold_calls, 1)
            finally:
                env_client.close()
                server.should_exit = True
                thread.join(timeout=5.0)
                client_artifacts.close()
                service.close()
                service_artifacts.close()

    def test_openarm_hardware_server_probe_cli(self):
        from evoab.embody.openarm import hardware_server

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            stage = root / "stage"
            follower = MockDoraFollower(stage, bus_healthy=True)
            follower.start()
            try:
                cfg_path = root / "openarm.toml"
                cfg_path.write_text(f'[arms]\nstage_dir = "{stage}"\n', encoding="utf-8")
                buf = io.StringIO()
                with (
                    patch.object(hardware_server, "OpenArmDualKinematics", return_value=LinearKinematics()),
                    patch("sys.stdout", buf),
                ):
                    hardware_server.main(["--hardware-config", str(cfg_path), "--probe"])
                output = json.loads(buf.getvalue())
                self.assertIn("left", output["state"]["arms"])
                self.assertIn("right", output["state"]["arms"])
                self.assertEqual(output["camera_shapes"], {})
            finally:
                follower.stop()


if __name__ == "__main__":
    unittest.main()
