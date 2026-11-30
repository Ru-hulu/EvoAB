"""Translate the Galaxea SDK's measured state and pose control to environment primitives."""

from __future__ import annotations

import base64
import io
import math
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Protocol

import numpy as np
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, model_validator

from evoab.envs.protocol.contracts import (
    ActionCommand,
    ArmCommand,
    ArmControlCapabilities,
    ArmDescription,
    ArmState,
    CameraDescription,
    EnvironmentDescription,
    EnvironmentState,
    FiniteFloat,
    HoldTarget,
    JointCommand,
    NativeCommand,
    Pose,
    PoseCommand,
    PosePathCheckRequest,
    PosePathFailure,
    RequestRejected,
    StateMeasurement,
    StepReceipt,
    Vector3,
)
from evoab.envs.protocol.snapshots import CameraFrame, CapturedObservation

if TYPE_CHECKING:
    from evoab.envs.r1_lite.kinematics import PosePathIK

ARMS = ("left", "right")


class Workspace(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    lower_m: Vector3
    upper_m: Vector3

    @model_validator(mode="after")
    def check_bounds(self):
        if any(lower >= upper for lower, upper in zip(self.lower_m, self.upper_m)):
            raise ValueError("Each lower bound must be below the corresponding upper bound")
        return self

    def contains(self, position: Vector3) -> bool:
        return all(lo <= value <= hi for lo, value, hi in zip(self.lower_m, position, self.upper_m))


class KinematicsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    urdf: Path
    base_link: str = Field(min_length=1)
    tip_links: dict[Literal["left", "right"], str]

    @model_validator(mode="after")
    def check_links(self):
        if set(self.tip_links) != set(ARMS) or len({self.base_link, *self.tip_links.values()}) != 3:
            raise ValueError("Configure a distinct SDK tip link for each arm and a common base link")
        return self


class HardwareConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    sdk_version: str = Field(min_length=1)
    frame_id: str = Field(min_length=1, max_length=128)
    # Set to an empty string when the SDK omits the frame ID and the operator has verified its frame.
    feedback_frame_id: str | None = None
    scene_topic: str = "/hdas/camera_head/left_raw/image_raw_color/compressed"
    workspace: dict[Literal["left", "right"], Workspace] = Field(default_factory=dict)
    kinematics: KinematicsConfig | None = None
    control_period_s: float = Field(default=0.1, ge=0.05, le=1, allow_inf_nan=False)
    feedback_timeout_s: float = Field(default=2.0, ge=0.5, le=15, allow_inf_nan=False)
    feedback_max_age_s: float = Field(default=0.3, gt=0, le=1, allow_inf_nan=False)
    max_step_m: float = Field(default=0.025, gt=0, le=0.05, allow_inf_nan=False)
    max_step_rad: float = Field(default=0.15, gt=0, le=0.35, allow_inf_nan=False)
    max_episode_steps: int = Field(default=500, gt=0)

    @model_validator(mode="after")
    def check_setup(self):
        if self.feedback_timeout_s <= self.control_period_s:
            raise ValueError("The feedback timeout must exceed the control period")
        if not self.scene_topic.startswith("/") or not self.scene_topic.endswith("/compressed"):
            raise ValueError("Use the absolute topic of a ROS CompressedImage scene camera")
        return self


class RobotState(BaseModel):
    """Fresh measured values returned by the SDK worker, in ROS units."""

    model_config = ConfigDict(extra="forbid")
    pose: Pose
    frame_id: str
    joints: list[FiniteFloat] = Field(min_length=6, max_length=6)
    gripper_mm: FiniteFloat = Field(ge=0, le=100)


class Feedback(BaseModel):
    model_config = ConfigDict(extra="forbid")
    arms: dict[Literal["left", "right"], RobotState]
    captured_at: FiniteFloat = Field(gt=0)
    scene: str | None = None


class Transport(Protocol):
    def request(self, operation: str, **payload) -> dict: ...
    def close(self) -> None: ...


class DispatchRefused(RuntimeError):
    """The worker confirmed that it published none of the command."""


def angular_distance(a: Pose, b: Pose) -> float:
    dot = abs(sum(x * y for x, y in zip(a.quaternion, b.quaternion)))
    return 2 * math.acos(min(1.0, dot))


class R1LiteHardware:
    check_pose_path: Callable[[PosePathCheckRequest], PosePathFailure | None]

    def __init__(self, transport: Transport, config: HardwareConfig, *, episode_id: str, task: str, instruction: str):
        self.transport = transport
        self.config = config
        self.episode_id, self.task, self.instruction = episode_id, task, instruction
        self.steps = 0
        self.state_version = 0
        self.fault: str | None = None
        self.outcome: dict | None = None
        self.feedback = self._read()
        self.gripper_targets = {side: arm.gripper_mm / 100 for side, arm in self.feedback.arms.items()}
        self._sent_grippers: set[str] = set()
        # The planner uses the same bounds as the hardware adapter for individual waypoints.
        radius = max(0.1, config.max_step_m / config.max_step_rad)
        self.description = EnvironmentDescription(
            arms=[
                ArmDescription(
                    name=side,
                    control_frame=config.frame_id,
                    grasp_site_description="Galaxea SDK end-effector pose origin.",
                    rotation_radius_m=radius,
                    joint_names=[f"{side}_arm_joint{i}" for i in range(1, 7)],
                    control=ArmControlCapabilities(commands=["pose"]),
                )
                for side in ARMS
            ],
            cameras=[CameraDescription(name="scene", has_depth=False, has_calibration=False)],
            control_frequency_hz=1 / config.control_period_s,
            max_episode_steps=config.max_episode_steps,
            metadata={
                "physical_hardware": True,
                "normalized_opening_tolerance": 0.05,
                "finish_statuses": ["success", "failure", "give_up"],
                "motion_profiles": {
                    profile: {
                        "max_step_m": min(config.max_step_m * 0.8, increment),
                        "position_tolerance_m": position_tolerance,
                        "orientation_tolerance_rad": orientation_tolerance,
                    }
                    for profile, increment, position_tolerance, orientation_tolerance in (
                        ("standard", 0.025, 0.02, 0.10),
                        ("approach", 0.018, 0.015, 0.08),
                        ("precision", 0.006, 0.005, 0.05),
                    )
                },
            },
        )
        if config.kinematics is not None:
            from evoab.envs.r1_lite.kinematics import load_hardware_kinematics

            model = config.kinematics
            self._ik: PosePathIK = load_hardware_kinematics(
                model.urdf, model.base_link, model.tip_links,
                {arm.name: arm.joint_names for arm in self.description.arms},
            )
            self._kinematics_seed(self.feedback)
            self.check_pose_path = self._check_pose_path

    @property
    def ended(self) -> bool:
        return self.fault is not None or self.outcome is not None or self.steps >= self.config.max_episode_steps

    def episode_identity(self):
        return self.instruction, {"task_id": self.task, "sdk_version": self.config.sdk_version}

    def _decode(self, data: dict) -> Feedback:
        feedback = Feedback.model_validate(data)
        frame = self.config.feedback_frame_id
        if frame is None:
            frame = self.config.frame_id
        if set(feedback.arms) != set(ARMS) or any(arm.frame_id != frame for arm in feedback.arms.values()):
            raise ValueError("SDK feedback is missing an arm or uses an unexpected frame")
        return feedback

    def _read(self, *, image: bool = False, fresh: bool = False) -> Feedback:
        return self._decode(self.transport.request("read", image=image, fresh=fresh))

    def _state(self, feedback: Feedback | None = None) -> EnvironmentState:
        return EnvironmentState(
            arms={
                side: ArmState(
                    control_pose=arm.pose,
                    joints=arm.joints,
                    gripper=arm.gripper_mm / 100,
                    gripper_command=self.gripper_targets[side],
                    metadata={"gripper_opening_measured": True},
                )
                for side, arm in (feedback or self.feedback).arms.items()
            },
            state_version=self.state_version,
            native_steps=self.steps,
            ended=self.ended,
            metadata={"motion_fault": self.fault, "feedback_stale": feedback is None} if self.fault else {},
        )

    def read_state(self) -> EnvironmentState:
        # The service reads the measurement paired with a receipt. Capture and
        # command preflight explicitly acquire fresh feedback.
        return self._state()

    def measure_state(self) -> StateMeasurement:
        feedback = self._read()
        return StateMeasurement(state=self._state(feedback), measured_at=feedback.captured_at)

    def _kinematics_seed(self, feedback: Feedback) -> np.ndarray:
        seed = self._ik.seed_from_joints({side: arm.joints for side, arm in feedback.arms.items()})
        for side, pose in self._ik.poses(seed).items():
            measured = feedback.arms[side].pose
            if math.dist(pose.position, measured.position) > 0.005 or angular_distance(pose, measured) > 0.05:
                raise RequestRejected(f"The {side} URDF tip does not match live SDK pose feedback")
        return seed

    def _check_pose_path(self, request: PosePathCheckRequest) -> PosePathFailure | None:
        try:
            feedback = self._read(fresh=True)
        except (RuntimeError, ValueError, OSError) as error:
            raise RequestRejected(f"Fresh robot state is unavailable: {error}") from error
        start = request.start.state.arms
        if start.keys() != feedback.arms.keys() or any(len(arm.joints) != 6 for arm in start.values()):
            raise RequestRejected("The pose path start must include measured poses and joints for both arms")
        for side, arm in feedback.arms.items():
            before = start[side]
            if (math.dist(before.control_pose.position, arm.pose.position) > 0.001
                    or angular_distance(before.control_pose, arm.pose) > 0.01
                    or np.max(np.abs(np.subtract(before.joints, arm.joints))) > 0.01):
                raise RequestRejected(f"The {side} arm moved since the pose path start was measured")
        return self._ik.check_path(request.waypoints, self._kinematics_seed(feedback))

    def validate_commands(self, commands: list[ActionCommand], mode: str) -> None:
        if mode != "pose":
            raise RequestRejected("The Galaxea SDK bridge accepts native pose control")
        for command in commands:
            if (not isinstance(command, PoseCommand) or command.solver != "native"
                    or set(command.arms) != set(ARMS)):
                raise RequestRejected("Supply exactly one native pose target per arm")
            for side, target in command.arms.items():
                if isinstance(target, HoldTarget):
                    continue
                if not isinstance(target, ArmCommand):
                    raise RequestRejected("Joint targets are unavailable in SDK pose control mode")
                workspace = self.config.workspace.get(side)
                if workspace is not None and not workspace.contains(target.pose.position):
                    raise RequestRejected(f"{side} target is outside its configured workspace")

    def step_pose(self, command: PoseCommand) -> StepReceipt:
        if self.ended:
            raise RequestRejected("This hardware episode no longer accepts motion")
        self.validate_commands([command], "pose")
        try:
            self.feedback = self._read()
        except (RuntimeError, ValueError, OSError) as error:
            raise RequestRejected(f"Fresh robot state is unavailable: {error}") from error
        payload, held_poses = {}, {}
        for side, target in command.arms.items():
            measured = self.feedback.arms[side].pose
            if isinstance(target, HoldTarget):
                pose = measured
                held_poses[side] = pose.model_dump(mode="json")
                gripper = self.gripper_targets[side] if target.gripper is None else target.gripper
                first_gripper_request = target.gripper is not None and side not in self._sent_grippers
            else:
                pose, gripper = target.pose, target.gripper
                first_gripper_request = False
            workspace = self.config.workspace.get(side)
            if workspace is not None and not workspace.contains(measured.position):
                raise RequestRejected(f"{side} measured pose is outside its configured workspace")
            if (math.dist(pose.position, measured.position) > self.config.max_step_m
                    or angular_distance(measured, pose) > self.config.max_step_rad):
                raise RequestRejected(f"{side} measured or requested pose exceeds the control limits")
            payload[side] = {
                "pose": pose.model_dump(mode="json"),
                "gripper": gripper,
                "send_gripper": first_gripper_request or not math.isclose(
                    gripper, self.gripper_targets[side], abs_tol=1e-9),
            }

        try:
            feedback = self._decode(self.transport.request("step", targets=payload, frame_id=self.config.frame_id))
        except DispatchRefused as error:
            raise RequestRejected(str(error)) from error
        except (RuntimeError, ValueError, OSError) as error:
            self.fault = str(error)
            self.state_version += 1
            return StepReceipt(
                accepted=False,
                state=self._state(),
                diagnostics={"reason": "sdk_execution_unconfirmed", "message": self.fault},
                execution_outcome="unknown",
                requires_operator_recovery=True,
            )
        self.feedback = feedback
        self.gripper_targets = {side: target["gripper"] for side, target in payload.items()}
        self._sent_grippers.update(side for side, target in payload.items() if target["send_gripper"])
        self.steps += 1
        self.state_version += 1
        diagnostics = {"sdk_feedback": "post_dispatch"}
        if held_poses:
            diagnostics["held_poses_at_dispatch"] = held_poses
        return StepReceipt(accepted=True, state=self._state(), diagnostics=diagnostics)

    step_pose_with_hold = step_pose

    def step_joints(self, command: JointCommand) -> StepReceipt:
        raise RequestRejected("Joint targets are unavailable in SDK pose control mode")

    def step_native(self, command: NativeCommand) -> StepReceipt:
        raise RequestRejected("Raw native commands are unavailable")

    def preview_joints(self, commands: list[JointCommand]) -> dict:
        raise RequestRejected("Joint previews are unavailable")

    def capture(self, cameras=None, *, high_resolution=False) -> CapturedObservation:
        if cameras is not None and cameras != ["scene"]:
            raise RequestRejected("Select the scene camera")
        if self.fault is not None:
            raise RequestRejected("A fresh snapshot requires recovery of the robot feedback path")
        try:
            feedback = self._read(image=True)
            if feedback.scene is None:
                raise ValueError("Observer supplied no image")
            with Image.open(io.BytesIO(base64.b64decode(feedback.scene, validate=True))) as image:
                rgb = np.asarray(image.convert("RGB"))
        except (RuntimeError, ValueError, OSError) as error:
            raise RequestRejected(f"Fresh robot scene is unavailable: {error}") from error
        self.feedback = feedback
        return CapturedObservation(
            self.episode_id, self.state_version, feedback.captured_at,
            self._state().model_dump(mode="json"), {"scene": CameraFrame(rgb)},
            truncated=self.steps >= self.config.max_episode_steps,
        )

    def finish(self, reason: str, status: str | None = None) -> dict:
        if self.outcome is None:
            self.outcome = {"task_success": None, "native_steps": self.steps, "reason": reason}
            if self.fault is not None:
                self.outcome.update(motion_fault=self.fault, requires_operator_recovery=True)
        return dict(self.outcome)

    def close(self) -> None:
        self.transport.close()
