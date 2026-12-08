"""Translate the Galaxea SDK's measured state and pose control to environment primitives."""

from __future__ import annotations

import base64
import math
from collections.abc import Callable
from typing import Literal, Protocol

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from evoab.envs.protocol.contracts import (
    ActionCommand,
    ArmCommand,
    ArmState,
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
from evoab.envs.protocol.snapshots import CameraFrame, CapturedObservation, sniff_image_media_type

from .interface import (
    ARMS, CONTROL_PERIOD_S, MAX_STEP_M, MAX_STEP_RAD, rejected_ik_step, robot_description, select_cameras,
    validate_path_start, validate_pose_commands, within_pose_step,
)
from .kinematics import KinematicsConfig, load_hardware_kinematics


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


class HardwareConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    sdk_version: str = Field(min_length=1)
    frame_id: str = Field(min_length=1, max_length=128)
    # Set to an empty string when the SDK omits the frame ID and the operator has verified its frame.
    feedback_frame_id: str | None = None
    scene_topic: str = "/hdas/camera_head/left_raw/image_raw_color/compressed"
    wrist_topics: dict[Literal["left", "right"], str] = Field(default_factory=dict)
    workspace: dict[Literal["left", "right"], Workspace] = Field(default_factory=dict)
    kinematics: KinematicsConfig | None = None
    control_period_s: float = Field(default=CONTROL_PERIOD_S, ge=0.05, le=1, allow_inf_nan=False)
    feedback_timeout_s: float = Field(default=2.0, ge=0.5, le=15, allow_inf_nan=False)
    feedback_max_age_s: float = Field(default=0.3, gt=0, le=1, allow_inf_nan=False)
    max_step_m: float = Field(default=MAX_STEP_M, gt=0, le=0.05, allow_inf_nan=False)
    max_step_rad: float = Field(default=MAX_STEP_RAD, gt=0, le=0.35, allow_inf_nan=False)
    max_episode_steps: int = Field(default=500, gt=0)

    @model_validator(mode="after")
    def check_setup(self):
        if self.feedback_timeout_s <= self.control_period_s:
            raise ValueError("The feedback timeout must exceed the control period")
        topics = list(self.camera_topics.values())
        if len(set(topics)) != len(topics) or any(not t.startswith("/") or not t.endswith("/compressed") for t in topics):
            raise ValueError("Use a distinct absolute ROS CompressedImage topic for each camera")
        return self

    @property
    def camera_topics(self) -> dict[str, str]:
        return {"scene": self.scene_topic, **{f"{side}_wrist": topic for side, topic in self.wrist_topics.items()}}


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
    images: dict[str, str] = Field(default_factory=dict)


class CameraFeedback(BaseModel):
    model_config = ConfigDict(extra="forbid")
    captured_at: FiniteFloat = Field(gt=0)
    images: dict[str, str] = Field(default_factory=dict)


class Transport(Protocol):
    def request(self, operation: str, **payload) -> dict: ...
    def close(self) -> None: ...


class DispatchRefused(RuntimeError):
    """The worker confirmed that it published none of the command."""


class R1LiteHardware:
    check_pose_path: Callable[[PosePathCheckRequest], PosePathFailure | None]
    capture_cameras: Callable[[list[str] | None], tuple[float, dict[str, CameraFrame]]]

    def __init__(self, transport: Transport, config: HardwareConfig, *, episode_id: str, task: str,
                 instruction: str, camera_transport: Transport | None = None):
        self.transport = transport
        self.camera_transport = camera_transport
        self.config = config
        self.episode_id, self.task, self.instruction = episode_id, task, instruction
        self.steps = 0
        self.state_version = 0
        self.fault: str | None = None
        self.outcome: dict | None = None
        self.feedback = self._read()
        self.gripper_targets = {side: arm.gripper_mm / 100 for side, arm in self.feedback.arms.items()}
        self._sent_grippers: set[str] = set()
        self.description = robot_description(
            frame=config.frame_id, period_s=config.control_period_s, max_steps=config.max_episode_steps,
            max_step_m=config.max_step_m, max_step_rad=config.max_step_rad, physical_hardware=True,
            cameras=config.camera_topics,
        )
        if camera_transport is not None:
            self.capture_cameras = self._capture_cameras
        if config.kinematics is not None:
            model = config.kinematics
            self._ik = load_hardware_kinematics(
                model.urdf, model.base_link, model.tip_links,
                {arm.name: arm.joint_names for arm in self.description.arms}, model.guards,
                capsule_self_collision=model.capsule_self_collision,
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

    def _read(self, *, cameras: list[str] | None = None, fresh: bool = False) -> Feedback:
        return self._decode(self.transport.request("read", cameras=cameras or [], fresh=fresh))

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
            if not within_pose_step(pose, measured, 0.005, 0.05):
                raise RequestRejected(f"The {side} URDF tip does not match live SDK pose feedback")
        return seed

    def _check_pose_path(self, request: PosePathCheckRequest) -> PosePathFailure | None:
        try:
            feedback = self._read(fresh=True)
        except (RuntimeError, ValueError, OSError) as error:
            raise RequestRejected(f"Fresh robot state is unavailable: {error}") from error
        validate_path_start(request.start.state, self._state(feedback))
        start_poses = {side: arm.pose for side, arm in feedback.arms.items()}
        return self._ik.check_path(request.waypoints, self._kinematics_seed(feedback), start_poses)

    def validate_commands(self, commands: list[ActionCommand], mode: str) -> None:
        for command in validate_pose_commands(commands, mode):
            for side, target in command.arms.items():
                if not isinstance(target, ArmCommand):
                    continue
                workspace = self.config.workspace.get(side)
                if workspace is not None and not workspace.contains(target.pose.position):
                    raise RequestRejected(f"{side} target is outside its configured workspace")

    def step_pose(self, command: PoseCommand) -> StepReceipt:
        if self.ended:
            raise RequestRejected("This hardware episode no longer accepts motion")
        self.validate_commands([command], "pose")
        try:
            self.feedback = self._read(fresh=self.config.kinematics is not None)
        except (RuntimeError, ValueError, OSError) as error:
            raise RequestRejected(f"Fresh robot state is unavailable: {error}") from error
        payload, held_poses = {}, {}
        waypoint: dict[str, Pose] = {}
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
            if not within_pose_step(measured, pose, self.config.max_step_m, self.config.max_step_rad):
                raise RequestRejected(f"{side} measured or requested pose exceeds the control limits")
            waypoint[side] = pose
            payload[side] = {
                "pose": pose.model_dump(mode="json"),
                "gripper": gripper,
                "send_gripper": first_gripper_request or not math.isclose(
                    gripper, self.gripper_targets[side], abs_tol=1e-9),
            }

        if self.config.kinematics is not None:
            seed = self._kinematics_seed(self.feedback)
            measured_poses = {side: arm.pose for side, arm in self.feedback.arms.items()}
            failure = self._ik.check_path([waypoint], seed, measured_poses, check_self_collision=False)
            if failure is not None:
                return rejected_ik_step(failure, self._state())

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

    @staticmethod
    def _decode_frames(images: dict[str, str], names: list[str]) -> dict[str, CameraFrame]:
        if set(images) != set(names):
            raise ValueError("SDK feedback did not include the requested camera set")
        frames = {}
        for name in names:
            raw = base64.b64decode(images[name], validate=True)
            frames[name] = CameraFrame(encoded_rgb=raw, media_type=sniff_image_media_type(raw))
        return frames

    def _capture_cameras(self, cameras: list[str] | None = None) -> tuple[float, dict[str, CameraFrame]]:
        assert self.camera_transport is not None
        names = select_cameras(self.description, cameras)
        if self.fault is not None:
            raise RequestRejected("A fresh snapshot requires recovery of the robot feedback path")
        try:
            payload = CameraFeedback.model_validate(self.camera_transport.request("read_cameras", cameras=names))
            frames = self._decode_frames(payload.images, names)
        except (RuntimeError, ValueError, OSError) as error:
            raise RequestRejected(f"Fresh robot scene is unavailable: {error}") from error
        return payload.captured_at, frames

    def capture(self, cameras=None, *, high_resolution=False) -> CapturedObservation:
        names = select_cameras(self.description, cameras)
        if self.fault is not None:
            raise RequestRejected("A fresh snapshot requires recovery of the robot feedback path")
        try:
            if self.camera_transport is not None:
                feedback = self._read()
                captured_at, frames = self._capture_cameras(names)
            else:
                feedback = self._read(cameras=names)
                captured_at = feedback.captured_at
                frames = self._decode_frames(feedback.images, names)
        except (RuntimeError, ValueError, OSError) as error:
            raise RequestRejected(f"Fresh robot scene is unavailable: {error}") from error
        self.feedback = feedback
        return CapturedObservation(
            self.episode_id, self.state_version, captured_at,
            self._state().model_dump(mode="json"), frames,
            truncated=self.steps >= self.config.max_episode_steps,
        )

    def finish(self, reason: str, status: str | None = None) -> dict:
        if self.outcome is None:
            self.outcome = {"task_success": None, "native_steps": self.steps, "reason": reason}
            if self.fault is not None:
                self.outcome.update(motion_fault=self.fault, requires_operator_recovery=True)
        return dict(self.outcome)

    def close(self) -> None:
        try:
            if self.camera_transport is not None:
                self.camera_transport.close()
        finally:
            self.transport.close()
