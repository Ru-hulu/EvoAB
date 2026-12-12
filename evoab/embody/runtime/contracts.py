"""Shared contracts and safety helpers for the uniform embodiment runtime."""

from __future__ import annotations

import math
from collections.abc import Collection
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from evoab.envs.protocol.contracts import (
    ArmControlCapabilities,
    ArmDescription,
    CameraDescription,
    EnvironmentDescription,
    EnvironmentState,
    FiniteFloat,
    Pose,
    PosePathFailure,
    RequestRejected,
    StepReceipt,
    Vector3,
)
from evoab.envs.protocol.snapshots import image_recording_stride


class DispatchRefused(RuntimeError):
    """The driver confirmed that it dispatched no motion to the control loop."""


class Workspace(BaseModel):
    """Axis-aligned Cartesian workspace bounds in the arm's control frame."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    lower_m: Vector3
    upper_m: Vector3

    @model_validator(mode="after")
    def _check_bounds(self):
        if any(lower >= upper for lower, upper in zip(self.lower_m, self.upper_m)):
            raise ValueError("Each lower bound must be below the corresponding upper bound")
        return self

    def contains(self, position: Vector3) -> bool:
        return all(lo <= value <= hi for lo, value, hi in zip(self.lower_m, position, self.upper_m))


class ArmTopology(BaseModel):
    """Static description of one controllable arm exposed by a robot driver."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(min_length=1)
    control_frame: str = Field(min_length=1)
    grasp_site_description: str = Field(min_length=1)
    rotation_radius_m: FiniteFloat = Field(ge=0)
    joint_names: list[str] = Field(min_length=1)
    control: ArmControlCapabilities
    joint_tracking_tolerance_rad: FiniteFloat | None = None
    pose_native: bool = False


class RobotTopology(BaseModel):
    """Static description of a robot backend (real hardware or simulator)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    arms: list[ArmTopology] = Field(min_length=1)
    cameras: list[CameraDescription] = Field(default_factory=list)
    control_frequency_hz: FiniteFloat = Field(gt=0)
    max_episode_steps: int = Field(gt=0)
    physical_hardware: bool
    motion_execution: Literal["stepwise", "wholepath"] = "stepwise"
    max_step_m: FiniteFloat | None = Field(default=None, gt=0)
    max_step_rad: FiniteFloat | None = Field(default=None, gt=0)
    max_joint_step_rad: FiniteFloat | None = Field(default=None, gt=0)
    motion_parameters: dict[str, Any] = Field(default_factory=dict)
    observation_interval_steps: int = Field(default=1, ge=1)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def arm_names(self) -> tuple[str, ...]:
        return tuple(arm.name for arm in self.arms)

    def to_environment_description(self, *, cameras: Collection[CameraDescription] | None = None) -> EnvironmentDescription:
        metadata = dict(self.metadata)
        metadata["physical_hardware"] = self.physical_hardware
        if self.motion_execution != "stepwise":
            metadata["motion_execution"] = self.motion_execution
        if self.motion_parameters:
            metadata["motion_parameters"] = dict(self.motion_parameters)
        if "image_recording_stride" not in metadata:
            metadata["image_recording_stride"] = image_recording_stride(self.control_frequency_hz)
        camera_list = list(self.cameras) if cameras is None else list(cameras)
        return EnvironmentDescription(
            arms=[
                ArmDescription(
                    name=arm.name,
                    control_frame=arm.control_frame,
                    grasp_site_description=arm.grasp_site_description,
                    rotation_radius_m=arm.rotation_radius_m,
                    joint_names=list(arm.joint_names),
                    joint_tracking_tolerance_rad=arm.joint_tracking_tolerance_rad,
                    control=arm.control,
                )
                for arm in self.arms
            ],
            cameras=camera_list,
            control_frequency_hz=self.control_frequency_hz,
            max_episode_steps=self.max_episode_steps,
            observation_interval_steps=self.observation_interval_steps,
            metadata=metadata,
        )


class ArmSample(BaseModel):
    """Measured state of one arm returned by a motion driver."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    joints: list[FiniteFloat] = Field(min_length=1)
    pose: Pose | None = None
    gripper: FiniteFloat = Field(ge=0, le=1)
    gripper_measured: bool = True
    metadata: dict[str, Any] = Field(default_factory=dict)


class ControllerHealth(BaseModel):
    """Health summary of the isolated System 0 control loop."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    ready: bool = True
    fault: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)


class RobotSample(BaseModel):
    """Timestamped full-robot measurement returned by a motion driver."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    arms: dict[str, ArmSample]
    measured_at: FiniteFloat = Field(gt=0)
    health: ControllerHealth = Field(default_factory=ControllerHealth)
    metadata: dict[str, Any] = Field(default_factory=dict)


class ArmStepTarget(BaseModel):
    """Validated single-arm target handed to a System 0 motion driver."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    pose: Pose | None = None
    joints: list[FiniteFloat] | None = None
    gripper: FiniteFloat = Field(ge=0, le=1)
    send_gripper: bool = True
    held: bool = False


class DriverStepCommand(BaseModel):
    """One validated command covering all arms for System 0 execution."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    arms: dict[str, ArmStepTarget]
    frame_id: str = Field(min_length=1)


class DriverPathCommand(BaseModel):
    """One preflighted whole-path trajectory handed to System 0."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    waypoints: list[DriverStepCommand] = Field(min_length=1)
    min_duration_s: FiniteFloat | None = Field(default=None, ge=0)
    dt_s: FiniteFloat | None = Field(default=None, gt=0)


class PlannedPath(BaseModel):
    """Collision-free joint-space trajectory returned by a Plane C MotionPlanner."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    waypoints: list[dict[str, list[FiniteFloat]]] = Field(min_length=1)
    dt_s: FiniteFloat | None = Field(default=None, gt=0)
    diagnostics: dict[str, Any] = Field(default_factory=dict)


class PlanningFailure(BaseModel):
    """Structured preflight refusal returned when whole-path motion planning fails."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    reason: str = Field(min_length=1)
    arm: str | None = None
    message: str | None = None
    diagnostics: dict[str, Any] = Field(default_factory=dict)


class DriverReceipt(BaseModel):
    """Explicit acknowledgement returned by System 0 after executing a command."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    dispatched: bool
    accepted: bool
    sample: RobotSample | None = None
    stop_confirmed: bool | None = None
    execution_outcome: Literal["none", "partial", "unknown"] | None = None
    requires_operator_recovery: bool = False
    diagnostics: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None


def within_pose_step(measured: Pose, target: Pose, max_step_m: float, max_step_rad: float) -> bool:
    """Return True when translation and orientation deltas lie within the given bounds."""
    dot = abs(sum(x * y for x, y in zip(measured.quaternion, target.quaternion)))
    return (
        math.dist(measured.position, target.position) <= max_step_m * (1.0 + 1e-9)
        and 2 * math.acos(min(1.0, dot)) <= max_step_rad * (1.0 + 1e-9)
    )


def same_pose(first: Pose, second: Pose) -> bool:
    """Allow only numeric roundoff and equivalent quaternion sign when recognizing a hold."""
    return within_pose_step(first, second, max_step_m=1e-10, max_step_rad=1e-7)


def rejected_ik_step(failure: PosePathFailure, state: EnvironmentState) -> StepReceipt:
    """Format a preflight kinematic or self-collision rejection as a non-mutating StepReceipt."""
    arm_evidence = failure.model_dump(exclude={"arm", "waypoint_index", "reason"}, exclude_none=True)
    return StepReceipt(
        accepted=False,
        state=state,
        execution_outcome="none",
        diagnostics={
            "arm": failure.arm,
            "reason": failure.reason,
            "arms": {failure.arm: {"ik_status": failure.reason, **arm_evidence}},
        },
    )


def rejected_plan_path(failure: PlanningFailure, state: EnvironmentState) -> StepReceipt:
    """Format a whole-path motion planning refusal as a non-mutating StepReceipt."""
    diagnostics: dict[str, Any] = {"reason": failure.reason, **failure.diagnostics}
    if failure.arm is not None:
        diagnostics["arm"] = failure.arm
    if failure.message is not None:
        diagnostics["message"] = failure.message
    return StepReceipt(
        accepted=False,
        state=state,
        execution_outcome="none",
        diagnostics=diagnostics,
    )


def select_cameras(description: EnvironmentDescription, requested: list[str] | None) -> list[str]:
    """Validate and resolve a requested camera subset against the environment description."""
    available = [camera.name for camera in description.cameras]
    if requested is None:
        return available
    if not requested or len(set(requested)) != len(requested) or not set(requested) <= set(available):
        raise RequestRejected(f"Select distinct cameras from {', '.join(available)}")
    return requested
