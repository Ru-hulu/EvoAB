"""Versioned episode protocol and the simulator-independent native boundary.

Positions use world metres. Quaternions use wxyz. Every public arm pose is the
registered grasp site; native controller conversion belongs to the integration.
"""
from __future__ import annotations

import re
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_serializer, model_validator

FiniteFloat = Annotated[float, Field(strict=True, allow_inf_nan=False)]
Vector3 = tuple[FiniteFloat, FiniteFloat, FiniteFloat]
Quaternion = tuple[FiniteFloat, FiniteFloat, FiniteFloat, FiniteFloat]
LIVE_ROBOT_STATE = "live_robot_state"
HOLD_CURRENT_POSE = "hold_current_pose"
POSE_PATH_IK = "pose_path_ik"
GRIPPER_PATH_CHECK = "gripper_path_check"
BASE_MOTION = "base_motion"
TORSO_MOTION = "torso_motion"
INSTRUCTION_AWARE_FINISH = "instruction_aware_finish"


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class Pose(Contract):
    position: Vector3
    quaternion: Quaternion

    @field_validator("quaternion")
    @classmethod
    def normalize_quaternion(cls, value: Quaternion) -> Quaternion:
        length = sum(x * x for x in value) ** 0.5
        if length < 1e-12:
            raise ValueError("quaternion cannot be zero")
        return tuple(x / length for x in value)


class ArmControlCapabilities(Contract):
    """Native control semantics available to shared action adapters."""

    commands: list[Literal["joints", "pose"]] = Field(min_length=1)
    pose_solver: Literal["native", "dls"] = "native"
    rotation: Literal["full", "fixed"] = "full"
    rotation_reference: Literal["measured", "target"] = "measured"
    gripper: Literal["continuous", "binary", "fixed"] = "continuous"
    joint_preview: bool = False

    @model_validator(mode="after")
    def valid_capabilities(self):
        if len(set(self.commands)) != len(self.commands):
            raise ValueError("Control commands must be unique")
        if self.joint_preview and "joints" not in self.commands:
            raise ValueError("Joint preview requires joint control")
        if self.rotation_reference == "target" and self.rotation != "fixed":
            raise ValueError("A retained rotation target requires fixed rotation control")
        return self


class ArmDescription(Contract):
    name: str
    control_frame: str = Field(min_length=1)
    grasp_site_description: str = Field(min_length=1)
    # Conservative radius for rotational waypoint budgeting, independent of frame naming.
    # Covers at least the displacement of the native controller point about the site.
    rotation_radius_m: FiniteFloat = Field(ge=0)
    joint_names: list[str] = Field(default_factory=list)
    joint_tracking_tolerance_rad: FiniteFloat | None = None
    control: ArmControlCapabilities | None = None


class CameraDescription(Contract):
    name: str
    role: str = "scene"
    has_depth: bool = True
    has_calibration: bool = True

class EnvironmentDescription(Contract):
    arms: list[ArmDescription] = Field(min_length=1)
    cameras: list[CameraDescription] = Field(default_factory=list)
    control_frequency_hz: FiniteFloat = Field(gt=0)
    max_episode_steps: int = Field(gt=0)
    # Optional default selected by the integration's binding factory.
    action_binding: str | None = None
    observation_interval_steps: int = Field(default=5, ge=1)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def unique_names(self):
        for items in (self.arms, self.cameras):
            names = [item.name for item in items]
            if len(names) != len(set(names)):
                raise ValueError("descriptor names must be unique")
        return self


class EpisodeInfo(Contract):
    protocol_version: Literal["4"] = "4"
    tool_schema_version: Literal["8"] = "8"
    episode_id: str = Field(min_length=1)
    task: str
    environment: EnvironmentDescription
    capabilities: list[str] = Field(default_factory=list)
    integration: str = Field(min_length=1)
    metadata: dict[str, Any] = Field(default_factory=dict)
    lifecycle: Literal["active", "finishing", "finished", "failed"] = "active"
    next_sequence: int = 1

    @property
    def episode_instance_id(self) -> str | None:
        value = self.metadata.get("episode_instance_id")
        return value if isinstance(value, str) and re.fullmatch(r"[0-9a-f]{32}", value) else None


class ArmState(Contract):
    control_pose: Pose
    joints: list[FiniteFloat] = Field(default_factory=list)
    gripper: FiniteFloat = Field(ge=0, le=1)
    # Complete accepted drive intent; an integration may expose its applied slew target separately.
    gripper_command: FiniteFloat = Field(ge=0, le=1)
    metadata: dict[str, Any] = Field(default_factory=dict)


class BaseState(Contract):
    """Measured planar pose in the world frame."""

    x_m: FiniteFloat
    y_m: FiniteFloat
    yaw_rad: FiniteFloat


class TorsoState(Contract):
    lift_m: FiniteFloat
    pitch_rad: FiniteFloat
    yaw_rad: FiniteFloat


class EnvironmentState(Contract):
    arms: dict[str, ArmState]
    base: BaseState | None = None
    torso: TorsoState | None = None
    state_version: int = Field(ge=0)
    native_steps: int = Field(ge=0)
    ended: bool = False
    # Public metadata must never contain privileged task-success or score fields.
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_serializer(mode="wrap")
    def serialize_present_groups(self, handler):
        state = handler(self)
        for name in ("base", "torso"):
            if state.get(name) is None:
                state.pop(name, None)
        return state


class StateMeasurement(Contract):
    """Robot state sampled by the adapter without capturing images."""

    state: EnvironmentState
    measured_at: FiniteFloat = Field(ge=0)


class ArmCommand(Contract):
    pose: Pose
    gripper: FiniteFloat = Field(ge=0, le=1)


class JointTarget(Contract):
    joints: list[FiniteFloat] = Field(min_length=1)
    gripper: FiniteFloat = Field(ge=0, le=1)


class HoldTarget(Contract):
    """Hold the pose measured at dispatch and optionally change the gripper."""

    hold_current: Literal[True]
    gripper: FiniteFloat | None = Field(default=None, ge=0, le=1)


class PoseCommand(Contract):
    kind: Literal["pose"] = "pose"
    # A held arm may retain measured joints while participating arms use poses.
    # Each arm has exactly one command, without override precedence rules.
    arms: dict[str, ArmCommand | JointTarget | HoldTarget]
    solver: Literal["native", "dls"] = "native"


class JointCommand(Contract):
    kind: Literal["joints"] = "joints"
    arms: dict[str, JointTarget]


class NativeCommand(Contract):
    kind: Literal["native"] = "native"
    values: list[FiniteFloat] = Field(min_length=1)


class BaseCommand(Contract):
    """Turn about the starting base, then travel along its new forward axis."""

    kind: Literal["base"] = "base"
    forward_m: FiniteFloat = 0.
    turn_rad: FiniteFloat = 0.

    @model_validator(mode="after")
    def has_target(self):
        if not {"forward_m", "turn_rad"}.intersection(self.model_fields_set):
            raise ValueError("Specify base travel or turn")
        return self


class TorsoCommand(Contract):
    """Absolute torso joint targets. Omitted axes hold their measured positions."""

    kind: Literal["torso"] = "torso"
    lift_m: FiniteFloat | None = None
    pitch_rad: FiniteFloat | None = None
    yaw_rad: FiniteFloat | None = None

    @model_validator(mode="after")
    def has_target(self):
        if self.lift_m is None and self.pitch_rad is None and self.yaw_rad is None:
            raise ValueError("Specify a torso axis")
        return self


BodyCommand = Annotated[BaseCommand | TorsoCommand, Field(discriminator="kind")]
BODY_CAPABILITIES = {"base": BASE_MOTION, "torso": TORSO_MOTION}


class PathCommand(Contract):
    """One whole path for every arm, preflighted by the environment and run without intermediate stops.

    A moving arm names its final grasp-site pose; a held arm keeps the given joints. The
    environment may run a verified reachable prefix instead of the whole path and reports
    ``reason: reachable_prefix``. Only environments that declare the ``wholepath`` motion
    mode accept it.
    """
    kind: Literal["path"] = "path"
    arms: dict[str, ArmCommand | JointTarget]
    # Bounds on the path: at most max_segments straight segments of at most segment_m each.
    max_segments: int = Field(ge=1, le=40, strict=True)
    segment_m: FiniteFloat = Field(gt=0)
    # The command lasts at least this long; a pure hold keeps every joint for this time.
    min_duration_s: FiniteFloat = Field(default=0., ge=0)


ActionCommand = Annotated[PoseCommand | JointCommand | NativeCommand | PathCommand | BaseCommand | TorsoCommand,
                          Field(discriminator="kind")]


class StepReceipt(Contract):
    """One primitive step's result.

    The three recovery facts tell the tool layer what a refused or interrupted step did; the
    replanning execution mode derives the model-facing ``replan`` report from them. An
    environment that reports none keeps the defaults: a simulated step leaves the world at rest.
    """

    accepted: bool
    state: EnvironmentState
    diagnostics: dict[str, Any] = Field(default_factory=dict)
    # What a refused or interrupted command ran; None means the receipt reports nothing beyond acceptance.
    execution_outcome: Literal["none", "partial", "unknown"] | None = None
    # True when the environment confirmed its actuators are stationary after this step.
    stop_confirmed: bool | None = None
    # Movement stays blocked until an operator recovers the robot.
    requires_operator_recovery: bool = False


class StepRequest(Contract):
    """Request one primitive environment step.

    The command is deliberately a low-level protocol value.  A model-facing
    tool may turn one intent into many such requests, while the environment
    service only validates the state version and forwards this one command to
    the native adapter.
    """

    command: ActionCommand
    expected_state_version: int = Field(ge=0, strict=True)


class PreviewRequest(Contract):
    commands: list[JointCommand] = Field(min_length=1, max_length=50)
    expected_state_version: int = Field(ge=0, strict=True)


class PosePathCheckRequest(Contract):
    """An ordered sequence of complete control-frame poses, bound to a measured state."""

    waypoints: list[dict[str, Pose]] = Field(min_length=1, max_length=40)
    start: StateMeasurement


class GripperPathCheckRequest(PosePathCheckRequest):
    """Include explicit jaw targets in the robot's pose-path clearance check."""

    grippers: dict[str, Annotated[FiniteFloat, Field(ge=0, le=1)]] = Field(min_length=1)

    @model_validator(mode="after")
    def named_arms(self):
        if any(not self.grippers.keys() <= waypoint.keys() for waypoint in self.waypoints):
            raise ValueError("Grippers must name arms in each waypoint")
        return self


class BodyPathCheckRequest(Contract):
    command: BodyCommand
    start: StateMeasurement


PathCheckRequest = GripperPathCheckRequest | PosePathCheckRequest | BodyPathCheckRequest


class PosePathFailure(Contract):
    arm: str
    waypoint_index: int = Field(ge=0, strict=True)
    reason: Literal["ik_no_solution", "joint_limits", "joint_jump_rejected", "singular_configuration",
                    "self_collision", "obstacle_collision"]
    exceeded_joint_indices: list[int] | None = None
    max_joint_delta_rad: FiniteFloat | None = None
    joint_delta_limit_rad: FiniteFloat | None = None
    jacobian_ratio: FiniteFloat | None = None
    min_jacobian_ratio: FiniteFloat | None = None
    collision_links: tuple[str, str] | None = None
    collision_clearance_m: FiniteFloat | None = None
    segment_fraction: FiniteFloat | None = Field(default=None, ge=0, le=1)


class BodyPathFailure(Contract):
    group: Literal["base", "torso"]
    waypoint_index: Literal[0] = 0
    reason: Literal["joint_limits", "motion_limit", "self_collision", "obstacle_collision"]
    phase: Literal["turn", "drive", "torso"] | None = None
    collision_links: tuple[str, str] | None = None
    segment_fraction: FiniteFloat | None = Field(default=None, ge=0, le=1)


class PosePathCheckReply(Contract):
    state_version: int = Field(ge=0, strict=True)
    solved_waypoints: int = Field(ge=0, strict=True)
    failure: PosePathFailure | BodyPathFailure | None = None


class GoalRegionRequest(Contract):
    """Solve-only query about an immutable final control-frame goal."""
    arm: str = Field(min_length=1)
    goal: Pose
    position_tolerance_m: FiniteFloat = Field(gt=0)
    orientation_tolerance_rad: FiniteFloat = Field(gt=0)
    expected_state_version: int = Field(ge=0, strict=True)


class GoalRegionReply(Contract):
    found: bool
    state_version: int = Field(ge=0, strict=True)
    pose: Pose | None = None
    diagnostics: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def found_has_pose(self):
        if self.found != (self.pose is not None):
            raise ValueError("A found goal must have exactly one candidate pose")
        return self


class CaptureRequest(Contract):
    cameras: list[str] | None = None
    high_resolution: bool = True


class FinishRequest(Contract):
    reason: str = Field(min_length=1)
    status: Literal["success", "failure", "give_up"] | None = None
    instruction: str | None = None


class RequestIdentity(Contract):
    episode_id: str = Field(min_length=1)
    request_id: str = Field(min_length=1)
    sequence: int = Field(ge=1, strict=True)
    execution_id: str | None = None


class RequestEnvelope(Contract):
    identity: RequestIdentity
    payload: dict[str, Any]


class ActionReply(Contract):
    identity: RequestIdentity
    state_before: EnvironmentState
    state_after: EnvironmentState
    feedback: dict[str, Any]
    snapshot: dict[str, Any] | None = None
    trace: dict[str, Any] | None = None
    artifact_error: str | None = None
    execution_status: Literal["completed", "partial", "rejected", "unknown"] = "completed"


class ProtocolError(Contract):
    code: str
    message: str
    request_id: str | None = None
    execution_status: Literal["not_started", "partial", "unknown"] = "not_started"
    details: dict[str, Any] = Field(default_factory=dict)


class RequestRejected(ValueError):
    """A request was rejected before its next native action."""
