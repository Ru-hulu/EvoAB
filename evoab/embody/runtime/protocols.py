"""Driver protocols separating Plane C (EvoAB adapter) from Plane D (System 0)."""

from __future__ import annotations

from typing import Any, Protocol

from evoab.envs.protocol.contracts import CameraDescription, Pose, PosePathFailure
from evoab.envs.protocol.snapshots import CameraFrame

from .contracts import (
    DriverReceipt,
    DriverStepCommand,
    PlannedPath,
    PlanningFailure,
    RobotSample,
    RobotTopology,
)


class MotionDriver(Protocol):
    """Bridge between the uniform adapter and a real-time or simulated control loop."""

    def describe(self) -> RobotTopology: ...
    def read_state(self, *, fresh: bool = False) -> RobotSample: ...
    def execute_step(self, command: DriverStepCommand) -> DriverReceipt: ...
    def hold_or_stop(self) -> bool: ...
    def close(self) -> None: ...


class KinematicsModel(Protocol):
    """Robot kinematics and collision checks shared across sim and hardware backends."""

    def fk(self, joints: dict[str, list[float]]) -> dict[str, Pose]: ...
    def check_joint_pose_path(
        self, joints: dict[str, list[float]], waypoints: list[dict[str, Pose]],
    ) -> PosePathFailure | None: ...


class MotionPlanner(Protocol):
    """Optional Plane C whole-path collision-free trajectory planner (e.g., cuRobo)."""

    def plan_path(
        self,
        current_joints: dict[str, list[float]],
        targets: dict[str, Pose],
        *,
        held_joints: dict[str, list[float]] | None = None,
        max_joint_step_rad: float | None = None,
    ) -> PlannedPath | PlanningFailure: ...


class CameraDriver(Protocol):
    """Decoupled camera source executed off the motion-owner thread."""

    def describe(self) -> list[CameraDescription]: ...
    def capture(self, cameras: list[str] | None = None) -> tuple[float, dict[str, CameraFrame]]: ...
    def close(self) -> None: ...


class TaskEvaluator(Protocol):
    """Optional task identity and outcome oracle (primarily for simulation backends)."""

    def identity(self) -> tuple[str, dict[str, Any]]: ...
    def evaluate(
        self, sample: RobotSample, *, steps: int, reason: str, status: str | None,
    ) -> dict[str, Any]: ...
