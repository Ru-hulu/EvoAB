"""Read-only pose-path validation for a configured robot model."""

from dataclasses import dataclass
from typing import Protocol

from evoab.envs.protocol.contracts import Pose, PosePathFailure


class PosePathModel(Protocol):
    def check_joint_pose_path(
        self, joints: dict[str, list[float]], waypoints: list[dict[str, Pose]],
    ) -> PosePathFailure | None: ...


@dataclass(frozen=True)
class PosePathResult:
    solved_waypoints: int
    failure: PosePathFailure | None

    @property
    def kinematically_feasible(self) -> bool:
        return self.failure is None


def check_pose_path(
    model: PosePathModel, joints: dict[str, list[float]], waypoints: list[dict[str, Pose]],
) -> PosePathResult:
    """Check explicit arm data for one robot, without an episode or simulator."""
    if not waypoints:
        raise ValueError("At least one pose waypoint is required")
    failure = model.check_joint_pose_path(joints, waypoints)
    return PosePathResult(len(waypoints) if failure is None else failure.waypoint_index, failure)
