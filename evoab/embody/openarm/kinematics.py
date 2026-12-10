"""OpenArm FK, IK, and pose-path validation shared across simulation and hardware."""

from __future__ import annotations

import math
from collections.abc import Sequence
from functools import cached_property

from evoab.embody.capsule_path import SerialCapsuleGuard
from evoab.embody.openarm.self_collision import make_openarm_collision
from evoab.envs.protocol.contracts import Pose, PosePathFailure


def pose_matches(actual: Pose, target: Pose, position_tolerance: float, orientation_tolerance: float) -> bool:
    dot = abs(sum(a * b for a, b in zip(actual.quaternion, target.quaternion)))
    return (
        math.dist(actual.position, target.position) <= position_tolerance
        and 2 * math.acos(min(1.0, dot)) <= orientation_tolerance
    )


def _fk_side(side: str, joints: list[float]) -> Pose:
    from robot_runtime.openarm_ik import fk

    if len(joints) != 7 or not all(map(math.isfinite, joints)):
        raise ValueError(f"OpenArm {side} FK requires seven finite arm joints")
    raw = fk(side, joints)
    if len(raw) != 7 or not all(map(math.isfinite, raw)):
        raise ValueError(f"OpenArm {side} FK returned a non-finite pose")
    return Pose(position=tuple(raw[:3]), quaternion=tuple(raw[3:]))


def _solve_side(side: str, joints: list[float], target: Pose) -> list[float]:
    from robot_runtime.openarm_ik import IKConstraints, step
    _cfg = IKConstraints(singularity_ratio_stop=0.005, singularity_ratio_slow=0.02)

    if len(joints) != 7 or not all(map(math.isfinite, joints)):
        raise ValueError(f"OpenArm {side} IK requires seven finite arm joints")
    solution = list(step(side, joints, (*target.position, *target.quaternion), config=_cfg))
    if len(solution) != 7 or not all(map(math.isfinite, solution)):
        raise ValueError(f"OpenArm {side} IK failed to produce seven finite joints")
    return solution


def _check_path(
    side: str, joints: list[float], targets: list[Pose], collision: SerialCapsuleGuard,
) -> PosePathFailure | None:
    """Check successive IK solutions in arm_origin using the execution solver."""
    from robot_runtime.openarm_ik import IKConstraints, fk, step
    _cfg = IKConstraints(singularity_ratio_stop=0.005, singularity_ratio_slow=0.02)

    if len(joints) != 7 or not all(map(math.isfinite, joints)):
        raise ValueError("OpenArm pose-path validation requires seven finite arm joints")
    for index, target in enumerate(targets):
        q = joints
        actual = None
        for _ in range(4):
            q = step(side, q, (*target.position, *target.quaternion), config=_cfg)
            if not all(map(math.isfinite, q)):
                return PosePathFailure(arm=side, waypoint_index=index, reason="ik_no_solution")
            actual = fk(side, q)
            if all(map(math.isfinite, actual)) and pose_matches(
                Pose(position=actual[:3], quaternion=actual[3:]), target, 0.025, 0.25
            ):
                break
        solution = q
        if actual is None or not all(map(math.isfinite, actual)) or not pose_matches(
            Pose(position=actual[:3], quaternion=actual[3:]), target, 0.04, 0.30
        ):
            return PosePathFailure(arm=side, waypoint_index=index, reason="ik_no_solution")
        contact = collision.check_segment(joints, solution)
        if contact is not None:
            return PosePathFailure(
                arm=side,
                waypoint_index=index,
                reason="self_collision",
                collision_links=contact.links,
                collision_clearance_m=contact.clearance_m,
                segment_fraction=contact.segment_fraction,
            )
        joints = solution
    return None


class OpenArmKinematics:
    """Single-arm OpenArm kinematics model implementing the shared KinematicsModel protocol."""

    def __init__(self, side: str):
        if side not in {"left", "right"}:
            raise ValueError("OpenArm side must be left or right")
        self.side = side

    @cached_property
    def _collision(self) -> SerialCapsuleGuard:
        return make_openarm_collision(self.side)

    def fk(self, joints: dict[str, list[float]]) -> dict[str, Pose]:
        if joints.keys() != {self.side}:
            raise ValueError(f"Expected joints for {self.side!r}")
        return {self.side: _fk_side(self.side, joints[self.side])}

    def solve_step(self, joints: dict[str, list[float]], targets: dict[str, Pose]) -> dict[str, list[float]]:
        if not set(targets) <= {self.side}:
            raise ValueError(f"Unknown OpenArm target arm; expected {self.side!r}")
        return {side: _solve_side(side, joints[side], target) for side, target in targets.items()}

    def check_joint_pose_path(
        self, joints: dict[str, list[float]], waypoints: list[dict[str, Pose]],
    ) -> PosePathFailure | None:
        active_arm = {self.side}
        if joints.keys() != active_arm or any(point.keys() != active_arm for point in waypoints):
            raise ValueError("Joint state and each waypoint must contain the configured OpenArm arm")
        return _check_path(self.side, joints[self.side], [point[self.side] for point in waypoints], self._collision)


class OpenArmDualKinematics:
    """Single- or dual-arm OpenArm kinematics model shared by real hardware and sim."""

    def __init__(self, sides: Sequence[str] = ("left", "right")):
        ordered = tuple(sides)
        if not ordered or len(set(ordered)) != len(ordered) or not set(ordered) <= {"left", "right"}:
            raise ValueError("OpenArm sides must be a non-empty subset of ('left', 'right')")
        self.sides = ordered
        self._arms = {side: OpenArmKinematics(side) for side in ordered}

    def fk(self, joints: dict[str, list[float]]) -> dict[str, Pose]:
        if set(joints) != set(self.sides):
            raise ValueError(f"Expected joints for {self.sides}")
        return {side: _fk_side(side, joints[side]) for side in self.sides}

    def solve_step(self, joints: dict[str, list[float]], targets: dict[str, Pose]) -> dict[str, list[float]]:
        if not set(targets) <= set(self.sides):
            raise ValueError(f"Target arms must be a subset of {self.sides}")
        return {side: _solve_side(side, joints[side], target) for side, target in targets.items()}

    def check_joint_pose_path(
        self, joints: dict[str, list[float]], waypoints: list[dict[str, Pose]],
    ) -> PosePathFailure | None:
        expected = set(self.sides)
        if set(joints) != expected or any(set(point) != expected for point in waypoints):
            raise ValueError("Joint state and each waypoint must contain every configured OpenArm arm")
        for side in self.sides:
            failure = self._arms[side].check_joint_pose_path(
                {side: joints[side]}, [{side: point[side]} for point in waypoints],
            )
            if failure is not None:
                return failure
        return None
