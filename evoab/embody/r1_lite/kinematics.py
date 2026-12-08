"""Fixed-base serial arm kinematics for R1 Lite pose-path checks."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from evoab.embody.capsule_path import SerialCapsuleGuard
from evoab.envs.protocol.contracts import FiniteFloat, Pose, PosePathFailure, RequestRejected
from evoab.tools.gripper.pose import quaternion_multiply, rpy_to_quaternion

from .interface import ARMS, arm_joints, same_pose
from .self_collision import make_r1_collision


class IKGuards(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    max_joint_delta_rad: float = Field(default=0.35, gt=0, allow_inf_nan=False)
    min_jacobian_ratio: float = Field(default=0.01, gt=0, lt=1, allow_inf_nan=False)
    controller_joint_limits_rad: dict[str, tuple[FiniteFloat, FiniteFloat]] = Field(default_factory=dict)

    @field_validator("controller_joint_limits_rad")
    @classmethod
    def ordered_limits(cls, limits: dict[str, tuple[float, float]]) -> dict[str, tuple[float, float]]:
        for name, (lower, upper) in limits.items():
            if lower >= upper:
                raise ValueError(f"Invalid controller joint limits for {name}")
        return limits


class KinematicsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    urdf: Path
    base_link: str = Field(min_length=1)
    tip_links: dict[Literal["left", "right"], str]
    guards: IKGuards = Field(default_factory=IKGuards)
    capsule_self_collision: bool = False

    @model_validator(mode="after")
    def check_links(self) -> KinematicsConfig:
        if set(self.tip_links) != set(ARMS) or len({self.base_link, *self.tip_links.values()}) != 3:
            raise ValueError("Configure a distinct SDK tip link for each arm and a common base link")
        return self


def _rotation_matrix(quat: np.ndarray) -> np.ndarray:
    w, x, y, z = quat
    return np.array([
        [1 - 2 * (y*y + z*z), 2 * (x*y - w*z), 2 * (x*z + w*y)],
        [2 * (x*y + w*z), 1 - 2 * (x*x + z*z), 2 * (y*z - w*x)],
        [2 * (x*z - w*y), 2 * (y*z + w*x), 1 - 2 * (x*x + y*y)],
    ])


@dataclass(frozen=True)
class KinematicArm:
    qpos: np.ndarray
    limits: np.ndarray
    # Successive base-to-joint and joint-to-tip offsets, all in the zero-pose base frame.
    offsets: np.ndarray
    axes: np.ndarray
    tip_quaternion: np.ndarray

    @classmethod
    def from_reference(
        cls, qpos: ArrayLike, limits: ArrayLike, anchors: ArrayLike, axes: ArrayLike,
        tip_position: ArrayLike, tip_quaternion: ArrayLike,
    ) -> KinematicArm:
        points = np.vstack((np.zeros(3), anchors, tip_position))
        return cls(np.asarray(qpos, dtype=int), np.asarray(limits, dtype=float), np.diff(points, axis=0),
                   np.asarray(axes, dtype=float), np.asarray(tip_quaternion, dtype=float))

    def forward(self, joints: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        position = np.zeros(3)
        orientation = np.array([1., 0., 0., 0.])
        axes = np.empty_like(self.axes)
        anchors = np.empty_like(self.axes)
        for i, (axis, angle) in enumerate(zip(self.axes, joints, strict=True)):
            rotation = _rotation_matrix(orientation)
            position += rotation @ self.offsets[i]
            anchors[i] = position
            axes[i] = rotation @ axis
            half = angle / 2
            orientation = quaternion_multiply(orientation, np.r_[math.cos(half), math.sin(half) * axis])
        position += _rotation_matrix(orientation) @ self.offsets[-1]
        return position, quaternion_multiply(orientation, self.tip_quaternion), anchors, axes


class PosePathIK:
    def __init__(
        self, reference: np.ndarray, arms: dict[str, KinematicArm], guards: IKGuards | None = None,
        *, capsule_guards: dict[str, SerialCapsuleGuard] | None = None,
    ):
        self.reference = reference.copy()
        self.arms = arms
        self.guards = guards or IKGuards()
        self.capsule_guards = capsule_guards or {}
        self.limits = {side: arm.limits.copy() for side, arm in arms.items()}
        self.controller_limits = {side: np.tile([-np.inf, np.inf], (len(arm.qpos), 1))
                                  for side, arm in arms.items()}
        joint_indices = {name: (side, i) for side in arms for i, name in enumerate(arm_joints(side))}
        for name, (lower, upper) in self.guards.controller_joint_limits_rad.items():
            if name not in joint_indices:
                raise ValueError(f"Unknown R1 Lite controller joint {name}")
            side, i = joint_indices[name]
            lo, hi = self.limits[side][i]
            if max(lo, lower) >= min(hi, upper):
                raise ValueError(f"Controller and URDF joint limits do not overlap for {name}")
            self.controller_limits[side][i] = (lower, upper)
            self.limits[side][i] = (max(lo, lower), min(hi, upper))

    def seed_from_joints(self, joints: dict[str, list[float]]) -> np.ndarray:
        seed = self.reference.copy()
        for side, arm in self.arms.items():
            seed[arm.qpos] = joints[side]
        return seed

    def poses(self, seed: np.ndarray) -> dict[str, Pose]:
        poses = {}
        for side, arm in self.arms.items():
            position, orientation, _, _ = arm.forward(seed[arm.qpos])
            poses[side] = Pose(position=position, quaternion=orientation)
        return poses

    def _joint_jump(
        self, side: str, index: int, measured: np.ndarray, candidate: np.ndarray,
    ) -> PosePathFailure | None:
        delta = np.abs(candidate - measured)
        exceeded = delta > self.guards.max_joint_delta_rad
        if not np.any(exceeded):
            return None
        return PosePathFailure(
            arm=side, waypoint_index=index, reason="joint_jump_rejected", max_joint_delta_rad=float(delta.max()),
            joint_delta_limit_rad=self.guards.max_joint_delta_rad, exceeded_joint_indices=np.flatnonzero(exceeded).tolist(),
        )

    def solve(
        self, side: str, pose: Pose | None, *, seed: np.ndarray, waypoint_index: int = 0,
    ) -> np.ndarray | PosePathFailure:
        """Validate one arm transition from measured joints or the last accepted waypoint."""
        arm = self.arms[side]
        measured = seed[arm.qpos]
        lower, upper = self.limits[side].T
        controller_lower, controller_upper = self.controller_limits[side].T
        blocked = (measured < controller_lower) | (measured > controller_upper)
        if np.any(blocked):
            return PosePathFailure(arm=side, waypoint_index=waypoint_index, reason="joint_limits",
                                   exceeded_joint_indices=np.flatnonzero(blocked).tolist())
        joints = np.clip(measured, lower, upper)
        if pose is None:
            jump = self._joint_jump(side, waypoint_index, measured, joints)
            return joints if jump is None else jump
        controller_at_lower = controller_lower >= arm.limits[:, 0]
        controller_at_upper = controller_upper <= arm.limits[:, 1]
        start_sign = 0.0
        for iteration in range(100):
            position, orientation, anchors, axes = arm.forward(joints)
            translation = pose.position - position
            delta = quaternion_multiply(pose.quaternion, orientation * [1, -1, -1, -1])
            if delta[0] < 0:
                delta = -delta
            sine = np.linalg.norm(delta[1:])
            angle = 2 * math.atan2(sine, delta[0])
            position_error = np.linalg.norm(translation)
            reached = position_error < 0.001 and angle < 0.01
            jac = np.vstack((np.cross(axes, position - anchors).T, 0.2 * axes.T))
            if reached:
                jump = self._joint_jump(side, waypoint_index, measured, joints)
                if jump is not None:
                    return jump
            if iteration == 0 or reached:
                singular_values = np.linalg.svd(jac, compute_uv=False)
                ratio = float(singular_values[-1] / singular_values[0])
                sign = np.linalg.slogdet(jac)[0]
                if iteration == 0:
                    start_sign = sign
                elif sign != start_sign:
                    # A continuous joint segment joining opposite determinant signs crosses a singularity.
                    ratio = 0.0
                if ratio < self.guards.min_jacobian_ratio:
                    return PosePathFailure(arm=side, waypoint_index=waypoint_index, reason="singular_configuration",
                                           jacobian_ratio=ratio, min_jacobian_ratio=self.guards.min_jacobian_ratio)
            if reached:
                return joints
            rotation = delta[1:] * (angle / sine if sine else 2.0)
            error = np.r_[translation, 0.2 * rotation]
            step = jac.T @ np.linalg.solve(jac @ jac.T + 0.0001 * np.eye(6), error)
            proposed = joints + np.clip(step, -0.15, 0.15)
            blocked = ((proposed < lower) & controller_at_lower) | ((proposed > upper) & controller_at_upper)
            joints = np.clip(proposed, lower, upper)
        if np.any(blocked):
            return PosePathFailure(arm=side, waypoint_index=waypoint_index, reason="joint_limits",
                                   exceeded_joint_indices=np.flatnonzero(blocked).tolist())
        return PosePathFailure(arm=side, waypoint_index=waypoint_index, reason="ik_no_solution")

    def check_joint_pose_path(
        self, joints: dict[str, list[float]], waypoints: list[dict[str, Pose]],
    ) -> PosePathFailure | None:
        if joints.keys() != self.arms.keys() or any(
            len(joints[side]) != len(arm.qpos) or not all(map(math.isfinite, joints[side]))
            for side, arm in self.arms.items()
        ):
            raise ValueError("Joint state must contain finite joint angles for every configured R1 Lite arm")
        seed = self.seed_from_joints(joints)
        return self.check_path(waypoints, seed, self.poses(seed))

    def check_path(self, waypoints: list[dict[str, Pose]], seed: np.ndarray,
                   start_poses: dict[str, Pose], *, check_self_collision: bool = True) -> PosePathFailure | None:
        previous = start_poses
        for index, waypoint in enumerate(waypoints):
            if waypoint.keys() != self.arms.keys():
                raise RequestRejected("Each pose waypoint must include both arms")
            next_seed = seed.copy()
            for side, arm in self.arms.items():
                target = None if same_pose(waypoint[side], previous[side]) else waypoint[side]
                joints = self.solve(side, target, seed=seed, waypoint_index=index)
                if isinstance(joints, PosePathFailure):
                    return joints
                next_seed[arm.qpos] = joints
            if check_self_collision:
                for side, guard in self.capsule_guards.items():
                    indices = self.arms[side].qpos
                    contact = guard.check_segment(seed[indices], next_seed[indices])
                    if contact is not None:
                        return PosePathFailure(
                            arm=side, waypoint_index=index, reason="self_collision",
                            collision_links=contact.links, collision_clearance_m=contact.clearance_m,
                            segment_fraction=contact.segment_fraction,
                        )
            seed = next_seed
            previous = waypoint
        return None


def _vector(element: ET.Element | None, attribute: str, default: str) -> np.ndarray:
    raw = default if element is None else element.get(attribute, default)
    values = np.array([float(item) for item in raw.split()])
    if values.shape != (3,) or not np.isfinite(values).all():
        raise ValueError(f"Expected three finite URDF values for {attribute}, got {raw!r}")
    return values


def load_hardware_kinematics(
    urdf: Path,
    base_link: str,
    tip_links: dict[str, str],
    joint_names: dict[str, list[str]],
    guards: IKGuards | None = None,
    *, capsule_self_collision: bool = False,
) -> PosePathIK:
    """Read the rigid mounts, revolute axes and SDK tip frames from an expanded URDF."""
    return _load_urdf_kinematics(
        ET.parse(urdf).getroot(), base_link, tip_links, joint_names, guards,
        capsule_self_collision=capsule_self_collision,
    )


def load_stock_kinematics(urdf: Path, *, grasp_offset_x: float, guards: IKGuards | None = None) -> PosePathIK:
    """Load the fixed-base stock arm profile from the pinned robot URDF."""
    robot = ET.parse(urdf).getroot()
    for joint in robot.findall("joint"):
        if joint.attrib["name"] in {"torso_joint1", "torso_joint2", "torso_joint3"}:
            joint.set("type", "fixed")
    return _load_urdf_kinematics(
        robot, "base_link", {side: f"{side}_gripper_link" for side in ARMS},
        {side: arm_joints(side) for side in ARMS}, guards,
        capsule_self_collision=True, grasp_offset_x=grasp_offset_x,
    )


def _load_urdf_kinematics(
    robot: ET.Element, base_link: str, tip_links: dict[str, str],
    joint_names: dict[str, list[str]], guards: IKGuards | None,
    *, capsule_self_collision: bool, grasp_offset_x: float = 0.0,
) -> PosePathIK:
    links = {link.attrib["name"] for link in robot.findall("link")}
    if base_link not in links or not set(tip_links.values()) <= links:
        raise ValueError("The kinematics URDF must define the configured base and tip links")
    by_child = {joint.find("child").attrib["link"]: joint for joint in robot.findall("joint")}
    arms = {}
    capsule_guards = {}
    offset = 0
    for side, tip_link in tip_links.items():
        chain = {}
        child = tip_link
        while child != base_link:
            if child in chain or child not in by_child or child not in links:
                raise ValueError(f"The {side} tip must descend from the configured base in the kinematics URDF")
            joint = by_child[child]
            chain[child] = joint
            child = joint.find("parent").attrib["link"]
        active = [joint for joint in reversed(chain.values()) if joint.attrib["type"] != "fixed"]
        if ([joint.attrib["name"] for joint in active] != joint_names[side]
                or any(joint.attrib["type"] != "revolute" or joint.find("mimic") is not None for joint in active)):
            raise ValueError(f"The {side} tip chain must contain the six SDK arm joints in order, with fixed mounts")

        position = np.zeros(3)
        orientation = np.array([1., 0., 0., 0.])
        anchors, axes, limits = [], [], []
        frames = {}
        for joint in reversed(chain.values()):
            origin = joint.find("origin")
            position = position + _rotation_matrix(orientation) @ _vector(origin, "xyz", "0 0 0")
            orientation = quaternion_multiply(orientation, rpy_to_quaternion(_vector(origin, "rpy", "0 0 0")))
            if capsule_self_collision:
                frames[joint.find("child").attrib["link"]] = (position, _rotation_matrix(orientation))
            if joint.attrib["type"] == "fixed":
                continue
            axis = _vector(joint.find("axis"), "xyz", "1 0 0")
            length = np.linalg.norm(axis)
            if length == 0:
                raise ValueError(f"The {side} joint {joint.attrib['name']} has a zero axis")
            limit = joint.find("limit")
            if limit is None or not {"lower", "upper"} <= limit.attrib.keys():
                raise ValueError(f"The {side} SDK arm joints require finite position limits in the kinematics URDF")
            lower, upper = float(limit.attrib["lower"]), float(limit.attrib["upper"])
            if not (math.isfinite(lower) and math.isfinite(upper) and lower < upper):
                raise ValueError(f"The {side} SDK arm joints require finite position limits in the kinematics URDF")
            anchors.append(position)
            axes.append(_rotation_matrix(orientation) @ (axis / length))
            limits.append((lower, upper))
        qpos = np.arange(offset, offset + len(active))
        arms[side] = KinematicArm.from_reference(
            qpos, limits, anchors, axes,
            position + _rotation_matrix(orientation)[:, 0] * grasp_offset_x, orientation,
        )
        if capsule_self_collision:
            model = arms[side]
            capsule_guards[side] = make_r1_collision(side, model.offsets[:-1], model.axes, frames)
        offset += len(active)
    return PosePathIK(np.zeros(offset), arms, guards, capsule_guards=capsule_guards)
