"""Read-only Cartesian kinematics for R1 Lite arm chains."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from evoab.envs.protocol.contracts import Pose, PosePathFailure, RequestRejected

#: Returns the arm whose links newly collide at one joint configuration, or None.
CollisionCheck = Callable[[np.ndarray], str | None]

#: Collision samples along one waypoint segment are spaced so no grasp site travels more than this.
COLLISION_SAMPLE_M = 0.005
#: Upper bound on samples per segment; a longer segment is sampled more coarsely.
COLLISION_MAX_SAMPLES = 20


@dataclass(frozen=True)
class KinematicArm:
    site: int
    qpos: np.ndarray
    dofs: np.ndarray
    limits: np.ndarray

    @classmethod
    def from_joints(cls, model: mujoco.MjModel, site: str, joint_names: list[str]) -> KinematicArm:
        joints = [model.joint(name).id for name in joint_names]
        return cls(model.site(site).id, model.jnt_qposadr[joints], model.jnt_dofadr[joints], model.jnt_range[joints])


class PosePathIK:
    def __init__(self, model: mujoco.MjModel, arms: dict[str, KinematicArm]):
        self.model = model
        self.arms = arms
        self.data = mujoco.MjData(model)

    def seed_from_joints(self, joints: dict[str, list[float]]) -> np.ndarray:
        seed = self.model.qpos0.copy()
        for side, arm in self.arms.items():
            seed[arm.qpos] = joints[side]
        return seed

    def poses(self, seed: np.ndarray) -> dict[str, Pose]:
        self.data.qpos[:] = seed
        mujoco.mj_kinematics(self.model, self.data)
        poses = {}
        for side, arm in self.arms.items():
            quaternion = np.empty(4)
            mujoco.mju_mat2Quat(quaternion, self.data.site_xmat[arm.site])
            poses[side] = Pose(position=self.data.site_xpos[arm.site], quaternion=quaternion)
        return poses

    def solve(self, arm: KinematicArm, pose: Pose, *, seed: np.ndarray) -> np.ndarray | None:
        data = self.data
        data.qpos[:] = seed
        pos_jac = np.empty((3, self.model.nv))
        rot_jac = np.empty_like(pos_jac)
        current = np.empty(4)
        inverse = np.empty(4)
        delta = np.empty(4)
        rotation = np.empty(3)
        for _ in range(100):
            mujoco.mj_kinematics(self.model, data)
            mujoco.mj_comPos(self.model, data)
            translation = pose.position - data.site_xpos[arm.site]
            mujoco.mju_mat2Quat(current, data.site_xmat[arm.site])
            mujoco.mju_negQuat(inverse, current)
            mujoco.mju_mulQuat(delta, np.asarray(pose.quaternion), inverse)
            mujoco.mju_quat2Vel(rotation, delta if delta[0] >= 0 else -delta, 1.0)
            if np.linalg.norm(translation) < 0.001 and np.linalg.norm(rotation) < 0.01:
                return data.qpos[arm.qpos].copy()
            mujoco.mj_jacSite(self.model, data, pos_jac, rot_jac, arm.site)
            jac = np.vstack((pos_jac[:, arm.dofs], 0.2 * rot_jac[:, arm.dofs]))
            error = np.r_[translation, 0.2 * rotation]
            step = jac.T @ np.linalg.solve(jac @ jac.T + 0.0001 * np.eye(6), error)
            data.qpos[arm.qpos] = np.clip(data.qpos[arm.qpos] + np.clip(step, -0.15, 0.15),
                                         arm.limits[:, 0], arm.limits[:, 1])
        return None

    def check_path(self, waypoints: list[dict[str, Pose]], seed: np.ndarray, *,
                   collision: CollisionCheck | None = None) -> PosePathFailure | None:
        for index, waypoint in enumerate(waypoints):
            if waypoint.keys() != self.arms.keys():
                raise RequestRejected("Each pose waypoint must include both arms")
            previous = seed
            next_seed = seed.copy()
            for side, arm in self.arms.items():
                joints = self.solve(arm, waypoint[side], seed=seed)
                if joints is None:
                    return PosePathFailure(arm=side, waypoint_index=index, reason="ik_no_solution")
                if np.any(joints < arm.limits[:, 0]) or np.any(joints > arm.limits[:, 1]):
                    return PosePathFailure(arm=side, waypoint_index=index, reason="joint_limits")
                next_seed[arm.qpos] = joints
            seed = next_seed
            if collision is not None:
                side = self._collision_between(previous, seed, collision)
                if side is not None:
                    return PosePathFailure(arm=side, waypoint_index=index, reason="collision")
        return None

    def _site_positions(self, seed: np.ndarray) -> np.ndarray:
        self.data.qpos[:] = seed
        mujoco.mj_kinematics(self.model, self.data)
        return np.array([self.data.site_xpos[arm.site] for arm in self.arms.values()])

    def _collision_between(self, previous: np.ndarray, current: np.ndarray,
                           collision: CollisionCheck) -> str | None:
        """Sample the nominal joint-space segment, both endpoints included."""
        travel = np.linalg.norm(self._site_positions(current) - self._site_positions(previous), axis=1)
        samples = min(COLLISION_MAX_SAMPLES, max(1, math.ceil(float(travel.max()) / COLLISION_SAMPLE_M)))
        for step in range(1, samples + 1):
            sample = current if step == samples else previous + (current - previous) * (step / samples)
            if (side := collision(sample)) is not None:
                return side
        return None


def load_hardware_kinematics(
    urdf: Path,
    base_link: str,
    tip_links: dict[str, str],
    joint_names: dict[str, list[str]],
) -> PosePathIK:
    """Import fixed-base arm chains and place sites at the SDK pose origins."""
    robot = ET.parse(urdf).getroot()
    links = {link.attrib["name"] for link in robot.findall("link")}
    if base_link not in links or not set(tip_links.values()) <= links:
        raise ValueError("The kinematics URDF must define the configured base and tip links")
    by_child = {joint.find("child").attrib["link"]: joint for joint in robot.findall("joint")}
    model_urdf = ET.Element("robot", name="r1_lite_kinematics")
    # Keep named fixed bodies while compiling a model without visual or inertial assets.
    ET.SubElement(ET.SubElement(model_urdf, "mujoco"), "compiler", fusestatic="false",
                  boundmass="0.001", boundinertia="0.000001")
    ET.SubElement(model_urdf, "link", name=base_link)
    included_links = {base_link}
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
        for child, joint in reversed(chain.items()):
            if child not in included_links:
                ET.SubElement(model_urdf, "link", name=child)
                model_urdf.append(joint)
                included_links.add(child)
    spec = mujoco.MjSpec.from_string(ET.tostring(model_urdf, encoding="unicode"))
    sites = {side: f"evoab_{side}_sdk_tip" for side in tip_links}
    for side, link in tip_links.items():
        spec.body(link).add_site(name=sites[side])
    model = spec.compile()
    arms = {side: KinematicArm.from_joints(model, sites[side], names) for side, names in joint_names.items()}
    for side, arm in arms.items():
        if (not np.all(np.isfinite(arm.limits)) or np.any(arm.limits[:, 0] >= arm.limits[:, 1])
                or not all(model.joint(name).limited[0] for name in joint_names[side])):
            raise ValueError(f"The {side} SDK arm joints require finite position limits in the kinematics URDF")
    return PosePathIK(model, arms)
