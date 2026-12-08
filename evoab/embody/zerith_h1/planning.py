"""Kinematic checks on a private MuJoCo state. Preview never advances the episode."""

from dataclasses import dataclass
import math

import mujoco
import numpy as np

from evoab.envs.protocol.contracts import (
    ArmCommand, BaseCommand, BodyPathFailure, JointTarget, Pose, PosePathFailure,
)
from .model import ARM_AXES, SIDES, TORSO_JOINTS


def wrapped(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def base_pose(data):
    root = data.body("robot_root")
    rotation = root.xmat.reshape(3, 3)
    axle = (data.body("left_middle_wheel_link").xpos + data.body("right_middle_wheel_link").xpos) / 2
    return np.array([*axle[:2], math.atan2(rotation[1, 0], rotation[0, 0])])


def site_pose(data, site):
    quat = np.empty(4)
    mujoco.mju_mat2Quat(quat, data.site_xmat[site])
    return Pose(position=data.site_xpos[site].tolist(), quaternion=quat.tolist())


@dataclass
class JointGroup:
    names: tuple[str, ...]
    qpos: np.ndarray
    dofs: np.ndarray
    drives: np.ndarray
    limits: np.ndarray

    @classmethod
    def bind(cls, model, names):
        names = tuple(names)
        ids = [model.joint(name).id for name in names]
        drives = np.array([model.actuator(name).id for name in names])
        return cls(names, model.jnt_qposadr[ids], model.jnt_dofadr[ids], drives, model.jnt_range[ids])


class Arm:
    def __init__(self, model, side):
        self.joints = JointGroup.bind(model, (f"{side}_{axis}_joint" for axis in ARM_AXES))
        self.fingers = JointGroup.bind(model, (f"{side}_jaw_{pad}_finger_joint" for pad in ("left", "right")))
        self.site = model.site(f"{side}_grasp").id

    def fingers_at(self, opening):
        # Reference meshes are open at zero; both slides travel inward to close.
        return np.array([self.fingers.limits[0, 0], self.fingers.limits[1, 1]]) * (1 - opening)

    def opening(self, qpos):
        closed = self.fingers_at(0.)
        return float(np.clip(1 - np.mean(qpos[self.fingers.qpos] / closed), 0., 1.))

    def solve(self, model, data, target):
        """Damped Cartesian IK using the present base and torso transforms."""
        xyz, quat = np.asarray(target.position), np.asarray(target.quaternion)
        pos_jac, rot_jac = np.empty((3, model.nv)), np.empty((3, model.nv))
        current, local_error = np.empty(4), np.empty(3)
        for _ in range(90):
            mujoco.mj_kinematics(model, data)
            mujoco.mj_comPos(model, data)
            mujoco.mju_mat2Quat(current, data.site_xmat[self.site])
            mujoco.mju_subQuat(local_error, quat, current)
            delta = xyz - data.site_xpos[self.site]
            if np.linalg.norm(delta) < .0015 and np.linalg.norm(local_error) < .012:
                return True
            mujoco.mj_jacSite(model, data, pos_jac, rot_jac, self.site)
            jac = np.vstack((pos_jac, rot_jac))[:, self.joints.dofs]
            error = np.r_[delta, data.site_xmat[self.site].reshape(3, 3) @ local_error]
            update = jac.T @ np.linalg.solve(jac @ jac.T + .0004 * np.eye(6), error)
            q = data.qpos[self.joints.qpos]
            q = np.clip(q + update / max(1., np.max(np.abs(update)) / .12), *self.joints.limits.T)
            if np.max(np.abs(q - data.qpos[self.joints.qpos])) < 1e-8:
                break
            data.qpos[self.joints.qpos] = q
        return False


@dataclass(frozen=True)
class Stage:
    group: str
    start: np.ndarray
    end: np.ndarray


class Planner:
    def __init__(self, model):
        self.model = model
        self.work = mujoco.MjData(model)
        self.arms = {side: Arm(model, side) for side in SIDES}
        self.torso = JointGroup.bind(model, TORSO_JOINTS)
        self.root_q = model.joint("chassis").qposadr[0]
        self.geom_names = [model.geom(i).name for i in range(model.ngeom)]
        self.robot_geom = model.geom_group == 3

    def reset(self, live):
        self.work.qpos[:] = live.qpos
        mujoco.mj_fwdPosition(self.model, self.work)

    def collision(self, data):
        for contact in data.contact:
            i, j = contact.geom
            a, b = self.geom_names[i], self.geom_names[j]
            robot = [self.robot_geom[i], self.robot_geom[j]]
            if not any(robot) or contact.dist > 0.:
                continue
            if all(robot):
                return "self_collision", (a, b)
            moving, scene = (a, b) if robot[0] else (b, a)
            if scene == "floor" and moving.endswith(("_tire", "_caster")):
                continue
            if scene == "block" and moving.endswith("_pad"):
                continue
            return "obstacle_collision", (moving, scene)
        return None

    def arm_waypoint(self, targets, index=0, *, grippers=None):
        """Solve both arms from the last checked configuration and sample their joint path together."""
        start = self.work.qpos.copy()
        for side, target in targets.items():
            arm = self.arms[side]
            if isinstance(target, (Pose, ArmCommand)):
                pose = target if isinstance(target, Pose) else target.pose
                if not arm.solve(self.model, self.work, pose):
                    return PosePathFailure(arm=side, waypoint_index=index, reason="ik_no_solution")
            elif isinstance(target, JointTarget):
                q = np.asarray(target.joints)
                if q.shape != (len(arm.joints.names),) or np.any(q < arm.joints.limits[:, 0]) or np.any(q > arm.joints.limits[:, 1]):
                    return PosePathFailure(arm=side, waypoint_index=index, reason="joint_limits")
                self.work.qpos[arm.joints.qpos] = q
            opening = (grippers or {}).get(side) if isinstance(target, Pose) else target.gripper
            if opening is not None:
                self.work.qpos[arm.fingers.qpos] = arm.fingers_at(opening)
        end = self.work.qpos.copy()
        count = max(1, math.ceil(np.max(np.abs(end - start)) / .018))
        for k in range(count + 1):
            fraction = k / count
            self.work.qpos[:] = start + fraction * (end - start)
            mujoco.mj_fwdPosition(self.model, self.work)
            if hit := self.collision(self.work):
                reason, pair = hit
                side = next((s for s in targets if any(name.startswith(s + "_") for name in pair)), next(iter(targets)))
                return PosePathFailure(arm=side, waypoint_index=index, reason=reason,
                                       collision_links=pair, segment_fraction=fraction)
        return None

    def body_stages(self, command):
        if isinstance(command, BaseCommand):
            if abs(command.turn_rad) > math.pi or abs(command.forward_m) > 1.5:
                return [], BodyPathFailure(group="base", reason="motion_limit")
            start = base_pose(self.work)
            turned = start + [0., 0., command.turn_rad]
            end = turned + command.forward_m * np.array([math.cos(turned[2]), math.sin(turned[2]), 0.])
            stages = [Stage("turn", start, turned), Stage("drive", turned, end)]
        else:
            start = self.work.qpos[self.torso.qpos].copy()
            values = (command.lift_m, command.pitch_rad, command.yaw_rad)
            lower, upper = self.torso.limits.T
            # Soft limits can leave a held joint just outside its range.
            end = np.clip(start, lower, upper)
            for axis, value in enumerate(values):
                if value is None:
                    continue
                if not lower[axis] - 1e-6 <= value <= upper[axis] + 1e-6:
                    return [], BodyPathFailure(group="torso", reason="joint_limits")
                end[axis] = value
            stages = [Stage("torso", start, end)]
        origin = self.work.qpos.copy()
        axle = base_pose(self.work)
        for stage in stages:
            displacement = stage.end - stage.start
            count = max(1, math.ceil(np.max(np.abs(displacement)) / .009))
            for k in range(count + 1):
                fraction = k / count
                target = stage.start + fraction * displacement
                if stage.group == "torso":
                    self.work.qpos[self.torso.qpos] = target
                else:
                    q = self.root_q
                    yaw = target[2] - axle[2]
                    c, s = math.cos(yaw), math.sin(yaw)
                    offset = origin[q:q + 2] - axle[:2]
                    self.work.qpos[q:q + 2] = target[:2] + np.array([[c, -s], [s, c]]) @ offset
                    angle = .5 * yaw
                    spin = np.array([math.cos(angle), 0., 0., math.sin(angle)])
                    mujoco.mju_mulQuat(self.work.qpos[q + 3:q + 7], spin, origin[q + 3:q + 7])
                mujoco.mj_fwdPosition(self.model, self.work)
                if hit := self.collision(self.work):
                    return [], BodyPathFailure(group=command.kind, phase=stage.group, reason=hit[0], collision_links=hit[1],
                                               segment_fraction=fraction)
        return stages, None
