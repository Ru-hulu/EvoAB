"""Staged, feedback-controlled motion in a prepared Zerith H1 simulation."""

import math
import time

import mujoco
import numpy as np

from evoab.envs.protocol.contracts import (
    ArmControlCapabilities, ArmDescription, ArmState, BaseState, CameraDescription, EnvironmentDescription,
    EnvironmentState, GripperPathCheckRequest, PoseCommand, RequestRejected, StateMeasurement, StepReceipt, TorsoState,
)
from evoab.envs.protocol.snapshots import CameraFrame, CapturedObservation
from . import MUJOCO
from .model import DT, HALF_TRACK, REVISION, SIDES, WHEEL_RADIUS, build_model
from .planning import Planner, base_pose, site_pose, wrapped

TASK = "pick_block"
CAMERAS = {"overview": "scene", "neck_d435": "head", "left_d405": "wrist", "right_d405": "wrist"}
TICKS = 5


class ZerithH1:
    def __init__(self, native_root, episode_id, max_steps, *, depth=False, seed=0):
        self.model = build_model(native_root)
        self.data = mujoco.MjData(self.model)
        self.planner = Planner(self.model)
        self.episode_id, self.max_steps, self.seed = episode_id, max_steps, seed
        self.steps, self.ended = 0, False
        self.depth, self.renderer = depth, None
        self.wheels = np.array([self.model.actuator(f"{side}_middle_wheel_joint").id for side in SIDES])
        for side, arm in self.planner.arms.items():
            home = [-.35, .18 if side == "left" else -.18, 0., -.6, 0., 0., .95]
            self.data.qpos[arm.joints.qpos] = self.data.ctrl[arm.joints.drives] = home
        torso = self.planner.torso
        self.data.qpos[torso.qpos] = self.data.ctrl[torso.drives] = [.36, 0., 0.]
        mujoco.mj_forward(self.model, self.data)
        mujoco.mj_step(self.model, self.data, nstep=250)
        mujoco.mj_forward(self.model, self.data)
        self.block_start_z = float(self.data.body("block").xpos[2])
        self.description = EnvironmentDescription(
            arms=[ArmDescription(name=side, control_frame="world", grasp_site_description="Between the fingertip pads.",
                                 rotation_radius_m=.18, joint_names=list(arm.joints.names),
                                 control=ArmControlCapabilities(commands=["pose"]))
                  for side, arm in self.planner.arms.items()],
            cameras=[CameraDescription(name=name, role=role, has_depth=self.depth) for name, role in CAMERAS.items()],
            control_frequency_hz=5, max_episode_steps=max_steps,
            metadata={"robot": MUJOCO.robot, "backend": MUJOCO.backend, "physical_hardware": False,
                      "observation_source": "mujoco", "action_snapshot_interval_steps": 5,
                      "normalized_opening_tolerance": .06},
        )

    def episode_identity(self):
        return ("Pick up the red block with a gripper and hold it above the table.",
                {"robot": MUJOCO.robot, "backend": MUJOCO.backend, "task_id": TASK, "seed": self.seed,
                 "model_variant": "H1 Pro", "native_revision": REVISION, "simulator_version": mujoco.__version__})

    def read_state(self):
        arms = {}
        for side, arm in self.planner.arms.items():
            arms[side] = ArmState(control_pose=site_pose(self.data, arm.site), joints=self.data.qpos[arm.joints.qpos].tolist(),
                                  gripper=arm.opening(self.data.qpos),
                                  gripper_command=float(np.clip(1 - np.mean(self.data.ctrl[arm.fingers.drives] / arm.fingers_at(0.)), 0, 1)))
        x, y, yaw = base_pose(self.data)
        lift, pitch, waist = self.data.qpos[self.planner.torso.qpos]
        return EnvironmentState(arms=arms, base=BaseState(x_m=x, y_m=y, yaw_rad=yaw),
                                torso=TorsoState(lift_m=lift, pitch_rad=pitch, yaw_rad=waist),
                                state_version=self.steps, native_steps=self.steps, ended=self.ended)

    def measure_state(self):
        return StateMeasurement(state=self.read_state(), measured_at=time.time())

    def _start_plan(self):
        if self.ended:
            raise RequestRejected("The H1 episode has ended")
        self.planner.reset(self.data)

    def check_pose_path(self, request):
        self._start_plan()
        grippers = request.grippers if isinstance(request, GripperPathCheckRequest) else {}
        for index, poses in enumerate(request.waypoints):
            if set(poses) != set(SIDES):
                raise RequestRejected("Provide a waypoint for each H1 arm")
            failure = self.planner.arm_waypoint(poses, index, grippers=grippers)
            if failure is not None:
                return failure
        return None

    def check_body_path(self, request):
        self._start_plan()
        _, failure = self.planner.body_stages(request.command)
        return failure

    def _refused(self, failure):
        return StepReceipt(accepted=False, state=self.read_state(), execution_outcome="none", stop_confirmed=self._stopped(),
                           diagnostics=failure.model_dump(exclude_none=True))

    def _advance(self, ticks=TICKS):
        mujoco.mj_step(self.model, self.data, nstep=ticks)
        mujoco.mj_fwdPosition(self.model, self.data)
        return self.planner.collision(self.data)

    def _hold_joints(self):
        for arm in self.planner.arms.values():
            self.data.ctrl[arm.joints.drives] = self.data.qpos[arm.joints.qpos]
        torso = self.planner.torso
        self.data.ctrl[torso.drives] = self.data.qpos[torso.qpos]
        self.data.ctrl[self.wheels] = 0.

    def _stopped(self):
        return bool(np.linalg.norm(self.data.body("robot_root").cvel) < .035
                    and np.max(np.abs(self.data.qvel[self.planner.torso.dofs])) < .04
                    and all(np.max(np.abs(self.data.qvel[arm.joints.dofs])) < .06 for arm in self.planner.arms.values()))

    def _brake(self, collision=None):
        self.data.ctrl[self.wheels] = 0.
        quiet_ticks = 0
        for _ in range(round(1. / (DT * TICKS))):
            hit = self._advance()
            if hit and collision is None:
                collision = hit
                self._hold_joints()
            quiet_ticks = quiet_ticks + 1 if self._stopped() else 0
            if quiet_ticks >= 5:
                return collision, True
        return collision, False

    def _receipt(self, reason=None, collision=None, *, stopped=None):
        self.steps += 1
        self.ended = self.steps >= self.max_steps
        diagnostics = {"executed_steps": 1}
        if reason:
            diagnostics["reason"] = reason
        if collision:
            diagnostics.update(reason=collision[0], collision_links=collision[1])
        accepted = reason is None and collision is None
        return StepReceipt(accepted=accepted, state=self.read_state(), diagnostics=diagnostics,
                           execution_outcome=None if accepted else "partial", stop_confirmed=stopped)

    def validate_commands(self, commands, mode):
        for command in commands:
            if (mode != "pose" or not isinstance(command, PoseCommand)
                    or set(command.arms) != set(SIDES) or command.solver != "native"):
                raise RequestRejected("H1 requires native control and a target or hold for each arm")

    def step_pose(self, command):
        self.validate_commands([command], "pose")
        self._start_plan()
        if failure := self.planner.arm_waypoint(command.arms):
            return self._refused(failure)
        self._hold_joints()
        for side, target in command.arms.items():
            arm = self.planner.arms[side]
            self.data.ctrl[arm.joints.drives] = self.planner.work.qpos[arm.joints.qpos]
            if target.gripper is not None:
                self.data.ctrl[arm.fingers.drives] = arm.fingers_at(target.gripper)
        for _ in range(round(.2 / (DT * TICKS))):
            if contact := self._advance():
                self._hold_joints()
                contact, stopped = self._brake(contact)
                return self._receipt(collision=contact, stopped=stopped)
        return self._receipt()

    step_pose_with_hold = step_pose

    def _track(self, stage):
        if stage.group == "torso":
            joints = self.planner.torso
            q = self.data.qpos[joints.qpos]
            control = self.data.ctrl[joints.drives]
            increment = np.array([.25, .6, .6]) * DT * TICKS
            self.data.ctrl[joints.drives] = control + np.clip(stage.end - control, -increment, increment)
            return bool(np.all(np.abs(stage.end - q) < [.002, .008, .008])
                        and np.max(np.abs(self.data.qvel[joints.dofs])) < .025)
        measured = base_pose(self.data)
        dx, dy = stage.end[:2] - measured[:2]
        yaw = measured[2]
        angle_error = wrapped(stage.end[2] - yaw)
        forward = 0.
        steering = 3. * angle_error
        if stage.group == "drive":
            distance = dx * math.cos(yaw) + dy * math.sin(yaw)
            lateral = -dx * math.sin(yaw) + dy * math.cos(yaw)
            forward = np.clip(2.6 * distance, -.36, .36)
            steering += np.sign(distance) * 2. * lateral
        angular = np.clip(steering, -1.1, 1.1)
        self.data.ctrl[self.wheels] = [(forward - HALF_TRACK * angular) / WHEEL_RADIUS,
                                       -(forward + HALF_TRACK * angular) / WHEEL_RADIUS]
        return abs(angle_error) < .009 and (stage.group == "turn" or math.hypot(dx, dy) < .005)

    def step_body(self, command):
        self._start_plan()
        stages, failure = self.planner.body_stages(command)
        if failure:
            return self._refused(failure)
        self._hold_joints()
        failure_reason, collision = None, None
        for stage in stages:
            if np.array_equal(stage.start, stage.end):
                continue
            for _ in range(round(12. / (DT * TICKS))):
                if self._track(stage):
                    break
                collision = self._advance()
                if collision:
                    break
            else:
                failure_reason = "tracking_timeout"
            if collision or failure_reason:
                self._hold_joints()
                break
        collision, stopped = self._brake(collision)
        if not collision and not failure_reason:
            goal = stages[-1].end
            if command.kind == "base":
                error = base_pose(self.data) - goal
                at_goal = np.linalg.norm(error[:2]) <= .012 and abs(wrapped(error[2])) <= .022
            else:
                error = self.data.qpos[self.planner.torso.qpos] - goal
                at_goal = np.all(np.abs(error) <= [.004, .015, .015])
            if not stopped:
                failure_reason = "braking_timeout"
            elif not at_goal:
                failure_reason = "tracking_tolerance"
        return self._receipt(failure_reason, collision, stopped=stopped)

    def step_native(self, command):
        raise RequestRejected("H1 does not expose raw motor actions")

    def step_joints(self, command):
        raise RequestRejected("Use H1 arm poses or a single body group")

    def preview_joints(self, commands):
        raise RequestRejected("Joint previews are unavailable")

    def capture(self, cameras=None, *, high_resolution=False):
        names = list(CAMERAS) if cameras is None else cameras
        if set(names) - CAMERAS.keys():
            raise RequestRejected("Unknown H1 camera")
        height, width = 480, 640
        if names and self.renderer is None:
            self.renderer = mujoco.Renderer(self.model, height, width)
        frames = {}
        for name in names:
            camera = self.model.camera(name).id
            self.renderer.update_scene(self.data, camera=name)
            rgb = self.renderer.render().copy()
            depth = None
            if self.depth:
                self.renderer.enable_depth_rendering()
                try:
                    depth = self.renderer.render().copy()
                finally:
                    self.renderer.disable_depth_rendering()
            focal = .5 * height / math.tan(math.radians(self.model.cam_fovy[camera]) / 2)
            K = np.array([[focal, 0, (width - 1) / 2], [0, focal, (height - 1) / 2], [0, 0, 1.]])
            transform = np.eye(4)
            transform[:3, :3] = self.data.cam_xmat[camera].reshape(3, 3) @ np.diag([1., -1., -1.])
            transform[:3, 3] = self.data.cam_xpos[camera]
            frames[name] = CameraFrame(rgb=rgb, depth_m=depth, intrinsic_K=K, T_world_from_optical=transform)
        state = self.read_state()
        return CapturedObservation(self.episode_id, self.steps, time.time(), state.model_dump(mode="json"),
                                   frames, truncated=self.steps >= self.max_steps)

    def finish(self, reason, status=None):
        self.ended = True
        pads = set()
        for c in self.data.contact:
            names = {self.model.geom(i).name for i in c.geom}
            if "block" in names:
                pads.update(names - {"block"})
        held = any({side + "_left_pad", side + "_right_pad"} <= pads for side in SIDES)
        rise = float(self.data.body("block").xpos[2]) - self.block_start_z
        return {"task_success": bool(held and rise >= .05), "block_rise_m": rise, "held": held,
                "native_steps": self.steps, "task_id": TASK, "reason": reason}

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
