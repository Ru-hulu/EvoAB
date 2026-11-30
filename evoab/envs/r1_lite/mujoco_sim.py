"""Serve a fixed-base Galaxea R1 Lite stacking episode in MuJoCo."""

from __future__ import annotations

import math
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from evoab.envs.protocol.contracts import (
    ActionCommand, ArmControlCapabilities, ArmDescription, ArmState, CameraDescription, EnvironmentDescription,
    EnvironmentState, JointCommand, JointTarget, Pose, PoseCommand, PosePathCheckRequest, PosePathFailure, RequestRejected,
    StateMeasurement, StepReceipt,
)
from evoab.envs.protocol.snapshots import CameraFrame, CapturedObservation
from evoab.envs.r1_lite.kinematics import KinematicArm, PosePathIK
from evoab.envs.r1_lite_mujoco import BENCHMARK_NAME
from evoab.envs.simulation import serve_episode, server_parser, source_root

GALAXEA_REVISION = "abe7f5161eeaa150e6eaffdf443af5df7f23f356"
TASK = "stack_blocks"
INSTRUCTION = "Stack the red block on top of the blue block and release it."
SIDES = ("left", "right")
CAMERA = "scene"
CONTROL_HZ = 25
SUBSTEPS = 20
TABLE_HEIGHT = 0.79
HALF_BLOCK = 0.023
FINGER_TRAVEL = np.array([0.05, -0.05])
HOME = {
    "left": (0.0, 1.0, -1.4, 0.0, 0.4, 0.0),
    "right": (0.0, 1.0, -1.4, 0.0, 0.4, 0.0),
}


def arm_joints(side: str) -> list[str]:
    return [f"{side}_arm_joint{i}" for i in range(1, 7)]


def finger_joints(side: str) -> list[str]:
    return [f"{side}_gripper_finger_joint{i}" for i in (1, 2)]


def build_model(asset_dir: Path, seed: int) -> mujoco.MjModel:
    robot = ET.parse(asset_dir / "robot.urdf").getroot()
    effort_limits = {}
    for joint in robot.findall("joint"):
        name = joint.attrib["name"]
        if name.startswith("torso_"):
            joint.set("type", "fixed")
        if joint.attrib["type"] in ("revolute", "prismatic"):
            effort_limits[name] = float(joint.find("limit").attrib["effort"])
    ET.SubElement(ET.SubElement(robot, "mujoco"), "compiler",
                  strippath="false", fusestatic="false", discardvisual="false")
    mesh_paths = {mesh.attrib["filename"] for mesh in robot.findall(".//mesh")}
    assets = {name: (asset_dir / name).read_bytes() for name in mesh_paths}
    spec = mujoco.MjSpec.from_string(ET.tostring(robot, encoding="unicode"), assets=assets)
    scene = ET.fromstring(spec.to_xml())
    ET.SubElement(scene, "option", timestep=str(1 / (CONTROL_HZ * SUBSTEPS)), integrator="implicitfast")
    world = scene.find("worldbody")
    if world is None:
        raise ValueError("The converted R1 Lite model is missing its worldbody")
    world.insert(0, ET.Element("light", pos="0 0 2.5", diffuse="0.8 0.8 0.8"))
    ET.SubElement(world, "camera", name=CAMERA, pos="1.25 -1.0 1.57",
                  xyaxes="0.816 0.578 0 -0.266 0.376 0.887", fovy="44")
    ET.SubElement(world, "geom", name="floor", type="plane", size="2 2 0.1", pos="0 0 -0.1",
                  rgba="0.25 0.27 0.30 1")
    ET.SubElement(world, "geom", name="table", type="box", size="0.26 0.38 0.025",
                  pos=f"0.63 0 {TABLE_HEIGHT - 0.025}", rgba="0.67 0.59 0.47 1")
    rng = np.random.default_rng(seed)
    for name, y, color in (("red", 0.22, "0.85 0.10 0.10 1"), ("blue", 0.08, "0.09 0.25 0.88 1")):
        x = 0.47 + rng.uniform(-0.015, 0.015)
        block = ET.SubElement(world, "body", name=name, pos=f"{x} {y} {TABLE_HEIGHT + HALF_BLOCK}")
        ET.SubElement(block, "freejoint")
        ET.SubElement(block, "geom", name=f"{name}_block", type="box", mass="0.04",
                      size=f"{HALF_BLOCK} {HALF_BLOCK} {HALF_BLOCK}", rgba=color,
                      friction="1.5 0.01 0.001", condim="4")

    bodies = {body.attrib["name"]: body for body in world.iter("body")}
    actuators = ET.SubElement(scene, "actuator")
    for side in SIDES:
        fingers = finger_joints(side)
        ET.SubElement(bodies[f"{side}_gripper_link"], "site", name=f"{side}_grasp",
                      pos="0.056 0 0", size="0.004", rgba="0 0 0 0")
        for i in (1, 2):
            finger = bodies[f"{side}_gripper_finger_link{i}"]
            for geom in finger.findall("geom"):
                if geom.get("type") == "box":
                    geom.set("friction", "2 0.02 0.001")
                    geom.set("condim", "4")
        for name in arm_joints(side) + fingers:
            joint = scene.find(f".//joint[@name='{name}']")
            if joint is None:
                raise ValueError(f"The converted R1 Lite model is missing joint {name}")
            is_finger = name in fingers
            effort = effort_limits[name]
            joint.set("armature", "0.0005" if is_finger else "0.025")
            joint.set("damping", "0.3" if is_finger else "0.9")
            ET.SubElement(actuators, "position", name=name, joint=name, ctrlrange=joint.attrib["range"],
                          forcerange=f"{-effort} {effort}", kp="350", kv="5" if is_finger else "20")
    return mujoco.MjModel.from_xml_string(ET.tostring(scene, encoding="unicode"), assets=assets)


@dataclass(frozen=True)
class Arm(KinematicArm):
    drives: np.ndarray
    finger_qpos: np.ndarray
    finger_drives: np.ndarray

    @classmethod
    def from_model(cls, model: mujoco.MjModel, side: str) -> Arm:
        names = arm_joints(side)
        arm = KinematicArm.from_joints(model, f"{side}_grasp", names)
        fingers = [model.joint(name).id for name in finger_joints(side)]
        return cls(arm.site, arm.qpos, arm.dofs, arm.limits, np.array([model.actuator(name).id for name in names]),
                   model.jnt_qposadr[fingers],
                   np.array([model.actuator(name).id for name in finger_joints(side)]))


class PosePathCollision:
    """Sample nominal joint segments in scratch MuJoCo data.

    A robot contact counts when it penetrates farther than at the measured start.
    Scene bodies remain at their measured poses throughout the check.
    """

    PENETRATION_M = 1e-4
    ARM_SAMPLE_RAD = 0.02
    FINGER_SAMPLE_M = 0.002

    def __init__(self, model: mujoco.MjModel, arms: dict[str, Arm], seed: np.ndarray,
                 grippers: dict[str, float]):
        self.model = model
        self.sites = {side: arm.site for side, arm in arms.items()}
        self.data = mujoco.MjData(model)
        self.arm_qpos = np.concatenate([arm.qpos for arm in arms.values()])
        self.finger_qpos = np.concatenate([arm.finger_qpos for arm in arms.values()])
        self.finger_target = np.concatenate([
            FINGER_TRAVEL * grippers[side] if side in grippers else seed[arm.finger_qpos]
            for side, arm in arms.items()
        ])
        self.opposing_fingers = {
            frozenset(int(model.jnt_bodyid[joint]) for joint in model.actuator_trnid[arm.finger_drives, 0])
            for arm in arms.values()
        }
        # Include the whole robot subtree, including fingers that branch off the grasp site chain.
        roots = {self._root(int(model.site_bodyid[site])) for site in self.sites.values()}
        self.robot_geoms = {geom for geom, body in enumerate(model.geom_bodyid) if self._root(int(body)) in roots}
        self.side_geoms = {}
        for geom in self.robot_geoms:
            body = self._body_name(geom)
            for side in arms:
                if body.startswith(f"{side}_"):
                    self.side_geoms[geom] = side
                    break
        self._load(seed)
        self.baseline = {}
        for contact in self.data.contact[:self.data.ncon]:
            pair = frozenset((int(contact.geom1), int(contact.geom2)))
            self.baseline[pair] = max(self.baseline.get(pair, 0.0), -float(contact.dist))

    def _root(self, body: int) -> int:
        while parent := int(self.model.body_parentid[body]):
            body = parent
        return body

    def _body_name(self, geom: int) -> str:
        body = int(self.model.geom_bodyid[geom])
        return mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, body) or ""

    def _load(self, seed: np.ndarray) -> None:
        self.data.qpos[:] = seed
        mujoco.mj_forward(self.model, self.data)

    def check_segment(self, previous: np.ndarray, current: np.ndarray) -> str | None:
        start = previous.copy()
        finish = current.copy()
        start[self.finger_qpos] = self.data.qpos[self.finger_qpos]
        finish[self.finger_qpos] = self.finger_target
        delta = finish - start
        arm_travel = float(np.max(np.abs(delta[self.arm_qpos])))
        finger_travel = float(np.max(np.abs(delta[self.finger_qpos])))
        samples = max(1, math.ceil(max(arm_travel / self.ARM_SAMPLE_RAD, finger_travel / self.FINGER_SAMPLE_M)))
        for step in range(1, samples + 1):
            if (side := self.check_configuration(start + delta * (step / samples))) is not None:
                return side
        return None

    def check_configuration(self, seed: np.ndarray) -> str | None:
        self._load(seed)
        for contact in self.data.contact[:self.data.ncon]:
            depth = -float(contact.dist)
            if depth <= self.PENETRATION_M:
                continue
            geom1, geom2 = int(contact.geom1), int(contact.geom2)
            if depth <= self.baseline.get(frozenset((geom1, geom2)), 0.0) + self.PENETRATION_M:
                continue
            if geom1 not in self.robot_geoms and geom2 not in self.robot_geoms:
                continue
            bodies = frozenset(int(self.model.geom_bodyid[geom]) for geom in (geom1, geom2))
            if bodies in self.opposing_fingers:
                # The opposing pads meet at the commanded closed position.
                continue
            side = self.side_geoms.get(geom1) or self.side_geoms.get(geom2)
            if side is not None:
                return side
            # A shared link (torso, base) collided; attribute it to the nearest end-effector.
            return min(self.sites, key=lambda name: float(np.linalg.norm(
                contact.pos - self.data.site_xpos[self.sites[name]])))
        return None


class R1Lite:
    def checks_pose_path_collisions(self) -> bool:
        """This backend evaluates contacts in addition to kinematics."""
        return True

    def __init__(self, asset_dir: Path, episode_id: str, seed: int, max_steps: int):
        self.model = build_model(asset_dir, seed)
        self.data = mujoco.MjData(self.model)
        self.arms = {side: Arm.from_model(self.model, side) for side in SIDES}
        self.ik = PosePathIK(self.model, self.arms)
        self.episode_id = episode_id
        self.seed = seed
        self.max_steps = max_steps
        self.steps = 0
        self.stack_steps = 0
        self.success = False
        self.ended = False
        self.outcome: dict | None = None
        self.renderer: mujoco.Renderer | None = None
        for side, arm in self.arms.items():
            self.data.qpos[arm.qpos] = self.data.ctrl[arm.drives] = HOME[side]
            self.data.qpos[arm.finger_qpos] = self.data.ctrl[arm.finger_drives] = FINGER_TRAVEL
        mujoco.mj_forward(self.model, self.data)
        self.description = EnvironmentDescription(
            arms=[
                ArmDescription(
                    name=side, control_frame="world", grasp_site_description="Between the gripper fingertips.",
                    rotation_radius_m=0.09, joint_names=arm_joints(side),
                    control=ArmControlCapabilities(commands=["pose", "joints"]),
                )
                for side in SIDES
            ],
            cameras=[CameraDescription(name=CAMERA, has_depth=False, has_calibration=False)],
            control_frequency_hz=CONTROL_HZ,
            max_episode_steps=max_steps,
            metadata={"benchmark": BENCHMARK_NAME, "observation_source": "mujoco"},
        )

    def episode_identity(self):
        return INSTRUCTION, {"benchmark": BENCHMARK_NAME, "task_id": TASK, "seed": self.seed,
                             "native_revision": GALAXEA_REVISION, "simulator_version": mujoco.__version__}

    def read_state(self) -> EnvironmentState:
        arms = {}
        for side, arm in self.arms.items():
            quaternion = np.empty(4)
            mujoco.mju_mat2Quat(quaternion, self.data.site_xmat[arm.site])
            arms[side] = ArmState(
                control_pose=Pose(position=self.data.site_xpos[arm.site], quaternion=quaternion),
                joints=self.data.qpos[arm.qpos].tolist(),
                gripper=float(np.clip(np.mean(self.data.qpos[arm.finger_qpos] / FINGER_TRAVEL), 0, 1)),
                gripper_command=float(np.clip(np.mean(self.data.ctrl[arm.finger_drives] / FINGER_TRAVEL), 0, 1)),
            )
        return EnvironmentState(arms=arms, state_version=self.steps, native_steps=self.steps, ended=self.ended)

    def measure_state(self) -> StateMeasurement:
        state = self.read_state()
        return StateMeasurement(state=state, measured_at=time.time())

    def validate_commands(self, commands: list[ActionCommand], mode: str) -> None:
        if mode not in ("pose", "joints"):
            raise RequestRejected("Use pose or joint position control")
        for command in commands:
            if (not isinstance(command, (PoseCommand, JointCommand)) or command.kind != mode
                    or command.arms.keys() != self.arms.keys()):
                raise RequestRejected("Supply a target for both arms")
            if isinstance(command, PoseCommand) and command.solver != "native":
                raise RequestRejected("This benchmark uses its native pose solver")
            for side, target in command.arms.items():
                if isinstance(target, JointTarget):
                    limits = self.arms[side].limits
                    q = np.asarray(target.joints)
                    if q.shape != (len(limits),) or np.any(q < limits[:, 0]) or np.any(q > limits[:, 1]):
                        raise RequestRejected(f"{side} joint target exceeds the model limits")

    def check_pose_path(self, request: PosePathCheckRequest) -> PosePathFailure | None:
        if request.grippers.keys() - self.arms.keys():
            raise RequestRejected("Gripper targets must name supported arms")
        seed = self.data.qpos.copy()
        collision = PosePathCollision(self.model, self.arms, seed, request.grippers)
        return self.ik.check_path(request.waypoints, seed, collision=collision.check_segment)

    def step_pose(self, command: PoseCommand) -> StepReceipt:
        if self.ended:
            raise RequestRejected("Episode has ended")
        self.validate_commands([command], "pose")
        targets = {}
        for side, target in command.arms.items():
            if isinstance(target, JointTarget):
                targets[side] = target
                continue
            q = self.ik.solve(self.arms[side], target.pose, seed=self.data.qpos)
            if q is None:
                return StepReceipt(accepted=False, state=self.read_state(), execution_outcome="none",
                                   diagnostics={"reason": f"{side} grasp pose is unreachable"})
            targets[side] = JointTarget(joints=q.tolist(), gripper=target.gripper)
        return self.step_joints(JointCommand(arms=targets))

    def step_joints(self, command: JointCommand) -> StepReceipt:
        if self.ended:
            raise RequestRejected("Episode has ended")
        self.validate_commands([command], "joints")
        for side, arm in self.arms.items():
            target = command.arms[side]
            self.data.ctrl[arm.drives] = target.joints
            self.data.ctrl[arm.finger_drives] = target.gripper * FINGER_TRAVEL
        for _ in range(SUBSTEPS):
            for arm in self.arms.values():
                self.data.qfrc_applied[arm.dofs] = self.data.qfrc_bias[arm.dofs]
            mujoco.mj_step(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)
        self.steps += 1
        self.stack_steps = self.stack_steps + 1 if self._is_stack() else 0
        self.success = self.stack_steps >= 10
        self.ended = self.success or self.steps >= self.max_steps
        return StepReceipt(accepted=True, state=self.read_state(), diagnostics={"executed_steps": 1})

    def _is_stack(self) -> bool:
        red, blue = self.data.body("red"), self.data.body("blue")
        relative = red.xpos - blue.xpos
        if (np.linalg.norm(relative[:2]) > 0.018 or abs(relative[2] - 2 * HALF_BLOCK) > 0.006
                or abs(blue.xpos[2] - TABLE_HEIGHT - HALF_BLOCK) > 0.006):
            return False
        block_pair = {self.model.geom("red_block").id, self.model.geom("blue_block").id}
        red_id = self.model.geom("red_block").id
        touches_blue = False
        for contact in self.data.contact:
            pair = set(contact.geom)
            if pair == block_pair:
                touches_blue = True
            elif red_id in pair:
                return False
        return (touches_blue and np.linalg.norm(red.cvel) < 0.06 and np.linalg.norm(blue.cvel) < 0.06
                and red.xmat[8] > 0.95 and blue.xmat[8] > 0.95)

    def step_native(self, command):
        raise RequestRejected("Raw action control is unavailable")

    def preview_joints(self, commands):
        raise RequestRejected("Joint previews are unavailable")

    def capture(self, cameras=None, *, high_resolution=False) -> CapturedObservation:
        if cameras is not None and cameras != [CAMERA]:
            raise RequestRejected(f"Select the {CAMERA} camera")
        if self.renderer is None:
            self.renderer = mujoco.Renderer(self.model, height=480, width=640)
        self.renderer.update_scene(self.data, camera=CAMERA)
        rgb = self.renderer.render()
        state = self.read_state()
        return CapturedObservation(self.episode_id, self.steps, time.time(), state.model_dump(mode="json"),
                                   {CAMERA: CameraFrame(rgb)}, terminated=self.success,
                                   truncated=self.steps >= self.max_steps and not self.success)

    def finish(self, reason: str, status: str | None = None) -> dict:
        if self.outcome is None:
            self.ended = True
            self.outcome = {"task_success": self.success, "native_steps": self.steps, "reason": reason,
                            "task_id": TASK, "seed": self.seed}
        return dict(self.outcome)

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None


def main():
    parser = server_parser(__doc__, 18790)
    parser.add_argument("--max-steps", type=int, default=1200)
    args = parser.parse_args()
    if args.task != TASK or args.seed < 0 or args.max_steps < 1 or args.depth:
        parser.error(f"Use task {TASK}, a nonnegative seed, a positive step limit and RGB observations")
    root = source_root(args.native_root, GALAXEA_REVISION)
    assets = root / "galaxea_sim" / "assets" / "r1_lite"
    serve_episode(lambda: R1Lite(assets, args.run_id, args.seed, args.max_steps), args, BENCHMARK_NAME,
                  capabilities=("pose", "joints", "published_observations"))


if __name__ == "__main__":
    main()
