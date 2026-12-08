"""Serve a fixed-base Galaxea R1 Lite stacking episode in MuJoCo."""

from __future__ import annotations

import time
import tomllib
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from evoab.envs.protocol.contracts import (
    ActionCommand, ArmState, EnvironmentState, HoldTarget, JointCommand, Pose, PoseCommand,
    PosePathCheckRequest, PosePathFailure, RequestRejected, StateMeasurement, StepReceipt,
)
from evoab.envs.protocol.contracts import ArmDescription, CameraDescription, EnvironmentDescription
from evoab.envs.protocol.snapshots import CameraFrame, CapturedObservation
from evoab.embody.r1_lite import MUJOCO
from evoab.embody.r1_lite.interface import (
    ARMS, CONTROL_PERIOD_S, MAX_STEP_M, MAX_STEP_RAD, RGB_CAMERAS, arm_joints, rejected_ik_step, robot_description,
    same_pose, select_cameras, validate_path_start, validate_pose_commands, within_pose_step,
)
from evoab.embody.r1_lite.kinematics import IKGuards, KinematicArm, KinematicsConfig, PosePathIK, load_stock_kinematics
from evoab.envs.simulation import serve_episode, server_parser, source_root

GALAXEA_REVISION = "abe7f5161eeaa150e6eaffdf443af5df7f23f356"
TASK = "stack_blocks"
KINEMATICS_TASK = "kinematics_check"
INSTRUCTION = "Stack the red block on top of the blue block and release it."
CAMERA_WIDTH, CAMERA_HEIGHT = 1280, 720
SUBSTEPS = 50
TABLE_HEIGHT = 0.79
HALF_BLOCK = 0.023
TABLETOP_GRASP_OFFSET_X = 0.0
KINEMATICS_GRASP_OFFSET_X = 0.056
FINGER_TRAVEL = np.array([0.05, -0.05])
HOME = {
    "left": (0.0, 1.0, -1.4, 0.0, 0.4, 0.0),
    "right": (0.0, 1.0, -1.4, 0.0, 0.4, 0.0),
}


def finger_joints(side: str) -> list[str]:
    return [f"{side}_gripper_finger_joint{i}" for i in (1, 2)]


def build_model(asset_dir: Path, seed: int, *, tabletop: bool) -> mujoco.MjModel:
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
    ET.SubElement(scene, "option", timestep=str(CONTROL_PERIOD_S / SUBSTEPS), integrator="implicitfast")
    world = scene.find("worldbody")
    if world is None:
        raise ValueError("The converted R1 Lite model is missing its worldbody")
    world.insert(0, ET.Element("light", pos="0 0 2.5", diffuse="0.8 0.8 0.8"))
    bodies = {body.attrib["name"]: body for body in world.iter("body")}
    if tabletop:
        ET.SubElement(world, "light", directional="true", pos="1 -0.8 1.9", dir="-0.45 0.5 -1",
                      ambient="0.08 0.08 0.08", diffuse="0.25 0.25 0.25", specular="0 0 0", castshadow="false")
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

        # The URDF camera link uses optical axes. MuJoCo cameras look along -Z with +Y up.
        ET.SubElement(bodies["camera_head_left_link"], "camera", name="scene", quat="0 1 0 0", fovy="116")
    else:
        ET.SubElement(world, "light", pos="1.8 -2.2 2.2", dir="-1.8 2.2 -1.4",
                      directional="true", diffuse="0.75 0.75 0.75", ambient="0.1 0.1 0.1")
        ET.SubElement(world, "camera", name="scene", pos="1.8 -2.2 1.45",
                      xyaxes="0.774 0.633 0 -0.128 0.157 0.979", fovy="42")
    actuators = ET.SubElement(scene, "actuator")
    for side in ARMS:
        if tabletop:
            ET.SubElement(bodies[f"{side}_D405_link"], "camera", name=f"{side}_wrist", quat="0 1 0 0", fovy="58")
        fingers = finger_joints(side)
        ET.SubElement(bodies[f"{side}_gripper_link"], "site", name=f"{side}_grasp",
                      pos=f"{TABLETOP_GRASP_OFFSET_X if tabletop else KINEMATICS_GRASP_OFFSET_X} 0 0", size="0.004", rgba="0 0 0 0")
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
class Arm:
    site: int
    qpos: np.ndarray
    dofs: np.ndarray
    limits: np.ndarray
    drives: np.ndarray
    finger_qpos: np.ndarray
    finger_drives: np.ndarray

    @classmethod
    def from_model(cls, model: mujoco.MjModel, side: str) -> Arm:
        names = arm_joints(side)
        joints = [model.joint(name).id for name in names]
        fingers = [model.joint(name).id for name in finger_joints(side)]
        return cls(model.site(f"{side}_grasp").id, model.jnt_qposadr[joints], model.jnt_dofadr[joints],
                   model.jnt_range[joints], np.array([model.actuator(name).id for name in names]),
                   model.jnt_qposadr[fingers],
                   np.array([model.actuator(name).id for name in finger_joints(side)]))

    def chain_at_reference(self, model: mujoco.MjModel, data: mujoco.MjData) -> KinematicArm:
        joints = model.dof_jntid[self.dofs]
        quaternion = np.empty(4)
        mujoco.mju_mat2Quat(quaternion, data.site_xmat[self.site])
        return KinematicArm.from_reference(self.qpos, self.limits, data.xanchor[joints],
                                           data.xaxis[joints], data.site_xpos[self.site], quaternion)


class R1Lite:
    tabletop = True
    image_size = (CAMERA_HEIGHT, CAMERA_WIDTH)

    def __init__(self, asset_dir: Path, episode_id: str, seed: int, max_steps: int, *, guards: IKGuards | None = None):
        self.model = build_model(asset_dir, seed, tabletop=self.tabletop)
        self.model.vis.global_.offwidth = CAMERA_WIDTH
        self.model.vis.global_.offheight = CAMERA_HEIGHT
        self.data = mujoco.MjData(self.model)
        self.arms = {side: Arm.from_model(self.model, side) for side in ARMS}
        mujoco.mj_kinematics(self.model, self.data)
        chains = {side: arm.chain_at_reference(self.model, self.data) for side, arm in self.arms.items()}
        self.ik = PosePathIK(self.model.qpos0, chains, guards)
        self.episode_id = episode_id
        self.seed = seed
        self.max_steps = max_steps
        self.steps = 0
        self.stack_steps = 0
        self.ended = False
        self.outcome: dict | None = None
        self.renderer: mujoco.Renderer | None = None
        if self.tabletop:
            for side, arm in self.arms.items():
                self.data.qpos[arm.qpos] = self.data.ctrl[arm.drives] = HOME[side]
                self.data.qpos[arm.finger_qpos] = self.data.ctrl[arm.finger_drives] = FINGER_TRAVEL
        mujoco.mj_forward(self.model, self.data)
        self.description = self.describe(max_steps)

    def describe(self, max_steps):
        description = robot_description(
            frame="base_link", period_s=CONTROL_PERIOD_S, max_steps=max_steps,
            max_step_m=MAX_STEP_M, max_step_rad=MAX_STEP_RAD, physical_hardware=False, cameras=RGB_CAMERAS,
        )
        description.metadata.update(robot=MUJOCO.robot, backend=MUJOCO.backend, observation_source="mujoco")
        return description

    def episode_identity(self):
        return INSTRUCTION, {"robot": MUJOCO.robot, "backend": MUJOCO.backend, "task_id": TASK, "seed": self.seed,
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
                metadata={"gripper_opening_measured": True},
            )
        return EnvironmentState(arms=arms, state_version=self.steps, native_steps=self.steps, ended=self.ended)

    def measure_state(self) -> StateMeasurement:
        state = self.read_state()
        return StateMeasurement(state=state, measured_at=time.time())

    def validate_commands(self, commands: list[ActionCommand], mode: str) -> None:
        validate_pose_commands(commands, mode)

    def step_pose(self, command: PoseCommand) -> StepReceipt:
        if self.ended:
            raise RequestRejected("Episode has ended")
        self.validate_commands([command], "pose")
        state = self.read_state()
        seed = self.ik.seed_from_joints({side: arm.joints for side, arm in state.arms.items()})
        targets = {}
        for side, target in command.arms.items():
            if isinstance(target, HoldTarget):
                opening = state.arms[side].gripper_command if target.gripper is None else target.gripper
                pose = None
            else:
                measured = state.arms[side].control_pose
                if not within_pose_step(measured, target.pose, MAX_STEP_M, MAX_STEP_RAD):
                    raise RequestRejected(f"{side} requested pose exceeds the control limits")
                pose = None if same_pose(target.pose, measured) else target.pose
                opening = target.gripper
            q = self.ik.solve(side, pose, seed=seed)
            if isinstance(q, PosePathFailure):
                return rejected_ik_step(q, state)
            targets[side] = (q, opening)
        for side, (joints, opening) in targets.items():
            arm = self.arms[side]
            self.data.ctrl[arm.drives] = joints
            self.data.ctrl[arm.finger_drives] = opening * FINGER_TRAVEL
        for _ in range(SUBSTEPS):
            for arm in self.arms.values():
                self.data.qfrc_applied[arm.dofs] = self.data.qfrc_bias[arm.dofs]
            mujoco.mj_step(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)
        self.steps += 1
        self.stack_steps = self.stack_steps + 1 if self._is_stack() else 0
        self.ended = self.steps >= self.max_steps
        return StepReceipt(accepted=True, state=self.read_state(), diagnostics={"executed_steps": 1})

    step_pose_with_hold = step_pose

    def step_joints(self, command: JointCommand) -> StepReceipt:
        raise RequestRejected("Joint targets are unavailable in SDK pose control mode")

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
        names = select_cameras(self.description, cameras)
        if self.renderer is None:
            height, width = self.image_size
            self.renderer = mujoco.Renderer(self.model, height=height, width=width)
        frames = {}
        for name in names:
            self.renderer.update_scene(self.data, camera=name)
            frames[name] = CameraFrame(self.renderer.render())
        state = self.read_state()
        return CapturedObservation(self.episode_id, self.steps, time.time(), state.model_dump(mode="json"),
                                   frames, terminated=self.tabletop and self.outcome is not None and self.steps < self.max_steps,
                                   truncated=self.steps >= self.max_steps)

    def finish(self, reason: str, status: str | None = None) -> dict:
        if self.outcome is None:
            self.ended = True
            self.outcome = {"task_success": self.stack_steps >= 10, "stack_steps": self.stack_steps,
                            "native_steps": self.steps, "reason": reason,
                            "task_id": TASK, "seed": self.seed}
        return dict(self.outcome)

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None


class R1LiteWithPoseCheck(R1Lite):
    """Expose the read-only kinematic and capsule path check."""

    def __init__(self, asset_dir: Path, episode_id: str, seed: int, max_steps: int, *, guards: IKGuards | None = None):
        super().__init__(asset_dir, episode_id, seed, max_steps, guards=guards)
        self.preflight = load_stock_kinematics(
            asset_dir / "robot.urdf", guards=guards,
            grasp_offset_x=TABLETOP_GRASP_OFFSET_X if self.tabletop else KINEMATICS_GRASP_OFFSET_X,
        )

    def check_pose_path(self, request: PosePathCheckRequest) -> PosePathFailure | None:
        measured = self.read_state()
        validate_path_start(request.start.state, measured)
        joints = {side: arm.joints for side, arm in measured.arms.items()}
        return self.preflight.check_joint_pose_path(joints, request.waypoints)


class KinematicsEpisode(R1LiteWithPoseCheck):
    """Read-only, robot-only world with the benchmark's fingertip grasp sites."""

    tabletop = False
    image_size = (480, 640)

    def describe(self, max_steps):
        return EnvironmentDescription(
            arms=[ArmDescription(name=side, control_frame="world", grasp_site_description="Between the gripper fingertips.",
                                 rotation_radius_m=0.09, joint_names=arm_joints(side)) for side in ARMS],
            cameras=[CameraDescription(name="scene", has_depth=False, has_calibration=False)],
            control_frequency_hz=25, max_episode_steps=max_steps,
            metadata={"robot": MUJOCO.robot, "backend": MUJOCO.backend, "physical_hardware": False,
                      "observation_source": "mujoco", "read_only": True},
        )

    def episode_identity(self):
        return ("Use check_move_feasibility to evaluate pose targets from the all-zero joint state.",
                {"robot": MUJOCO.robot, "backend": MUJOCO.backend, "task_id": KINEMATICS_TASK, "seed": self.seed,
                 "native_revision": GALAXEA_REVISION, "simulator_version": mujoco.__version__})

    def validate_commands(self, commands, mode):
        raise RequestRejected("This episode only supports read-only kinematic checks")

    def finish(self, reason, status=None):
        if self.outcome is None:
            self.ended = True
            self.outcome = {"task_success": None, "native_steps": self.steps, "reason": reason,
                            "task_id": KINEMATICS_TASK, "seed": self.seed}
        return dict(self.outcome)


def main():
    parser = server_parser(__doc__, 18790)
    parser.add_argument("--max-steps", type=int, default=1200)
    parser.add_argument("--pose-path-ik", action="store_true", help="Enable the same read-only path IK check as hardware with configured kinematics")
    parser.add_argument("--hardware-config", type=Path, help="Use the IK guards from the hardware TOML's [kinematics] section")
    args = parser.parse_args()
    if args.task not in {TASK, KINEMATICS_TASK} or args.seed < 0 or args.max_steps < 1 or args.depth:
        parser.error(f"Use task {TASK} or {KINEMATICS_TASK}, a nonnegative seed, a positive step limit and RGB observations")
    root = source_root(args.native_root, GALAXEA_REVISION)
    assets = root / "galaxea_sim" / "assets" / "r1_lite"
    backend = R1LiteWithPoseCheck if args.pose_path_ik else R1Lite
    capabilities = ("pose", "published_observations")
    if args.task == KINEMATICS_TASK:
        backend, capabilities = KinematicsEpisode, ("published_observations",)
    guards = IKGuards()
    if args.hardware_config is not None:
        with args.hardware_config.open("rb") as file:
            config = tomllib.load(file)
        if "kinematics" not in config:
            parser.error("--hardware-config must contain a [kinematics] section")
        guards = KinematicsConfig.model_validate(config["kinematics"]).guards
    serve_episode(lambda: backend(assets, args.run_id, args.seed, args.max_steps, guards=guards), args, MUJOCO.integration,
                  capabilities=capabilities)


if __name__ == "__main__":
    main()
