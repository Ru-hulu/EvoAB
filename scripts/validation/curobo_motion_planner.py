"""CPU validation for the optional Plane C MotionPlanner/cuRobo slot and OpenArm wholepath execution."""

from __future__ import annotations

import json
import math
from pathlib import Path
import socket
import tempfile
import threading
import time
import unittest

import uvicorn

from evoab.embody.openarm.curobo_config import (
    build_openarm_curobo_robot_cfg,
    capsule_to_spheres,
    export_openarm_curobo_templates,
    openarm_curobo_template_path,
)
from evoab.embody.openarm.dora_driver import OpenArmDoraConfig, OpenArmDoraDriver
from evoab.embody.openarm.hardware_server import (
    OpenArmHardwareConfig,
    build_openarm_hardware_adapter,
    load_hardware_config,
)
from evoab.embody.runtime import (
    ArmIKResult,
    ArmPlanResult,
    CuboidObstacle,
    CuRoboArmConfig,
    CuRoboConfig,
    CuRoboMotionPlanner,
    DispatchRefused,
    DriverPathCommand,
    PlannedPath,
    PlanningFailure,
    RobotEpisodeAdapter,
    Workspace,
)
from evoab.envs.prepared_episode import Episode
from evoab.envs.protocol.client import EnvironmentClient
from evoab.envs.protocol.contracts import (
    ArmCommand,
    EpisodeInfo,
    JointTarget,
    PathCommand,
    Pose,
    RequestRejected,
)
from evoab.envs.protocol.owner import OwnedAdapter
from evoab.envs.protocol.routes import build_router
from evoab.envs.protocol.service import EnvironmentService
from evoab.records.artifacts.store import ArtifactStore
from evoab.servers.hosting import create_app
from evoab.tools.gripper.provider import GripperTools


class _MockCuRoboArmBackend:
    """Deterministic single-arm backend emulating cuRobo FK, multi-seed IK, and MotionGen."""

    def __init__(
        self,
        side: str,
        *,
        obstacle_x_min: float | None = None,
        unreachable_x_min: float = 1.5,
        coarse_steps: int = 3,
        dt_s: float = 0.02,
    ) -> None:
        self.side = side
        self.base_y = 0.2 if side == "left" else -0.2
        self.obstacle_x_min = obstacle_x_min
        self.unreachable_x_min = unreachable_x_min
        self.coarse_steps = coarse_steps
        self.dt_s = dt_s
        self.plan_calls = 0
        self.ik_calls = 0
        self.closed = False

    def fk(self, joints: list[float]) -> Pose:
        return Pose(
            position=(0.3 + joints[0], self.base_y + joints[1], 0.4 + joints[2]),
            quaternion=(1.0, 0.0, 0.0, 0.0),
        )

    def solve_ik(self, seed_joints: list[float], target: Pose) -> ArmIKResult:
        self.ik_calls += 1
        if target.position[0] >= self.unreachable_x_min:
            return ArmIKResult(success=False, reason="ik_no_solution")
        if self.obstacle_x_min is not None and target.position[0] >= self.obstacle_x_min:
            return ArmIKResult(success=False, reason="obstacle_collision")
        sol = list(seed_joints)
        sol[0] = target.position[0] - 0.3
        sol[1] = target.position[1] - self.base_y
        sol[2] = target.position[2] - 0.4
        return ArmIKResult(success=True, joints=sol, position_error_m=0.0, rotation_error_rad=0.0)

    def plan_single(self, start_joints: list[float], target: Pose) -> ArmPlanResult:
        self.plan_calls += 1
        if target.position[0] >= self.unreachable_x_min:
            return ArmPlanResult(
                success=False,
                reason="ik_no_solution",
                message=f"Target unreachable for {self.side}",
                planning_time_s=0.002,
            )
        if self.obstacle_x_min is not None and target.position[0] >= self.obstacle_x_min:
            return ArmPlanResult(
                success=False,
                reason="obstacle_collision",
                message=f"World collision detected for {self.side}",
                planning_time_s=0.003,
            )
        goal = list(start_joints)
        goal[0] = target.position[0] - 0.3
        goal[1] = target.position[1] - self.base_y
        goal[2] = target.position[2] - 0.4
        traj = []
        for idx in range(1, self.coarse_steps + 1):
            alpha = idx / self.coarse_steps
            traj.append([a + (b - a) * alpha for a, b in zip(start_joints, goal)])
        return ArmPlanResult(success=True, trajectory=traj, dt_s=self.dt_s, planning_time_s=0.004)

    def close(self) -> None:
        self.closed = True


class _MockDoraFollower:
    """100 Hz simulated Dora follower writing arm status files and honoring agent_move.json."""

    def __init__(
        self,
        stage_dir: Path,
        *,
        sides: tuple[str, ...] = ("left", "right"),
        speed_rad_s: float = 4.0,
        fault_on_seq_offset: int | None = None,
        reject_on_seq_offset: int | None = None,
    ) -> None:
        self.stage_dir = stage_dir
        self.sides = sides
        self.speed_rad_s = speed_rad_s
        self.fault_on_seq_offset = fault_on_seq_offset
        self.reject_on_seq_offset = reject_on_seq_offset
        self.epoch = "mock-epoch-01"
        self.positions = {side: [0.0] * 7 + [-math.pi / 4] for side in sides}
        self.targets = {side: list(self.positions[side]) for side in sides}
        self.velocities = {side: [0.0] * 8 for side in sides}
        self.mode = {side: "holding" for side in sides}
        self.fault = {side: "" for side in sides}
        self.seen_seqs: list[int] = []
        self.hold_received = False
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        (self.stage_dir / "status").mkdir(parents=True, exist_ok=True)
        self._write_status()

    def _write_status(self) -> None:
        now = time.time()
        for side in self.sides:
            doc = {
                "updated_at": now,
                "control_epoch": self.epoch,
                "positions": list(self.positions[side]),
                "velocities": list(self.velocities[side]),
                "mode": self.mode[side],
                "powered": True,
                "fault": self.fault[side],
                "feedback_fresh": True,
                "bus": {"link_running": True, "healthy": True, "bus_off": 0, "error_passive": 0},
            }
            path = self.stage_dir / "status" / f"arm-{side}-status.json"
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(doc), encoding="utf-8")
            tmp.replace(path)

    def _step_once(self, dt: float) -> None:
        move_path = self.stage_dir / "agent_move.json"
        if move_path.is_file():
            try:
                doc = json.loads(move_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                doc = None
            if isinstance(doc, dict) and doc.get("seq") not in self.seen_seqs:
                seq = int(doc["seq"])
                self.seen_seqs.append(seq)
                offset = len(self.seen_seqs)
                if doc.get("mode") == "hold":
                    self.hold_received = True
                    for side in self.sides:
                        self.targets[side] = list(self.positions[side])
                        self.mode[side] = "holding"
                elif self.reject_on_seq_offset is not None and offset == self.reject_on_seq_offset:
                    receipt = {
                        "seq": seq,
                        "accepted": False,
                        "dispatched": offset > 1,
                        "stop_confirmed": True,
                        "error": "operator rejected waypoint",
                    }
                    (self.stage_dir / "agent_move_receipt.json").write_text(json.dumps(receipt), encoding="utf-8")
                else:
                    if self.fault_on_seq_offset is not None and offset == self.fault_on_seq_offset:
                        self.fault[self.sides[0]] = "overcurrent"
                    raw_targets = doc.get("targets") or {}
                    for side in self.sides:
                        if side in raw_targets:
                            self.targets[side] = [float(v) for v in raw_targets[side]]
                            self.mode[side] = "following"

        max_delta = self.speed_rad_s * dt
        for side in self.sides:
            moved = False
            for idx in range(8):
                diff = self.targets[side][idx] - self.positions[side][idx]
                if abs(diff) <= max_delta:
                    self.velocities[side][idx] = diff / dt if dt > 0 else 0.0
                    self.positions[side][idx] = self.targets[side][idx]
                else:
                    step = math.copysign(max_delta, diff)
                    self.positions[side][idx] += step
                    self.velocities[side][idx] = step / dt
                    moved = True
            if not moved and self.mode[side] == "following":
                self.mode[side] = "holding"
                self.velocities[side] = [0.0] * 8
        self._write_status()

    def start(self) -> None:
        def _loop():
            while not self._stop.is_set():
                self._step_once(0.01)
                time.sleep(0.01)

        self._thread = threading.Thread(target=_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)


def _start_http_service(adapter: RobotEpisodeAdapter, artifact_root: Path):
    owner = OwnedAdapter(lambda: adapter)
    info = EpisodeInfo(
        episode_id=adapter.episode_id,
        task=adapter.instruction,
        integration="openarm",
        environment=owner.description,
        capabilities=["pose", "published_observations"],
    )
    service = EnvironmentService(owner, info, ArtifactStore(artifact_root))
    service.initialize()
    app = create_app(build_router(service))
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 5.0
    while not server.started and time.monotonic() < deadline:
        time.sleep(0.02)

    def _stop():
        server.should_exit = True
        thread.join(timeout=5.0)
        service.close()
        owner.close()

    return f"http://127.0.0.1:{port}", _stop


class CuRoboMotionPlannerTests(unittest.TestCase):
    def test_config_loads_and_resolves_paths_without_curobo_installed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            toml_path = root / "openarm_curobo.toml"
            toml_path.write_text(
                """
[arms]
stage_dir = "stage"
sides = ["left", "right"]
motion_execution = "wholepath"

[planner]
device = "cuda:0"
num_ik_seeds = 32
interpolation_dt = 0.04
table_height_z = 0.02

[planner.arms.left]
robot_config_path = "curobo/openarm_left.yml"
urdf_path = "urdf/openarm.urdf"

[planner.arms.right]
robot_config_path = "curobo/openarm_right.yml"

[[planner.cuboids]]
name = "mast"
dims = [0.1, 0.1, 0.6]
pose = [0.0, 0.0, 0.3, 1.0, 0.0, 0.0, 0.0]
""".strip(),
                encoding="utf-8",
            )
            cfg = load_hardware_config(toml_path)
            self.assertEqual(cfg.arms.motion_execution, "wholepath")
            self.assertIsNotNone(cfg.planner)
            assert cfg.planner is not None
            self.assertEqual(cfg.planner.arms["left"].robot_config_path, (root / "curobo/openarm_left.yml").resolve())
            self.assertEqual(cfg.planner.arms["left"].urdf_path, (root / "urdf/openarm.urdf").resolve())
            world = cfg.planner.build_world_dict()
            self.assertIn("evoab_table", world["cuboid"])
            self.assertIn("mast", world["cuboid"])
            self.assertAlmostEqual(world["cuboid"]["evoab_table"]["pose"][2], 0.02 - 0.025)

    def test_curobo_planner_subdivides_and_synchronizes_dual_arm_trajectories(self):
        cfg = CuRoboConfig(
            arms={
                "left": CuRoboArmConfig(robot_config_path=Path("left.yml")),
                "right": CuRoboArmConfig(robot_config_path=Path("right.yml")),
            },
        )
        backends: dict[str, _MockCuRoboArmBackend] = {}

        def _factory(side, arm_cfg, planner_cfg):
            backend = _MockCuRoboArmBackend(side, coarse_steps=2, dt_s=0.02)
            backends[side] = backend
            return backend

        planner = CuRoboMotionPlanner(cfg, backend_factory=_factory)
        current = {"left": [0.0] * 7, "right": [0.0] * 7}
        # 0.24 rad jump with max_joint_step_rad=0.08 must be subdivided into >= 3 segments.
        plan = planner.plan_path(
            current,
            {"left": Pose(position=(0.54, 0.2, 0.4), quaternion=(1.0, 0.0, 0.0, 0.0))},
            held_joints={"right": [0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]},
            max_joint_step_rad=0.08,
        )
        self.assertIsInstance(plan, PlannedPath)
        assert isinstance(plan, PlannedPath)
        self.assertGreaterEqual(len(plan.waypoints), 4)
        prev = current["left"]
        for wp in plan.waypoints:
            self.assertEqual(wp["right"], [0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
            self.assertTrue(all(abs(a - b) <= 0.08 + 1e-6 for a, b in zip(wp["left"], prev)))
            prev = wp["left"]
        self.assertAlmostEqual(plan.waypoints[-1]["left"][0], 0.24, places=5)
        self.assertEqual(backends["left"].plan_calls, 1)
        self.assertEqual(backends["right"].plan_calls, 0)
        planner.close()
        self.assertTrue(all(b.closed for b in backends.values()))

    def test_wholepath_single_goal_move_and_set_gripper_over_http_v4(self):
        with tempfile.TemporaryDirectory() as tmp:
            stage_dir = Path(tmp) / "stage"
            follower = _MockDoraFollower(stage_dir, speed_rad_s=6.0)
            follower.start()
            try:
                curobo_cfg = CuRoboConfig(
                    arms={
                        "left": CuRoboArmConfig(robot_config_path=Path("left.yml")),
                        "right": CuRoboArmConfig(robot_config_path=Path("right.yml")),
                    },
                    interpolation_dt=0.02,
                )
                planner = CuRoboMotionPlanner(
                    curobo_cfg,
                    backend_factory=lambda side, _a, _c: _MockCuRoboArmBackend(
                        side, obstacle_x_min=0.75, coarse_steps=3, dt_s=0.015,
                    ),
                )
                hw_cfg = OpenArmHardwareConfig(
                    arms=OpenArmDoraConfig(
                        stage_dir=stage_dir,
                        motion_execution="wholepath",
                        control_period_s=0.05,
                        path_waypoint_period_s=0.015,
                        settle_timeout_s=1.0,
                        poll_interval_s=0.005,
                        settle_joint_tolerance_rad=0.005,
                        max_joint_step_rad=0.08,
                        max_gripper_step_rad=0.25,
                        workspace={
                            "left": Workspace(lower_m=(-0.5, -0.5, -0.5), upper_m=(1.0, 1.0, 1.0)),
                            "right": Workspace(lower_m=(-0.5, -0.5, -0.5), upper_m=(1.0, 1.0, 1.0)),
                        },
                    ),
                )
                adapter = build_openarm_hardware_adapter(
                    hw_cfg,
                    episode_id="ep_curobo_wp",
                    task="openarm_wholepath",
                    instruction="Move left arm and close gripper.",
                    allow_motion=True,
                    planner=planner,
                )
                self.assertEqual(adapter.description.metadata["motion_execution"], "wholepath")
                url, stop_http = _start_http_service(adapter, Path(tmp) / "service_artifacts")
                try:
                    client = EnvironmentClient(url)
                    connected = client.connect()
                    store = ArtifactStore(Path(tmp) / "artifacts")
                    episode = Episode(client, connected, Path(tmp) / "run", artifacts=store)
                    tools = GripperTools(episode)

                    # 1. Single-goal move over 0.20 m with max_steps=60 (verifies PathCommand max_segments=60).
                    move_out = tools.move(
                        targets=[{"arm": "left", "pose": [0.50, 0.20, 0.40, 0.0, 0.0, 0.0]}],
                        max_steps=60,
                    )
                    self.assertTrue(move_out.success, move_out.to_dict())
                    move_fb = move_out.extra["feedback"]
                    self.assertEqual(move_fb["execution"], "wholepath")
                    self.assertTrue(move_fb["pose_reached"])
                    self.assertEqual(move_fb["stop_reason"], "pose_reached")
                    self.assertAlmostEqual(episode.state.arms["left"].control_pose.position[0], 0.50, places=2)
                    self.assertAlmostEqual(episode.state.arms["right"].control_pose.position[0], 0.30, places=3)

                    # 2. Stationary set_gripper full close (1.0 -> 0.0 = 0.785 rad > 0.25 max_gripper_step_rad)
                    # must bypass MotionGen and ramp smoothly within max_gripper_step_rad.
                    grip_out = tools.set_gripper(targets=[{"arm": "left", "gripper": 0.0}], max_steps=2)
                    self.assertTrue(grip_out.success, grip_out.to_dict())
                    grip_fb = grip_out.extra["feedback"]
                    self.assertEqual(grip_fb["execution"], "wholepath_joint_hold")
                    self.assertTrue(grip_fb["arms"]["left"]["opening_reached"])
                    self.assertLessEqual(abs(episode.state.arms["left"].gripper - 0.0), 0.05)

                    # 3. Collision target is rejected before dispatch without advancing state_version.
                    version_before = episode.state.state_version
                    seqs_before = len(follower.seen_seqs)
                    blocked_out = tools.move(
                        targets=[{"arm": "left", "pose": [0.80, 0.20, 0.40, 0.0, 0.0, 0.0]}],
                    )
                    blocked_fb = blocked_out.extra["feedback"]
                    self.assertFalse(blocked_fb["pose_reached"])
                    self.assertTrue(blocked_fb["no_execution"])
                    self.assertEqual(episode.state.state_version, version_before)
                    self.assertEqual(len(follower.seen_seqs), seqs_before)
                finally:
                    stop_http()
            finally:
                follower.stop()

    def test_execute_path_mid_trajectory_fault_holds_and_latches_recovery(self):
        with tempfile.TemporaryDirectory() as tmp:
            stage_dir = Path(tmp) / "stage"
            follower = _MockDoraFollower(stage_dir, speed_rad_s=5.0, fault_on_seq_offset=2)
            follower.start()
            try:
                curobo_cfg = CuRoboConfig(
                    arms={
                        "left": CuRoboArmConfig(robot_config_path=Path("left.yml")),
                        "right": CuRoboArmConfig(robot_config_path=Path("right.yml")),
                    },
                    interpolation_dt=0.02,
                )
                planner = CuRoboMotionPlanner(
                    curobo_cfg,
                    backend_factory=lambda side, _a, _c: _MockCuRoboArmBackend(side, coarse_steps=4, dt_s=0.02),
                )
                hw_cfg = OpenArmHardwareConfig(
                    arms=OpenArmDoraConfig(
                        stage_dir=stage_dir,
                        motion_execution="wholepath",
                        control_period_s=0.05,
                        path_waypoint_period_s=0.02,
                        settle_timeout_s=0.5,
                        poll_interval_s=0.005,
                        max_joint_step_rad=0.08,
                    ),
                )
                adapter = build_openarm_hardware_adapter(
                    hw_cfg,
                    episode_id="ep_fault",
                    task="openarm_fault",
                    instruction="Fault mid-path.",
                    allow_motion=True,
                    planner=planner,
                )
                receipt = adapter.step_path(
                    PathCommand(
                        arms={
                            "left": ArmCommand(
                                pose=Pose(position=(0.54, 0.20, 0.40), quaternion=(1.0, 0.0, 0.0, 0.0)),
                                gripper=1.0,
                            ),
                            "right": JointTarget(joints=[0.0] * 7, gripper=1.0),
                        },
                        max_segments=10,
                        segment_m=0.025,
                    )
                )
                self.assertFalse(receipt.accepted)
                self.assertEqual(receipt.execution_outcome, "partial")
                self.assertTrue(receipt.requires_operator_recovery)
                self.assertIsNotNone(adapter.fault)
                move_doc = json.loads((stage_dir / "agent_move.json").read_text(encoding="utf-8"))
                self.assertEqual(move_doc.get("mode"), "hold")
                deadline = time.monotonic() + 0.5
                while not follower.hold_received and time.monotonic() < deadline:
                    time.sleep(0.01)
                self.assertTrue(follower.hold_received)
                # Once fault-latched, subsequent motion is refused.
                with self.assertRaises(RequestRejected):
                    adapter.step_path(
                        PathCommand(
                            arms={
                                "left": JointTarget(joints=[0.0] * 7, gripper=1.0),
                                "right": JointTarget(joints=[0.0] * 7, gripper=1.0),
                            },
                            max_segments=1,
                            segment_m=0.025,
                        )
                    )
                adapter.close()
            finally:
                follower.stop()

    def test_stepwise_openarm_unchanged_without_planner(self):
        with tempfile.TemporaryDirectory() as tmp:
            stage_dir = Path(tmp) / "stage"
            follower = _MockDoraFollower(stage_dir)
            follower.start()
            try:
                hw_cfg = OpenArmHardwareConfig(
                    arms=OpenArmDoraConfig(stage_dir=stage_dir),
                )
                driver = OpenArmDoraDriver(hw_cfg.arms)
                topology = driver.describe()
                self.assertEqual(topology.motion_execution, "stepwise")
                # Without motion_execution="wholepath", RobotEpisodeAdapter does not expose step_path.
                curobo_cfg = CuRoboConfig(
                    arms={
                        "left": CuRoboArmConfig(robot_config_path=Path("left.yml")),
                        "right": CuRoboArmConfig(robot_config_path=Path("right.yml")),
                    },
                )
                kin = CuRoboMotionPlanner(
                    curobo_cfg,
                    backend_factory=lambda side, _a, _c: _MockCuRoboArmBackend(side),
                )
                adapter = build_openarm_hardware_adapter(
                    hw_cfg,
                    episode_id="ep_stepwise",
                    task="openarm_stepwise",
                    instruction="Stepwise default unchanged.",
                    allow_motion=True,
                    kinematics=kin,
                )
                self.assertNotIn("motion_execution", adapter.description.metadata)
                self.assertFalse(hasattr(adapter, "step_path"))
                adapter.close()
            finally:
                follower.stop()

    def test_stepwise_tier_a_uses_curobo_kinematics_and_feasibility_check(self):
        curobo_cfg = CuRoboConfig(
            arms={
                "left": CuRoboArmConfig(robot_config_path=Path("left.yml")),
                "right": CuRoboArmConfig(robot_config_path=Path("right.yml")),
            },
        )
        planner = CuRoboMotionPlanner(
            curobo_cfg,
            backend_factory=lambda side, _a, _c: _MockCuRoboArmBackend(side, obstacle_x_min=0.70),
        )
        current = {"left": [0.0] * 7, "right": [0.0] * 7}
        poses = planner.fk(current)
        self.assertAlmostEqual(poses["left"].position[0], 0.30)
        solved = planner.solve_step(
            current,
            {"left": Pose(position=(0.35, 0.20, 0.40), quaternion=(1.0, 0.0, 0.0, 0.0))},
        )
        self.assertAlmostEqual(solved["left"][0], 0.05)
        self.assertIsNone(
            planner.check_joint_pose_path(
                current,
                [
                    {
                        "left": Pose(position=(0.45, 0.20, 0.40), quaternion=(1.0, 0.0, 0.0, 0.0)),
                        "right": poses["right"],
                    }
                ],
            )
        )
        failure = planner.check_joint_pose_path(
            current,
            [
                {
                    "left": Pose(position=(0.75, 0.20, 0.40), quaternion=(1.0, 0.0, 0.0, 0.0)),
                    "right": poses["right"],
                }
            ],
        )
        self.assertIsNotNone(failure)
        assert failure is not None
        self.assertEqual(failure.arm, "left")
        self.assertEqual(failure.reason, "obstacle_collision")

    def test_openarm_curobo_templates_match_capsule_geometry(self):
        import yaml

        for side in ("left", "right"):
            template_path = openarm_curobo_template_path(side)
            self.assertTrue(template_path.is_file(), f"Missing template {template_path}")
            loaded = yaml.safe_load(template_path.read_text(encoding="utf-8"))
            generated = build_openarm_curobo_robot_cfg(side)
            self.assertEqual(loaded, generated)
            kin = loaded["robot_cfg"]["kinematics"]
            self.assertEqual(kin["base_link"], f"openarm_{side}_base_link")
            self.assertEqual(kin["tool_frames"], [f"openarm_{side}_ee_base_link"])
            self.assertEqual(len(kin["cspace"]["joint_names"]), 7)
            self.assertEqual(len(kin["collision_link_names"]), 8)
            for link in kin["collision_link_names"]:
                spheres = kin["collision_spheres"][link]
                self.assertGreaterEqual(len(spheres), 1)
                for sphere in spheres:
                    self.assertEqual(len(sphere["center"]), 3)
                    self.assertGreater(sphere["radius"], 0.0)
            self.assertIn(f"openarm_{side}_link2", kin["self_collision_ignore"][f"openarm_{side}_base_link"])

        left_cfg = build_openarm_curobo_robot_cfg("left")["robot_cfg"]["kinematics"]
        right_cfg = build_openarm_curobo_robot_cfg("right")["robot_cfg"]["kinematics"]
        # Mirrored base_link sphere Y coordinates must be opposite in sign.
        left_y = left_cfg["collision_spheres"]["openarm_left_base_link"][0]["center"][1]
        right_y = right_cfg["collision_spheres"]["openarm_right_base_link"][0]["center"][1]
        self.assertAlmostEqual(left_y, -right_y, places=6)

        with tempfile.TemporaryDirectory() as tmp:
            written = export_openarm_curobo_templates(Path(tmp), urdf_path="custom/openarm.urdf")
            self.assertEqual(set(written), {"left", "right"})
            exported = yaml.safe_load(written["left"].read_text(encoding="utf-8"))
            self.assertEqual(exported["robot_cfg"]["kinematics"]["urdf_path"], "custom/openarm.urdf")

    def test_missing_curobo_raises_clear_runtime_error_at_instantiation(self):
        cfg = CuRoboConfig(
            arms={"left": CuRoboArmConfig(robot_config_path=Path("left.yml"))},
        )
        with self.assertRaises(RuntimeError) as ctx:
            CuRoboMotionPlanner(cfg)
        self.assertIn("cuRobo", str(ctx.exception))


if __name__ == "__main__":
    unittest.main(verbosity=2)
