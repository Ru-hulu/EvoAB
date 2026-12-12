"""Optional GPU-parallel cuRobo multi-seed IK and collision-free trajectory planner.

Implements both ``KinematicsModel`` and ``MotionPlanner`` for Plane C
(``RobotEpisodeAdapter``). Native ``torch`` and ``curobo`` dependencies are
imported lazily only when a real cuRobo backend is instantiated, so offline CLI
validation and non-GPU robots never require CUDA or cuRobo.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math
from pathlib import Path
import time
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, model_validator

from evoab.envs.protocol.contracts import FiniteFloat, Pose, PosePathFailure, Vector3

from .contracts import PlannedPath, PlanningFailure


class CuboidObstacle(BaseModel):
    """Static axis-aligned or oriented cuboid obstacle in the planner base frame."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(min_length=1)
    dims: tuple[FiniteFloat, FiniteFloat, FiniteFloat]
    pose: tuple[
        FiniteFloat,
        FiniteFloat,
        FiniteFloat,
        FiniteFloat,
        FiniteFloat,
        FiniteFloat,
        FiniteFloat,
    ] = (0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0)

    @model_validator(mode="after")
    def _validate(self):
        if any(d <= 0 for d in self.dims):
            raise ValueError("Cuboid dimensions must be positive")
        quat_norm = math.sqrt(sum(v * v for v in self.pose[3:]))
        if quat_norm <= 1e-6:
            raise ValueError("Cuboid pose quaternion must be non-zero")
        return self


class CuRoboArmConfig(BaseModel):
    """Per-arm cuRobo robot configuration (URDF, collision spheres YAML, links)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    robot_config_path: Path
    urdf_path: Path | None = None
    base_link: str | None = None
    ee_link: str | None = None
    joint_names: list[str] | None = None

    def resolve_paths(self, base_dir: Path) -> CuRoboArmConfig:
        updates: dict[str, Any] = {}
        robot_cfg = self.robot_config_path.expanduser()
        if not robot_cfg.is_absolute():
            robot_cfg = (base_dir / robot_cfg).resolve()
        updates["robot_config_path"] = robot_cfg
        if self.urdf_path is not None:
            urdf = self.urdf_path.expanduser()
            if not urdf.is_absolute():
                urdf = (base_dir / urdf).resolve()
            updates["urdf_path"] = urdf
        return self.model_copy(update=updates)


class CuRoboConfig(BaseModel):
    """Configuration for the optional Plane C cuRobo IK + MotionGen planner."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    arms: dict[str, CuRoboArmConfig] = Field(min_length=1)
    device: str = Field(default="cuda:0", min_length=1)
    dtype: Literal["float32", "float16"] = "float32"
    num_ik_seeds: int = Field(default=32, ge=1, le=256)
    num_trajopt_seeds: int = Field(default=12, ge=1, le=64)
    num_graph_seeds: int = Field(default=12, ge=1, le=64)
    interpolation_dt: FiniteFloat = Field(default=0.04, gt=0.001, le=0.5)
    position_threshold_m: FiniteFloat = Field(default=0.005, gt=0.0001, le=0.1)
    rotation_threshold_rad: FiniteFloat = Field(default=0.05, gt=0.001, le=0.5)
    self_collision_check: bool = True
    use_cuda_graph: bool = True
    warmup: bool = True
    max_plan_attempts: int = Field(default=2, ge=1, le=10)
    table_height_z: FiniteFloat | None = None
    table_extent_xy_m: tuple[FiniteFloat, FiniteFloat] = (2.5, 2.5)
    table_thickness_m: FiniteFloat = Field(default=0.05, gt=0.001, le=1.0)
    cuboids: list[CuboidObstacle] = Field(default_factory=list)
    world_config_path: Path | None = None

    @model_validator(mode="after")
    def _validate(self):
        if any(extent <= 0 for extent in self.table_extent_xy_m):
            raise ValueError("table_extent_xy_m must contain positive extents")
        return self

    def resolve_paths(self, base_dir: Path) -> CuRoboConfig:
        resolved_arms = {side: arm.resolve_paths(base_dir) for side, arm in self.arms.items()}
        world_cfg = self.world_config_path
        if world_cfg is not None:
            expanded = world_cfg.expanduser()
            world_cfg = expanded if expanded.is_absolute() else (base_dir / expanded).resolve()
        return self.model_copy(update={"arms": resolved_arms, "world_config_path": world_cfg})

    def build_world_dict(self) -> dict[str, Any]:
        """Build a cuRobo-compatible static obstacle dictionary (table + cuboids)."""
        cuboids: dict[str, dict[str, Any]] = {}
        if self.table_height_z is not None:
            half_t = self.table_thickness_m / 2.0
            cuboids["evoab_table"] = {
                "dims": [float(self.table_extent_xy_m[0]), float(self.table_extent_xy_m[1]), float(self.table_thickness_m)],
                "pose": [0.0, 0.0, float(self.table_height_z - half_t), 1.0, 0.0, 0.0, 0.0],
            }
        for item in self.cuboids:
            cuboids[item.name] = {
                "dims": [float(v) for v in item.dims],
                "pose": [float(v) for v in item.pose],
            }
        return {"cuboid": cuboids} if cuboids else {}


@dataclass(frozen=True)
class ArmIKResult:
    """Result of one single-arm multi-seed IK query."""

    success: bool
    joints: list[float] | None = None
    reason: str | None = None
    position_error_m: float | None = None
    rotation_error_rad: float | None = None


@dataclass(frozen=True)
class ArmPlanResult:
    """Result of one single-arm collision-free trajectory planning query."""

    success: bool
    trajectory: list[list[float]] = ()
    dt_s: float | None = None
    reason: str | None = None
    message: str | None = None
    planning_time_s: float | None = None


class ArmPlannerBackend(Protocol):
    """Per-arm backend interface separating cuRobo native calls from Plane C orchestration."""

    def fk(self, joints: list[float]) -> Pose: ...
    def solve_ik(self, seed_joints: list[float], target: Pose) -> ArmIKResult: ...
    def plan_single(self, start_joints: list[float], target: Pose) -> ArmPlanResult: ...
    def close(self) -> None: ...


def _map_curobo_failure(status: str) -> str:
    upper = status.upper()
    if "SELF_COLLISION" in upper:
        return "self_collision"
    if "WORLD_COLLISION" in upper or "COLLISION" in upper:
        return "obstacle_collision"
    if "IK" in upper or "LIMIT" in upper:
        return "ik_no_solution"
    return "planning_failed"


def _build_curobo_arm_backend(side: str, arm_cfg: CuRoboArmConfig, config: CuRoboConfig) -> ArmPlannerBackend:
    """Lazily import torch and cuRobo 2.0 and construct a GPU-backed arm backend."""
    try:
        import torch
        from curobo.config_io import load_yaml
        from curobo.inverse_kinematics import InverseKinematics, InverseKinematicsCfg
        from curobo.motion_planner import MotionPlanner as CuRoboNativeMotionPlanner
        from curobo.motion_planner import MotionPlannerCfg
        from curobo.scene import Cuboid, Scene
        from curobo.types import DeviceCfg, GoalToolPose, JointState, Pose as CuRoboPose
    except ImportError as error:
        raise RuntimeError(
            "cuRobo motion planner requires NVIDIA CUDA, PyTorch, and cuRobo 2.0 installed on the robot host"
        ) from error

    torch_dtype = torch.float32 if config.dtype == "float32" else torch.float16
    device_cfg = DeviceCfg(device=torch.device(config.device), dtype=torch_dtype)

    robot_yaml = load_yaml(str(arm_cfg.robot_config_path))
    robot_dict = dict(robot_yaml.get("robot_cfg", robot_yaml))
    kinematics_cfg = dict(robot_dict.get("kinematics", {}))
    if arm_cfg.urdf_path is not None:
        kinematics_cfg["urdf_path"] = str(arm_cfg.urdf_path)
    elif "urdf_path" in kinematics_cfg:
        raw_urdf = Path(str(kinematics_cfg["urdf_path"])).expanduser()
        if not raw_urdf.is_absolute():
            candidate = (arm_cfg.robot_config_path.parent / raw_urdf).resolve()
            if candidate.is_file():
                kinematics_cfg["urdf_path"] = str(candidate)
    if arm_cfg.base_link is not None:
        kinematics_cfg["base_link"] = arm_cfg.base_link
    if arm_cfg.ee_link is not None:
        kinematics_cfg["tool_frames"] = [arm_cfg.ee_link]
    if arm_cfg.joint_names is not None:
        cspace = dict(kinematics_cfg.get("cspace", {}))
        cspace["joint_names"] = list(arm_cfg.joint_names)
        kinematics_cfg["cspace"] = cspace
    robot_dict = {"robot_cfg": {**robot_dict, "kinematics": kinematics_cfg}}

    scene_model: Any = None
    cuboids: list[Any] = []
    if config.world_config_path is not None:
        world_yaml = dict(load_yaml(str(config.world_config_path)))
        for name, item in (world_yaml.get("cuboid") or {}).items():
            cuboids.append(Cuboid(name=str(name), dims=list(item["dims"]), pose=list(item["pose"])))
    extra_world = config.build_world_dict()
    for name, item in (extra_world.get("cuboid") or {}).items():
        cuboids.append(Cuboid(name=str(name), dims=list(item["dims"]), pose=list(item["pose"])))
    if cuboids:
        scene_model = Scene(cuboid=cuboids)

    ik_cfg = InverseKinematicsCfg.create(
        robot=robot_dict,
        scene_model=scene_model,
        self_collision_check=config.self_collision_check,
        device_cfg=device_cfg,
        num_seeds=config.num_ik_seeds,
        position_tolerance=config.position_threshold_m,
        orientation_tolerance=config.rotation_threshold_rad,
        use_cuda_graph=config.use_cuda_graph,
    )
    ik_solver = InverseKinematics(ik_cfg)

    mp_cfg = MotionPlannerCfg.create(
        robot=robot_dict,
        scene_model=scene_model,
        self_collision_check=config.self_collision_check,
        device_cfg=device_cfg,
        num_ik_seeds=config.num_ik_seeds,
        num_trajopt_seeds=config.num_trajopt_seeds,
        position_tolerance=config.position_threshold_m,
        orientation_tolerance=config.rotation_threshold_rad,
        use_cuda_graph=config.use_cuda_graph,
    )
    if getattr(mp_cfg, "trajopt_solver_cfg", None) is not None and hasattr(mp_cfg.trajopt_solver_cfg, "interpolation_dt"):
        mp_cfg.trajopt_solver_cfg.interpolation_dt = float(config.interpolation_dt)
    motion_planner = CuRoboNativeMotionPlanner(mp_cfg)
    if config.warmup:
        motion_planner.warmup(enable_graph=True, num_warmup_iterations=2)

    tool_frame = ik_solver.tool_frames[0]
    joint_names = list(ik_solver.joint_names)

    class _NativeCuRoboArmBackend:
        def _to_goal_tool_pose(self, target: Pose) -> Any:
            pos = torch.tensor([[list(target.position)]], device=device_cfg.device, dtype=device_cfg.dtype).reshape(1, 3)
            quat = torch.tensor([[list(target.quaternion)]], device=device_cfg.device, dtype=device_cfg.dtype).reshape(1, 4)
            return GoalToolPose.from_poses({tool_frame: CuRoboPose(position=pos, quaternion=quat)}, num_goalset=1)

        def _to_joint_state(self, joints: list[float]) -> Any:
            q = torch.tensor([joints], device=device_cfg.device, dtype=device_cfg.dtype)
            return JointState.from_position(q, joint_names=joint_names)

        def fk(self, joints: list[float]) -> Pose:
            state = ik_solver.compute_kinematics(self._to_joint_state(joints))
            pos = state.tool_poses.position.reshape(-1, 3)[0].detach().cpu().tolist()
            quat = state.tool_poses.quaternion.reshape(-1, 4)[0].detach().cpu().tolist()
            return Pose(
                position=(float(pos[0]), float(pos[1]), float(pos[2])),
                quaternion=(float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])),
            )

        def solve_ik(self, seed_joints: list[float], target: Pose) -> ArmIKResult:
            goal = self._to_goal_tool_pose(target)
            current_state = self._to_joint_state(seed_joints)
            result = ik_solver.solve_pose(goal, current_state=current_state)
            ok = bool(result.success.any().item())
            pos_err = float(result.position_error.reshape(-1)[0].item()) if getattr(result, "position_error", None) is not None else None
            rot_err = float(result.rotation_error.reshape(-1)[0].item()) if getattr(result, "rotation_error", None) is not None else None
            if not ok:
                reason = "ik_no_solution"
                metrics = getattr(result, "metrics", None)
                if metrics is not None:
                    sc = getattr(metrics, "self_collision_cost", None)
                    wc = getattr(metrics, "primitive_collision_cost", None)
                    if sc is not None and float(sc.min().item()) > 0.0:
                        reason = "self_collision"
                    elif wc is not None and float(wc.min().item()) > 0.0:
                        reason = "obstacle_collision"
                return ArmIKResult(
                    success=False,
                    reason=reason,
                    position_error_m=pos_err,
                    rotation_error_rad=rot_err,
                )
            sol = result.js_solution.position.reshape(-1, len(joint_names))[0].detach().cpu().tolist()
            return ArmIKResult(
                success=True,
                joints=[float(v) for v in sol],
                position_error_m=pos_err,
                rotation_error_rad=rot_err,
            )

        def plan_single(self, start_joints: list[float], target: Pose) -> ArmPlanResult:
            t0 = time.monotonic()
            start_state = self._to_joint_state(start_joints)
            goal = self._to_goal_tool_pose(target)
            result = motion_planner.plan_pose(
                goal,
                start_state,
                max_attempts=config.max_plan_attempts,
                enable_graph_attempt=1,
            )
            elapsed = time.monotonic() - t0
            ok = result is not None and result.success is not None and bool(result.success.any().item())
            if not ok:
                raw_status = str(getattr(result, "status", "planning_failed")) if result is not None else "planning_failed"
                reason = _map_curobo_failure(raw_status)
                if reason == "planning_failed":
                    # Fall back to IK diagnostics to distinguish collision vs unreachable.
                    ik_diag = self.solve_ik(start_joints, target)
                    if not ik_diag.success and ik_diag.reason is not None:
                        reason = ik_diag.reason
                return ArmPlanResult(
                    success=False,
                    reason=reason,
                    message=f"cuRobo MotionPlanner failed for arm {side!r}: {raw_status}",
                    planning_time_s=elapsed,
                )
            plan = result.get_interpolated_plan()
            positions = plan.position.reshape(-1, len(joint_names)).detach().cpu().tolist()
            dt = float(
                getattr(
                    getattr(motion_planner, "trajopt_solver", None),
                    "config",
                    None,
                ).interpolation_dt
                if getattr(getattr(motion_planner, "trajopt_solver", None), "config", None) is not None
                and hasattr(motion_planner.trajopt_solver.config, "interpolation_dt")
                else config.interpolation_dt
            )
            return ArmPlanResult(
                success=True,
                trajectory=[[float(v) for v in row] for row in positions],
                dt_s=dt,
                planning_time_s=elapsed,
            )

        def close(self) -> None:
            for obj in (motion_planner, ik_solver):
                destroy = getattr(obj, "destroy", None)
                if callable(destroy):
                    destroy()

    return _NativeCuRoboArmBackend()


def _subdivide_joint_trajectory(
    start_joints: list[float],
    trajectory: Sequence[Sequence[float]],
    max_joint_step_rad: float | None,
) -> list[list[float]]:
    """Ensure every consecutive joint transition respects ``max_joint_step_rad``."""
    points = [[float(v) for v in row] for row in trajectory]
    if not points:
        return [list(start_joints)]
    if max_joint_step_rad is None:
        return points
    limit = max_joint_step_rad * (1.0 - 1e-6)
    refined: list[list[float]] = []
    prev = [float(v) for v in start_joints]
    for target in points:
        max_delta = max((abs(b - a) for a, b in zip(prev, target)), default=0.0)
        if max_delta <= limit:
            refined.append(target)
        else:
            segments = max(2, math.ceil(max_delta / limit))
            for step in range(1, segments + 1):
                alpha = step / segments
                refined.append([a + (b - a) * alpha for a, b in zip(prev, target)])
        prev = target
    return refined


def _synchronize_arm_trajectories(
    per_arm: dict[str, list[list[float]]],
    held_joints: dict[str, list[float]],
    all_sides: Sequence[str],
) -> list[dict[str, list[float]]]:
    """Pad shorter arm trajectories with their final waypoint so all arms stay aligned."""
    total_steps = max((len(traj) for traj in per_arm.values()), default=1)
    waypoints: list[dict[str, list[float]]] = []
    for idx in range(total_steps):
        frame: dict[str, list[float]] = {}
        for side in all_sides:
            if side in per_arm:
                traj = per_arm[side]
                frame[side] = list(traj[min(idx, len(traj) - 1)])
            else:
                frame[side] = list(held_joints[side])
        waypoints.append(frame)
    return waypoints


class CuRoboMotionPlanner:
    """Shared Plane C cuRobo KinematicsModel + MotionPlanner plugin.

    Supports both Tier A (multi-seed GPU IK via ``solve_step`` /
    ``check_joint_pose_path``) and Tier B (whole-path collision-free trajectory
    planning via ``plan_path``) without changing any agent tools or affecting
    robots that do not enable a planner.
    """

    def __init__(
        self,
        config: CuRoboConfig,
        *,
        backend_factory: Callable[[str, CuRoboArmConfig, CuRoboConfig], ArmPlannerBackend] | None = None,
    ) -> None:
        self.config = config
        self.sides = tuple(config.arms)
        factory = backend_factory or _build_curobo_arm_backend
        self._backends: dict[str, ArmPlannerBackend] = {
            side: factory(side, arm_cfg, config) for side, arm_cfg in config.arms.items()
        }

    def fk(self, joints: dict[str, list[float]]) -> dict[str, Pose]:
        if set(joints) != set(self.sides):
            raise ValueError(f"Expected joints for {self.sides}")
        return {side: self._backends[side].fk(list(joints[side])) for side in self.sides}

    def solve_step(self, joints: dict[str, list[float]], targets: dict[str, Pose]) -> dict[str, list[float]]:
        if not set(targets) <= set(self.sides):
            raise ValueError(f"Target arms must be a subset of {self.sides}")
        solved: dict[str, list[float]] = {}
        for side, pose in targets.items():
            result = self._backends[side].solve_ik(list(joints[side]), pose)
            if not result.success or result.joints is None:
                raise ValueError(f"cuRobo IK failed for arm {side!r}: {result.reason or 'ik_no_solution'}")
            solved[side] = list(result.joints)
        return solved

    def check_joint_pose_path(
        self, joints: dict[str, list[float]], waypoints: list[dict[str, Pose]],
    ) -> PosePathFailure | None:
        if set(joints) != set(self.sides):
            raise ValueError(f"Expected joints for {self.sides}")
        current = {side: list(joints[side]) for side in self.sides}
        for index, waypoint in enumerate(waypoints):
            if set(waypoint) != set(self.sides):
                raise ValueError(f"Waypoint {index} must contain all configured arms {self.sides}")
            for side in self.sides:
                result = self._backends[side].solve_ik(current[side], waypoint[side])
                if not result.success or result.joints is None:
                    reason = result.reason or "ik_no_solution"
                    if reason not in {
                        "ik_no_solution",
                        "joint_limits",
                        "joint_jump_rejected",
                        "singular_configuration",
                        "self_collision",
                        "obstacle_collision",
                    }:
                        reason = "ik_no_solution"
                    return PosePathFailure(
                        arm=side,
                        waypoint_index=index,
                        reason=reason,
                    )
                current[side] = list(result.joints)
        return None

    def plan_path(
        self,
        current_joints: dict[str, list[float]],
        targets: dict[str, Pose],
        *,
        held_joints: dict[str, list[float]] | None = None,
        max_joint_step_rad: float | None = None,
    ) -> PlannedPath | PlanningFailure:
        if not targets:
            raise ValueError("plan_path requires at least one moving arm target")
        if not set(targets) <= set(self.sides):
            raise ValueError(f"Target arms must be a subset of {self.sides}")

        held = {
            side: list((held_joints or {}).get(side, current_joints[side]))
            for side in self.sides
            if side not in targets
        }
        per_arm: dict[str, list[list[float]]] = {}
        arm_diagnostics: dict[str, dict[str, Any]] = {}
        dt_values: list[float] = []

        for side, pose in targets.items():
            start_q = list(current_joints[side])
            result = self._backends[side].plan_single(start_q, pose)
            if not result.success or not result.trajectory:
                return PlanningFailure(
                    reason=result.reason or "planning_failed",
                    arm=side,
                    message=result.message or f"cuRobo failed to plan trajectory for arm {side!r}",
                    diagnostics={
                        "planner": "curobo",
                        "planning_time_s": round(result.planning_time_s, 4) if result.planning_time_s is not None else None,
                    },
                )
            refined = _subdivide_joint_trajectory(start_q, result.trajectory, max_joint_step_rad)
            per_arm[side] = refined
            if result.dt_s is not None:
                dt_values.append(result.dt_s)
            arm_diagnostics[side] = {
                "raw_waypoints": len(result.trajectory),
                "dispatched_waypoints": len(refined),
                **({"planning_time_s": round(result.planning_time_s, 4)} if result.planning_time_s is not None else {}),
            }

        waypoints = _synchronize_arm_trajectories(per_arm, held, self.sides)
        dt_s = min(dt_values) if dt_values else float(self.config.interpolation_dt)
        return PlannedPath(
            waypoints=waypoints,
            dt_s=dt_s,
            diagnostics={
                "planner": "curobo",
                "num_waypoints": len(waypoints),
                "arms": arm_diagnostics,
            },
        )

    def close(self) -> None:
        for backend in self._backends.values():
            try:
                backend.close()
            except Exception:  # noqa: BLE001 - close remaining arm backends cleanly
                pass
