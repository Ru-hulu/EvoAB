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
    """Lazily import torch and cuRobo and construct a GPU-backed arm backend."""
    try:
        import torch
        from curobo.types.base import TensorDeviceType
        from curobo.types.math import Pose as CuRoboPose
        from curobo.types.robot import JointState
        from curobo.util_file import load_yaml
        from curobo.wrap.reacher.ik_solver import IKSolver, IKSolverConfig
        from curobo.wrap.reacher.motion_gen import MotionGen, MotionGenConfig, MotionGenPlanConfig
    except ImportError as error:
        raise RuntimeError(
            "cuRobo motion planner requires NVIDIA CUDA, PyTorch, and curobo installed on the robot host"
        ) from error

    torch_dtype = torch.float32 if config.dtype == "float32" else torch.float16
    tensor_args = TensorDeviceType(device=torch.device(config.device), dtype=torch_dtype)

    robot_yaml = load_yaml(str(arm_cfg.robot_config_path))
    robot_dict = robot_yaml.get("robot_cfg", robot_yaml)
    kinematics_cfg = dict(robot_dict.get("kinematics", {}))
    if arm_cfg.urdf_path is not None:
        kinematics_cfg["urdf_path"] = str(arm_cfg.urdf_path)
    if arm_cfg.base_link is not None:
        kinematics_cfg["base_link"] = arm_cfg.base_link
    if arm_cfg.ee_link is not None:
        kinematics_cfg["ee_link"] = arm_cfg.ee_link
    if arm_cfg.joint_names is not None:
        cspace = dict(kinematics_cfg.get("cspace", {}))
        cspace["joint_names"] = list(arm_cfg.joint_names)
        kinematics_cfg["cspace"] = cspace
    robot_dict = {**robot_dict, "kinematics": kinematics_cfg}

    world_dict: dict[str, Any] = {}
    if config.world_config_path is not None:
        world_dict = dict(load_yaml(str(config.world_config_path)))
    extra_world = config.build_world_dict()
    if extra_world:
        merged_cuboids = dict(world_dict.get("cuboid", {}))
        merged_cuboids.update(extra_world.get("cuboid", {}))
        world_dict["cuboid"] = merged_cuboids
    world_arg = world_dict if world_dict else None

    ik_cfg = IKSolverConfig.load_from_robot_config(
        robot_dict,
        world_model=world_arg,
        tensor_args=tensor_args,
        num_seeds=config.num_ik_seeds,
        position_threshold=config.position_threshold_m,
        rotation_threshold=config.rotation_threshold_rad,
        self_collision_check=config.self_collision_check,
        use_cuda_graph=config.use_cuda_graph,
    )
    ik_solver = IKSolver(ik_cfg)

    mg_cfg = MotionGenConfig.load_from_robot_config(
        robot_dict,
        world_model=world_arg,
        tensor_args=tensor_args,
        num_ik_seeds=config.num_ik_seeds,
        num_trajopt_seeds=config.num_trajopt_seeds,
        num_graph_seeds=config.num_graph_seeds,
        interpolation_dt=config.interpolation_dt,
        self_collision_check=config.self_collision_check,
        use_cuda_graph=config.use_cuda_graph,
        position_threshold=config.position_threshold_m,
        rotation_threshold=config.rotation_threshold_rad,
    )
    motion_gen = MotionGen(mg_cfg)
    if config.warmup:
        motion_gen.warmup()

    plan_cfg = MotionGenPlanConfig(
        max_attempts=config.max_plan_attempts,
        enable_graph=True,
        enable_graph_attempt=2,
    )

    class _NativeCuRoboArmBackend:
        def _to_curobo_pose(self, target: Pose) -> Any:
            pos = torch.tensor([list(target.position)], device=tensor_args.device, dtype=tensor_args.dtype)
            quat = torch.tensor([list(target.quaternion)], device=tensor_args.device, dtype=tensor_args.dtype)
            return CuRoboPose(position=pos, quaternion=quat)

        def fk(self, joints: list[float]) -> Pose:
            q = torch.tensor([joints], device=tensor_args.device, dtype=tensor_args.dtype)
            state = ik_solver.fk(q)
            pos = state.ee_position[0].detach().cpu().tolist()
            quat = state.ee_quaternion[0].detach().cpu().tolist()
            return Pose(position=(float(pos[0]), float(pos[1]), float(pos[2])),
                        quaternion=(float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])))

        def solve_ik(self, seed_joints: list[float], target: Pose) -> ArmIKResult:
            goal = self._to_curobo_pose(target)
            retract = torch.tensor([seed_joints], device=tensor_args.device, dtype=tensor_args.dtype)
            result = ik_solver.solve_single(goal, retract_config=retract)
            ok = bool(result.success.item())
            pos_err = float(result.position_error.item()) if getattr(result, "position_error", None) is not None else None
            rot_err = float(result.rotation_error.item()) if getattr(result, "rotation_error", None) is not None else None
            if not ok:
                return ArmIKResult(success=False, reason="ik_no_solution", position_error_m=pos_err, rotation_error_rad=rot_err)
            sol = result.solution[0].detach().cpu().tolist()
            return ArmIKResult(
                success=True,
                joints=[float(v) for v in sol],
                position_error_m=pos_err,
                rotation_error_rad=rot_err,
            )

        def plan_single(self, start_joints: list[float], target: Pose) -> ArmPlanResult:
            t0 = time.monotonic()
            q = torch.tensor([start_joints], device=tensor_args.device, dtype=tensor_args.dtype)
            start_state = JointState.from_position(q)
            goal = self._to_curobo_pose(target)
            result = motion_gen.plan_single(start_state, goal, plan_cfg)
            elapsed = time.monotonic() - t0
            ok = bool(result.success.item())
            if not ok:
                raw_status = str(getattr(result, "status", "planning_failed"))
                return ArmPlanResult(
                    success=False,
                    reason=_map_curobo_failure(raw_status),
                    message=f"cuRobo MotionGen failed for arm {side!r}: {raw_status}",
                    planning_time_s=elapsed,
                )
            plan = result.get_interpolated_plan()
            positions = plan.position.detach().cpu().tolist()
            dt = float(getattr(result, "interpolation_dt", config.interpolation_dt))
            return ArmPlanResult(
                success=True,
                trajectory=[[float(v) for v in row] for row in positions],
                dt_s=dt,
                planning_time_s=elapsed,
            )

        def close(self) -> None:
            return None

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
