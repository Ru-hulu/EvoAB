"""Uniform episode adapter enforcing safety, holds, and receipt reconciliation across robots."""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping
from typing import Any

from evoab.envs.protocol.contracts import (
    ActionCommand,
    ArmCommand,
    ArmState,
    EnvironmentState,
    HoldTarget,
    JointCommand,
    JointTarget,
    NativeCommand,
    PathCommand,
    Pose,
    PoseCommand,
    PosePathCheckRequest,
    PosePathFailure,
    RequestRejected,
    StateMeasurement,
    StepReceipt,
)
from evoab.envs.protocol.snapshots import CameraFrame, CapturedObservation

from .contracts import (
    ArmStepTarget,
    DispatchRefused,
    DriverPathCommand,
    DriverReceipt,
    DriverStepCommand,
    PlannedPath,
    PlanningFailure,
    RobotSample,
    Workspace,
    rejected_ik_step,
    rejected_plan_path,
    select_cameras,
    within_pose_step,
)
from .protocols import CameraDriver, KinematicsModel, MotionDriver, MotionPlanner, TaskEvaluator


class RobotEpisodeAdapter:
    """Shared Plane C adapter that isolates EvoAB from System 0 control loops.

    Works uniformly for physical robots (``physical_hardware=True``) and
    simulated control loops (``physical_hardware=False``): only the System 0
    drivers (``MotionDriver``, ``CameraDriver``), optional ``KinematicsModel``,
    and optional ``TaskEvaluator`` vary by robot/backend.
    """

    check_pose_path: Callable[[PosePathCheckRequest], PosePathFailure | None]
    capture_cameras: Callable[[list[str] | None], tuple[float, dict[str, CameraFrame]]]
    step_path: Callable[[PathCommand], StepReceipt]

    def __init__(
        self,
        driver: MotionDriver,
        *,
        episode_id: str,
        task: str,
        instruction: str,
        kinematics: KinematicsModel | None = None,
        planner: MotionPlanner | None = None,
        cameras: CameraDriver | None = None,
        evaluator: TaskEvaluator | None = None,
        workspace: Mapping[str, Workspace] | None = None,
        feedback_max_age_s: float | None = None,
        identity_metadata: Mapping[str, Any] | None = None,
        allow_motion: bool = True,
        verify_fk_on_init: bool = True,
    ) -> None:
        self.driver = driver
        self.kinematics = kinematics
        self.planner = planner
        self.cameras = cameras
        self.evaluator = evaluator
        self.workspace = dict(workspace or {})
        self.feedback_max_age_s = feedback_max_age_s
        self.allow_motion = allow_motion
        self.episode_id = episode_id
        self.task = task
        self.instruction = instruction
        self._identity_metadata = dict(identity_metadata or {})

        self.topology = driver.describe()
        self._arm_topology = {arm.name: arm for arm in self.topology.arms}
        camera_descriptions = cameras.describe() if cameras is not None else self.topology.cameras
        self.description = self.topology.to_environment_description(cameras=camera_descriptions)

        self.steps = 0
        self.state_version = 0
        self.fault: str | None = None
        self.outcome: dict[str, Any] | None = None
        self._closed = False

        self.sample = self._read_sample(fresh=False)
        self._poses = self._resolve_poses(self.sample, verify_fk=verify_fk_on_init)
        self.gripper_targets = {side: arm.gripper for side, arm in self.sample.arms.items()}
        self._sent_grippers: set[str] = set()

        if cameras is not None:
            self.capture_cameras = self._capture_cameras
        if kinematics is not None:
            self.check_pose_path = self._check_pose_path
        if self.topology.motion_execution == "wholepath" and callable(getattr(driver, "execute_path", None)):
            self.step_path = self._step_path

    @property
    def ended(self) -> bool:
        return self.fault is not None or self.outcome is not None or self.steps >= self.topology.max_episode_steps

    def episode_identity(self) -> tuple[str, dict[str, Any]]:
        if self.evaluator is not None:
            return self.evaluator.identity()
        return self.instruction, {"task_id": self.task, **self._identity_metadata}

    def _validate_sample(self, sample: RobotSample, *, check_freshness: bool) -> RobotSample:
        expected_arms = set(self._arm_topology)
        if set(sample.arms) != expected_arms:
            raise ValueError(f"Driver feedback arms {sorted(sample.arms)} do not match {sorted(expected_arms)}")
        for side, arm in sample.arms.items():
            expected_dof = len(self._arm_topology[side].joint_names)
            if len(arm.joints) != expected_dof:
                raise ValueError(f"Arm {side!r} reported {len(arm.joints)} joints; expected {expected_dof}")
        if check_freshness and self.feedback_max_age_s is not None:
            age = time.time() - sample.measured_at
            if age > self.feedback_max_age_s:
                raise RuntimeError(f"Robot feedback is stale ({age:.3f}s > {self.feedback_max_age_s:.3f}s)")
        return sample

    def _read_sample(self, *, fresh: bool) -> RobotSample:
        return self._validate_sample(self.driver.read_state(fresh=fresh), check_freshness=True)

    def _resolve_poses(self, sample: RobotSample, *, verify_fk: bool = False) -> dict[str, Pose]:
        joints = {side: list(arm.joints) for side, arm in sample.arms.items()}
        fk_poses = self.kinematics.fk(joints) if self.kinematics is not None else None
        resolved: dict[str, Pose] = {}
        for side, arm in sample.arms.items():
            if arm.pose is not None:
                if verify_fk and fk_poses is not None:
                    if not within_pose_step(fk_poses[side], arm.pose, 0.005, 0.05):
                        raise RequestRejected(f"The {side} kinematics tip does not match live driver pose feedback")
                resolved[side] = arm.pose
            elif fk_poses is not None:
                resolved[side] = fk_poses[side]
            else:
                raise RuntimeError(f"Arm {side!r} requires either native pose feedback or a KinematicsModel")
        return resolved

    def _build_state(self, sample: RobotSample | None = None, poses: dict[str, Pose] | None = None) -> EnvironmentState:
        active_sample = self.sample if sample is None else sample
        active_poses = self._poses if poses is None else poses
        metadata: dict[str, Any] = dict(active_sample.metadata)
        metadata["controller"] = {
            "ready": active_sample.health.ready,
            "fault": self.fault or active_sample.health.fault,
            **({"details": dict(active_sample.health.details)} if active_sample.health.details else {}),
        }
        if self.fault is not None:
            metadata["motion_fault"] = self.fault
            metadata["feedback_stale"] = sample is None
        return EnvironmentState(
            arms={
                side: ArmState(
                    control_pose=active_poses[side],
                    joints=list(arm.joints),
                    gripper=arm.gripper,
                    gripper_command=self.gripper_targets[side],
                    metadata={"gripper_opening_measured": arm.gripper_measured, **arm.metadata},
                )
                for side, arm in active_sample.arms.items()
            },
            state_version=self.state_version,
            native_steps=self.steps,
            ended=self.ended,
            metadata=metadata,
        )

    def read_state(self) -> EnvironmentState:
        return self._build_state()

    def measure_state(self) -> StateMeasurement:
        try:
            sample = self._read_sample(fresh=False)
            poses = self._resolve_poses(sample)
        except (RuntimeError, ValueError, OSError) as error:
            raise RequestRejected(f"Fresh robot state is unavailable: {error}") from error
        return StateMeasurement(state=self._build_state(sample, poses), measured_at=sample.measured_at)

    def _validate_path_start(self, start: EnvironmentState, measured: EnvironmentState) -> None:
        if start.arms.keys() != measured.arms.keys():
            raise RequestRejected("The pose path start must include all configured robot arms")
        for side, arm in measured.arms.items():
            before = start.arms[side]
            if len(before.joints) != len(arm.joints):
                raise RequestRejected(f"The {side} pose path start must include {len(arm.joints)} measured joints")
            if (
                not within_pose_step(before.control_pose, arm.control_pose, 0.001, 0.01)
                or any(abs(x - y) > 0.01 for x, y in zip(before.joints, arm.joints))
            ):
                raise RequestRejected(f"The {side} arm moved since the pose path start was measured")

    def _check_pose_path(self, request: PosePathCheckRequest) -> PosePathFailure | None:
        assert self.kinematics is not None
        try:
            sample = self._read_sample(fresh=True)
            poses = self._resolve_poses(sample, verify_fk=True)
        except (RuntimeError, ValueError, OSError) as error:
            raise RequestRejected(f"Fresh robot state is unavailable: {error}") from error
        self._validate_path_start(request.start.state, self._build_state(sample, poses))
        joints = {side: list(arm.joints) for side, arm in sample.arms.items()}
        return self.kinematics.check_joint_pose_path(joints, request.waypoints)

    def _supported_modes(self) -> set[str]:
        modes: set[str] | None = None
        for arm in self.topology.arms:
            arm_modes = set(arm.control.commands)
            modes = arm_modes if modes is None else (modes & arm_modes)
        return modes or set()

    def validate_commands(self, commands: list[ActionCommand], mode: str) -> None:
        if mode not in self._supported_modes():
            raise RequestRejected(f"Control mode {mode!r} is unavailable on this robot backend")
        expected_arms = set(self._arm_topology)
        for command in commands:
            if mode == "pose":
                if not isinstance(command, PoseCommand) or command.solver != "native":
                    raise RequestRejected("Only native pose control is supported")
                if set(command.arms) != expected_arms:
                    raise RequestRejected(f"Supply one pose target for each arm: {', '.join(sorted(expected_arms))}")
                for side, target in command.arms.items():
                    if not isinstance(target, (ArmCommand, HoldTarget)):
                        raise RequestRejected("Pose mode requires ArmCommand or HoldTarget")
                    if isinstance(target, ArmCommand):
                        ws = self.workspace.get(side)
                        if ws is not None and not ws.contains(target.pose.position):
                            raise RequestRejected(f"{side} target is outside its configured workspace")
            elif mode == "joints":
                if not isinstance(command, JointCommand):
                    raise RequestRejected("Joint mode requires JointCommand")
                if set(command.arms) != expected_arms:
                    raise RequestRejected(f"Supply one joint target for each arm: {', '.join(sorted(expected_arms))}")
                for side, target in command.arms.items():
                    if not isinstance(target, (JointTarget, HoldTarget)):
                        raise RequestRejected("Joint mode requires JointTarget or HoldTarget")
                    if isinstance(target, JointTarget):
                        expected_dof = len(self._arm_topology[side].joint_names)
                        if len(target.joints) != expected_dof:
                            raise RequestRejected(f"{side} requires {expected_dof} joint targets")

    def _require_motion_ready(self) -> tuple[RobotSample, dict[str, Pose]]:
        if not self.allow_motion:
            raise RequestRejected("Robot service was started without --enable-motion")
        if self.ended:
            raise RequestRejected("This robot episode no longer accepts motion")
        try:
            sample = self._read_sample(fresh=True)
            poses = self._resolve_poses(sample, verify_fk=self.kinematics is not None)
        except (RuntimeError, ValueError, OSError) as error:
            raise RequestRejected(f"Fresh robot state is unavailable: {error}") from error
        if not sample.health.ready:
            detail = sample.health.fault or "controller is not ready"
            raise RequestRejected(f"Robot controller is not ready for motion: {detail}")
        self.sample = sample
        self._poses = poses
        return sample, poses

    def _reconcile_dispatch(
        self,
        execute_fn: Callable[[], DriverReceipt],
        *,
        grippers: dict[str, float],
        sent_grippers: set[str],
        held_poses: dict[str, dict[str, Any]],
    ) -> StepReceipt:
        try:
            receipt = execute_fn()
        except DispatchRefused as error:
            raise RequestRejected(str(error)) from error
        except (RuntimeError, ValueError, OSError) as error:
            self.fault = str(error)
            self.state_version += 1
            try:
                self.driver.hold_or_stop()
            except Exception:  # noqa: BLE001 - best-effort safe stop after fault
                pass
            physical = self.topology.physical_hardware
            return StepReceipt(
                accepted=False,
                state=self.read_state(),
                diagnostics={"reason": "driver_execution_unconfirmed", "message": self.fault},
                execution_outcome="unknown",
                stop_confirmed=False if physical else True,
                requires_operator_recovery=physical,
            )

        if not receipt.dispatched:
            raise RequestRejected(receipt.error or "Command refused before dispatch")

        if receipt.sample is not None:
            try:
                sample = self._validate_sample(receipt.sample, check_freshness=False)
                poses = self._resolve_poses(sample)
            except (RuntimeError, ValueError, OSError) as error:
                self.fault = f"Invalid post-step robot feedback: {error}"
                self.state_version += 1
                physical = self.topology.physical_hardware
                return StepReceipt(
                    accepted=False,
                    state=self.read_state(),
                    diagnostics={"reason": "invalid_post_feedback", "message": self.fault},
                    execution_outcome="unknown",
                    stop_confirmed=False if physical else True,
                    requires_operator_recovery=physical,
                )
            self.sample = sample
            self._poses = poses

        diagnostics = dict(receipt.diagnostics)
        if held_poses:
            diagnostics["held_poses_at_dispatch"] = held_poses

        if not receipt.accepted:
            self.state_version += 1
            if receipt.requires_operator_recovery:
                self.fault = receipt.error or diagnostics.get("message") or "controller faulted during motion"
                diagnostics.setdefault("message", self.fault)
            elif receipt.error:
                diagnostics.setdefault("message", receipt.error)
            return StepReceipt(
                accepted=False,
                state=self.read_state(),
                diagnostics=diagnostics,
                execution_outcome=receipt.execution_outcome or "partial",
                stop_confirmed=receipt.stop_confirmed,
                requires_operator_recovery=receipt.requires_operator_recovery,
            )

        self.gripper_targets.update(grippers)
        self._sent_grippers.update(sent_grippers)
        self.steps += 1
        self.state_version += 1
        stop_confirmed = receipt.stop_confirmed if self.topology.physical_hardware else True
        return StepReceipt(
            accepted=True,
            state=self.read_state(),
            diagnostics=diagnostics,
            stop_confirmed=stop_confirmed,
        )

    def _prepare_pose_step(
        self, command: PoseCommand, sample: RobotSample, poses: dict[str, Pose],
    ) -> tuple[DriverStepCommand | None, StepReceipt | None, dict[str, float], set[str], dict[str, dict[str, Any]]]:
        waypoint: dict[str, Pose] = {}
        held_poses: dict[str, dict[str, Any]] = {}
        grippers: dict[str, float] = {}
        sent_grippers: set[str] = set()
        moving_targets: dict[str, Pose] = {}
        arm_targets: dict[str, ArmStepTarget] = {}
        current_joints = {side: list(arm.joints) for side, arm in sample.arms.items()}

        for side, target in command.arms.items():
            measured = poses[side]
            ws = self.workspace.get(side)
            if ws is not None and not ws.contains(measured.position):
                raise RequestRejected(f"{side} measured pose is outside its configured workspace")
            if isinstance(target, HoldTarget):
                pose = measured
                held_poses[side] = pose.model_dump(mode="json")
                gripper = self.gripper_targets[side] if target.gripper is None else target.gripper
                first_request = target.gripper is not None and side not in self._sent_grippers
                send_gripper = first_request or not math.isclose(gripper, self.gripper_targets[side], abs_tol=1e-9)
                held = True
            else:
                pose = target.pose
                gripper = target.gripper
                send_gripper = not math.isclose(gripper, self.gripper_targets[side], abs_tol=1e-9)
                held = False
                moving_targets[side] = pose
            if (
                self.topology.max_step_m is not None
                and self.topology.max_step_rad is not None
                and not within_pose_step(measured, pose, self.topology.max_step_m, self.topology.max_step_rad)
            ):
                raise RequestRejected(f"{side} measured or requested pose exceeds the control limits")
            waypoint[side] = pose
            grippers[side] = gripper
            if send_gripper:
                sent_grippers.add(side)
            arm_targets[side] = ArmStepTarget(
                pose=pose,
                joints=current_joints[side] if held else None,
                gripper=gripper,
                send_gripper=send_gripper,
                held=held,
            )

        needs_joint_ik = any(
            not self._arm_topology[side].pose_native and not arm_targets[side].held
            for side in arm_targets
        )

        if self.kinematics is not None:
            check_step = getattr(self.kinematics, "check_step", None)
            if callable(check_step):
                failure = check_step(current_joints, waypoint, poses)
            else:
                failure = self.kinematics.check_joint_pose_path(current_joints, [waypoint])
            if failure is not None:
                return None, rejected_ik_step(failure, self.read_state()), grippers, sent_grippers, held_poses

        if needs_joint_ik:
            solve_step = getattr(self.kinematics, "solve_step", None)
            if not callable(solve_step):
                raise RequestRejected("Joint-native robot driver requires a KinematicsModel with solve_step()")
            solved = solve_step(current_joints, moving_targets)
            for side, target_joints in solved.items():
                if self.topology.max_joint_step_rad is not None and any(
                    abs(after - before) > self.topology.max_joint_step_rad
                    for after, before in zip(target_joints, current_joints[side])
                ):
                    raise RequestRejected(f"{side} IK joint step exceeds max_joint_step_rad")
                arm_targets[side] = arm_targets[side].model_copy(update={"joints": list(target_joints)})

        frame_id = next(iter(self._arm_topology.values())).control_frame
        return DriverStepCommand(arms=arm_targets, frame_id=frame_id), None, grippers, sent_grippers, held_poses

    def step_pose(self, command: PoseCommand) -> StepReceipt:
        self.validate_commands([command], "pose")
        sample, poses = self._require_motion_ready()
        driver_cmd, rejected, grippers, sent_grippers, held_poses = self._prepare_pose_step(command, sample, poses)
        if rejected is not None:
            return rejected
        assert driver_cmd is not None
        return self._reconcile_dispatch(
            lambda: self.driver.execute_step(driver_cmd),
            grippers=grippers,
            sent_grippers=sent_grippers,
            held_poses=held_poses,
        )

    step_pose_with_hold = step_pose

    def step_joints(self, command: JointCommand) -> StepReceipt:
        self.validate_commands([command], "joints")
        sample, poses = self._require_motion_ready()
        arm_targets: dict[str, ArmStepTarget] = {}
        held_poses: dict[str, dict[str, Any]] = {}
        grippers: dict[str, float] = {}
        sent_grippers: set[str] = set()

        for side, target in command.arms.items():
            measured_joints = list(sample.arms[side].joints)
            if isinstance(target, HoldTarget):
                joints = measured_joints
                held_poses[side] = poses[side].model_dump(mode="json")
                gripper = self.gripper_targets[side] if target.gripper is None else target.gripper
                first_request = target.gripper is not None and side not in self._sent_grippers
                send_gripper = first_request or not math.isclose(gripper, self.gripper_targets[side], abs_tol=1e-9)
                held = True
            else:
                joints = list(target.joints)
                if self.topology.max_joint_step_rad is not None and any(
                    abs(after - before) > self.topology.max_joint_step_rad
                    for after, before in zip(joints, measured_joints)
                ):
                    raise RequestRejected(f"{side} requested joint step exceeds max_joint_step_rad")
                gripper = target.gripper
                send_gripper = not math.isclose(gripper, self.gripper_targets[side], abs_tol=1e-9)
                held = False
            grippers[side] = gripper
            if send_gripper:
                sent_grippers.add(side)
            arm_targets[side] = ArmStepTarget(
                pose=poses[side] if held else None,
                joints=joints,
                gripper=gripper,
                send_gripper=send_gripper,
                held=held,
            )

        frame_id = next(iter(self._arm_topology.values())).control_frame
        driver_cmd = DriverStepCommand(arms=arm_targets, frame_id=frame_id)
        return self._reconcile_dispatch(
            lambda: self.driver.execute_step(driver_cmd),
            grippers=grippers,
            sent_grippers=sent_grippers,
            held_poses=held_poses,
        )

    def _validate_planned_path(
        self,
        plan: PlannedPath,
        current_joints: dict[str, list[float]],
    ) -> PlanningFailure | None:
        expected_arms = set(self._arm_topology)
        previous = {side: list(joints) for side, joints in current_joints.items()}
        max_step = self.topology.max_joint_step_rad
        for index, waypoint in enumerate(plan.waypoints):
            if set(waypoint) != expected_arms:
                return PlanningFailure(
                    reason="planning_failed",
                    message=f"Planned waypoint {index} arms {sorted(waypoint)} do not match {sorted(expected_arms)}",
                )
            for side, joints in waypoint.items():
                expected_dof = len(self._arm_topology[side].joint_names)
                if len(joints) != expected_dof:
                    return PlanningFailure(
                        reason="planning_failed",
                        arm=side,
                        message=f"Planned waypoint {index} for {side} has {len(joints)} joints; expected {expected_dof}",
                    )
                if max_step is not None and any(
                    abs(after - before) > max_step * (1.0 + 1e-6)
                    for after, before in zip(joints, previous[side])
                ):
                    return PlanningFailure(
                        reason="joint_jump_rejected",
                        arm=side,
                        message=f"Planned waypoint {index} for {side} exceeds max_joint_step_rad",
                    )
            previous = {side: list(joints) for side, joints in waypoint.items()}
        return None

    def _step_path(self, command: PathCommand) -> StepReceipt:
        execute_path = getattr(self.driver, "execute_path", None)
        if not callable(execute_path):
            raise RequestRejected("This robot driver does not support whole-path execution")
        sample, poses = self._require_motion_ready()
        if set(command.arms) != set(self._arm_topology):
            raise RequestRejected("PathCommand must include all configured robot arms")
        current_joints = {side: list(arm.joints) for side, arm in sample.arms.items()}
        arm_targets: dict[str, ArmStepTarget] = {}
        moving_targets: dict[str, ArmCommand] = {}
        held_targets: dict[str, JointTarget] = {}
        held_poses: dict[str, dict[str, Any]] = {}
        grippers: dict[str, float] = {}
        sent_grippers: set[str] = set()

        for side, target in command.arms.items():
            if isinstance(target, JointTarget):
                held_targets[side] = target
                held_poses[side] = poses[side].model_dump(mode="json")
                arm_targets[side] = ArmStepTarget(
                    joints=list(target.joints),
                    gripper=target.gripper,
                    send_gripper=True,
                    held=True,
                )
            else:
                ws = self.workspace.get(side)
                if ws is not None and not ws.contains(poses[side].position):
                    raise RequestRejected(f"{side} measured pose is outside its configured workspace")
                if ws is not None and not ws.contains(target.pose.position):
                    raise RequestRejected(f"{side} path target is outside its configured workspace")
                moving_targets[side] = target
                arm_targets[side] = ArmStepTarget(
                    pose=target.pose,
                    gripper=target.gripper,
                    send_gripper=True,
                    held=False,
                )
            grippers[side] = target.gripper
            sent_grippers.add(side)

        frame_id = next(iter(self._arm_topology.values())).control_frame
        planner_diagnostics: dict[str, Any] | None = None

        if self.planner is not None and moving_targets:
            plan = self.planner.plan_path(
                current_joints,
                {side: target.pose for side, target in moving_targets.items()},
                held_joints={side: list(target.joints) for side, target in held_targets.items()},
                max_joint_step_rad=self.topology.max_joint_step_rad,
            )
            if isinstance(plan, PlanningFailure):
                return rejected_plan_path(plan, self.read_state())
            validation_failure = self._validate_planned_path(plan, current_joints)
            if validation_failure is not None:
                return rejected_plan_path(validation_failure, self.read_state())

            waypoints: list[DriverStepCommand] = []
            last_index = len(plan.waypoints) - 1
            for index, joint_frame in enumerate(plan.waypoints):
                is_final = index == last_index
                wp_arms: dict[str, ArmStepTarget] = {}
                for side in self._arm_topology:
                    held = side in held_targets
                    gripper = grippers[side] if is_final else self.gripper_targets[side]
                    wp_arms[side] = ArmStepTarget(
                        pose=moving_targets[side].pose if (is_final and not held) else None,
                        joints=list(joint_frame[side]),
                        gripper=gripper,
                        send_gripper=is_final,
                        held=held,
                    )
                waypoints.append(DriverStepCommand(arms=wp_arms, frame_id=frame_id))
            path_cmd = DriverPathCommand(
                waypoints=waypoints,
                min_duration_s=command.min_duration_s,
                dt_s=plan.dt_s,
            )
            planner_diagnostics = dict(plan.diagnostics)
        else:
            path_cmd = DriverPathCommand(
                waypoints=[DriverStepCommand(arms=arm_targets, frame_id=frame_id)],
                min_duration_s=command.min_duration_s,
            )

        receipt = self._reconcile_dispatch(
            lambda: execute_path(path_cmd),
            grippers=grippers,
            sent_grippers=sent_grippers,
            held_poses=held_poses,
        )
        if planner_diagnostics:
            merged_diag = {**receipt.diagnostics, "planner": planner_diagnostics}
            return receipt.model_copy(update={"diagnostics": merged_diag})
        return receipt

    def step_native(self, command: NativeCommand) -> StepReceipt:
        raise RequestRejected("Raw native actions are unavailable on this robot backend")

    def preview_joints(self, commands: list[JointCommand]) -> dict[str, Any]:
        raise RequestRejected("Joint previews are unavailable on this robot backend")

    def _capture_cameras(self, cameras: list[str] | None = None) -> tuple[float, dict[str, CameraFrame]]:
        assert self.cameras is not None
        names = select_cameras(self.description, cameras)
        if self.fault is not None:
            raise RequestRejected("A fresh snapshot requires recovery of the robot feedback path")
        try:
            return self.cameras.capture(names)
        except (RuntimeError, ValueError, OSError) as error:
            raise RequestRejected(f"Fresh robot scene is unavailable: {error}") from error

    def capture(self, cameras: list[str] | None = None, *, high_resolution: bool = False) -> CapturedObservation:
        if self.fault is not None:
            raise RequestRejected("A fresh snapshot requires recovery of the robot feedback path")
        names = select_cameras(self.description, cameras) if self.description.cameras else []
        try:
            sample = self._read_sample(fresh=False)
            poses = self._resolve_poses(sample)
            if self.cameras is not None and names:
                captured_at, frames = self._capture_cameras(names)
            else:
                captured_at, frames = sample.measured_at, {}
        except RequestRejected:
            raise
        except (RuntimeError, ValueError, OSError) as error:
            raise RequestRejected(f"Fresh robot observation is unavailable: {error}") from error
        self.sample = sample
        self._poses = poses
        return CapturedObservation(
            self.episode_id,
            self.state_version,
            captured_at,
            self._build_state().model_dump(mode="json"),
            frames,
            truncated=self.steps >= self.topology.max_episode_steps,
        )

    def finish(self, reason: str, status: str | None = None) -> dict[str, Any]:
        try:
            self.driver.hold_or_stop()
        except Exception:  # noqa: BLE001 - finish must still record outcome on shutdown
            pass
        if self.outcome is None:
            if self.evaluator is not None:
                self.outcome = self.evaluator.evaluate(
                    self.sample, steps=self.steps, reason=reason, status=status,
                )
            else:
                self.outcome = {"task_success": None, "native_steps": self.steps, "reason": reason}
            if self.fault is not None:
                self.outcome.update(motion_fault=self.fault, requires_operator_recovery=True)
        return dict(self.outcome)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self.driver.hold_or_stop()
        except Exception:  # noqa: BLE001 - ensure driver and cameras still close
            pass
        try:
            if self.cameras is not None:
                self.cameras.close()
        finally:
            try:
                close_planner = getattr(self.planner, "close", None)
                if callable(close_planner):
                    close_planner()
            finally:
                self.driver.close()
