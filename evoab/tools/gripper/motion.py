"""Model-level gripper programs built from primitive environment steps.

The program is intentionally client-side; each individual command is sent through
``EnvironmentClient.step`` by the small backend adapter used by the caller. The
environment's ``motion_execution`` metadata selects one of two modes:

- ``stepwise`` (default): the program plans waypoints, checks tracking progress
  after every step and chooses when to stop.
- ``wholepath``: one move is one ``PathCommand`` that the environment preflights
  and runs without intermediate stops; arrival is checked once. Gripper-only
  actions hold every joint at its measured angle in one command.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Collection, Mapping
from typing import Any

import numpy as np

from evoab.envs.protocol.contracts import (
    GoalRegionRequest,
    ArmCommand,
    ArmDescription,
    ArmState,
    EnvironmentDescription,
    EnvironmentState,
    HOLD_CURRENT_POSE,
    HoldTarget,
    JointCommand,
    JointTarget,
    NativeCommand,
    PathCommand,
    Pose,
    PoseCommand,
    RequestRejected,
    StepReceipt,
    StepRequest,
)
from evoab.tools.gripper.contracts import (
    MotionParameters,
    MoveRequest,
    MoveTarget,
    StationaryRequest,
    motion_parameters,
)
from evoab.tools.gripper.pose import (
    pose_waypoint,
    quaternion,
    quaternion_distance,
    rpy_to_quaternion,
    quaternion_to_rpy,
    vector,
)


from evoab.tools.gripper.opening import opening_tracker

MOTION_EXECUTIONS = ("stepwise", "wholepath")
# Native reasons a refused whole path keeps as its stop reason; any other refusal is planning_rejected.
PATH_FAILURES = frozenset({"tracking_interrupted", "native_end"})


def _refusal_reason(receipt: StepReceipt) -> str:
    """A refused step that an operator must recover is not a planning rejection."""
    return "operator_recovery_required" if receipt.requires_operator_recovery else "planning_rejected"


def motion_execution(metadata) -> str:
    """The environment's declared motion mode; environments that declare none run stepwise."""
    mode = metadata.get("motion_execution", "stepwise")
    if mode not in MOTION_EXECUTIONS:
        raise ValueError(f"motion_execution must be one of {MOTION_EXECUTIONS}")
    return mode


def _settled(opening) -> dict:
    """One whole-path command is over when its receipt returns, so an opening short of its target missed it."""
    feedback = opening.feedback()
    if feedback["opening_status"] == "pending":
        feedback["opening_status"] = "not_reached"
    return feedback


class PoseTracker:
    """Per-arm tracking; the executor alone advances the complete world."""

    def __init__(
        self, *, initial_pose, target_xyz, target_quaternion, gripper: float,
        rotation_radius_m: float, parameters: MotionParameters,
    ) -> None:
        self.previous = vector(initial_pose, 7, "initial_pose")
        self.target_xyz = vector(target_xyz, 3, "xyz")
        self.target_quaternion = quaternion(target_quaternion)
        self.execution_xyz = self.target_xyz.copy()
        self.execution_quaternion = self.target_quaternion.copy()
        self.gripper = gripper
        self.rotation_radius_m = rotation_radius_m
        self.parameters = parameters
        self.position_errors: list[float] = []
        self.orientation_errors: list[float] = []
        self.prior_score = self.position_error + .1 * self.orientation_error
        self.worsening = 0
        self.hold_pose: np.ndarray | None = None

    def position(self, pose) -> np.ndarray:
        return np.asarray(pose[:3], dtype=float)

    @property
    def position_error(self) -> float:
        return float(np.linalg.norm(self.position(self.previous) - self.target_xyz))

    @property
    def orientation_error(self) -> float:
        return quaternion_distance(self.previous[3:], self.target_quaternion)

    @property
    def reached(self) -> bool:
        return (self.position_error <= self.parameters.position_tolerance_m
                and self.orientation_error <= self.parameters.orientation_tolerance_rad)

    def set_execution_goal(self, pose: Pose) -> None:
        xyz, orientation = vector(pose.position, 3, "execution_goal"), quaternion(pose.quaternion)
        if (np.linalg.norm(xyz - self.target_xyz) > self.parameters.position_tolerance_m
                or quaternion_distance(orientation, self.target_quaternion) > self.parameters.orientation_tolerance_rad):
            raise RequestRejected("Recovered goal exceeds the original target tolerance")
        self.execution_xyz, self.execution_quaternion = xyz, orientation
        self.position_errors.clear()
        self.orientation_errors.clear()
        self.prior_score = (np.linalg.norm(self.previous[:3] - xyz)
                            + .1 * quaternion_distance(self.previous[3:], orientation))
        self.worsening = 0
        self.hold_pose = None

    def waypoint(self) -> np.ndarray:
        xyz = self.execution_xyz if self.hold_pose is None else self.position(self.hold_pose)
        orientation = self.execution_quaternion if self.hold_pose is None else self.hold_pose[3:]
        return pose_waypoint(
            self.previous, xyz, orientation, max_step_m=self.parameters.max_step_m,
            rotation_radius_m=self.rotation_radius_m,
        )

    def update(self, actual) -> tuple[str, dict] | None:
        self.previous = vector(actual, 7, "actual_pose")
        # Progress follows the execution goal; acceptance always uses the original goal.
        position_error = float(np.linalg.norm(self.previous[:3] - self.execution_xyz))
        orientation_error = quaternion_distance(self.previous[3:], self.execution_quaternion)
        self.position_errors.append(position_error)
        self.orientation_errors.append(orientation_error)
        score = position_error + .1 * orientation_error
        if self.reached:
            self.prior_score, self.worsening = score, 0
            if self.hold_pose is None:
                self.hold_pose = self.previous.copy()
            return None
        self.worsening = self.worsening + 1 if score > self.prior_score + .01 else 0
        if self.worsening >= 2:
            return "diverging", {
                "previous_score": self.prior_score, "current_score": score,
                "orientation_weight": .1, "score_increase_threshold": .01,
                "consecutive_increases": self.worsening,
            }
        self.prior_score = score
        position_threshold = self.parameters.position_tolerance_m * .1
        orientation_threshold = self.parameters.orientation_tolerance_rad * .1
        if (len(self.position_errors) >= 4
                and self.position_errors[-4] - min(self.position_errors[-3:]) <= position_threshold
                and self.orientation_errors[-4] - min(self.orientation_errors[-3:]) <= orientation_threshold):
            return "stalled", {
                "window_steps": 4,
                "position_improvement_m": self.position_errors[-4] - min(self.position_errors[-3:]),
                "orientation_improvement_rad": self.orientation_errors[-4] - min(self.orientation_errors[-3:]),
                "position_improvement_threshold_m": position_threshold,
                "orientation_improvement_threshold_rad": orientation_threshold,
            }
        return None

    def feedback(self) -> dict:
        return {
            "target_pose": [*self.target_xyz.tolist(), *quaternion_to_rpy(self.target_quaternion).tolist()],
            "actual_pose": [*self.position(self.previous).tolist(), *quaternion_to_rpy(self.previous[3:]).tolist()],
            "target_position": self.target_xyz.tolist(), "target_quaternion": self.target_quaternion.tolist(),
            "actual_position": self.position(self.previous).tolist(), "actual_quaternion": self.previous[3:].tolist(),
            "position_error_m": self.position_error, "orientation_error_rad": self.orientation_error,
            "position_tolerance_m": self.parameters.position_tolerance_m,
            "orientation_tolerance_rad": self.parameters.orientation_tolerance_rad,
            "pose_reached": self.reached,
            "execution_target_position": self.execution_xyz.tolist(),
            "execution_target_quaternion": self.execution_quaternion.tolist(),
        }


def _pose_values(pose: Pose) -> np.ndarray:
    return np.array([*pose.position, *pose.quaternion], dtype=float)


def _pose(values) -> Pose:
    return Pose(position=tuple(values[:3]), quaternion=tuple(values[3:]))


def _pose_tracker(arm: ArmDescription, state: ArmState, target: MoveTarget,
                  parameters: MotionParameters) -> PoseTracker:
    return PoseTracker(
        initial_pose=_pose_values(state.control_pose), target_xyz=target.pose[:3],
        target_quaternion=rpy_to_quaternion(target.pose[3:]),
        gripper=state.gripper_command,
        rotation_radius_m=arm.rotation_radius_m, parameters=parameters,
    )


def nominal_pose_path(description: EnvironmentDescription, state: EnvironmentState,
                      request: MoveRequest | StationaryRequest) -> tuple[list[dict[str, Pose]], bool]:
    """Generate stepwise move waypoints assuming each planned pose is reached exactly."""
    initial = {name: arm.control_pose for name, arm in state.arms.items()}
    if isinstance(request, StationaryRequest):
        return [initial], True
    targets = {target.arm: target for target in request.targets}
    parameters = request.parameters(motion_parameters(description.metadata.get("motion_parameters")))
    trackers = {arm.name: _pose_tracker(arm, state.arms[arm.name], targets[arm.name], parameters)
                for arm in description.arms if arm.name in targets}
    path = []
    for _ in range(request.max_steps):
        waypoint = initial.copy()
        for name, tracker in trackers.items():
            pose = tracker.waypoint()
            waypoint[name] = _pose(pose)
            tracker.update(pose)
        path.append(waypoint)
        if all(tracker.reached for tracker in trackers.values()):
            return path, True
    return path, False


def _rejection_evidence(diagnostics: dict) -> dict:
    """Keep the failed planning evidence; full diagnostics live in primitive receipts."""
    evidence = {key: diagnostics[key] for key in ("reason", "arm", "solver", "message") if key in diagnostics}
    arms = {
        name: {key: item[key] for key in (
            "ik_status", "max_joint_delta_rad", "joint_delta_limit_rad", "exceeded_joint_indices",
            "jacobian_ratio", "min_jacobian_ratio", "recovery",
        ) if key in item}
        for name, item in diagnostics.get("arms", {}).items()
        if "arm" not in diagnostics or name == diagnostics["arm"]
    }
    if arms:
        evidence["arms"] = arms
    return evidence


class MotionExecutor:
    """Run one bounded model action against a primitive-step backend."""

    def __init__(self, backend: Any, on_step: Callable[[EnvironmentState], None] | None = None) -> None:
        self.backend = backend
        self.on_step = on_step
        self.arms = {arm.name: arm for arm in backend.description.arms}

    def _participants(self, names: list[str]) -> list[str]:
        if not names or len(names) != len(set(names)) or not set(names) <= self.arms.keys():
            raise RequestRejected("arms must name distinct supported arms")
        return [name for name in self.arms if name in names]

    def _state(self) -> EnvironmentState:
        state = self.backend.read_state()
        if set(state.arms) != set(self.arms):
            raise RuntimeError("Environment state does not match its arm description")
        return state

    def _held(self, state: EnvironmentState, grippers: Mapping[str, float] | None = None,
              *, moving: Collection[str] = ()) -> dict[str, ArmCommand | JointTarget | HoldTarget]:
        grippers = grippers or {}
        held = {name: arm for name, arm in state.arms.items() if name not in moving}
        if getattr(self.backend, "supports_pose_hold", False):
            return {name: HoldTarget(hold_current=True, gripper=grippers.get(name)) for name in held}
        if held and self.backend.description.metadata.get("physical_hardware"):
            raise RequestRejected("The hardware service must support holding the current pose at dispatch")
        return {name: ArmCommand(pose=arm.control_pose, gripper=grippers.get(name, arm.gripper_command))
                for name, arm in held.items()}

    def _held_joints(self, state: EnvironmentState, grippers: dict[str, float] | None = None) -> dict[str, JointTarget]:
        """Every arm at its measured joints; only the named grippers change."""
        grippers = grippers or {}
        return {name: JointTarget(joints=list(arm.joints), gripper=grippers.get(name, arm.gripper_command))
                for name, arm in state.arms.items()}

    @property
    def wholepath(self) -> bool:
        return motion_execution(self.backend.description.metadata) == "wholepath"

    def _path_outcome(self, receipt: StepReceipt) -> tuple[str | None, dict | None]:
        """The stop reason and evidence of a refused or truncated whole path, or (None, None)."""
        native = receipt.diagnostics.get("reason")
        if receipt.state.ended:
            return "native_end", _rejection_evidence(receipt.diagnostics)
        if not receipt.accepted:
            reason = native if native in PATH_FAILURES and not receipt.requires_operator_recovery else _refusal_reason(receipt)
            return reason, _rejection_evidence(receipt.diagnostics)
        if native == "reachable_prefix":
            return "reachable_prefix", _rejection_evidence(receipt.diagnostics)
        return None, None

    def _advance(self, command) -> StepReceipt:
        if isinstance(command, PathCommand):
            receipt = self.backend.step_path(command)
        elif isinstance(command, PoseCommand):
            receipt = self.backend.step_pose(command)
        elif isinstance(command, JointCommand):
            receipt = self.backend.step_joints(command)
        elif isinstance(command, NativeCommand):
            receipt = self.backend.step_native(command)
        else:
            raise TypeError("Unsupported control command")
        if receipt.accepted and self.on_step is not None:
            self.on_step(receipt.state)
        return receipt

    def _motion(self, before: EnvironmentState, receipt: StepReceipt, active: set[str]) -> tuple[dict, list[str]]:
        motions, unsafe = {}, []
        held = receipt.diagnostics.get("held_poses_at_dispatch", {})
        for name in self.arms:
            start = Pose.model_validate(held[name]) if name in held else before.arms[name].control_pose
            old = _pose_values(start)
            new = _pose_values(receipt.state.arms[name].control_pose)
            moved = float(np.linalg.norm(new[:3] - old[:3]))
            rotated = quaternion_distance(new[3:], old[3:])
            motions[name] = {"translation_m": moved, "rotation_rad": rotated}
            translation_limit, rotation_limit = (.2, .8) if name in active else (.05, .25)
            if moved > translation_limit or rotated > rotation_limit:
                unsafe.append(name)
        return motions, unsafe

    def move(self, request: MoveRequest) -> dict:
        if self.wholepath:
            return self._move_wholepath(request)
        targets = {target.arm: target for target in request.targets}
        participants = self._participants([target.arm for target in request.targets])
        start = state = self._state()
        metadata = self.backend.description.metadata
        parameters = request.parameters(motion_parameters(metadata.get("motion_parameters")))
        trackers = {
            name: _pose_tracker(self.arms[name], state.arms[name], targets[name], parameters)
            for name in participants
        }
        executed = 0
        no_execution = True
        reason, evidence = "max_steps", None
        recovery_attempted, projection_queried, goal_recovery = False, False, None
        ik_statistics = Counter()
        while executed < request.max_steps:
            if state.ended:
                reason = "native_end"
                break
            command_arms = self._held(start, moving=participants)
            waypoints = {name: tracker.waypoint() for name, tracker in trackers.items()}
            command_arms.update({
                name: ArmCommand(pose=_pose(waypoint), gripper=trackers[name].gripper)
                for name, waypoint in waypoints.items()
            })
            receipt = self._advance(PoseCommand(arms=command_arms))
            if receipt.accepted or receipt.execution_outcome in {"partial", "unknown"}:
                no_execution = False
            for arm in receipt.diagnostics.get("arms", {}).values():
                ik_statistics.update(arm.get("recovery", {}).get("stats", {}))
            if not receipt.accepted:
                reason, evidence = _refusal_reason(receipt), _rejection_evidence(receipt.diagnostics)
                motion, unsafe = self._motion(state, receipt, set(participants))
                state = receipt.state
                # Rejection advances no command, but pooled physics may change observations.
                # Refresh measurements without counting an attempt as tracking progress.
                for name, tracker in trackers.items():
                    tracker.previous = _pose_values(state.arms[name].control_pose)
                if state.ended:
                    reason = "native_end"
                    break
                if unsafe:
                    reason, evidence = "unsafe_motion", {"arms": motion, "unsafe_arms": unsafe,
                                                        "rejection": evidence}
                    break
                failed_arm = receipt.diagnostics.get("arm")
                if (failed_arm in trackers
                        and receipt.diagnostics.get("reason") in {"ik_failed", "joint_jump_rejected", "ik_candidate_rejected"}
                        and self.backend.description.metadata.get("goal_region_search")):
                    if not recovery_attempted:
                        recovery_attempted = True
                        tracker = trackers[failed_arm]
                        recovered = self.backend.solve_goal_region(GoalRegionRequest(
                            arm=failed_arm, goal=_pose(np.r_[tracker.target_xyz, tracker.target_quaternion]),
                            position_tolerance_m=parameters.position_tolerance_m,
                            orientation_tolerance_rad=parameters.orientation_tolerance_rad,
                            expected_state_version=state.state_version,
                        ))
                        goal_recovery = {"arm": failed_arm, "trigger": evidence,
                                         **recovered.model_dump(mode="json")}
                        if recovered.state_version != state.state_version:
                            raise RequestRejected("Recovered goal is based on a stale state")
                        if recovered.found:
                            tracker.set_execution_goal(recovered.pose)
                            reason, evidence = "max_steps", None
                            continue
                        nearest = (recovered.diagnostics or {}).get("nearest_feasible_pose")
                        if isinstance(nearest, Mapping):
                            goal_recovery["nearest_feasible_pose"] = dict(nearest)
                            if isinstance(evidence, dict):
                                evidence = {**evidence, "nearest_feasible_pose": dict(nearest)}
                    elif not projection_queried:
                        projection_queried = True
                        tracker = trackers[failed_arm]
                        projected = self.backend.solve_goal_region(GoalRegionRequest(
                            arm=failed_arm, goal=_pose(np.r_[tracker.target_xyz, tracker.target_quaternion]),
                            position_tolerance_m=parameters.position_tolerance_m,
                            orientation_tolerance_rad=parameters.orientation_tolerance_rad,
                            expected_state_version=state.state_version,
                        ))
                        if projected.state_version != state.state_version:
                            raise RequestRejected("Projected goal is based on a stale state")
                        nearest = (projected.diagnostics or {}).get("nearest_feasible_pose")
                        if not isinstance(nearest, Mapping) and projected.found and projected.pose is not None:
                            nearest = {
                                "pose": [*projected.pose.position, *quaternion_to_rpy(projected.pose.quaternion).tolist()],
                                "position_delta_m": (projected.diagnostics or {}).get("position_error_m"),
                                "orientation_delta_rad": (projected.diagnostics or {}).get("orientation_error_rad"),
                                "projection_mode": (projected.diagnostics or {}).get("source", "goal_region"),
                                "step1_feasible": True,
                            }
                        if isinstance(nearest, Mapping):
                            if isinstance(goal_recovery, dict):
                                goal_recovery["nearest_feasible_pose"] = dict(nearest)
                            if isinstance(evidence, dict):
                                evidence = {**evidence, "nearest_feasible_pose": dict(nearest)}
                break
            motion, unsafe = self._motion(state, receipt, set(participants))
            state = receipt.state
            executed += 1
            failures = {}
            for name, tracker in trackers.items():
                failure = tracker.update(_pose_values(state.arms[name].control_pose))
                if failure is not None:
                    failures[name] = {"stop_reason": failure[0], **failure[1]}
            if state.ended:
                reason = "native_end"
                break
            if unsafe:
                reason, evidence = "unsafe_motion", {"arms": motion, "unsafe_arms": unsafe}
                break
            if all(tracker.reached for tracker in trackers.values()):
                reason = "pose_reached"
                break
            if failures:
                name = next(iter(failures))
                reason = failures[name]["stop_reason"]
                evidence = {"arm": name, **failures[name], "failures": failures}
                break
        pose_reached = all(tracker.reached for tracker in trackers.values())
        feedback = {
            "targets_reached": pose_reached,
            "goal_recovery": goal_recovery,
            "ik_statistics": dict(ik_statistics) if ik_statistics else None,
            "control_frames": {name: self.arms[name].control_frame for name in participants},
            "motion_parameters": parameters.model_dump(),
            "arms": {name: {**tracker.feedback(), "target_gripper": tracker.gripper,
                            "actual_gripper": state.arms[name].gripper,
                            "gripper_command_submitted": executed > 0,
                            "opening_reached": None, "opening_status": "not_requested"}
                     for name, tracker in trackers.items()},
            "steps_executed": executed, "requested_max_steps": request.max_steps,
            "executed_native_steps": state.native_steps - start.native_steps,
            "pose_reached": pose_reached,
            "stop_reason": reason, "stop_evidence": evidence,
            "no_execution": no_execution,
        }
        return feedback

    def _move_wholepath(self, request: MoveRequest) -> dict:
        """One preflighted path for every arm; the environment monitors it, the program checks arrival once."""
        metadata = self.backend.description.metadata
        targets = {target.arm: target for target in request.targets}
        participants = self._participants(list(targets))
        start = self._state()
        parameters = request.parameters(motion_parameters(metadata.get("motion_parameters")))
        trackers = {
            name: _pose_tracker(self.arms[name], start.arms[name], targets[name], parameters)
            for name in participants
        }
        # Idle arms hold their measured joints; a path is never retried inside this call.
        arms: dict[str, ArmCommand | JointTarget] = dict(self._held_joints(start))
        arms.update({name: ArmCommand(pose=_pose(np.r_[tracker.target_xyz, tracker.target_quaternion]),
                                      gripper=tracker.gripper) for name, tracker in trackers.items()})
        receipt = self._advance(PathCommand(arms=arms, max_segments=request.max_steps, segment_m=parameters.max_step_m))
        state = receipt.state
        for name, tracker in trackers.items():
            tracker.update(_pose_values(state.arms[name].control_pose))
        reason, evidence = self._path_outcome(receipt)
        pose_reached = reason is None and all(tracker.reached for tracker in trackers.values())
        if reason is None:
            reason = "pose_reached" if pose_reached else "target_not_reached"
        steps = state.native_steps - start.native_steps
        return {
            "execution": "wholepath", "targets_reached": pose_reached,
            "hold_reports": receipt.diagnostics.get("hold_reports", {}),
            "control_frames": {name: self.arms[name].control_frame for name in participants},
            "motion_parameters": parameters.model_dump(),
            "arms": {name: {**tracker.feedback(), "target_gripper": tracker.gripper,
                            "actual_gripper": state.arms[name].gripper, "gripper_command_submitted": steps > 0,
                            "opening_reached": None, "opening_status": "not_requested"}
                     for name, tracker in trackers.items()},
            "steps_executed": int(receipt.accepted), "requested_max_steps": request.max_steps,
            "executed_native_steps": steps, "pose_reached": pose_reached,
            "stop_reason": reason, "stop_evidence": evidence, "no_execution": steps == 0,
        }

    def _stationary_wholepath(self, steps: int, grippers: dict[str, float]) -> dict:
        """Every joint keeps its measured angle and only the named grippers change, in one command.

        A step lasts one control period, as in a stepped simulation. Joint holds never enter an
        end-effector workspace check, so an arm resting just outside it is reported in
        hold_reports instead of truncating the gripper command.
        """
        metadata = self.backend.description.metadata
        start = self._state()
        openings = {name: tracker for name, value in grippers.items()
                    if (tracker := opening_tracker(value, name, metadata)) is not None}
        for name, opening in openings.items():
            opening.update(start.arms[name])
        duration = steps / self.backend.description.control_frequency_hz
        receipt = self._advance(PathCommand(
            arms=self._held_joints(start, grippers), max_segments=1,
            segment_m=motion_parameters(metadata.get("motion_parameters")).max_step_m,
            min_duration_s=duration))
        state = receipt.state
        for name, opening in openings.items():
            opening.update(state.arms[name], advanced=receipt.accepted)
        reason, evidence = self._path_outcome(receipt)
        executed = state.native_steps - start.native_steps
        settled = {name: _settled(openings[name]) for name in openings}
        if reason is None:
            if not grippers:
                reason = "requested_step_budget"
            elif openings and len(openings) == len(grippers):
                if all(settled[name]["opening_reached"] is True for name in grippers):
                    reason = "opening_reached"
                elif all(settled[name]["opening_reached"] is True or settled[name]["opening_status"] == "stalled"
                         for name in grippers):
                    reason = "opening_stalled"
                else:
                    reason = "max_steps"
            else:
                reason = "max_steps"
        return {
            "execution": "wholepath_joint_hold",
            "arms": {name: {"target_gripper": value, "actual_gripper": state.arms[name].gripper,
                            **(settled[name] if name in settled else
                               {"opening_reached": None, "opening_status": "unavailable"})}
                     for name, value in grippers.items()},
            "hold_reports": receipt.diagnostics.get("hold_reports", {}),
            "requested_max_steps": steps, "requested_duration_s": duration, "steps_executed": int(receipt.accepted),
            "executed_native_steps": executed, "stop_reason": reason,
            "stop_evidence": evidence, "no_execution": executed == 0,
        }

    def stationary(self, request: StationaryRequest) -> dict:
        self._participants(request.arms)
        steps, grippers = request.max_steps, request.grippers
        run = self._stationary_wholepath if self.wholepath else self._stationary
        feedback = run(steps, grippers)
        for name in request.closing_arms:
            feedback["arms"][name]["closing_command"] = True
        return feedback

    def _stationary(self, steps: int, grippers: dict[str, float]) -> dict:
        start = state = self._state()
        metadata = self.backend.description.metadata
        openings = {name: tracker for name, value in grippers.items()
                    if (tracker := opening_tracker(value, name, metadata)) is not None}
        for name, opening in openings.items():
            opening.update(state.arms[name])
        executed = 0
        no_execution = True
        reason, evidence = ("max_steps" if grippers else "requested_step_budget"), None
        for _ in range(steps):
            if state.ended:
                reason = "native_end"
                break
            receipt = self._advance(PoseCommand(arms=self._held(state, grippers)))
            if receipt.accepted or receipt.execution_outcome in {"partial", "unknown"}:
                no_execution = False
            if not receipt.accepted:
                reason, evidence = _refusal_reason(receipt), _rejection_evidence(receipt.diagnostics)
                motion, unsafe = self._motion(state, receipt, set())
                state = receipt.state
                for name, opening in openings.items():
                    opening.update(state.arms[name], advanced=False)
                if state.ended:
                    reason = "native_end"
                elif unsafe:
                    reason, evidence = "unsafe_motion", {"arms": motion, "unsafe_arms": unsafe,
                                                        "rejection": evidence}
                break
            motion, unsafe = self._motion(state, receipt, set())
            state = receipt.state
            executed += 1
            for name, opening in openings.items():
                opening.update(state.arms[name])
            if state.ended:
                reason = "native_end"
                break
            if unsafe:
                reason, evidence = "unsafe_motion", {"arms": motion, "unsafe_arms": unsafe}
                break
            if grippers and len(openings) == len(grippers):
                if all(openings[name].reached is True for name in grippers):
                    reason = "opening_reached"
                    break
                if all(openings[name].reached is True or openings[name].stalled is True for name in grippers):
                    reason = "opening_stalled"
                    break
        feedback = {
            "arms": {name: {"target_gripper": value,
                            **(openings[name].feedback() if name in openings else
                               {"opening_reached": None, "opening_status": "unavailable"})}
                     for name, value in grippers.items()},
            "requested_max_steps": steps, "steps_executed": executed,
            "executed_native_steps": state.native_steps - start.native_steps,
            "stop_reason": reason, "stop_evidence": evidence,
            "no_execution": no_execution,
        }
        return feedback

class ClientPrimitiveBackend:
    """Adapt ``EnvironmentClient`` to the motion program's step interface.

    The adapter keeps the latest state returned by each HTTP receipt, so the
    next command carries the exact ``state_version`` it was planned against.
    This avoids a read-before-every-step request while preserving the service's
    stale-observation guard.  The service remains responsible for one physical
    step; this object only translates its reply for tool-side orchestration.
    """

    def __init__(self, client, state: EnvironmentState | None = None, *, on_reply=None) -> None:
        self.client = client
        if client.info is None:
            raise RuntimeError("EnvironmentClient.connect() must precede motion tools")
        self.description = client.info.environment
        self.supports_pose_hold = HOLD_CURRENT_POSE in client.info.capabilities
        self._state = state.model_copy(deep=True) if state is not None else None
        self.last_reply = None
        self.on_reply = on_reply

    def read_state(self) -> EnvironmentState:
        if self._state is None:
            manifest = self.client.record(-1)
            self._state = EnvironmentState.model_validate(manifest["state"])
        return self._state.model_copy(deep=True)

    def _step(self, command) -> StepReceipt:
        before = self.read_state()
        reply = self.client.step(StepRequest(
            command=command, expected_state_version=before.state_version,
        ))
        self.last_reply = reply
        self._state = reply.state_after.model_copy(deep=True)
        if self.on_reply is not None:
            self.on_reply(reply)
        feedback = dict(reply.feedback)
        return StepReceipt(
            accepted=bool(feedback.get("accepted", True)),
            state=self._state,
            diagnostics=dict(feedback.get("diagnostics", feedback)),
            execution_outcome=feedback.get("execution_outcome"),
            stop_confirmed=feedback.get("stop_confirmed"),
            requires_operator_recovery=bool(feedback.get("requires_operator_recovery")),
        )

    def step_pose(self, command: PoseCommand) -> StepReceipt:
        return self._step(command)

    def step_joints(self, command: JointCommand) -> StepReceipt:
        return self._step(command)

    def step_native(self, command: NativeCommand) -> StepReceipt:
        return self._step(command)

    def step_path(self, command: PathCommand) -> StepReceipt:
        return self._step(command)

    def solve_goal_region(self, request: GoalRegionRequest):
        return self.client.solve_goal_region(request)

    def preview_joints(self, commands) -> dict:
        return self.client.preview(commands)
