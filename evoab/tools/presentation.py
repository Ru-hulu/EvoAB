"""Compact physical measurements and motion feedback for model-facing tool results."""
from __future__ import annotations

from typing import Any


def _quat_to_rpy_list(value: Any) -> list[float]:
    from evoab.tools.gripper.pose import quaternion_to_rpy

    return quaternion_to_rpy(value).tolist()


def round_physical(value):
    """Copy physical values with at most five decimal places and positive zero."""
    if isinstance(value, float):
        return round(value, 5) or 0.0
    if isinstance(value, dict):
        return {key: round_physical(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(round_physical(item) for item in value)
    return value


def state_for_model(state):
    """Format measured robot state for the model without evaluation or static-base clutter."""
    from evoab.agent.context.prompt import without_evaluation_facts
    result = without_evaluation_facts(state)
    for group in ("base", "torso"):
        if group in result:
            result[group] = round_physical(result[group])
    for arm in result["arms"].values():
        control_pose = arm.get("control_pose")
        if isinstance(control_pose, dict) and "position" in control_pose and "quaternion" in control_pose:
            arm["control_pose"] = {
                "position_m": round_physical(list(control_pose["position"])),
                "rpy_rad": round_physical(_quat_to_rpy_list(control_pose["quaternion"])),
            }
        elif control_pose is not None:
            arm["control_pose"] = round_physical(control_pose)
        for key in ("joints", "gripper", "gripper_command"):
            if key in arm:
                arm[key] = round_physical(arm[key])
        metadata = arm.get("metadata")
        if isinstance(metadata, dict):
            metadata.pop("T_world_from_root", None)
            for key in ("gripper_opening_m", "gripper_target_opening_m", "gripper_applied_command",
                        "gripper_applied_target_opening_m"):
                if key in metadata:
                    metadata[key] = round_physical(metadata[key])
    for key in ("policy_state", "eef_pos", "eef_quat_xyzw", "gripper_qpos", "actor_observation_state"):
        if key in result.get("metadata", {}):
            result["metadata"][key] = round_physical(result["metadata"][key])
    for camera in result.get("metadata", {}).get("camera_provenance", {}).values():
        alignments = list(camera.get("actor_joint_alignment", {}).values())
        if "joint_alignment" in camera:
            alignments.append(camera["joint_alignment"])
        for aligned in alignments:
            aligned["joint_position_rad"] = round_physical(aligned["joint_position_rad"])
    return result


_ARM_FEEDBACK_KEYS = (
    "pose_reached",
    "actual_pose",
    "position_error_m",
    "orientation_error_rad",
    "execution_target_pose",
    "opening_reached",
    "opening_status",
    "actual_opening_m",
    "target_opening_m",
    "opening_error_m",
)


def _pose_to_rpy6(value: Any) -> Any:
    if isinstance(value, dict) and "position" in value and "quaternion" in value:
        return [*value["position"], *_quat_to_rpy_list(value["quaternion"])]
    return value


def _compact_nearest_pose(value: Any) -> Any:
    if not isinstance(value, dict):
        return value
    return {k: v for k, v in value.items() if k != "quaternion_wxyz"}


def _compact_goal_recovery(recovery: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key in ("arm", "found", "pose", "nearest_feasible_pose"):
        if recovery.get(key) is not None:
            val = recovery[key]
            if key == "pose":
                val = _pose_to_rpy6(val)
            elif key == "nearest_feasible_pose":
                val = _compact_nearest_pose(val)
            out[key] = val
    diagnostics = recovery.get("diagnostics")
    trigger = recovery.get("trigger")
    reason = (
        (diagnostics.get("reason") if isinstance(diagnostics, dict) else None)
        or (trigger.get("reason") if isinstance(trigger, dict) else None)
    )
    if reason:
        out["reason"] = reason
    if "nearest_feasible_pose" not in out and isinstance(diagnostics, dict) and diagnostics.get("nearest_feasible_pose") is not None:
        out["nearest_feasible_pose"] = _compact_nearest_pose(diagnostics["nearest_feasible_pose"])
    return out


def _compact_stop_evidence(evidence: Any, *, has_recovery_pose: bool = False) -> Any:
    if not isinstance(evidence, dict):
        return evidence
    out: dict[str, Any] = {}
    for key in ("reason", "arm", "group", "waypoint_index", "message"):
        if evidence.get(key) is not None:
            out[key] = evidence[key]
    if not has_recovery_pose and evidence.get("nearest_feasible_pose") is not None:
        out["nearest_feasible_pose"] = _compact_nearest_pose(evidence["nearest_feasible_pose"])
    return out or None


def feedback_for_model(feedback: dict[str, Any]) -> dict[str, Any]:
    """Return decision-critical motion/gripper feedback without internal IK solver counters."""
    result: dict[str, Any] = {}
    for key in (
        "targets_reached", "pose_reached", "stop_reason",
        "steps_executed", "executed_native_steps", "no_execution",
        "opening_requests", "execution", "hold_reports",
    ):
        if key in feedback and feedback[key] is not None:
            result[key] = feedback[key]

    arms = feedback.get("arms")
    if isinstance(arms, dict) and arms:
        compact_arms = {}
        for name, arm_data in arms.items():
            if not isinstance(arm_data, dict):
                compact_arms[name] = arm_data
                continue
            compact_arm = {k: arm_data[k] for k in _ARM_FEEDBACK_KEYS if k in arm_data and arm_data[k] is not None}
            if compact_arm:
                compact_arms[name] = compact_arm
        if compact_arms:
            result["arms"] = compact_arms

    recovery = feedback.get("goal_recovery")
    has_recovery_pose = False
    if isinstance(recovery, dict) and recovery:
        compact_rec = _compact_goal_recovery(recovery)
        if compact_rec:
            result["goal_recovery"] = compact_rec
            has_recovery_pose = "nearest_feasible_pose" in compact_rec

    if feedback.get("stop_evidence") is not None:
        compact_ev = _compact_stop_evidence(feedback["stop_evidence"], has_recovery_pose=has_recovery_pose)
        if compact_ev is not None:
            result["stop_evidence"] = compact_ev

    return round_physical(result)
