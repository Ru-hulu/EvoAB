"""Control and observation contracts of the Galaxea SDK pose bridge."""

import math
from collections.abc import Collection

from evoab.envs.protocol.contracts import (
    ActionCommand, ArmCommand, ArmControlCapabilities, ArmDescription, CameraDescription,
    EnvironmentDescription, EnvironmentState, HoldTarget, Pose, PoseCommand, PosePathFailure, RequestRejected,
    StepReceipt,
)
from evoab.envs.protocol.snapshots import image_recording_stride

ARMS = ("left", "right")
RGB_CAMERAS = ("scene", "left_wrist", "right_wrist")
CONTROL_PERIOD_S = 0.1
MAX_STEP_M = 0.025
MAX_STEP_RAD = 0.15


def arm_joints(side: str) -> list[str]:
    return [f"{side}_arm_joint{i}" for i in range(1, 7)]


def rejected_ik_step(failure: PosePathFailure, state: EnvironmentState) -> StepReceipt:
    arm_evidence = failure.model_dump(exclude={"arm", "waypoint_index", "reason"}, exclude_none=True)
    return StepReceipt(accepted=False, state=state, execution_outcome="none", diagnostics={
        "arm": failure.arm, "reason": failure.reason,
        "arms": {failure.arm: {"ik_status": failure.reason, **arm_evidence}},
    })


def within_pose_step(measured: Pose, target: Pose, max_step_m: float, max_step_rad: float) -> bool:
    dot = abs(sum(x * y for x, y in zip(measured.quaternion, target.quaternion)))
    return (math.dist(measured.position, target.position) <= max_step_m
            and 2 * math.acos(min(1.0, dot)) <= max_step_rad)


def same_pose(first: Pose, second: Pose) -> bool:
    """Allow only numeric roundoff and the equivalent quaternion sign when recognizing a hold."""
    return within_pose_step(first, second, max_step_m=1e-10, max_step_rad=1e-7)


def validate_path_start(start: EnvironmentState, measured: EnvironmentState) -> None:
    if start.arms.keys() != measured.arms.keys() or any(len(arm.joints) != 6 for arm in start.arms.values()):
        raise RequestRejected("The pose path start must include measured poses and joints for both arms")
    for side, arm in measured.arms.items():
        before = start.arms[side]
        if (not within_pose_step(before.control_pose, arm.control_pose, 0.001, 0.01)
                or any(abs(x - y) > 0.01 for x, y in zip(before.joints, arm.joints))):
            raise RequestRejected(f"The {side} arm moved since the pose path start was measured")


def select_cameras(description: EnvironmentDescription, requested: list[str] | None) -> list[str]:
    available = [camera.name for camera in description.cameras]
    if requested is None:
        return available
    if not requested or len(set(requested)) != len(requested) or not set(requested) <= set(available):
        raise RequestRejected(f"Select distinct cameras from {', '.join(available)}")
    return requested


def robot_description(*, frame: str, period_s: float, max_steps: int, max_step_m: float,
                      max_step_rad: float, physical_hardware: bool, cameras: Collection[str]) -> EnvironmentDescription:
    # The planner uses the same bounds as the hardware adapter for individual waypoints.
    radius = max(0.1, max_step_m / max_step_rad)
    return EnvironmentDescription(
        arms=[
            ArmDescription(
                name=side,
                control_frame=frame,
                grasp_site_description="Galaxea SDK end-effector pose origin.",
                rotation_radius_m=radius,
                joint_names=arm_joints(side),
                control=ArmControlCapabilities(commands=["pose"]),
            )
            for side in ARMS
        ],
        cameras=[CameraDescription(name=name, role="scene" if name == "scene" else "wrist",
                                   has_depth=False, has_calibration=False)
                 for name in RGB_CAMERAS if name in cameras],
        control_frequency_hz=1 / period_s,
        max_episode_steps=max_steps,
        metadata={
            "physical_hardware": physical_hardware,
            "image_recording_stride": image_recording_stride(1 / period_s),
            "normalized_opening_tolerance": 0.05,
            "finish_statuses": ["success", "failure", "give_up"],
            "motion_parameters": {
                "max_step_m": min(max_step_m * 0.8, 0.025),
                "position_tolerance_m": 0.02,
                "orientation_tolerance_rad": 0.10,
            },
        },
    )


def validate_pose_commands(commands: list[ActionCommand], mode: str) -> list[PoseCommand]:
    if mode != "pose":
        raise RequestRejected("The Galaxea SDK bridge accepts native pose control")
    validated = []
    for command in commands:
        if (not isinstance(command, PoseCommand) or command.solver != "native"
                or set(command.arms) != set(ARMS)):
            raise RequestRejected("Supply exactly one native pose target per arm")
        for target in command.arms.values():
            if not isinstance(target, (ArmCommand, HoldTarget)):
                raise RequestRejected("Joint targets are unavailable in SDK pose control mode")
        validated.append(command)
    return validated
