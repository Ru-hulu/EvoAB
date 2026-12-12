"""System 0 Dora MotionDriver for physical OpenArm 2.0 arms."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import time
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from evoab.embody.runtime.contracts import (
    ArmSample,
    ArmTopology,
    ControllerHealth,
    DispatchRefused,
    DriverPathCommand,
    DriverReceipt,
    DriverStepCommand,
    RobotSample,
    RobotTopology,
    Workspace,
)
from evoab.envs.protocol.contracts import ArmControlCapabilities, FiniteFloat

VALID_SIDES = ("left", "right")
ACTIVE_MODES = frozenset({"holding", "home_ready", "following"})


def arm_joints(side: str) -> list[str]:
    return [f"openarm_{side}_joint{i}" for i in range(1, 8)]


class OpenArmDoraConfig(BaseModel):
    """Configuration for the isolated OpenArm Dora holding/following control loop."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    stage_dir: Path
    sides: tuple[Literal["left", "right"], ...] = ("left", "right")
    control_frame: str = Field(default="arm_origin", min_length=1)
    motion_execution: Literal["stepwise", "wholepath"] = "stepwise"
    control_period_s: FiniteFloat = Field(default=0.2, ge=0.05, le=2.0)
    path_waypoint_period_s: FiniteFloat = Field(default=0.04, ge=0.01, le=1.0)
    feedback_max_age_s: FiniteFloat = Field(default=0.5, gt=0.05, le=5.0)
    settle_timeout_s: FiniteFloat = Field(default=1.5, ge=0.1, le=10.0)
    poll_interval_s: FiniteFloat = Field(default=0.02, ge=0.005, le=0.2)
    settle_joint_tolerance_rad: FiniteFloat = Field(default=0.015, gt=0.001, le=0.2)
    settle_gripper_tolerance_rad: FiniteFloat = Field(default=0.05, gt=0.001, le=0.5)
    stop_velocity_rad_s: FiniteFloat = Field(default=0.05, gt=0.001, le=1.0)
    require_bus_healthy: bool = True
    max_step_m: FiniteFloat = Field(default=0.025, gt=0.001, le=0.1)
    max_step_rad: FiniteFloat = Field(default=0.15, gt=0.01, le=0.6)
    max_joint_step_rad: FiniteFloat = Field(default=0.08, gt=0.001, le=0.5)
    max_gripper_step_rad: FiniteFloat = Field(default=0.25, gt=0.01, le=1.0)
    position_tolerance_m: FiniteFloat = Field(default=0.01, ge=0.001, le=0.1)
    orientation_tolerance_rad: FiniteFloat = Field(default=0.1, ge=0.02, le=0.5)
    gripper_closed_rad: FiniteFloat = 0.0
    gripper_open_rad: FiniteFloat = -math.pi / 4
    max_episode_steps: int = Field(default=200, gt=0, le=5000)
    workspace: dict[Literal["left", "right"], Workspace] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate(self):
        if not self.sides or len(set(self.sides)) != len(self.sides):
            raise ValueError("sides must be a non-empty tuple of distinct sides ('left', 'right')")
        if self.settle_timeout_s < self.control_period_s:
            raise ValueError("settle_timeout_s must be at least control_period_s")
        if math.isclose(self.gripper_closed_rad, self.gripper_open_rad, abs_tol=1e-6):
            raise ValueError("gripper_closed_rad and gripper_open_rad must be distinct")
        if not set(self.workspace) <= set(self.sides):
            raise ValueError("workspace keys must be a subset of configured sides")
        return self


class OpenArmDoraDriver:
    """MotionDriver communicating with OpenArm's isolated Dora holding/following graph."""

    def __init__(self, config: OpenArmDoraConfig) -> None:
        self.config = config
        self.stage_dir = config.stage_dir
        self._seq = int(time.time() * 1000)
        self._epoch: str | None = None
        self._previous_targets: dict[str, list[float]] = {}

    def describe(self) -> RobotTopology:
        radius = max(0.1, self.config.max_step_m / self.config.max_step_rad)
        return RobotTopology(
            arms=[
                ArmTopology(
                    name=side,
                    control_frame=self.config.control_frame,
                    grasp_site_description=f"openarm_{side}_ee_base_link (wrist)",
                    rotation_radius_m=radius,
                    joint_names=arm_joints(side),
                    control=ArmControlCapabilities(commands=["pose", "joints"]),
                    pose_native=False,
                )
                for side in self.config.sides
            ],
            cameras=[],
            control_frequency_hz=1.0 / self.config.control_period_s,
            max_episode_steps=self.config.max_episode_steps,
            physical_hardware=True,
            motion_execution=self.config.motion_execution,
            max_step_m=self.config.max_step_m,
            max_step_rad=self.config.max_step_rad,
            max_joint_step_rad=self.config.max_joint_step_rad,
            motion_parameters={
                "max_step_m": self.config.max_step_m,
                "position_tolerance_m": self.config.position_tolerance_m,
                "orientation_tolerance_rad": self.config.orientation_tolerance_rad,
            },
            observation_interval_steps=1,
            metadata={
                "robot": "openarm",
                "backend": "hardware",
                "observation_source": "dora_openarm_can",
                "normalized_opening_tolerance": 0.05,
                "finish_statuses": ["success", "failure", "give_up"],
                "robot_prompt": (
                    f"You control a PHYSICAL OpenArm 2.0 robot in {self.config.control_frame}. "
                    + (
                        "Plan collision-free whole-path arm motions and inspect feedback.stop_reason and actual_pose after each move."
                        if self.config.motion_execution == "wholepath"
                        else (
                            f"Command small bounded steps (<= {self.config.max_step_m:g} m, <= {self.config.max_step_rad:g} rad) "
                            "and inspect feedback.stop_reason and actual_pose after each move."
                        )
                    )
                ),
            },
        )

    def opening_from_rad(self, rad: float) -> float:
        span = self.config.gripper_open_rad - self.config.gripper_closed_rad
        return min(1.0, max(0.0, (rad - self.config.gripper_closed_rad) / span))

    def rad_from_opening(self, opening: float) -> float:
        clamped = min(1.0, max(0.0, opening))
        return self.config.gripper_closed_rad + clamped * (
            self.config.gripper_open_rad - self.config.gripper_closed_rad
        )

    def _status_path(self, side: str) -> Path:
        return self.stage_dir / "status" / f"arm-{side}-status.json"

    def _read_report(self, side: str) -> dict[str, Any]:
        path = self._status_path(side)
        if not path.is_file():
            raise RuntimeError(f"Missing OpenArm {side} status file: {path}")
        return json.loads(path.read_text(encoding="utf-8"))

    def _read_receipt_for(self, seq: int) -> dict[str, Any] | None:
        path = self.stage_dir / "agent_move_receipt.json"
        if not path.is_file():
            return None
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if isinstance(doc, dict) and doc.get("seq") == seq:
            return doc
        return None

    def _write_move_doc(self, payload: dict[str, Any]) -> None:
        tmp = self.stage_dir / f".agent_move.{os.getpid()}.{time.time_ns()}.tmp"
        tmp.write_text(json.dumps(payload, allow_nan=False), encoding="utf-8")
        os.replace(tmp, self.stage_dir / "agent_move.json")

    def _parse_reports(self, reports: dict[str, dict[str, Any]]) -> RobotSample:
        now = time.time()
        arms: dict[str, ArmSample] = {}
        epochs: set[str] = set()
        timestamps: list[float] = []
        faults: list[str] = []
        details: dict[str, Any] = {}

        for side in self.config.sides:
            report = reports[side]
            updated_at = report.get("updated_at")
            if type(updated_at) not in (int, float) or not math.isfinite(updated_at) or updated_at <= 0:
                raise RuntimeError(f"OpenArm {side} status is missing a valid updated_at timestamp")
            age = now - float(updated_at)
            if age > self.config.feedback_max_age_s:
                raise RuntimeError(
                    f"OpenArm {side} status feedback is stale ({age:.3f}s > {self.config.feedback_max_age_s:.3f}s)"
                )
            timestamps.append(float(updated_at))

            epoch = report.get("control_epoch")
            if not isinstance(epoch, str) or not epoch:
                raise RuntimeError(f"OpenArm {side} status is missing control_epoch")
            epochs.add(epoch)

            positions = report.get("positions")
            if (
                not isinstance(positions, list)
                or len(positions) != 8
                or any(type(v) not in (int, float) or not math.isfinite(v) for v in positions)
            ):
                raise RuntimeError(f"OpenArm {side} status is missing eight finite motor positions")
            joints = [float(v) for v in positions[:7]]
            finger_rad = float(positions[7])
            velocities = report.get("velocities")
            vel_list = (
                [float(v) for v in velocities[:8]]
                if isinstance(velocities, list)
                and len(velocities) >= 8
                and all(type(v) in (int, float) and math.isfinite(v) for v in velocities[:8])
                else []
            )

            bus = report.get("bus") if isinstance(report.get("bus"), dict) else {}
            mode = report.get("mode")
            powered = bool(report.get("powered"))
            arm_fault = str(report.get("fault") or "")
            feedback_fresh = bool(report.get("feedback_fresh", True))
            link_running = bool(bus.get("link_running", False))
            bus_healthy = bool(bus.get("healthy", False))

            if not powered:
                faults.append(f"{side}: unpowered")
            if mode not in ACTIVE_MODES:
                faults.append(f"{side}: mode={mode!r}")
            if arm_fault:
                faults.append(f"{side}: fault={arm_fault}")
            if not feedback_fresh:
                faults.append(f"{side}: feedback_fresh=false")
            if not link_running:
                faults.append(f"{side}: CAN link not running")
            if self.config.require_bus_healthy and not bus_healthy:
                faults.append(
                    f"{side}: bus unhealthy (bus_off={bus.get('bus_off', 0)}, error_passive={bus.get('error_passive', 0)})"
                )

            details[side] = {
                "mode": mode,
                "powered": powered,
                "bus_healthy": bus_healthy,
                "link_running": link_running,
                "control_epoch": epoch,
            }
            arms[side] = ArmSample(
                joints=joints,
                pose=None,
                gripper=self.opening_from_rad(finger_rad),
                gripper_measured=True,
                metadata={
                    "finger_rad": finger_rad,
                    "mode": mode,
                    **({"velocities": vel_list} if vel_list else {}),
                },
            )

        if len(epochs) != 1:
            raise RuntimeError("OpenArm controllers report mismatched control_epoch values")
        self._epoch = next(iter(epochs))
        health = ControllerHealth(ready=not faults, fault="; ".join(faults) if faults else None, details=details)
        return RobotSample(
            arms=arms,
            measured_at=min(timestamps),
            health=health,
            metadata={"control_epoch": self._epoch},
        )

    def read_state(self, *, fresh: bool = False) -> RobotSample:
        target_after = time.time() if fresh else 0.0
        deadline = time.monotonic() + self.config.feedback_max_age_s
        while True:
            reports = {side: self._read_report(side) for side in self.config.sides}
            sample = self._parse_reports(reports)
            if not fresh or sample.measured_at >= target_after - self.config.poll_interval_s:
                return sample
            if time.monotonic() >= deadline:
                return sample
            time.sleep(self.config.poll_interval_s)

    def _is_settled(self, sample: RobotSample, targets: dict[str, list[float]]) -> tuple[bool, bool]:
        """Return (targets_settled, stop_confirmed) from measured positions and velocities."""
        settled = True
        stopped = True
        for side, desired in targets.items():
            arm = sample.arms[side]
            measured_joints = arm.joints
            measured_finger = float(arm.metadata["finger_rad"])
            if any(abs(m - d) > self.config.settle_joint_tolerance_rad for m, d in zip(measured_joints, desired[:7])):
                settled = False
            if abs(measured_finger - desired[7]) > self.config.settle_gripper_tolerance_rad:
                settled = False
            velocities = arm.metadata.get("velocities") or []
            if velocities and any(abs(v) > self.config.stop_velocity_rad_s for v in velocities[:7]):
                stopped = False
        return settled, (stopped or all(sample.arms[s].metadata.get("mode") == "holding" for s in targets))

    def execute_step(self, command: DriverStepCommand) -> DriverReceipt:
        before = self.read_state(fresh=True)
        if not before.health.ready:
            raise DispatchRefused(f"OpenArm controller is not healthy for motion: {before.health.fault}")
        assert self._epoch is not None

        limits = [self.config.max_joint_step_rad] * 7 + [self.config.max_gripper_step_rad]
        targets: dict[str, list[float]] = {}
        for side in self.config.sides:
            target = command.arms[side]
            if target.joints is None or len(target.joints) != 7:
                raise DispatchRefused(f"OpenArm {side} requires seven joint targets")
            desired = [float(v) for v in target.joints] + [self.rad_from_opening(target.gripper)]
            measured = [*before.arms[side].joints, float(before.arms[side].metadata["finger_rad"])]
            if any(abs(v - m) > lim for v, m, lim in zip(desired, measured, limits)):
                raise DispatchRefused(f"OpenArm {side} target exceeds per-step motor limit")
            if side in self._previous_targets and any(
                abs(v - p) > lim for v, p, lim in zip(desired, self._previous_targets[side], limits)
            ):
                raise DispatchRefused(f"OpenArm {side} target jumps between consecutive commands")
            targets[side] = desired

        self._seq += 1
        seq = self._seq
        issued_at = time.time()
        self._write_move_doc({
            "epoch": self._epoch,
            "seq": seq,
            "issued_at": issued_at,
            "targets": targets,
        })
        self._previous_targets.update(targets)

        start = time.monotonic()
        min_wait_deadline = start + self.config.control_period_s
        settle_deadline = start + self.config.settle_timeout_s
        latest = before
        settled = False
        stop_confirmed = False

        while True:
            receipt_doc = self._read_receipt_for(seq)
            if receipt_doc is not None and receipt_doc.get("accepted") is False:
                dispatched = bool(receipt_doc.get("dispatched", False))
                reason = str(receipt_doc.get("error") or "Dora operator rejected agent_move request")
                if not dispatched:
                    return DriverReceipt(dispatched=False, accepted=False, error=reason)
                return DriverReceipt(
                    dispatched=True,
                    accepted=False,
                    sample=latest,
                    stop_confirmed=bool(receipt_doc.get("stop_confirmed", False)),
                    execution_outcome="partial",
                    requires_operator_recovery=bool(receipt_doc.get("requires_operator_recovery", False)),
                    error=reason,
                    diagnostics={"seq": seq, "operator_receipt": receipt_doc},
                )

            latest = self.read_state(fresh=False)
            if not latest.health.ready:
                self.hold_or_stop()
                return DriverReceipt(
                    dispatched=True,
                    accepted=False,
                    sample=latest,
                    stop_confirmed=False,
                    execution_outcome="partial",
                    requires_operator_recovery=True,
                    error=f"OpenArm controller faulted during step: {latest.health.fault}",
                    diagnostics={"seq": seq},
                )

            fresh_after_dispatch = latest.measured_at > before.measured_at or latest.measured_at >= issued_at
            settled, stop_confirmed = self._is_settled(latest, targets)
            now_mono = time.monotonic()
            if fresh_after_dispatch and settled and now_mono >= min_wait_deadline:
                break
            if now_mono >= settle_deadline:
                break
            time.sleep(self.config.poll_interval_s)

        elapsed_s = time.monotonic() - start
        return DriverReceipt(
            dispatched=True,
            accepted=True,
            sample=latest,
            stop_confirmed=stop_confirmed,
            diagnostics={"seq": seq, "settled": settled, "elapsed_s": round(elapsed_s, 4)},
        )

    def execute_path(self, command: DriverPathCommand) -> DriverReceipt:
        """Stream a preflighted joint-space trajectory sequentially to the Dora follower."""
        before = self.read_state(fresh=True)
        if not before.health.ready:
            raise DispatchRefused(f"OpenArm controller is not healthy for motion: {before.health.fault}")
        assert self._epoch is not None

        joint_limit = self.config.max_joint_step_rad * (1.0 + 1e-6)
        gripper_step = self.config.max_gripper_step_rad * (1.0 - 1e-6)
        prev_targets: dict[str, list[float]] = {
            side: [*before.arms[side].joints, float(before.arms[side].metadata["finger_rad"])]
            for side in self.config.sides
        }
        resolved_waypoints: list[dict[str, list[float]]] = []
        for wp_index, waypoint in enumerate(command.waypoints):
            wp_joints: dict[str, list[float]] = {}
            wp_fingers: dict[str, float] = {}
            max_finger_steps = 1
            for side in self.config.sides:
                target = waypoint.arms[side]
                if target.joints is None or len(target.joints) != 7:
                    raise DispatchRefused(f"OpenArm {side} path waypoint {wp_index} requires seven joint targets")
                joints = [float(v) for v in target.joints]
                if any(abs(v - m) > joint_limit for v, m in zip(joints, prev_targets[side][:7])):
                    raise DispatchRefused(
                        f"OpenArm {side} path waypoint {wp_index} exceeds per-step motor limit"
                    )
                if wp_index == 0 and side in self._previous_targets and any(
                    abs(v - p) > joint_limit for v, p in zip(joints, self._previous_targets[side][:7])
                ):
                    raise DispatchRefused(f"OpenArm {side} path start jumps from previous command")
                finger = self.rad_from_opening(target.gripper)
                finger_delta = abs(finger - prev_targets[side][7])
                if finger_delta > gripper_step:
                    max_finger_steps = max(max_finger_steps, math.ceil(finger_delta / gripper_step))
                wp_joints[side] = joints
                wp_fingers[side] = finger

            # Move arm joints first (keeping previous finger position) if arm moves and gripper also ramps,
            # then smoothly step the gripper within max_gripper_step_rad.
            arm_moved = any(
                any(abs(a - b) > 1e-9 for a, b in zip(wp_joints[side], prev_targets[side][:7]))
                for side in self.config.sides
            )
            if max_finger_steps == 1:
                step_targets = {side: [*wp_joints[side], wp_fingers[side]] for side in self.config.sides}
                resolved_waypoints.append(step_targets)
                prev_targets = step_targets
            else:
                if arm_moved:
                    arm_only = {side: [*wp_joints[side], prev_targets[side][7]] for side in self.config.sides}
                    resolved_waypoints.append(arm_only)
                    prev_targets = arm_only
                start_fingers = {side: prev_targets[side][7] for side in self.config.sides}
                for step_idx in range(1, max_finger_steps + 1):
                    alpha = step_idx / max_finger_steps
                    finger_step_targets = {
                        side: [
                            *wp_joints[side],
                            start_fingers[side] + (wp_fingers[side] - start_fingers[side]) * alpha,
                        ]
                        for side in self.config.sides
                    }
                    resolved_waypoints.append(finger_step_targets)
                    prev_targets = finger_step_targets

        path_start = time.monotonic()
        total_waypoints = len(resolved_waypoints)
        step_dt = float(command.dt_s) if command.dt_s is not None else float(self.config.path_waypoint_period_s)
        latest = before
        settled = False
        stop_confirmed = False
        seq = self._seq

        for wp_index, targets in enumerate(resolved_waypoints):
            is_final = wp_index == total_waypoints - 1
            wp_before_measured_at = latest.measured_at
            self._seq += 1
            seq = self._seq
            issued_at = time.time()
            wp_start = time.monotonic()
            self._write_move_doc({
                "epoch": self._epoch,
                "seq": seq,
                "issued_at": issued_at,
                "targets": targets,
            })
            self._previous_targets.update(targets)

            pace_deadline = wp_start + step_dt
            min_final_deadline = max(
                wp_start + self.config.control_period_s,
                path_start + (float(command.min_duration_s) if command.min_duration_s is not None else 0.0),
            )
            settle_deadline = max(min_final_deadline, wp_start + self.config.settle_timeout_s)

            while True:
                receipt_doc = self._read_receipt_for(seq)
                if receipt_doc is not None and receipt_doc.get("accepted") is False:
                    dispatched = bool(receipt_doc.get("dispatched", False)) or wp_index > 0
                    reason = str(receipt_doc.get("error") or "Dora operator rejected agent_move request")
                    if not dispatched:
                        return DriverReceipt(dispatched=False, accepted=False, error=reason)
                    self.hold_or_stop()
                    return DriverReceipt(
                        dispatched=True,
                        accepted=False,
                        sample=latest,
                        stop_confirmed=bool(receipt_doc.get("stop_confirmed", False)),
                        execution_outcome="partial",
                        requires_operator_recovery=bool(receipt_doc.get("requires_operator_recovery", False)),
                        error=reason,
                        diagnostics={
                            "seq": seq,
                            "completed_waypoints": wp_index,
                            "total_waypoints": total_waypoints,
                            "operator_receipt": receipt_doc,
                        },
                    )

                latest = self.read_state(fresh=False)
                if not latest.health.ready:
                    self.hold_or_stop()
                    return DriverReceipt(
                        dispatched=True,
                        accepted=False,
                        sample=latest,
                        stop_confirmed=False,
                        execution_outcome="partial",
                        requires_operator_recovery=True,
                        error=f"OpenArm controller faulted during path waypoint {wp_index}: {latest.health.fault}",
                        diagnostics={
                            "seq": seq,
                            "completed_waypoints": wp_index,
                            "total_waypoints": total_waypoints,
                        },
                    )

                now_mono = time.monotonic()
                if not is_final:
                    if now_mono >= pace_deadline:
                        break
                else:
                    fresh_after_dispatch = latest.measured_at > wp_before_measured_at or latest.measured_at >= issued_at
                    settled, stop_confirmed = self._is_settled(latest, targets)
                    if fresh_after_dispatch and settled and stop_confirmed and now_mono >= min_final_deadline:
                        break
                    if now_mono >= settle_deadline:
                        break
                time.sleep(self.config.poll_interval_s)

        elapsed_s = time.monotonic() - path_start
        return DriverReceipt(
            dispatched=True,
            accepted=True,
            sample=latest,
            stop_confirmed=stop_confirmed,
            diagnostics={
                "seq": seq,
                "waypoints_executed": total_waypoints,
                "settled": settled,
                "elapsed_s": round(elapsed_s, 4),
            },
        )

    def hold_or_stop(self) -> bool:
        if self._epoch is None:
            return True
        self._seq += 1
        self._write_move_doc({
            "epoch": self._epoch,
            "seq": self._seq,
            "issued_at": time.time(),
            "mode": "hold",
        })
        return True

    def close(self) -> None:
        self.hold_or_stop()
