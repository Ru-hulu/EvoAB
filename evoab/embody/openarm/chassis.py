"""FW-mini mobile base integration for OpenArm 2.0 on the uniform embodiment runtime."""

from __future__ import annotations

import math
import time
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from evoab.embody.openarm.fw_mini_can import BaseOdometry, FWMiniCanBus
from evoab.embody.runtime.adapter import RobotEpisodeAdapter
from evoab.envs.protocol.contracts import (
    BaseCommand,
    BodyPathCheckRequest,
    BodyPathFailure,
    EnvironmentState,
    FiniteFloat,
    JointCommand,
    PoseCommand,
    RequestRejected,
    StepReceipt,
)


def _wrap_angle(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


class OpenArmChassisConfig(BaseModel):
    """TOML configuration for the YHS FW-mini omnidirectional base on SocketCAN."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    can_interface: str = Field(default="can0", min_length=1)
    control_period_s: FiniteFloat = Field(default=0.1, gt=0.01, le=0.5)
    command_hz: FiniteFloat = Field(default=50.0, ge=10.0, le=200.0)
    feedback_timeout_s: FiniteFloat = Field(default=2.0, gt=0.1, le=10.0)
    feedback_max_age_s: FiniteFloat = Field(default=0.5, gt=0.05, le=5.0)
    max_linear_mps: FiniteFloat = Field(default=0.12, gt=0.0, le=0.30)
    max_angular_radps: FiniteFloat = Field(default=0.35, gt=0.0, le=0.90)
    max_step_travel_m: FiniteFloat = Field(default=0.25, gt=0.01, le=1.0)
    max_step_turn_rad: FiniteFloat = Field(default=1.05, gt=0.05, le=3.15)
    max_episode_travel_m: FiniteFloat = Field(default=0.40, gt=0.05, le=5.0)
    position_tolerance_m: FiniteFloat = Field(default=0.012, gt=0.002, le=0.10)
    yaw_tolerance_rad: FiniteFloat = Field(default=0.025, gt=0.005, le=0.20)
    stall_timeout_s: FiniteFloat = Field(default=8.0, ge=1.0, le=30.0)


class OpenArmMobileEpisodeAdapter(RobotEpisodeAdapter):
    """RobotEpisodeAdapter extended with FW-mini mobile base motion and geofencing."""

    def __init__(
        self,
        *args: Any,
        chassis_bus: FWMiniCanBus,
        chassis_config: OpenArmChassisConfig,
        **kwargs: Any,
    ) -> None:
        self.chassis_bus = chassis_bus
        self.chassis_config = chassis_config
        super().__init__(*args, **kwargs)

    def _chassis_metadata(self) -> dict[str, Any]:
        meta: dict[str, Any] = {}
        try:
            odom, fb, age_s = self.chassis_bus.read_odometry()
            dist = math.hypot(odom.pose[0], odom.pose[1])
            meta["base_odometry"] = odom.to_dict()
            meta["chassis_status"] = {
                "gear": fb.gear,
                "feedback_age_s": round(age_s, 3),
                "distance_from_origin_m": round(dist, 4),
                "max_episode_travel_m": self.chassis_config.max_episode_travel_m,
            }
        except Exception as exc:  # noqa: BLE001
            meta["chassis_status"] = {"error": str(exc)}
        io_state = self.chassis_bus.read_io_feedback()
        if io_state is not None:
            io, _ = io_state
            meta["chassis_io"] = {
                "estop": io.estop,
                "joypad_ctrl": io.joypad_ctrl,
                "charger_connected": io.charger_connected,
                "charge_state": io.charge_state,
            }
        bms_state = self.chassis_bus.read_bms_feedback()
        if bms_state is not None:
            bms, soc, _ = bms_state
            meta["chassis_bms"] = {
                "battery_voltage_v": round(bms.voltage_v, 2),
                "battery_current_a": round(bms.current_a, 2),
                "soc_pct": soc,
            }
        return meta

    def _build_state(self, sample=None, poses=None) -> EnvironmentState:
        state = super()._build_state(sample=sample, poses=poses)
        merged = {**state.metadata, **self._chassis_metadata()}
        return state.model_copy(update={"metadata": merged})

    def _require_chassis_stationary(self) -> None:
        odom, _, _ = self.chassis_bus.read_odometry()
        if not odom.stationary:
            raise RequestRejected("Chassis must be stationary before commanding OpenArm arms")

    def step_pose(self, command: PoseCommand) -> StepReceipt:
        self._require_chassis_stationary()
        return super().step_pose(command)

    step_pose_with_hold = step_pose

    def step_joints(self, command: JointCommand) -> StepReceipt:
        self._require_chassis_stationary()
        return super().step_joints(command)

    def _validate_base_command(self, command: BaseCommand, odom: BaseOdometry) -> str | None:
        cfg = self.chassis_config
        if abs(command.forward_m) > cfg.max_step_travel_m + 1e-9:
            return f"forward_m ({command.forward_m:.3f}) exceeds max_step_travel_m ({cfg.max_step_travel_m:.3f})"
        if abs(command.turn_rad) > cfg.max_step_turn_rad + 1e-9:
            return f"turn_rad ({command.turn_rad:.3f}) exceeds max_step_turn_rad ({cfg.max_step_turn_rad:.3f})"
        cur_x, cur_y, cur_yaw = odom.pose
        new_yaw = cur_yaw + command.turn_rad
        proj_x = cur_x + command.forward_m * math.cos(new_yaw)
        proj_y = cur_y + command.forward_m * math.sin(new_yaw)
        cur_dist = math.hypot(cur_x, cur_y)
        proj_dist = math.hypot(proj_x, proj_y)
        if proj_dist > cfg.max_episode_travel_m + 1e-9 and proj_dist > cur_dist + 1e-6:
            return (
                f"Projected distance from origin ({proj_dist:.3f} m) exceeds "
                f"max_episode_travel_m ({cfg.max_episode_travel_m:.3f} m); move back toward origin"
            )
        return None

    def check_body_path(self, request: BodyPathCheckRequest) -> BodyPathFailure | None:
        if not isinstance(request.command, BaseCommand):
            return BodyPathFailure(group=request.command.kind, reason="motion_limit", waypoint_index=0)
        odom, _, _ = self.chassis_bus.read_odometry()
        if self._validate_base_command(request.command, odom) is not None:
            return BodyPathFailure(group="base", reason="motion_limit", waypoint_index=0)
        return None

    def _wait_stationary(self, timeout_s: float = 0.8) -> BaseOdometry:
        deadline = time.monotonic() + timeout_s
        odom, _, _ = self.chassis_bus.read_odometry()
        while not odom.stationary and time.monotonic() < deadline:
            self.chassis_bus.park(repeats=2)
            time.sleep(0.05)
            odom, _, _ = self.chassis_bus.read_odometry()
        return odom

    def step_body(self, command: BaseCommand) -> StepReceipt:
        if not isinstance(command, BaseCommand):
            raise RequestRejected(f"Unsupported body command: {command.kind}")
        if not self.allow_motion:
            raise RequestRejected("Robot service was started without --enable-motion")
        if self.ended:
            raise RequestRejected("This robot episode no longer accepts motion")

        sample, poses = self._require_motion_ready()
        odom, _, _ = self.chassis_bus.read_odometry()
        rejection = self.chassis_bus.check_motion_ready()
        if rejection is not None:
            raise RequestRejected(rejection)
        limit_err = self._validate_base_command(command, odom)
        if limit_err is not None:
            raise RequestRejected(limit_err)

        cfg = self.chassis_config
        start_x, start_y, start_yaw = odom.pose
        target_yaw = _wrap_angle(start_yaw + command.turn_rad)
        goal_x = start_x + command.forward_m * math.cos(target_yaw)
        goal_y = start_y + command.forward_m * math.sin(target_yaw)

        failure_reason: str | None = None
        try:
            if abs(command.turn_rad) > 0.005:
                deadline = time.monotonic() + cfg.stall_timeout_s
                while True:
                    odom, _, _ = self.chassis_bus.read_odometry()
                    yaw_err = _wrap_angle(target_yaw - odom.pose[2])
                    if abs(yaw_err) <= cfg.yaw_tolerance_rad:
                        break
                    if time.monotonic() >= deadline:
                        failure_reason = "turn_timeout"
                        break
                    wz = max(-cfg.max_angular_radps, min(cfg.max_angular_radps, 1.8 * yaw_err))
                    if abs(wz) < 0.06:
                        wz = math.copysign(0.06, yaw_err)
                    self.chassis_bus.send_velocity_period(0.0, 0.0, wz, duration_s=cfg.control_period_s)

            if failure_reason is None and abs(command.forward_m) > 0.003:
                deadline = time.monotonic() + cfg.stall_timeout_s
                heading_x, heading_y = math.cos(target_yaw), math.sin(target_yaw)
                while True:
                    odom, _, _ = self.chassis_bus.read_odometry()
                    dx = goal_x - odom.pose[0]
                    dy = goal_y - odom.pose[1]
                    along = dx * heading_x + dy * heading_y
                    if abs(along) <= cfg.position_tolerance_m:
                        break
                    if time.monotonic() >= deadline:
                        failure_reason = "drive_timeout"
                        break
                    dist_now = math.hypot(odom.pose[0], odom.pose[1])
                    if dist_now > cfg.max_episode_travel_m + 0.05 and (
                        odom.pose[0] * heading_x * math.copysign(1.0, along)
                        + odom.pose[1] * heading_y * math.copysign(1.0, along)
                        > 0.0
                    ):
                        failure_reason = "geofence_exceeded"
                        break
                    vx = max(-cfg.max_linear_mps, min(cfg.max_linear_mps, 1.5 * along))
                    if abs(vx) < 0.03:
                        vx = math.copysign(0.03, along)
                    yaw_err = _wrap_angle(target_yaw - odom.pose[2])
                    wz = max(-0.20, min(0.20, 1.0 * yaw_err))
                    self.chassis_bus.send_velocity_period(vx, 0.0, wz, duration_s=cfg.control_period_s)
        finally:
            self.chassis_bus.park(repeats=5)

        final_odom = self._wait_stationary()
        self.sample = sample
        self._poses = poses
        self.steps += 1
        self.state_version += 1

        rem_dist = math.hypot(goal_x - final_odom.pose[0], goal_y - final_odom.pose[1])
        rem_yaw = abs(_wrap_angle(target_yaw - final_odom.pose[2]))
        accepted = failure_reason is None and final_odom.stationary
        return StepReceipt(
            accepted=accepted,
            state=self.read_state(),
            stop_confirmed=final_odom.stationary,
            execution_outcome=None if accepted else "partial",
            diagnostics={
                "reason": failure_reason or "targets_reached",
                "remaining_distance_m": round(rem_dist, 4),
                "remaining_yaw_rad": round(rem_yaw, 4),
                "base_odometry": final_odom.to_dict(),
            },
        )

    def finish(self, reason: str, status: str | None = None) -> dict[str, Any]:
        try:
            self.chassis_bus.park(repeats=5)
        except Exception:  # noqa: BLE001
            pass
        return super().finish(reason, status=status)

    def close(self) -> None:
        try:
            self.chassis_bus.close()
        except Exception:  # noqa: BLE001
            pass
        super().close()
