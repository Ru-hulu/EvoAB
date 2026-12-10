"""Pure-Python SocketCAN driver for the YHS FW-mini omnidirectional chassis.

Protocol matches ``yhs_can_control.cpp`` (V1.1.0) and ``dora-openarm-chassis``:
- Command frame: CAN ID ``0x98C4D1D0`` (extended), 8 bytes, XOR checksum in byte 7.
- Feedback frame: CAN ID ``0x98C4D1EF`` (extended), 8 bytes, XOR checksum in byte 7.
- Optional IO feedback: CAN ID ``0x98C4DAEF`` (E-stop, RC mode, charging status).
- Optional BMS feedback: CAN ID ``0x98C4E1EF`` (voltage/current) and ``0x98C4E2EF`` (SOC).
- Linear velocities use mm/s (int16); angular velocity uses 0.01 deg/s (int16).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import select
import socket
import struct
import threading
import time
from typing import Protocol

@dataclass(frozen=True)
class BaseOdometry:
    pose: tuple[float, float, float]
    body_velocity: tuple[float, float, float]

    @property
    def stationary(self) -> bool:
        return math.hypot(self.body_velocity[0], self.body_velocity[1]) <= 0.015 and abs(self.body_velocity[2]) <= 0.03

    def to_dict(self) -> dict[str, object]:
        return {
            "x_m": round(self.pose[0], 5),
            "y_m": round(self.pose[1], 5),
            "yaw_rad": round(self.pose[2], 5),
            "vx_mps": round(self.body_velocity[0], 4),
            "vy_mps": round(self.body_velocity[1], 4),
            "wz_radps": round(self.body_velocity[2], 4),
            "stationary": self.stationary,
        }

GEAR_DISABLE = 0
GEAR_PARK = 1
GEAR_NEUTRAL = 2
GEAR_FOUR_WHEEL_STEER = 6
GEAR_CRAB = 8

CAN_ID_CTRL_CMD = 0x98C4D1D0
CAN_ID_CTRL_FB = 0x98C4D1EF
CAN_ID_IO_FB = 0x98C4DAEF
CAN_ID_FRONT_ANGLE_FB = 0x98C4DCEF
CAN_ID_REAR_ANGLE_FB = 0x98C4DDEF
CAN_ID_BMS_FB = 0x98C4E1EF
CAN_ID_BMS_FLAG_FB = 0x98C4E2EF
CAN_FRAME_FMT = "<IB3x8s"
CAN_FRAME_SIZE = struct.calcsize(CAN_FRAME_FMT)

AF_CAN = getattr(socket, "AF_CAN", 29)
CAN_RAW = getattr(socket, "CAN_RAW", 1)

# Deadbands separating intentional lateral crab motion (gear 8) from 4T4D driving (gear 6).
CRAB_LATERAL_MIN_MPS = 0.005
CRAB_MAX_YAW_RADPS = 0.02


def _to_int16(value: int) -> int:
    value &= 0xFFFF
    return value - 0x10000 if value & 0x8000 else value


def _xor_checksum(data: bytes | bytearray) -> int:
    crc = 0
    for b in data[:7]:
        crc ^= b
    return crc


def select_drive_command(
    vx_mps: float,
    vy_mps: float,
    wz_radps: float,
) -> tuple[int, float, float, float]:
    """Map SI body velocities to FW-mini gear and active velocity axes.

    YHS FW-mini V1.1.0 activates X+Z in ``GEAR_FOUR_WHEEL_STEER`` (6) and
    X+Y in ``GEAR_CRAB`` (8). Inactive axes are zeroed on the wire.
    """
    if abs(vx_mps) < 1e-6 and abs(vy_mps) < 1e-6 and abs(wz_radps) < 1e-6:
        return GEAR_PARK, 0.0, 0.0, 0.0
    pure_lateral = abs(vx_mps) < 1e-6 and abs(wz_radps) < 1e-6 and abs(vy_mps) >= 1e-6
    crab_translation = abs(vy_mps) >= CRAB_LATERAL_MIN_MPS and abs(wz_radps) < CRAB_MAX_YAW_RADPS
    if pure_lateral or crab_translation:
        return GEAR_CRAB, vx_mps, vy_mps, 0.0
    return GEAR_FOUR_WHEEL_STEER, vx_mps, 0.0, wz_radps


def encode_ctrl_cmd(
    gear: int,
    vx_mps: float,
    vy_mps: float,
    wz_radps: float,
    counter: int = 0,
) -> bytes:
    """Encode an 8-byte YHS FW-mini ``ctrl_cmd`` payload (SI units -> CAN wire format)."""
    x = max(-32768, min(32767, int(round(vx_mps * 1000.0))))
    y = max(-32768, min(32767, int(round(vy_mps * 1000.0))))
    # YHS FW-mini protocol expects z_angular in 0.01 deg/s.
    z = max(-32768, min(32767, int(round(math.degrees(wz_radps) * 100.0))))

    d = bytearray(8)
    d[0] = (gear & 0x0F) | ((x & 0x0F) << 4)
    d[1] = (x >> 4) & 0xFF
    d[2] = ((x >> 12) & 0x0F) | ((z & 0x0F) << 4)
    d[3] = (z >> 4) & 0xFF
    d[4] = ((z >> 12) & 0x0F) | ((y & 0x0F) << 4)
    d[5] = (y >> 4) & 0xFF
    d[6] = ((y >> 12) & 0x0F) | ((counter & 0x0F) << 4)
    d[7] = _xor_checksum(d)
    return bytes(d)


@dataclass(frozen=True)
class CtrlFeedback:
    gear: int
    vx_mps: float
    vy_mps: float
    wz_radps: float
    received_monotonic: float


@dataclass(frozen=True)
class IoFeedback:
    estop: bool
    joypad_ctrl: bool
    charge_state: bool
    charger_connected: bool
    joypad_online: bool
    received_monotonic: float


@dataclass(frozen=True)
class BmsFeedback:
    voltage_v: float
    current_a: float
    remaining_capacity_ah: float
    received_monotonic: float


def decode_ctrl_fb(payload: bytes, received_monotonic: float | None = None) -> CtrlFeedback | None:
    """Decode an 8-byte YHS FW-mini ``ctrl_fb`` payload into SI units; return None on bad CRC."""
    if len(payload) < 8 or _xor_checksum(payload) != payload[7]:
        return None
    gear = payload[0] & 0x0F
    raw_x = ((payload[2] & 0x0F) << 12) | (payload[1] << 4) | ((payload[0] & 0xF0) >> 4)
    raw_z = ((payload[4] & 0x0F) << 12) | (payload[3] << 4) | ((payload[2] & 0xF0) >> 4)
    raw_y = ((payload[6] & 0x0F) << 12) | (payload[5] << 4) | ((payload[4] & 0xF0) >> 4)
    vx_mps = _to_int16(raw_x) / 1000.0
    wz_radps = math.radians(_to_int16(raw_z) / 100.0)
    vy_mps = _to_int16(raw_y) / 1000.0
    ts = time.monotonic() if received_monotonic is None else received_monotonic
    return CtrlFeedback(gear=gear, vx_mps=vx_mps, vy_mps=vy_mps, wz_radps=wz_radps, received_monotonic=ts)


def decode_io_fb(payload: bytes, received_monotonic: float | None = None) -> IoFeedback | None:
    """Decode an 8-byte YHS FW-mini ``io_fb`` (0x98C4DAEF) safety/mode payload."""
    if len(payload) < 8 or _xor_checksum(payload) != payload[7]:
        return None
    flags = payload[5]
    ts = time.monotonic() if received_monotonic is None else received_monotonic
    return IoFeedback(
        estop=bool(flags & 0x01),
        joypad_ctrl=bool(flags & 0x02),
        charge_state=bool(flags & 0x04),
        charger_connected=bool(flags & 0x08),
        joypad_online=bool(flags & 0x20),
        received_monotonic=ts,
    )


def decode_bms_fb(payload: bytes, received_monotonic: float | None = None) -> BmsFeedback | None:
    """Decode an 8-byte YHS FW-mini ``bms_fb`` (0x98C4E1EF) payload."""
    if len(payload) < 8 or _xor_checksum(payload) != payload[7]:
        return None
    voltage_v = ((payload[1] << 8) | payload[0]) / 100.0
    current_a = _to_int16((payload[3] << 8) | payload[2]) / 100.0
    remaining_capacity_ah = ((payload[5] << 8) | payload[4]) / 100.0
    ts = time.monotonic() if received_monotonic is None else received_monotonic
    return BmsFeedback(
        voltage_v=voltage_v,
        current_a=current_a,
        remaining_capacity_ah=remaining_capacity_ah,
        received_monotonic=ts,
    )


def decode_bms_soc(payload: bytes) -> int | None:
    """Decode battery state-of-charge percentage from ``bms_flag_fb`` (0x98C4E2EF)."""
    if len(payload) < 8 or _xor_checksum(payload) != payload[7]:
        return None
    return int(payload[0])


def decode_angle_pair_deg(payload: bytes) -> tuple[float, float] | None:
    """Decode left/right steering angles in degrees from 0x98C4DCEF or 0x98C4DDEF."""
    if len(payload) < 8 or _xor_checksum(payload) != payload[7]:
        return None
    left_deg = _to_int16((payload[1] << 8) | payload[0]) / 100.0
    right_deg = _to_int16((payload[3] << 8) | payload[2]) / 100.0
    return left_deg, right_deg


def pack_can_frame(can_id: int, payload: bytes) -> bytes:
    if len(payload) != 8:
        raise ValueError("CAN payload must be exactly 8 bytes")
    return struct.pack(CAN_FRAME_FMT, can_id, 8, payload)


def unpack_can_frame(frame: bytes) -> tuple[int, bytes]:
    can_id, dlc, data = struct.unpack(CAN_FRAME_FMT, frame[:CAN_FRAME_SIZE])
    return can_id, data[:dlc]


class CanTransport(Protocol):
    """Minimal raw CAN frame transport (SocketCAN in production, fake in unit tests)."""

    def send_frame(self, frame: bytes) -> None: ...
    def recv_frame(self, timeout_s: float) -> bytes | None: ...
    def close(self) -> None: ...


class SocketCanTransport:
    """Linux SocketCAN raw transport bound to one interface (e.g. ``can0``)."""

    def __init__(self, interface: str):
        self.interface = interface
        self._sock = socket.socket(AF_CAN, socket.SOCK_RAW, CAN_RAW)
        self._sock.bind((interface,))
        self._sock.setblocking(False)

    def send_frame(self, frame: bytes) -> None:
        self._sock.send(frame)

    def recv_frame(self, timeout_s: float) -> bytes | None:
        ready, _, _ = select.select([self._sock], [], [], max(0.0, timeout_s))
        if not ready:
            return None
        return self._sock.recv(CAN_FRAME_SIZE)

    def close(self) -> None:
        self._sock.close()


class FWMiniCanBus:
    """Thread-safe FW-mini CAN controller with continuous feedback decoding and dead-reckoning odometry."""

    def __init__(
        self,
        interface: str = "can2",
        *,
        motion_enabled: bool = False,
        feedback_max_age_s: float = 0.5,
        command_hz: float = 50.0,
        transport: CanTransport | None = None,
    ):
        self.interface = interface
        self.motion_enabled = motion_enabled
        self.feedback_max_age_s = feedback_max_age_s
        self.command_period_s = 1.0 / command_hz
        self._transport = transport if transport is not None else SocketCanTransport(interface)
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._counter = 0
        self._closed = False
        self._active_drive_gear: int | None = None

        # Episode-local dead-reckoning state in base_link start frame.
        self._x = 0.0
        self._y = 0.0
        self._yaw = 0.0
        self._latest_fb: CtrlFeedback | None = None
        self._latest_io: IoFeedback | None = None
        self._latest_bms: BmsFeedback | None = None
        self._latest_soc_pct: int | None = None
        self._front_angles_deg: tuple[float, float] | None = None
        self._rear_angles_deg: tuple[float, float] | None = None
        self._last_integ_ts: float | None = None

        self._reader = threading.Thread(target=self._read_loop, name=f"fwmini-{interface}", daemon=True)
        self._reader.start()

    def _read_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                frame = self._transport.recv_frame(0.05)
            except OSError:
                if self._stop_event.is_set():
                    break
                time.sleep(0.02)
                continue
            if frame is None or len(frame) < CAN_FRAME_SIZE:
                continue
            can_id, payload = unpack_can_frame(frame)
            now = time.monotonic()
            if can_id == CAN_ID_CTRL_FB:
                fb = decode_ctrl_fb(payload, received_monotonic=now)
                if fb is None:
                    continue
                with self._lock:
                    if self._last_integ_ts is not None:
                        dt = now - self._last_integ_ts
                        if 0.0 < dt <= 0.25:
                            # Midpoint integration of measured body velocities into episode-local pose.
                            mid_yaw = self._yaw + 0.5 * fb.wz_radps * dt
                            c, s = math.cos(mid_yaw), math.sin(mid_yaw)
                            self._x += (c * fb.vx_mps - s * fb.vy_mps) * dt
                            self._y += (s * fb.vx_mps + c * fb.vy_mps) * dt
                            self._yaw += fb.wz_radps * dt
                    self._last_integ_ts = now
                    self._latest_fb = fb
            elif can_id == CAN_ID_IO_FB:
                io = decode_io_fb(payload, received_monotonic=now)
                if io is not None:
                    with self._lock:
                        self._latest_io = io
            elif can_id == CAN_ID_BMS_FB:
                bms = decode_bms_fb(payload, received_monotonic=now)
                if bms is not None:
                    with self._lock:
                        self._latest_bms = bms
            elif can_id == CAN_ID_FRONT_ANGLE_FB:
                angles = decode_angle_pair_deg(payload)
                if angles is not None:
                    with self._lock:
                        self._front_angles_deg = angles
            elif can_id == CAN_ID_REAR_ANGLE_FB:
                angles = decode_angle_pair_deg(payload)
                if angles is not None:
                    with self._lock:
                        self._rear_angles_deg = angles
            elif can_id == CAN_ID_BMS_FLAG_FB:
                soc = decode_bms_soc(payload)
                if soc is not None:
                    with self._lock:
                        self._latest_soc_pct = soc

    def wait_for_feedback(self, timeout_s: float = 2.0) -> CtrlFeedback:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            with self._lock:
                fb = self._latest_fb
            if fb is not None:
                return fb
            time.sleep(0.02)
        raise TimeoutError(
            f"No valid FW-mini ctrl_fb frame (0x{CAN_ID_CTRL_FB:X}) received on {self.interface} within {timeout_s:.1f}s"
        )

    def read_odometry(self) -> tuple[BaseOdometry, CtrlFeedback, float]:
        with self._lock:
            fb = self._latest_fb
            pose = (self._x, self._y, self._yaw)
        if fb is None:
            raise RuntimeError(f"No FW-mini feedback received yet on {self.interface}")
        age_s = time.monotonic() - fb.received_monotonic
        if age_s > self.feedback_max_age_s:
            raise RuntimeError(
                f"FW-mini feedback on {self.interface} is stale ({age_s:.2f}s > {self.feedback_max_age_s:.2f}s)"
            )
        odom = BaseOdometry(pose=pose, body_velocity=(fb.vx_mps, fb.vy_mps, fb.wz_radps))
        return odom, fb, age_s

    def read_io_feedback(self) -> tuple[IoFeedback, float] | None:
        with self._lock:
            io = self._latest_io
        if io is None:
            return None
        return io, time.monotonic() - io.received_monotonic

    def read_wheel_angles_deg(self) -> tuple[float, float, float, float] | None:
        with self._lock:
            front = self._front_angles_deg
            rear = self._rear_angles_deg
        if front is None or rear is None:
            return None
        return (front[0], front[1], rear[0], rear[1])

    def read_bms_feedback(self) -> tuple[BmsFeedback, int | None, float] | None:
        with self._lock:
            bms = self._latest_bms
            soc = self._latest_soc_pct
        if bms is None:
            return None
        return bms, soc, time.monotonic() - bms.received_monotonic

    def check_motion_ready(self) -> str | None:
        """Return a rejection reason if fresh IO feedback blocks CAN motion, else None."""
        io_state = self.read_io_feedback()
        if io_state is None:
            return None
        io, age_s = io_state
        if age_s > self.feedback_max_age_s:
            return None
        if io.estop:
            return "FW-mini E-stop is active; release the E-stop before commanding motion"
        if io.joypad_ctrl:
            return "FW-mini is in RC remote mode; switch RC toggle 5 down to Command mode"
        if io.charger_connected or io.charge_state:
            return "FW-mini charger is connected; unplug the manual charger before commanding motion"
        return None

    def _send_once(self, gear: int, vx_mps: float, vy_mps: float, wz_radps: float) -> None:
        with self._lock:
            self._counter = (self._counter + 1) & 0x0F
            cnt = self._counter
        payload = encode_ctrl_cmd(gear, vx_mps, vy_mps, wz_radps, counter=cnt)
        self._transport.send_frame(pack_can_frame(CAN_ID_CTRL_CMD, payload))

    def send_velocity_period(self, vx_mps: float, vy_mps: float, wz_radps: float, duration_s: float) -> BaseOdometry:
        """Stream one control period of FW-mini velocity frames (or park frames if zero), then read fresh odometry."""
        if not self.motion_enabled:
            raise RuntimeError("Chassis motion is disabled (running in read-only probe mode)")
        # Verify fresh feedback and hardware safety interlocks BEFORE dispatching any physical motion.
        self.read_odometry()
        gear, cmd_vx, cmd_vy, cmd_wz = select_drive_command(vx_mps, vy_mps, wz_radps)
        if gear != GEAR_PARK:
            rejection = self.check_motion_ready()
            if rejection is not None:
                raise RuntimeError(rejection)

        try:
            # Transition smoothly through GEAR_PARK when switching between 4T4D (6) and crab (8).
            if (
                gear in (GEAR_FOUR_WHEEL_STEER, GEAR_CRAB)
                and self._active_drive_gear in (GEAR_FOUR_WHEEL_STEER, GEAR_CRAB)
                and gear != self._active_drive_gear
            ):
                for _ in range(2):
                    self._send_once(GEAR_PARK, 0.0, 0.0, 0.0)
                    time.sleep(self.command_period_s)

            self._active_drive_gear = None if gear == GEAR_PARK else gear
            deadline = time.monotonic() + max(0.0, duration_s)
            while True:
                self._send_once(gear, cmd_vx, cmd_vy, cmd_wz)
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    break
                time.sleep(min(self.command_period_s, remaining))

            odom, _, _ = self.read_odometry()
            return odom
        except BaseException:
            self.park(repeats=5)
            raise

    def park(self, repeats: int = 5) -> None:
        """Immediately send repeated GEAR_PARK zero-velocity frames when motion is enabled."""
        self._active_drive_gear = None
        if not self.motion_enabled or self._closed:
            return
        for _ in range(max(1, repeats)):
            try:
                self._send_once(GEAR_PARK, 0.0, 0.0, 0.0)
            except OSError:
                break
            time.sleep(0.02)

    def close(self) -> None:
        if self._closed:
            return
        self.park(repeats=5)
        self._closed = True
        self._stop_event.set()
        self._reader.join(timeout=1.0)
        try:
            self._transport.close()
        except OSError:
            pass
