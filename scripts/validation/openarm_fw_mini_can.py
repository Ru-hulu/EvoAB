"""Offline CPU validation for the YHS FW-mini SocketCAN protocol codec and FWMiniCanBus."""
from __future__ import annotations
from collections import deque
import math, queue, unittest
from evoab.embody.openarm.fw_mini_can import (
    CAN_ID_BMS_FB, CAN_ID_BMS_FLAG_FB, CAN_ID_CTRL_CMD, CAN_ID_CTRL_FB,
    CAN_ID_FRONT_ANGLE_FB, CAN_ID_IO_FB, CAN_ID_REAR_ANGLE_FB,
    GEAR_CRAB, GEAR_FOUR_WHEEL_STEER, GEAR_PARK, FWMiniCanBus, _xor_checksum,
    decode_angle_pair_deg, decode_bms_fb, decode_bms_soc, decode_ctrl_fb,
    decode_io_fb, encode_ctrl_cmd, pack_can_frame, select_drive_command, unpack_can_frame,
)

def _crc(b: bytes) -> bytes:
    return b + bytes([_xor_checksum(b)])

class FakeTransport:
    def __init__(self, frames: list[bytes]) -> None:
        self._rx: queue.Queue[bytes] = queue.Queue()
        for f in frames:
            self._rx.put(f)
        self.tx: deque[bytes] = deque()
        self.closed = False
    def send_frame(self, frame: bytes) -> None: self.tx.append(frame)
    def recv_frame(self, timeout_s: float) -> bytes | None:
        try: return self._rx.get(timeout=min(timeout_s, 0.02))
        except queue.Empty: return None
    def close(self) -> None: self.closed = True

class FWMiniCanProtocolTest(unittest.TestCase):
    def test_select_drive_and_ctrl_roundtrip(self) -> None:
        self.assertEqual(select_drive_command(0.0, 0.0, 0.0), (GEAR_PARK, 0.0, 0.0, 0.0))
        self.assertEqual(select_drive_command(0.25, 0.01, 0.3), (GEAR_FOUR_WHEEL_STEER, 0.25, 0.0, 0.3))
        self.assertEqual(select_drive_command(0.0, 0.15, 0.0), (GEAR_CRAB, 0.0, 0.15, 0.0))
        p = encode_ctrl_cmd(GEAR_FOUR_WHEEL_STEER, 0.321, -0.045, math.radians(-12.34), counter=7)
        fb = decode_ctrl_fb(p, received_monotonic=10.0)
        self.assertAlmostEqual(fb.vx_mps, 0.321, places=3)
        self.assertAlmostEqual(fb.vy_mps, -0.045, places=3)
        self.assertAlmostEqual(math.degrees(fb.wz_radps), -12.34, places=2)
        bad = bytearray(p); bad[7] ^= 0xFF
        self.assertIsNone(decode_ctrl_fb(bytes(bad)))

    def test_io_bms_angles_and_bus(self) -> None:
        io_fb = decode_io_fb(_crc(bytes([0, 0, 0, 0, 0, 0x09, 0])), received_monotonic=1.0)
        self.assertTrue(io_fb.estop and io_fb.charger_connected)
        bms = decode_bms_fb(_crc(bytes([0xF0, 0x0A, 0x7E, 0xFF, 0xE2, 0x04, 0])), received_monotonic=2.0)
        self.assertAlmostEqual(bms.voltage_v, 28.00, places=2)
        self.assertAlmostEqual(bms.current_a, -1.30, places=2)
        self.assertEqual(decode_bms_soc(_crc(bytes([49, 0, 0, 0, 0, 0, 0]))), 49)
        self.assertEqual(decode_angle_pair_deg(_crc(bytes([0x18, 0x15, 0x06, 0xEB, 0, 0, 0]))), (54.0, -53.7))
        tr = FakeTransport([
            pack_can_frame(CAN_ID_CTRL_FB, encode_ctrl_cmd(GEAR_PARK, 0.0, 0.0, 0.0)),
            pack_can_frame(CAN_ID_IO_FB, _crc(bytes([0, 0, 0, 0, 0, 0x08, 0]))),
            pack_can_frame(CAN_ID_BMS_FB, _crc(bytes([0xF0, 0x0A, 0x7E, 0xFF, 0xE2, 0x04, 0]))),
            pack_can_frame(CAN_ID_BMS_FLAG_FB, _crc(bytes([50, 0, 0, 0, 0, 0, 0]))),
            pack_can_frame(CAN_ID_FRONT_ANGLE_FB, _crc(bytes([0x18, 0x15, 0x06, 0xEB, 0, 0, 0]))),
            pack_can_frame(CAN_ID_REAR_ANGLE_FB, _crc(bytes([0x06, 0xEB, 0x18, 0x15, 0, 0, 0]))),
        ])
        bus = FWMiniCanBus("can0", motion_enabled=True, transport=tr)
        try:
            self.assertEqual(bus.wait_for_feedback(1.0).gear, GEAR_PARK)
            self.assertIsNotNone(bus.check_motion_ready())
            bus.park(repeats=2)
            self.assertEqual(len(tr.tx), 2)
            self.assertEqual(unpack_can_frame(tr.tx[0])[0], CAN_ID_CTRL_CMD)
        finally:
            bus.close()
        self.assertTrue(tr.closed)

if __name__ == "__main__":
    unittest.main()
