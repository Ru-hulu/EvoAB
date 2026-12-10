"""Offline CPU validation for OpenArm camera RGB-D depth sanitization, calibration metadata, and V4L2 fallback."""

from __future__ import annotations

import sys
import types
import unittest
from unittest.mock import patch

import numpy as np

from evoab.embody.openarm.cameras import (
    OpenArmCameraConfig,
    OpenArmCameraDriver,
    _OpenCVCamera,
    _ZedCamera,
)


class OpenArmCamerasTest(unittest.TestCase):
    def test_describe_depth_and_calibration_flags(self) -> None:
        eye4 = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
        with (
            patch("evoab.embody.openarm.cameras._ZedCamera", return_value=types.SimpleNamespace(close=lambda: None)),
            patch("evoab.embody.openarm.cameras._OpenCVCamera", return_value=types.SimpleNamespace(close=lambda: None)),
        ):
            driver = OpenArmCameraDriver(
                [
                    OpenArmCameraConfig(name="head", backend="zed", enable_depth=True, extrinsic_arm_from_optical=eye4),
                    OpenArmCameraConfig(name="head_uncal", backend="zed", enable_depth=True),
                    OpenArmCameraConfig(name="wrist_left", backend="opencv", device_index=0, enable_depth=False),
                ]
            )
        descs = {d.name: d for d in driver.describe()}
        self.assertTrue(descs["head"].has_depth)
        self.assertTrue(descs["head"].has_calibration)
        self.assertTrue(descs["head_uncal"].has_depth)
        self.assertFalse(descs["head_uncal"].has_calibration)
        self.assertFalse(descs["wrist_left"].has_depth)
        self.assertFalse(descs["wrist_left"].has_calibration)

    def test_zed_camera_depth_sanitization_and_calibration(self) -> None:
        class FakeMat:
            def __init__(self, data=None) -> None:
                self._data = data

            def get_data(self):
                return self._data

        class FakeCam:
            def open(self, _params):
                return 0

            def get_camera_information(self):
                left = types.SimpleNamespace(fx=500.0, fy=500.0, cx=320.0, cy=240.0)
                return types.SimpleNamespace(
                    camera_configuration=types.SimpleNamespace(
                        calibration_parameters=types.SimpleNamespace(left_cam=left)
                    )
                )

            def grab(self, _rt):
                return 0

            def retrieve_image(self, mat, _view):
                mat._data = np.zeros((4, 4, 4), dtype=np.uint8)

            def retrieve_measure(self, mat, _measure):
                mat._data = np.array(
                    [
                        [0.0, 1.5, 25.0, float("inf")],
                        [-1.0, 0.8, float("nan"), 2.0],
                        [0.5, 0.5, 0.5, 0.5],
                        [1.0, 1.0, 1.0, 1.0],
                    ],
                    dtype=np.float32,
                )

            def close(self):
                pass

        fake_sl = types.ModuleType("pyzed.sl")
        fake_sl.Camera = FakeCam
        fake_sl.InitParameters = lambda: types.SimpleNamespace()
        fake_sl.RuntimeParameters = lambda: types.SimpleNamespace()
        fake_sl.Mat = FakeMat
        fake_sl.UNIT = types.SimpleNamespace(METER="m")
        fake_sl.DEPTH_MODE = types.SimpleNamespace(ULTRA="ultra", NONE="none")
        fake_sl.ERROR_CODE = types.SimpleNamespace(SUCCESS=0)
        fake_sl.VIEW = types.SimpleNamespace(LEFT="left")
        fake_sl.MEASURE = types.SimpleNamespace(DEPTH="depth")
        fake_pyzed = types.ModuleType("pyzed")
        fake_pyzed.sl = fake_sl

        eye4 = [[1.0, 0.0, 0.0, 0.1], [0.0, 1.0, 0.0, 0.2], [0.0, 0.0, 1.0, 0.3], [0.0, 0.0, 0.0, 1.0]]
        with patch.dict(sys.modules, {"pyzed": fake_pyzed, "pyzed.sl": fake_sl}):
            cam = _ZedCamera(
                OpenArmCameraConfig(name="head", backend="zed", enable_depth=True, extrinsic_arm_from_optical=eye4)
            )
            frame = cam.read()
            self.assertEqual(frame.rgb.shape, (4, 4, 3))
            self.assertIsNotNone(frame.depth_m)
            self.assertTrue(np.isnan(frame.depth_m[0, 0]))
            self.assertAlmostEqual(float(frame.depth_m[0, 1]), 1.5, places=5)
            self.assertTrue(np.isnan(frame.depth_m[0, 2]))
            self.assertTrue(np.isnan(frame.depth_m[0, 3]))
            self.assertEqual(frame.intrinsic_K.shape, (3, 3))
            self.assertEqual(frame.T_world_from_optical.shape, (4, 4))

            with self.assertRaises(ValueError):
                _ZedCamera(
                    OpenArmCameraConfig(name="bad", backend="zed", extrinsic_arm_from_optical=[[1.0, 0.0]])
                )

    def test_opencv_camera_prefers_v4l2_and_falls_back(self) -> None:
        calls: list[tuple] = []

        class FakeCapture:
            def __init__(self, opened: bool) -> None:
                self._opened = opened

            def isOpened(self) -> bool:
                return self._opened

            def set(self, *_args) -> bool:
                return True

            def release(self) -> None:
                pass

        def fake_video_capture(*args):
            calls.append(args)
            return FakeCapture(opened=(len(args) == 1))

        fake_cv2 = types.ModuleType("cv2")
        fake_cv2.CAP_V4L2 = 200
        fake_cv2.CAP_ANY = 0
        fake_cv2.CAP_PROP_FRAME_WIDTH = 3
        fake_cv2.CAP_PROP_FRAME_HEIGHT = 4
        fake_cv2.CAP_PROP_FPS = 5
        fake_cv2.VideoCapture = fake_video_capture

        with patch.dict(sys.modules, {"cv2": fake_cv2}):
            cam = _OpenCVCamera(OpenArmCameraConfig(name="wrist", backend="opencv", device_index=2))
            cam.close()

        self.assertEqual(calls, [(2, 200), (2,)])


if __name__ == "__main__":
    unittest.main()
