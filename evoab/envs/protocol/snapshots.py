"""Frozen sensor frames shared by capture, action records, and observers."""

from __future__ import annotations

import copy
import io
import math
import threading
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from types import MappingProxyType

import numpy as np
from PIL import Image

from evoab.records.artifacts.store import ArtifactStore

IMAGE_MEDIA_TYPES = frozenset({"image/png", "image/jpeg", "image/webp"})
_SUFFIX_MEDIA_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
}


def sniff_image_media_type(data: bytes) -> str:
    """Identify supported compressed image bytes from their file header."""
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    raise ValueError("Unsupported encoded image format; expected JPEG, PNG, or WebP")


def image_media_type_for_path(path: str | Path) -> str:
    """Infer MIME type from a stored image path, defaulting to PNG."""
    return _SUFFIX_MEDIA_TYPES.get(Path(path).suffix.lower(), "image/png")


@dataclass(frozen=True)
class CameraFrame:
    rgb: np.ndarray | None = None
    depth_m: np.ndarray | None = None
    intrinsic_K: np.ndarray | None = None
    T_world_from_optical: np.ndarray | None = None
    calibration: Mapping[str, Any] | None = None
    encoded_rgb: bytes | None = None
    media_type: str | None = None
    image_size: tuple[int, int] | None = None

    @property
    def dimensions(self) -> tuple[int, int]:
        if self.rgb is not None:
            return int(self.rgb.shape[0]), int(self.rgb.shape[1])
        if self.image_size is not None:
            return self.image_size
        if self.encoded_rgb is not None:
            with Image.open(io.BytesIO(self.encoded_rgb)) as image:
                width, height = image.size
            return int(height), int(width)
        raise ValueError("CameraFrame requires either rgb pixels or encoded_rgb bytes")

    def freeze(self) -> CameraFrame:
        if (self.rgb is None) == (self.encoded_rgb is None):
            raise ValueError("CameraFrame requires exactly one of rgb or encoded_rgb")
        depth = _array(self.depth_m, np.float32)
        intrinsic = _array(self.intrinsic_K, np.float64)
        extrinsic = _array(self.T_world_from_optical, np.float64)
        if (intrinsic is None) != (extrinsic is None):
            raise ValueError("Camera calibration requires both K and optical-to-world")
        if intrinsic is not None:
            if intrinsic.shape != (3, 3) or extrinsic.shape != (4, 4):
                raise ValueError("Camera calibration must have shapes [3,3] and [4,4]")
            if not np.isfinite(intrinsic).all() or not np.isfinite(extrinsic).all():
                raise ValueError("Camera calibration must be finite")
        if self.encoded_rgb is not None:
            encoded = bytes(self.encoded_rgb)
            if not encoded:
                raise ValueError("encoded_rgb must not be empty")
            media_type = self.media_type or sniff_image_media_type(encoded)
            if media_type not in IMAGE_MEDIA_TYPES:
                raise ValueError(f"Unsupported camera media_type: {media_type}")
            if self.image_size is None:
                with Image.open(io.BytesIO(encoded)) as image:
                    width, height = image.size
                size = (int(height), int(width))
            else:
                height, width = self.image_size
                if type(height) is not int or type(width) is not int or height <= 0 or width <= 0:
                    raise ValueError("image_size must be positive (height, width) integers")
                size = (height, width)
            if depth is not None and depth.shape != size:
                raise ValueError("Depth and RGB must have the same dimensions")
            for value in (depth, intrinsic, extrinsic):
                if value is not None:
                    value.setflags(write=False)
            return CameraFrame(
                None, depth, intrinsic, extrinsic, _metadata(self.calibration, freeze=True),
                encoded, media_type, size,
            )
        rgb = np.array(self.rgb, dtype=np.uint8, copy=True)
        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError("RGB must have shape [height, width, 3]")
        if depth is not None and depth.shape != rgb.shape[:2]:
            raise ValueError("Depth and RGB must have the same dimensions")
        for value in (rgb, depth, intrinsic, extrinsic):
            if value is not None:
                value.setflags(write=False)
        return CameraFrame(rgb, depth, intrinsic, extrinsic, _metadata(self.calibration, freeze=True))


@dataclass(frozen=True)
class CapturedHistoryFrame:
    """One real native capture; model padding and sampling belong to backends."""
    frame_id: str
    captured_at: float
    simulation_time_s: float
    state_version: int
    frame: CameraFrame

    def freeze(self) -> CapturedHistoryFrame:
        if not self.frame_id or self.state_version < 0:
            raise ValueError("History requires a frame ID and nonnegative state version")
        if any(not math.isfinite(value) or value < 0 for value in (self.captured_at, self.simulation_time_s)):
            raise ValueError("History timestamps must be finite and nonnegative")
        return CapturedHistoryFrame(self.frame_id, self.captured_at, self.simulation_time_s,
                                    self.state_version, self.frame.freeze())


@dataclass(frozen=True)
class CapturedObservation:
    episode_id: str
    state_version: int
    captured_at: float
    state: Mapping[str, Any]
    cameras: Mapping[str, CameraFrame]
    terminated: bool = False
    truncated: bool = False
    history: Mapping[str, tuple[CapturedHistoryFrame, ...]] = field(default_factory=dict)

    def freeze(self) -> CapturedObservation:
        return CapturedObservation(
            self.episode_id, self.state_version, self.captured_at,
            copy.deepcopy(dict(self.state)),
            {name: frame.freeze() for name, frame in self.cameras.items()},
            self.terminated, self.truncated,
            {name: tuple(sample.freeze() for sample in samples) for name, samples in self.history.items()},
        )


def image_recording_stride(control_hz: float) -> int:
    """Use the nearest native control step to a 400 ms sample period."""
    return max(1, round(0.4 * control_hz))


def _encode_frame(frame: CameraFrame) -> tuple[bytes, str, list[int]]:
    """Return image bytes, MIME type, and [height, width], avoiding re-encoding compressed inputs."""
    if frame.encoded_rgb is not None:
        assert frame.media_type is not None and frame.image_size is not None
        return frame.encoded_rgb, frame.media_type, [frame.image_size[0], frame.image_size[1]]
    assert frame.rgb is not None
    stream = io.BytesIO()
    Image.fromarray(frame.rgb).save(stream, format="PNG")
    return stream.getvalue(), "image/png", list(frame.rgb.shape[:2])


class SnapshotStore:
    """Publish immutable snapshots without holding an environment execution lock."""

    def __init__(self, artifacts: ArtifactStore):
        self.artifacts = artifacts
        self._lock = threading.RLock()
        self._latest: str | None = None
        self._latest_order: tuple[int, float] = (-1, -1.0)
        self._records: list[str] = []
        self._samples: list[str] = []

    def publish(self, observation: CapturedObservation, *, record: bool = False,
                retain: bool = True, sampled_step: int | None = None) -> dict:
        observation = observation.freeze()
        cameras = {}
        # Encoding and persistence run after copying; native buffers are no longer accessed.
        for name, frame in observation.cameras.items():
            encoded, media_type, image_size = _encode_frame(frame)
            cameras[name] = {
                "rgb": self.artifacts.put_bytes(encoded, media_type, retain=retain),
                "image_size": image_size,
                "depth_m": None if frame.depth_m is None else self.artifacts.put_array(frame.depth_m, retain=retain),
                "intrinsic_K": None if frame.intrinsic_K is None else frame.intrinsic_K.tolist(),
                "T_world_from_optical": (
                    None if frame.T_world_from_optical is None else frame.T_world_from_optical.tolist()
                ),
            }
            if frame.calibration is not None:
                cameras[name]["calibration"] = _metadata(frame.calibration)
        manifest = {
            "artifact_type": "environment_snapshot", "schema_version": 2,
            "episode_id": observation.episode_id,
            "state_version": observation.state_version,
            "captured_at": observation.captured_at,
            "state": dict(observation.state), "cameras": cameras,
            "terminated": observation.terminated, "truncated": observation.truncated,
        }
        if sampled_step is not None:
            manifest["sampled_step"] = sampled_step
        if observation.history:
            history = {}
            for name, samples in observation.history.items():
                if name not in cameras or not 1 <= len(samples) <= 4096:
                    raise ValueError("History requires a declared camera and 1..4096 real frames")
                entries, seen, previous = [], set(), None
                for sample in samples:
                    if sample.frame_id in seen or sample.state_version > observation.state_version:
                        raise ValueError("History contains duplicate IDs or a future state")
                    if previous is not None and (sample.simulation_time_s <= previous.simulation_time_s
                                                 or sample.state_version < previous.state_version):
                        raise ValueError("History must follow simulation time and state ordering")
                    encoded, media_type, _ = _encode_frame(sample.frame)
                    entries.append({"frame_id": sample.frame_id, "captured_at": sample.captured_at,
                                    "simulation_time_s": sample.simulation_time_s,
                                    "state_version": sample.state_version,
                                    "rgb": self.artifacts.put_bytes(encoded, media_type,
                                                                    retain=retain and sampled_step is None)})
                    seen.add(sample.frame_id)
                    previous = sample
                history[name] = entries
            manifest["history"] = history
        if retain and sampled_step is not None and "history" in manifest:
            archive = self.artifacts.put_json({key: value for key, value in manifest.items() if key != "history"})
            ref = self.artifacts.put_json(manifest, retain=False)
        else:
            ref = archive = self.artifacts.put_json(manifest, retain=retain)
        snapshot_id = ref["artifact_id"]
        order = (observation.state_version, observation.captured_at)
        with self._lock:
            if self._latest is None or order >= self._latest_order:
                self._latest = snapshot_id
                self._latest_order = order
            if record:
                self._records.append(snapshot_id)
            if sampled_step is not None and cameras and self.artifacts.root is not None:
                self._samples.append(archive["artifact_id"])
            count = len(self._samples)
        result = dict(manifest, snapshot_id=snapshot_id, manifest=ref)
        if count:
            result["sample_count"] = count
        return result

    def sampled_images(self, start: int) -> list[dict]:
        """Resolve archived paths after the corresponding files are published."""
        with self._lock:
            if not 0 <= start <= len(self._samples):
                raise LookupError("Invalid sample cursor")
            ids = self._samples[start:]
        samples = []
        for snapshot_id in ids:
            path = self.artifacts.local_path(snapshot_id)
            manifest = self.artifacts.read_json(snapshot_id)
            images = {name: str(self.artifacts.local_path(frame["rgb"]["artifact_id"]))
                      for name, frame in manifest["cameras"].items()}
            samples.append({"native_step": manifest["sampled_step"], "captured_at": manifest["captured_at"],
                            "snapshot_ref": str(path), "image_paths": images})
        return samples

    def get(self, snapshot_id: str) -> dict:
        try:
            manifest = self.artifacts.read_json(snapshot_id)
        except (ValueError, UnicodeError) as error:
            raise LookupError(f"Artifact is not a snapshot: {snapshot_id}") from error
        if not isinstance(manifest, dict) or manifest.get("artifact_type") != "environment_snapshot":
            raise LookupError(f"Artifact is not a snapshot: {snapshot_id}")
        if manifest.get("schema_version") != 2:
            raise LookupError(f"Unsupported snapshot schema: {snapshot_id}")
        return dict(manifest, snapshot_id=snapshot_id, manifest=self.artifacts.describe(snapshot_id))

    def latest(self) -> dict:
        with self._lock:
            snapshot_id = self._latest
        if snapshot_id is None:
            raise LookupError("No observation has been published")
        return self.get(snapshot_id)

    def record(self, index: int = -1) -> dict:
        with self._lock:
            if index < -1 or not self._records or index >= len(self._records):
                raise LookupError(f"Unknown completed record: {index}")
            actual_index = len(self._records) - 1 if index == -1 else index
            snapshot_id = self._records[actual_index]
        return dict(self.get(snapshot_id), record_index=actual_index)

    def frame(self, snapshot_id: str, camera: str) -> CameraFrame:
        payload = self.get(snapshot_id)["cameras"][camera]
        with Image.open(io.BytesIO(self.artifacts.read_bytes(payload["rgb"]["artifact_id"]))) as image:
            rgb = np.asarray(image.convert("RGB"))
        depth = payload["depth_m"]
        return CameraFrame(
            rgb, None if depth is None else self.artifacts.read_array(depth["artifact_id"]),
            payload["intrinsic_K"], payload["T_world_from_optical"], payload.get("calibration"),
        ).freeze()


def _array(value, dtype):
    return None if value is None else np.array(value, dtype=dtype, copy=True)


def _metadata(value, *, freeze=False):
    if isinstance(value, Mapping):
        result = {key: _metadata(item, freeze=freeze) for key, item in value.items()}
        return MappingProxyType(result) if freeze else result
    if isinstance(value, (list, tuple)):
        result = [_metadata(item, freeze=freeze) for item in value]
        return tuple(result) if freeze else result
    return copy.deepcopy(value)
