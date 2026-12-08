"""Pure joint-space capsule clearance for configured serial link chains."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from evoab.embody.capsule_geometry import segment_distance

MAX_SAMPLE_DELTA_RAD = 0.05


@dataclass(frozen=True)
class LinkCapsule:
    link: str
    frame: int
    start: Sequence[float]
    end: Sequence[float]
    radius_m: float


@dataclass(frozen=True)
class CapsuleCollision:
    links: tuple[str, str]
    clearance_m: float
    segment_fraction: float


def nonadjacent_pairs(capsules: Sequence[LinkCapsule], excluded: set[frozenset[str]]):
    """Select pairs outside their shared or neighbouring joint frames."""
    return tuple(
        (a, b) for a, left in enumerate(capsules) for b, right in enumerate(capsules)
        if a < b and abs(left.frame - right.frame) > 1
        and frozenset((left.link, right.link)) not in excluded
    )


class SerialCapsuleGuard:
    """Check one serial chain using offsets and axes from its zero pose."""

    def __init__(self, offsets, axes, capsules: Sequence[LinkCapsule], pairs: Sequence[tuple[int, int]]):
        self._offsets = np.asarray(offsets, dtype=float)
        self._identity = np.eye(3)
        self._rotation_terms = []
        for axis in np.asarray(axes, dtype=float):
            x, y, z = axis
            self._rotation_terms.append((np.outer(axis, axis), np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])))
        self._capsules = tuple(capsules)
        self._endpoints = np.asarray([(c.start, c.end) for c in capsules], dtype=float)
        self._frames = np.asarray([c.frame for c in capsules], dtype=int)
        self._pairs = tuple(pairs)

    def _place(self, joints: np.ndarray) -> np.ndarray:
        rotations, positions = [self._identity], [np.zeros(3)]
        for offset, (outer, cross), angle in zip(self._offsets, self._rotation_terms, joints, strict=True):
            rotation, position = rotations[-1], positions[-1]
            positions.append(position + rotation @ offset)
            cosine, sine = math.cos(angle), math.sin(angle)
            rotations.append(rotation @ (cosine * self._identity + (1 - cosine) * outer + sine * cross))
        return self._endpoints @ np.asarray(rotations)[self._frames].transpose(0, 2, 1) + np.asarray(positions)[self._frames, None]

    def check_segment(self, start: Sequence[float], end: Sequence[float]) -> CapsuleCollision | None:
        """Return the first sampled interference, including the segment endpoints."""
        initial, target = np.asarray(start, dtype=float), np.asarray(end, dtype=float)
        if initial.shape != (len(self._offsets),) or target.shape != initial.shape:
            raise ValueError("Capsule check requires one angle per configured joint")
        delta = target - initial
        if not np.isfinite([initial, delta]).all():
            raise ValueError("Capsule check requires finite joint angles and deltas")
        intervals = max(1, math.ceil(float(np.max(np.abs(delta))) / MAX_SAMPLE_DELTA_RAD))
        for index in range(intervals + 1):
            fraction = index / intervals
            endpoints = self._place(initial + fraction * delta)
            for a, b in self._pairs:
                left, right = self._capsules[a], self._capsules[b]
                gap = segment_distance(*endpoints[a], *endpoints[b]) - left.radius_m - right.radius_m
                if gap <= 0:
                    return CapsuleCollision((left.link, right.link), gap, fraction)
        return None
