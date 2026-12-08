"""Standalone clearance checks for capsules in a shared Cartesian frame."""
from dataclasses import dataclass
from itertools import product

import numpy as np

from evoab.embody.capsule_geometry import segment_distance


@dataclass(frozen=True)
class Capsule:
    link: str
    start: np.ndarray
    end: np.ndarray
    radius: float


def clearance(left, right, *, excluded_pairs=()):
    """Return the minimum surface clearance in metres and the link pair."""
    excluded_pairs = set(excluded_pairs)
    return min(
        (segment_distance(a.start, a.end, b.start, b.end) - a.radius - b.radius,
         a.link, b.link)
        for a, b in product(left, right) if (a.link, b.link) not in excluded_pairs
    )


def fit_capsule(link, vertices):
    """Enclose geometry vertices with a capsule aligned to the major axis."""
    vertices = np.asarray(vertices, dtype=float)
    center = vertices.mean(axis=0)
    centered = vertices - center
    _, _, axes = np.linalg.svd(centered, full_matrices=False)
    axis = axes[0]
    along = centered @ axis
    radius = np.linalg.norm(centered - along[:, None] * axis, axis=1).max()
    return Capsule(link, center + along.min() * axis, center + along.max() * axis,
                   float(radius))


def check_path(start, goal, capsules_at, margin_m, intervals=25, *, excluded_pairs=()):
    """Check sampled joint poses and return the worst clearance and location.

    capsules_at maps a joint vector to the two sets of world-frame capsules.
    This is discrete sampling; it does not certify the swept volume.
    """
    if intervals < 1 or not np.isfinite(margin_m) or margin_m < 0:
        raise ValueError("Expected positive intervals and a nonnegative finite margin")
    start, goal = np.asarray(start, float), np.asarray(goal, float)
    if start.shape != goal.shape or not np.isfinite([start, goal]).all():
        raise ValueError("Expected equally shaped, finite joint vectors")
    worst = None
    for index in range(intervals + 1):
        fraction = (1 - np.cos(np.pi * index / intervals)) / 2
        left, right = capsules_at(start + fraction * (goal - start))
        gap, link_left, link_right = clearance(left, right, excluded_pairs=excluded_pairs)
        if worst is None or gap < worst[0]:
            worst = gap, link_left, link_right, float(fraction)
    gap, link_left, link_right, fraction = worst
    return {"safe": gap >= margin_m, "clearance_m": gap,
            "pair": (link_left, link_right), "fraction": fraction}
