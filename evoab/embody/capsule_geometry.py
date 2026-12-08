"""Geometry shared by capsule clearance checks."""

import numpy as np


def segment_distance(a, b, c, d):
    """Minimum distance between closed segments, including point segments."""
    u, v, w = b - a, d - c, a - c
    uu, vv, uv = u @ u, v @ v, u @ v
    candidates = []
    for s in (0., 1.):
        t = np.clip(v @ (w + s * u) / vv, 0., 1.) if vv else 0.
        candidates.append(w + s * u - t * v)
    for t in (0., 1.):
        s = np.clip(u @ (t * v - w) / uu, 0., 1.) if uu else 0.
        candidates.append(w + s * u - t * v)
    normal = np.cross(u, v)
    denominator = normal @ normal
    if denominator > np.finfo(float).eps * uu * vv:
        s = np.cross(v, w) @ normal / denominator
        t = np.cross(u, w) @ normal / denominator
        if 0 <= s <= 1 and 0 <= t <= 1:
            candidates.append(w + s * u - t * v)
    return min(float(np.linalg.norm(offset)) for offset in candidates)
