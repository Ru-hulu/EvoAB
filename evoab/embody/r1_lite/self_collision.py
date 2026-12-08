"""Capsule profile for the rigid links of one Galaxea R1 Lite arm."""

import numpy as np

from evoab.embody.capsule_path import LinkCapsule, SerialCapsuleGuard, nonadjacent_pairs

# Metres, link-local. The two arms share the same collision mesh coordinates.
# Fitted to GalaxeaManipSim robot.urdf collision meshes at
# abe7f5161eeaa150e6eaffdf443af5df7f23f356.
_PROFILE = (
    ("arm_base_link", 0, (-0.023823, 0.0002412, 0.0376822), (0.0240256, 0.0002412, 0.0376822), 0.033205),
    ("arm_link1", 1, (0.0000001, -0.0019946, 0.0229439), (0.0000001, -0.0019946, 0.0659988), 0.025499),
    ("arm_link2", 2, (-0.2355914, -0.0302641, -0.0003047), (-0.0516821, -0.0302641, -0.0003047), 0.029433),
    ("arm_link3", 3, (0.0242156, -0.0304157, 0.0596827), (0.1134881, -0.0304157, 0.0596827), 0.056609),
    ("arm_link4", 4, (0.0568361, -0.0259487, 0.0186925), (0.0568361, -0.0259487, 0.0538264), 0.043361),
    ("arm_link5", 5, (0.0022645, 0.0000004, -0.0539306), (0.0022645, 0.0000004, -0.0231029), 0.019805),
    ("arm_link6", 6, (0.0068535, -0.0123123, -0.0000106), (0.0068535, 0.0123129, -0.0000106), 0.011584),
    ("gripper_link", 6, (-0.030455, -0.0265007, -0.0000006), (-0.030455, 0.0265012, -0.0000006), 0.024468),
)


def r1_capsule_links(side: str) -> tuple[str, ...]:
    return tuple(f"{side}_{suffix}" for suffix, *_ in _PROFILE)


def make_r1_collision(
    side: str, offsets: np.ndarray, axes: np.ndarray,
    frames: dict[str, tuple[np.ndarray, np.ndarray]],
) -> SerialCapsuleGuard:
    """Place the link-local profile relative to the chain's zero-pose anchors."""
    anchors = np.vstack((np.zeros(3), np.cumsum(offsets, axis=0)))
    capsules = []
    for name, (_, frame, start, end, radius) in zip(r1_capsule_links(side), _PROFILE, strict=True):
        if name not in frames:
            raise ValueError(f"R1 Lite capsule profile requires the calibrated {name} frame")
        position, rotation = frames[name]
        shift = position - anchors[frame]
        capsules.append(LinkCapsule(name, frame, rotation @ start + shift, rotation @ end + shift, radius))
    # The link4 and link6 envelopes overlap at the nominal tabletop home
    # posture across their intervening wrist joint.
    excluded = {frozenset((f"{side}_arm_link4", f"{side}_arm_link6"))}
    return SerialCapsuleGuard(offsets, axes, capsules, nonadjacent_pairs(capsules, excluded))
