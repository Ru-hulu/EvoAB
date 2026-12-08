"""Sampled self-clearance for the rigid links of one OpenArm 2.0 arm."""

from __future__ import annotations

from evoab.embody.capsule_path import LinkCapsule, SerialCapsuleGuard, nonadjacent_pairs

# Metres, link-local. Capsules enclose the collision STL vertices in
# enactic/openarm_description at e36b9fda795ecaad8c0ef8c71a34f2fd4dd9f532.
# The base and link transforms use the same seven hinges as the native IK.
_RIGHT_CAPSULES = (
    ("base_link", (-0.0000614, -0.0312497, -0.0202048), (-0.0000614, -0.0312497, 0.0201205), 0.058023),
    ("link1", (0.001162, -0.0608773, -0.0000098), (0.001162, -0.0361598, -0.0000098), 0.058659),
    ("link2", (-0.0069001, -0.0000397, -0.0296535), (-0.0069001, -0.0000397, 0.0002423), 0.055857),
    ("link3", (-0.0037426, -0.0000164, -0.1529664), (-0.0037426, -0.0000164, -0.0262685), 0.044315),
    ("link4", (-0.0050258, 0.0000307, -0.0660407), (-0.0050258, 0.0000307, -0.0003922), 0.051843),
    ("link5", (-0.0000992, 0.0000119, -0.1021251), (-0.0000992, 0.0000119, -0.0321652), 0.04529),
    ("link6", (0.0011962, -0.0052168, 0.0005001), (0.0011962, 0.0052083, 0.0005001), 0.03933),
    ("ee_base_link", (0.0066098, -0.0156927, -0.0750818), (0.0066098, 0.0164437, -0.0750818), 0.05228),
)
_MIRRORED_LINKS = {"base_link", "link1", "link2", "link5", "link6", "ee_base_link"}
# These close-neighbour envelopes overlap in the nominal home pose:
# base/shoulder, shoulder/upper arm, and forearm/gripper across the wrist.
_NEIGHBOUR_ENVELOPE_EXCLUSIONS = {("base_link", "link2"), ("link1", "link3"), ("link5", "ee_base_link")}


def make_openarm_collision(side: str) -> SerialCapsuleGuard:
    from robot_runtime.openarm_ik import arm

    model = arm(side)
    prefix = f"openarm_{side}_"
    capsules = []
    for index, (name, start, end, radius) in enumerate(_RIGHT_CAPSULES):
        if side == "left" and name in _MIRRORED_LINKS:
            start = (start[0], -start[1], start[2])
            end = (end[0], -end[1], end[2])
        capsules.append(LinkCapsule(prefix + name, index, start, end, radius))
    excluded = {frozenset(prefix + name for name in pair) for pair in _NEIGHBOUR_ENVELOPE_EXCLUSIONS}
    return SerialCapsuleGuard(
        [hinge.origin for hinge in model.hinges], [hinge.axis for hinge in model.hinges],
        capsules, nonadjacent_pairs(capsules, excluded),
    )
