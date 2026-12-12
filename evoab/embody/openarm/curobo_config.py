"""Generate cuRobo 2.0 robot and collision-sphere YAML templates from OpenArm 2.0 capsules.

Uses ``evoab.embody.openarm.self_collision`` as the single source of truth for
OpenArm 2.0 link capsule geometry (derived from ``enactic/openarm_description``
at ``e36b9fda795ecaad8c0ef8c71a34f2fd4dd9f532``) so self-collision spheres and
exclusion pairs stay aligned across CPU capsule checks and GPU cuRobo planning.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any, Literal

import yaml

from evoab.embody.openarm.dora_driver import arm_joints
from evoab.embody.openarm.self_collision import (
    _MIRRORED_LINKS,
    _NEIGHBOUR_ENVELOPE_EXCLUSIONS,
    _RIGHT_CAPSULES,
)

Side = Literal["left", "right"]

_DEFAULT_JOINTS: dict[Side, list[float]] = {
    "right": [0.0, 0.2, 0.0, 0.5, 0.0, 0.0, 0.0],
    "left": [0.0, -0.2, 0.0, 0.5, 0.0, 0.0, 0.0],
}

_CUROBO_DIR = Path(__file__).resolve().parent / "curobo"


def openarm_curobo_template_path(side: Side) -> Path:
    """Return the packaged cuRobo 2.0 YAML template path for one OpenArm 2.0 arm."""
    if side not in ("left", "right"):
        raise ValueError("OpenArm side must be 'left' or 'right'")
    return _CUROBO_DIR / f"openarm_{side}.yml"


def capsule_to_spheres(
    start: tuple[float, float, float],
    end: tuple[float, float, float],
    radius: float,
    *,
    max_spacing_ratio: float = 0.65,
) -> list[dict[str, Any]]:
    """Sample overlapping spheres along a capsule axis to match its swept envelope."""
    if radius <= 0:
        raise ValueError("Capsule radius must be positive")
    if max_spacing_ratio <= 0:
        raise ValueError("max_spacing_ratio must be positive")
    length = math.dist(start, end)
    if length <= 1e-6:
        return [{"center": [round(v, 6) for v in start], "radius": round(radius, 6)}]
    max_spacing = radius * max_spacing_ratio
    count = max(2, math.ceil(length / max_spacing) + 1)
    spheres: list[dict[str, Any]] = []
    for index in range(count):
        alpha = index / (count - 1)
        center = [round(a + (b - a) * alpha, 6) for a, b in zip(start, end)]
        spheres.append({"center": center, "radius": round(radius, 6)})
    return spheres


def openarm_collision_spheres(
    side: Side,
    *,
    max_spacing_ratio: float = 0.65,
) -> dict[str, list[dict[str, Any]]]:
    """Build per-link cuRobo collision spheres for one OpenArm 2.0 arm."""
    if side not in ("left", "right"):
        raise ValueError("OpenArm side must be 'left' or 'right'")
    prefix = f"openarm_{side}_"
    spheres_by_link: dict[str, list[dict[str, Any]]] = {}
    for name, start, end, radius in _RIGHT_CAPSULES:
        if side == "left" and name in _MIRRORED_LINKS:
            start = (start[0], -start[1], start[2])
            end = (end[0], -end[1], end[2])
        spheres_by_link[prefix + name] = capsule_to_spheres(
            start, end, radius, max_spacing_ratio=max_spacing_ratio,
        )
    return spheres_by_link


def openarm_self_collision_ignore(side: Side) -> dict[str, list[str]]:
    """Build symmetric cuRobo self-collision ignore map for adjacent and excluded links."""
    if side not in ("left", "right"):
        raise ValueError("OpenArm side must be 'left' or 'right'")
    prefix = f"openarm_{side}_"
    link_names = [prefix + name for name, _, _, _ in _RIGHT_CAPSULES]
    ignored: dict[str, set[str]] = {link: set() for link in link_names}
    for first, second in zip(link_names, link_names[1:]):
        ignored[first].add(second)
        ignored[second].add(first)
    for first_raw, second_raw in _NEIGHBOUR_ENVELOPE_EXCLUSIONS:
        first, second = prefix + first_raw, prefix + second_raw
        ignored[first].add(second)
        ignored[second].add(first)
    return {link: sorted(ignored[link]) for link in link_names if ignored[link]}


def build_openarm_curobo_robot_cfg(
    side: Side,
    *,
    urdf_path: str = "openarm_v2.urdf",
    max_spacing_ratio: float = 0.65,
    max_acceleration: float = 4.0,
    max_jerk: float = 40.0,
) -> dict[str, Any]:
    """Build a complete cuRobo 2.0 robot configuration dictionary for one OpenArm 2.0 arm."""
    if side not in ("left", "right"):
        raise ValueError("OpenArm side must be 'left' or 'right'")
    prefix = f"openarm_{side}_"
    link_names = [prefix + name for name, _, _, _ in _RIGHT_CAPSULES]
    spheres = openarm_collision_spheres(side, max_spacing_ratio=max_spacing_ratio)
    joints = arm_joints(side)
    return {
        "robot_cfg": {
            "kinematics": {
                "format_version": 2.0,
                "urdf_path": urdf_path,
                "base_link": f"{prefix}base_link",
                "tool_frames": [f"{prefix}ee_base_link"],
                "collision_link_names": link_names,
                "collision_spheres": spheres,
                "collision_sphere_buffer": 0.0,
                "self_collision_buffer": {link: 0.0 for link in link_names},
                "self_collision_ignore": openarm_self_collision_ignore(side),
                "cspace": {
                    "joint_names": joints,
                    "default_joint_position": list(_DEFAULT_JOINTS[side]),
                    "cspace_distance_weight": [1.0] * len(joints),
                    "null_space_weight": [1.0] * len(joints),
                    "max_acceleration": float(max_acceleration),
                    "max_jerk": float(max_jerk),
                },
            },
            "load_dynamics": False,
        }
    }


def export_openarm_curobo_templates(
    output_dir: Path | None = None,
    *,
    urdf_path: str = "openarm_v2.urdf",
    max_spacing_ratio: float = 0.65,
) -> dict[Side, Path]:
    """Write cuRobo 2.0 YAML templates for both OpenArm 2.0 arms."""
    target_dir = _CUROBO_DIR if output_dir is None else Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    header = (
        "# Generated from evoab/embody/openarm/self_collision.py capsule geometry\n"
        "# (enactic/openarm_description @ e36b9fda795ecaad8c0ef8c71a34f2fd4dd9f532).\n"
        "# Override urdf_path here or via [planner.arms.<side>].urdf_path in hardware TOML.\n"
    )
    written: dict[Side, Path] = {}
    for side in ("left", "right"):
        cfg = build_openarm_curobo_robot_cfg(
            side,
            urdf_path=urdf_path,
            max_spacing_ratio=max_spacing_ratio,
        )
        out_path = target_dir / f"openarm_{side}.yml"
        body = yaml.safe_dump(cfg, sort_keys=False, default_flow_style=None)
        out_path.write_text(header + body, encoding="utf-8")
        written[side] = out_path
    return written


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Export OpenArm 2.0 cuRobo 2.0 YAML templates.")
    parser.add_argument("--output-dir", type=Path, default=_CUROBO_DIR)
    parser.add_argument("--urdf-path", default="openarm_v2.urdf")
    parser.add_argument("--max-spacing-ratio", type=float, default=0.65)
    args = parser.parse_args(argv)
    written = export_openarm_curobo_templates(
        args.output_dir,
        urdf_path=args.urdf_path,
        max_spacing_ratio=args.max_spacing_ratio,
    )
    for side, path in written.items():
        print(f"{side}: {path}")


if __name__ == "__main__":
    main()
