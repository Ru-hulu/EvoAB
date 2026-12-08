"""Read one OpenArm Gazebo joint snapshot and check inter-arm clearance."""
import argparse
import json
import time
import xml.etree.ElementTree as ET
from itertools import product
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

from .capsules import Capsule, check_path, clearance, fit_capsule


def vector(text):
    return np.fromstring(text, sep=" ")


def origin(element):
    matrix = np.eye(4)
    if element is not None:
        matrix[:3, 3] = vector(element.get("xyz", "0 0 0"))
        matrix[:3, :3] = Rotation.from_euler(
            "xyz", vector(element.get("rpy", "0 0 0"))
        ).as_matrix()
    return matrix


def geometry_vertices(geometry):
    shape = geometry[0]
    if shape.tag == "mesh":
        filename = shape.attrib["filename"]
        if filename.startswith("package://"):
            from ament_index_python.packages import get_package_share_directory

            package, relative = filename[10:].split("/", 1)
            filename = str(Path(get_package_share_directory(package)) / relative)
        else:
            filename = filename.removeprefix("file://")
        mesh = trimesh.load(filename, force="mesh", process=False)
        return mesh.vertices * vector(shape.get("scale", "1 1 1"))
    if shape.tag == "box":
        half = vector(shape.attrib["size"]) / 2
    elif shape.tag == "cylinder":
        radius = float(shape.attrib["radius"])
        half = np.array([radius, radius, float(shape.attrib["length"]) / 2])
    elif shape.tag == "sphere":
        half = np.repeat(float(shape.attrib["radius"]), 3)
    else:
        raise ValueError(f"Unsupported collision shape: {shape.tag}")
    return np.array(list(product((-1, 1), repeat=3))) * half


def link_capsules(robot):
    result = {}
    for link in robot.findall("link"):
        name = link.attrib["name"]
        if not name.startswith(("openarm_left_", "openarm_right_")):
            continue
        pieces = []
        for collision in link.findall("collision"):
            transform = origin(collision.find("origin"))
            vertices = geometry_vertices(collision.find("geometry"))
            pieces.append(vertices @ transform[:3, :3].T + transform[:3, 3])
        if pieces:
            result[name] = fit_capsule(name, np.concatenate(pieces))
    return result


def placements(robot, positions, links):
    parents = {joint.find("child").attrib["link"]: joint for joint in robot.findall("joint")}
    joints = {joint.attrib["name"]: joint for joint in parents.values()}
    transforms = {}

    def position(joint):
        name = joint.attrib["name"]
        if name in positions:
            return positions[name]
        mimic = joint.find("mimic")
        if mimic is not None:
            return (float(mimic.get("multiplier", "1")) * position(joints[mimic.attrib["joint"]])
                    + float(mimic.get("offset", "0")))
        raise ValueError(f"Missing measured joint: {name}")

    def transform(link):
        if link in transforms:
            return transforms[link]
        joint = parents.get(link)
        if joint is None:
            return np.eye(4)
        pose = origin(joint.find("origin"))
        kind = joint.attrib["type"]
        if kind != "fixed":
            axis_tag = joint.find("axis")
            axis = vector(axis_tag.attrib["xyz"] if axis_tag is not None else "1 0 0")
            axis /= np.linalg.norm(axis)
            angle = position(joint)
            if kind in ("revolute", "continuous"):
                pose[:3, :3] = pose[:3, :3] @ Rotation.from_rotvec(axis * angle).as_matrix()
            elif kind == "prismatic":
                pose[:3, 3] += pose[:3, :3] @ (axis * angle)
            else:
                raise ValueError(f"Unsupported joint: {kind}")
        transforms[link] = transform(joint.find("parent").attrib["link"]) @ pose
        return transforms[link]

    return {link: transform(link) for link in links}


def rigid_pairs(robot, capsules):
    """Exclude cross-arm links that belong to the same fixed assembly."""
    fixed_parents = {
        joint.find("child").attrib["link"]: joint.find("parent").attrib["link"]
        for joint in robot.findall("joint") if joint.attrib["type"] == "fixed"
    }

    def rigid_root(link):
        while link in fixed_parents:
            link = fixed_parents[link]
        return link

    left = [name for name in capsules if name.startswith("openarm_left_")]
    right = [name for name in capsules if name.startswith("openarm_right_")]
    return {(a, b) for a, b in product(left, right) if rigid_root(a) == rigid_root(b)}


def world_capsules(robot, local, positions):
    transforms = placements(robot, positions, local)
    arms = {"left": [], "right": []}
    for name, capsule in local.items():
        pose = transforms[name]
        rotation, translation = pose[:3, :3], pose[:3, 3]
        side = name.split("_")[1]
        arms[side].append(Capsule(name, rotation @ capsule.start + translation,
                                  rotation @ capsule.end + translation, capsule.radius))
    return arms


def main():
    import rclpy
    from rclpy.qos import QoSProfile, DurabilityPolicy, qos_profile_sensor_data
    from sensor_msgs.msg import JointState
    from std_msgs.msg import String

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--goal", type=Path, help="JSON object of joint names to target radians or metres")
    parser.add_argument("--margin-mm", type=float, default=0.0)
    args = parser.parse_args()
    if not np.isfinite(args.margin_mm) or args.margin_mm < 0:
        parser.error("--margin-mm must be finite and nonnegative")
    rclpy.init(args=[])
    node = rclpy.create_node("openarm_capsule_readonly_probe")
    descriptions = []
    snapshots = []
    node.create_subscription(String, "/robot_description", descriptions.append,
                             QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
    node.create_subscription(JointState, "/joint_states", snapshots.append,
                             qos_profile_sensor_data)
    try:
        deadline = time.monotonic() + 30
        while not (descriptions and snapshots) and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.25)
        if not (descriptions and snapshots):
            raise RuntimeError("Timed out waiting for Gazebo robot description and joint states")
        robot = ET.fromstring(descriptions[-1].data)
        snapshot = snapshots[-1]
        local = link_capsules(robot)
        positions = dict(zip(snapshot.name, snapshot.position))
        arms = world_capsules(robot, local, positions)
        excluded = rigid_pairs(robot, local)
        distance, left, right = clearance(arms["left"], arms["right"], excluded_pairs=excluded)
        report = {
            "minimum_clearance_mm": 1000 * distance,
            "margin_mm": args.margin_mm,
            "passes_margin_at_snapshot": distance * 1000 >= args.margin_mm,
            "closest_pair": [left, right],
            "capsules_per_arm": {side: len(items) for side, items in arms.items()},
            "excluded_fixed_pairs": sorted(excluded),
            "joint_stamp_sec": snapshot.header.stamp.sec,
        }
        if args.goal:
            targets = json.loads(args.goal.read_text())
            joints = {j.attrib["name"]: j for j in robot.findall("joint")}
            for name, target in targets.items():
                if name not in positions or name not in joints or not name.startswith(
                    ("openarm_left_", "openarm_right_")
                ):
                    raise ValueError(f"Unknown or unmeasured arm joint: {name}")
                joint = joints[name]
                limit = joint.find("limit")
                if joint.attrib["type"] == "fixed" or joint.find("mimic") is not None:
                    raise ValueError(f"Cannot give a goal for dependent joint: {name}")
                if limit is not None and not (
                    float(limit.get("lower", "-inf")) <= target <= float(limit.get("upper", "inf"))
                ):
                    raise ValueError(f"Goal outside URDF joint limits: {name}")

            def capsules_at(values):
                pose = positions | dict(zip(targets, values))
                placed = world_capsules(robot, local, pose)
                return placed["left"], placed["right"]

            report["path"] = check_path(
                [positions[name] for name in targets], list(targets.values()),
                capsules_at, args.margin_mm / 1000, excluded_pairs=excluded,
            )
        print(json.dumps(report, indent=2))
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
