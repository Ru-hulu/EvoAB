"""Build a mobile H1 Pro scene from the pinned PhyAgentOS MJCF and meshes."""

from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco


REVISION = "caa04ebd32a4cfb8460a1426bf34d6ce08e8a78a"
SIDES = ("left", "right")
ARM_AXES = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_yaw", "wrist_pitch")
TORSO_JOINTS = ("daogui_joint", "body_pitch_joint", "body_yaw_joint")
WHEEL_RADIUS = .084
HALF_TRACK = .1895
DT = .002
GRASP_X = .181


def build_model(native_root: Path) -> mujoco.MjModel:
    directory = native_root / "assets" / "mjcf"
    robot = ET.parse(directory / "H1_PRO.xml").getroot()
    assets = {mesh.get("file"): (directory / mesh.get("file")).read_bytes() for mesh in robot.findall("./asset/mesh")}
    # The upstream visual meshes intersect at their housings. Contact proxies below handle physics and preview.
    robot.find("default/geom").attrib.update(contype="0", conaffinity="0")
    ET.SubElement(robot, "option", timestep=str(DT), integrator="implicitfast", gravity="0 0 -9.81")
    world = robot.find("worldbody")
    bodies = {body.get("name"): body for body in world.iter("body")}
    root = bodies["robot_root"]
    root.set("pos", f"0 0 {WHEEL_RADIUS + .0965}")
    ET.SubElement(root, "freejoint", name="chassis")
    # The fixed-base MJCF omitted chassis inertia. Read it from the matching H1 Pro URDF.
    urdf = ET.parse(native_root / "assets/urdf/Zerith_H1_PRO.urdf")
    chassis = urdf.find("link[@name='dipan_link']/inertial")
    inertia = chassis.find("inertia").attrib
    ET.SubElement(root, "inertial", pos=chassis.find("origin").attrib["xyz"], mass=chassis.find("mass").attrib["value"],
                  fullinertia=" ".join(inertia[key] for key in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz")))

    def proxy(body, name, shape, **attributes):
        return ET.SubElement(bodies[body], "geom", name=name, type=shape, group="3", mass="0",
                             rgba="0 0 0 0", contype="4", conaffinity="29", **attributes)

    proxy("robot_root", "base_shell", "box", pos=".054 0 -.058", size=".312 .225 .094")
    proxy("robot_root", "mast", "box", pos="-.078 0 .585", size=".099 .101 .552")
    proxy("daogui_link", "carriage", "box", pos=".113 0 .136", size=".106 .068 .06")
    proxy("body_pitch_link", "waist", "capsule", fromto="0 0 0 0 0 .08", size=".064")
    proxy("body_yaw_link", "chest", "box", pos="0 0 .108", size=".085 .105 .143")
    proxy("neck_pitch_link", "head", "sphere", pos="0 0 .03", size=".088")
    contact = ET.SubElement(robot, "contact")

    def exclude(first, second):
        ET.SubElement(contact, "exclude", body1=first, body2=second)

    # Mechanically nested components of the slide and waist.
    exclude("robot_root", "body_pitch_link")
    exclude("robot_root", "body_yaw_link")
    exclude("daogui_link", "body_yaw_link")
    exclude("body_yaw_link", "neck_pitch_link")
    for side in SIDES:
        sign = 1 if side == "left" else -1
        prefix = side + "_"
        def link(part):
            return prefix + part + "_link"

        proxy(link("shoulder_roll"), prefix + "shoulder", "capsule", fromto="0 0 -.02 0 0 -.09", size=".043")
        proxy(link("shoulder_yaw"), prefix + "upper_arm", "capsule", fromto="0 0 0 .04 0 -.16", size=".04")
        proxy(link("elbow"), prefix + "elbow", "capsule", fromto=".005 0 0 .064 0 -.036", size=".035")
        proxy(link("wrist_roll"), prefix + "forearm", "capsule", fromto=".018 0 0 .153 0 0", size=".035")
        proxy(link("wrist_pitch"), prefix + "palm", "box", pos=".067 0 .012", size=".05 .063 .03")
        exclude(link("wrist_roll"), link("wrist_pitch"))
        exclude(link("shoulder_roll"), "body_yaw_link")
        for finger, pad_sign in (("left", 1), ("right", -1)):
            proxy(link("jaw_" + finger + "_finger"), prefix + finger + "_pad", "box",
                  pos=f".065 {pad_sign * .049} 0", size=".028 .009 .020", friction="2 .01 .001", condim="4")
        exclude(link("jaw_left_finger"), link("jaw_right_finger"))
        ET.SubElement(bodies[link("wrist_pitch")], "site", name=prefix + "grasp",
                      pos=f"{GRASP_X} 0 0", size=".003", rgba="0 0 0 0")
        wheel = proxy(link("middle_wheel"), prefix + "tire", "cylinder", size=f"{WHEEL_RADIUS} .019",
                      quat=".70710678 .70710678 0 0", friction="1.25 .004 .0001", condim="3")
        wheel.attrib.update(contype="2", conaffinity="9")
        for label, x in (("front", .184), ("rear", -.1465)):
            caster = proxy("robot_root", prefix + label + "_caster", "sphere",
                           pos=f"{x} {sign * .149} -.154", size=".026")
            caster.attrib.update(contype="2", conaffinity="9", condim="1", friction="0 0 0", priority="1")

    for body in world.iter("body"):
        if body is not root and "wheel" not in body.get("name"):
            body.set("gravcomp", "1")
    ET.SubElement(world, "light", pos="1 -1 3", dir="-.2 .2 -1", directional="true")
    ET.SubElement(world, "camera", name="overview", pos="2 -2 1.65", xyaxes=".707 .707 0 -.23 .23 .946")
    ET.SubElement(world, "geom", name="floor", type="plane", size="5 5 .05", contype="1", conaffinity="22",
                  rgba=".35 .38 .4 1", friction="1.2 .005 .0001")
    ET.SubElement(world, "geom", name="table", type="box", pos=".93 0 .725", size=".20 .48 .025",
                  contype="8", conaffinity="22", rgba=".65 .48 .30 1")
    ET.SubElement(world, "geom", name="post", type="box", pos=".98 -.225 .91", size=".035 .04 .16",
                  contype="8", conaffinity="22", rgba=".42 .43 .45 1")
    block = ET.SubElement(world, "body", name="block", pos=".79 .225 .772")
    ET.SubElement(block, "freejoint", name="block_free")
    ET.SubElement(block, "geom", name="block", type="box", size=".021 .021 .021", mass=".055",
                  contype="16", conaffinity="13", friction="1.6 .01 .001", rgba=".85 .13 .10 1")
    return mujoco.MjModel.from_xml_string(ET.tostring(robot, encoding="unicode"), assets=assets)
