import unittest

from robot_runtime.openarm_ik import arm, fk

from evoab.embody.feasibility import check_pose_path
from evoab.embody.openarm.kinematics import OpenArmKinematics
from evoab.embody.openarm.self_collision import make_openarm_collision
from evoab.envs.protocol.contracts import Pose, PosePathCheckReply


def pose_at(side, joints):
    pose = fk(side, joints)
    return Pose(position=pose[:3], quaternion=pose[3:])


class OpenArmPathTests(unittest.TestCase):
    def test_nominal_home_and_small_ik_move(self):
        for side in ("left", "right"):
            with self.subTest(side=side):
                home = list(arm(side).home)
                goal = home.copy()
                goal[3] += 0.02
                result = check_pose_path(
                    OpenArmKinematics(side), {side: home},
                    [{side: pose_at(side, home)}, {side: pose_at(side, goal)}],
                )
                self.assertIsNone(result.failure)
                self.assertEqual(result.solved_waypoints, 2)

    def test_ik_failure_keeps_its_reason(self):
        side = "right"
        home = list(arm(side).home)
        unreachable = Pose(position=(10.0, 0.0, 0.0), quaternion=(1.0, 0.0, 0.0, 0.0))
        result = check_pose_path(OpenArmKinematics(side), {side: home}, [{side: unreachable}])
        self.assertEqual(result.failure.reason, "ik_no_solution")
        self.assertEqual(result.solved_waypoints, 0)

    def test_collision_is_reported_after_a_valid_ik_solution(self):
        side = "left"
        joints = [-3.273, -1.757, -1.155, 2.431, -1.533, -0.332, -0.134]
        result = check_pose_path(
            OpenArmKinematics(side), {side: joints}, [{side: pose_at(side, joints)}],
        )
        self.assertFalse(result.kinematically_feasible)
        self.assertEqual(result.solved_waypoints, 0)
        reply = PosePathCheckReply(state_version=7, solved_waypoints=0, failure=result.failure)
        data = reply.model_dump(mode="json", exclude_none=True)["failure"]
        self.assertEqual(data["reason"], "self_collision")
        self.assertEqual(data["waypoint_index"], 0)
        self.assertEqual(data["collision_links"], ["openarm_left_link3", "openarm_left_link5"])
        self.assertLess(data["collision_clearance_m"], 0)
        self.assertEqual(data["segment_fraction"], 0)

    def test_detects_same_arm_collision_between_clear_poses(self):
        guard = make_openarm_collision("left")
        start = [-3.417, -0.061, 1.156, 2.228, 0.888, 0.589, -0.51]
        end = [0.071, -0.88, 1.27, 2.355, -1.037, 0.318, 0.989]
        self.assertIsNone(guard.check_segment(start, start))
        self.assertIsNone(guard.check_segment(end, end))
        contact = guard.check_segment(start, end)
        self.assertIsNotNone(contact)
        self.assertEqual(contact.links, ("openarm_left_base_link", "openarm_left_ee_base_link"))
        self.assertLess(contact.clearance_m, 0)
        self.assertGreater(contact.segment_fraction, 0)
        self.assertLess(contact.segment_fraction, 1)
