import unittest
from unittest.mock import patch

import numpy as np

from evoab.embody.capsule_path import LinkCapsule, SerialCapsuleGuard, nonadjacent_pairs
from evoab.embody.r1_lite.kinematics import KinematicArm, PosePathIK


class R1LiteCapsulePathTests(unittest.TestCase):
    def test_capsule_diagnostics_and_kinematic_only_execution_check(self):
        # The distal capsule swings through the base at zero angle.
        model = KinematicArm.from_reference(
            [0, 1], [[-2, 2], [-2, 2]], [[0, 0, 0], [0, 0, 0]],
            [[0, 0, 1], [0, 0, 1]], [1, 0, 0], [1, 0, 0, 0],
        )
        capsules = [
            LinkCapsule("base", 0, [1, 0, 0], [1, 0, 0], 0.1),
            LinkCapsule("distal", 2, [1, 0, 0], [1, 0, 0], 0.1),
        ]
        guard = SerialCapsuleGuard(model.offsets[:-1], model.axes, capsules, nonadjacent_pairs(capsules, set()))
        initial, target = np.array([-1., 0.]), np.array([1., 0.])
        self.assertIsNone(guard.check_segment(initial, initial))
        self.assertIsNone(guard.check_segment(target, target))
        ik = PosePathIK(initial, {"left": model}, capsule_guards={"left": guard})
        start_poses = ik.poses(initial)
        waypoints = [ik.poses(target)]
        with patch.object(ik, "solve", return_value=target):
            failure = ik.check_path(waypoints, initial, start_poses)
            self.assertIsNone(ik.check_path(waypoints, initial, start_poses, check_self_collision=False))
        self.assertEqual(failure.reason, "self_collision")
        self.assertEqual(failure.collision_links, ("base", "distal"))
        self.assertEqual(failure.waypoint_index, 0)
        self.assertLess(failure.collision_clearance_m, 0)
        self.assertTrue(0 < failure.segment_fraction < 1)
        np.testing.assert_array_equal(initial, [-1., 0.])


if __name__ == "__main__":
    unittest.main()
