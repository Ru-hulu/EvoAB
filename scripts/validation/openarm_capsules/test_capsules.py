import unittest

import numpy as np

from capsules import Capsule, check_path, clearance, fit_capsule, segment_distance


class CapsuleTests(unittest.TestCase):
    def test_crossing_segments(self):
        a, b, c, d = np.array([[-1, 0, 0], [1, 0, 0], [0, -1, 0], [0, 1, 0]])
        self.assertAlmostEqual(segment_distance(a, b, c, d), 0)

    def test_parallel_and_point_segments(self):
        a, b, c, d = np.array([[0, 0, 0], [2, 0, 0], [1, 3, 0], [3, 3, 0]])
        self.assertAlmostEqual(segment_distance(a, b, c, d), 3)
        self.assertAlmostEqual(segment_distance(a, b, c, c), 3)

    def test_capsule_encloses_fit_vertices(self):
        vertices = np.array([[0, 1, 0], [0, -1, 0], [4, 1, 0], [4, -1, 0]])
        capsule = fit_capsule("test", vertices)
        for point in vertices:
            self.assertLessEqual(
                segment_distance(capsule.start, capsule.end, point, point),
                capsule.radius + 1e-12,
            )

    def test_intermediate_collision_with_clear_endpoints(self):
        def capsules_at(q):
            left, right = np.array([q[0], 0, 0]), np.zeros(3)
            return [Capsule("left", left, left, .1)], [Capsule("right", right, right, .1)]

        self.assertAlmostEqual(clearance(*capsules_at([-1]))[0], .8)
        self.assertAlmostEqual(clearance(*capsules_at([1]))[0], .8)
        result = check_path([-1], [1], capsules_at, margin_m=.02, intervals=26)
        self.assertFalse(result["safe"])
        self.assertAlmostEqual(result["clearance_m"], -.2)
        self.assertEqual(result["pair"], ("left", "right"))


if __name__ == "__main__":
    unittest.main()
