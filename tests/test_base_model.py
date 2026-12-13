import math
import unittest

from pc.ros2.base_model import Pose2D, clamp_twist, integrate, watchdog_stale, wrap_angle


class BaseModelTest(unittest.TestCase):
    def test_straight_line(self):
        pose = integrate(Pose2D(0.0, 0.0, math.pi / 2), 1.0, 0.0, 2.0)
        self.assertAlmostEqual(pose.x, 0.0)
        self.assertAlmostEqual(pose.y, 2.0)
        self.assertAlmostEqual(pose.yaw, math.pi / 2)

    def test_pure_rotation(self):
        pose = integrate(Pose2D(), 0.0, math.pi, 0.5)
        self.assertAlmostEqual(pose.x, 0.0)
        self.assertAlmostEqual(pose.y, 0.0)
        self.assertAlmostEqual(pose.yaw, math.pi / 2)

    def test_arc_ends_at_expected_pose(self):
        pose = integrate(Pose2D(), 1.0, 1.0, math.pi / 2)
        self.assertAlmostEqual(pose.x, 1.0)
        self.assertAlmostEqual(pose.y, 1.0)
        self.assertAlmostEqual(pose.yaw, math.pi / 2)

    def test_non_positive_dt_is_noop(self):
        pose = Pose2D(1.0, 2.0, 0.3)
        self.assertEqual(integrate(pose, 1.0, 1.0, 0.0), pose)

    def test_clamp_twist(self):
        self.assertEqual(clamp_twist(2.0, -3.0, 0.6, 1.5), (0.6, -1.5))
        self.assertEqual(clamp_twist(-0.2, 0.1, 0.6, 1.5), (-0.2, 0.1))

    def test_wrap_angle(self):
        self.assertAlmostEqual(wrap_angle(3 * math.pi / 2), -math.pi / 2)
        self.assertAlmostEqual(wrap_angle(-math.pi), -math.pi)

    def test_watchdog(self):
        self.assertTrue(watchdog_stale(10.0, None, 0.5))
        self.assertTrue(watchdog_stale(10.0, 9.0, 0.5))
        self.assertFalse(watchdog_stale(10.0, 9.8, 0.5))
        self.assertFalse(watchdog_stale(10.0, None, 0.0))


if __name__ == "__main__":
    unittest.main()
