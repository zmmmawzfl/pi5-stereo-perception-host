"""Guard the camera body/optical frame contract used by ROS 2."""
import unittest
from pathlib import Path

import numpy as np

from pc.ros2.frames import (
    BODY_TO_OPTICAL_QUATERNION,
    CAMERA_BODY_FRAME,
    CAMERA_OPTICAL_FRAME,
    OPTICAL_TO_BODY_QUATERNION,
    optical_static_args,
)
from shared.config import load_config


ROOT = Path(__file__).resolve().parents[1]


def _quaternion_matrix(quaternion) -> np.ndarray:
    """Return the active rotation matrix for an (x, y, z, w) quaternion."""
    x, y, z, w = quaternion
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


class CameraFramesTest(unittest.TestCase):
    def test_named_frames_are_distinct(self):
        self.assertNotEqual(CAMERA_BODY_FRAME, CAMERA_OPTICAL_FRAME)
        self.assertEqual(CAMERA_BODY_FRAME, "camera_left")
        self.assertEqual(CAMERA_OPTICAL_FRAME, "camera_left_optical")

    def test_quaternion_rotates_body_into_optical(self):
        self.assertAlmostEqual(float(np.linalg.norm(BODY_TO_OPTICAL_QUATERNION)), 1.0)
        rotation = _quaternion_matrix(BODY_TO_OPTICAL_QUATERNION)
        # body x forward -> optical z forward
        np.testing.assert_allclose(rotation @ [1, 0, 0], [0, 0, 1], atol=1e-12)
        # body y left -> optical -x (right is +x)
        np.testing.assert_allclose(rotation @ [0, 1, 0], [-1, 0, 0], atol=1e-12)
        # body z up -> optical -y (down is +y)
        np.testing.assert_allclose(rotation @ [0, 0, 1], [0, -1, 0], atol=1e-12)

    def test_static_args_use_quaternion_form(self):
        args = optical_static_args()
        self.assertEqual(args[:7], ["0", "0", "0", "-0.5", "0.5", "-0.5", "0.5"])
        self.assertEqual(args[-2:], [CAMERA_BODY_FRAME, CAMERA_OPTICAL_FRAME])

    def test_static_rotation_is_the_inverse(self):
        body_to_optical = _quaternion_matrix(BODY_TO_OPTICAL_QUATERNION)
        optical_to_body = _quaternion_matrix(OPTICAL_TO_BODY_QUATERNION)
        np.testing.assert_allclose(body_to_optical @ optical_to_body, np.eye(3), atol=1e-12)
        # optical z forward -> body x forward; optical x right -> body -y; optical y down -> body -z
        np.testing.assert_allclose(optical_to_body @ [0, 0, 1], [1, 0, 0], atol=1e-12)
        np.testing.assert_allclose(optical_to_body @ [1, 0, 0], [0, -1, 0], atol=1e-12)
        np.testing.assert_allclose(optical_to_body @ [0, 1, 0], [0, 0, -1], atol=1e-12)

    def test_defaults_use_the_optical_frame(self):
        self.assertEqual(
            load_config(ROOT / "configs/default.yaml").pointcloud.frame_id,
            CAMERA_OPTICAL_FRAME,
        )
        self.assertIn(
            f"frame_id: {CAMERA_OPTICAL_FRAME}",
            (ROOT / "ros2/config/rtabmap.yaml").read_text(encoding="utf-8"),
        )


if __name__ == "__main__":
    unittest.main()
