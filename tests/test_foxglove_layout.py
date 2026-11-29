"""Guard the native Studio layout contract without needing a ROS graph or a browser."""
import json
import math
import unittest
from pathlib import Path

from shared.config import load_config


ROOT = Path(__file__).resolve().parents[1]


class FoxgloveLayoutTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        layout_path = ROOT / "ros2/config/stereo_foxglove_layout.json"
        cls.layout = json.loads(layout_path.read_text(encoding="utf-8"))
        cls.panel = cls.layout["configById"][cls.layout["layout"]]
        cls.cloud = load_config(ROOT / "configs/default.yaml").pointcloud

    def test_native_panel_uses_opaque_packed_rgb_on_the_ros_topic(self):
        self.assertEqual(self.layout["layout"].split("!", 1)[0], "3D")
        self.assertEqual(self.layout["userNodes"], {})
        self.assertEqual(self.panel["followTf"], self.cloud.frame_id)
        self.assertEqual(self.panel["followMode"], "follow-pose")
        settings = self.panel["topics"][self.cloud.cloud_topic]
        self.assertTrue(settings["visible"])
        # UI calls this BGR (packed); "rgba" would use the zero high byte as alpha.
        self.assertEqual((settings["colorMode"], settings["colorField"]), ("rgb", "rgb"))
        self.assertEqual(settings["explicitAlpha"], 1)

    def test_view_starts_at_left_optical_frame_looking_forward(self):
        camera = self.panel["cameraState"]
        self.assertTrue(camera["perspective"])
        self.assertGreater(camera["near"], 0)
        self.assertGreater(camera["far"], self.cloud.max_depth_m)
        # Studio 1.87 CameraStateSettings: a +Z-up orbit, angles in degrees.
        phi = math.radians(camera["phi"])
        theta = -math.radians(camera["thetaOffset"])
        forward = (-math.sin(phi) * math.sin(theta), math.sin(phi) * math.cos(theta), -math.cos(phi))
        eye = [c - camera["distance"] * v for c, v in zip(camera["targetOffset"], forward)]
        self.assertLess(math.dist(eye, (0, 0, 0)), camera["near"])
        self.assertGreater(forward[2], 0.99)  # camera +Z is forward
        self.assertGreater(math.cos(theta), 0.99)  # camera +X is screen-right
        self.assertLess(math.cos(theta) * math.cos(phi), -0.99)  # camera +Y is screen-down


if __name__ == "__main__":
    unittest.main()
