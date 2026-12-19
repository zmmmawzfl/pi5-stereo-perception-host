import unittest
from types import SimpleNamespace

import numpy as np


def _cloud_msg(points):
    arr = np.asarray(points, dtype=np.float32)
    fields = [SimpleNamespace(name=n, offset=i * 4) for i, n in enumerate("xyz")]
    return SimpleNamespace(
        header=SimpleNamespace(frame_id="camera_left_optical"),
        fields=fields,
        point_step=12,
        data=arr.tobytes(),
    )


class CheckNav2CostmapTest(unittest.TestCase):
    def test_import_without_ros(self):
        from tools import check_nav2_costmap as tool
        self.assertTrue(callable(tool.main))
        self.assertTrue(callable(tool.summarize_cloud))
        self.assertTrue(callable(tool.summarize_costmap))

    def test_help_exits_before_ros_import(self):
        from tools import check_nav2_costmap as tool
        with self.assertRaises(SystemExit) as ctx:
            tool.main(["--help"])
        self.assertEqual(ctx.exception.code, 0)

    def test_summarize_cloud(self):
        from tools import check_nav2_costmap as tool
        s = tool.summarize_cloud(_cloud_msg([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]))
        self.assertEqual(s["frame"], "camera_left_optical")
        self.assertEqual(s["points"], 2)
        self.assertEqual(s["x"], (1.0, 4.0))
        self.assertEqual(s["y"], (2.0, 5.0))
        self.assertEqual(s["z"], (3.0, 6.0))
        empty = tool.summarize_cloud(
            SimpleNamespace(header=SimpleNamespace(frame_id="x"),
                            fields=[SimpleNamespace(name=n, offset=i * 4)
                                    for i, n in enumerate("xyz")],
                            point_step=12, data=b""))
        self.assertEqual(empty["points"], 0)

    def test_summarize_costmap(self):
        from tools import check_nav2_costmap as tool
        info = SimpleNamespace(
            width=4, height=4, resolution=0.5,
            origin=SimpleNamespace(
                position=SimpleNamespace(x=-1.0, y=-1.0),
                orientation=SimpleNamespace(z=0.0, w=1.0)))
        data = [-1, 0, 1, 50,
                99, 100, 0, 0,
                0, 0, 0, 0,
                0, 0, 0, 0]
        msg = SimpleNamespace(header=SimpleNamespace(frame_id="odom"),
                              info=info, data=data)
        s = tool.summarize_costmap(msg)
        self.assertEqual(s["free"], 11)
        self.assertEqual(s["unknown"], 1)
        self.assertEqual(s["lethal"], 1)
        self.assertEqual(s["inscribed"], 1)
        self.assertEqual(s["inflated"], 2)
        self.assertEqual(s["occupied"], 3)
        self.assertAlmostEqual(s["x"][0], -0.75)
        self.assertAlmostEqual(s["x"][1], 0.75)
        self.assertAlmostEqual(s["y"][0], -0.75)
        self.assertAlmostEqual(s["y"][1], -0.25)

    def test_format_report(self):
        from tools import check_nav2_costmap as tool
        text = tool.format_report(None, None)
        self.assertIn("CLOUD: none", text)
        self.assertIn("GRID: none", text)

    def test_parse_args_defaults(self):
        from tools import check_nav2_costmap as tool

        args = tool.parse_args([])
        self.assertEqual(args.cloud_topic, "/stereo/obstacle_points")
        self.assertEqual(args.costmap_topic, "/local_costmap/costmap")
        self.assertEqual(args.duration, 8.0)
        self.assertFalse(args.expect_occupied)
        self.assertTrue(tool.parse_args(["--expect-occupied"]).expect_occupied)

    def test_parse_args_rejects_bad_values(self):
        import io
        from contextlib import redirect_stderr

        from tools import check_nav2_costmap as tool

        cases = [
            ["--duration", "0"], ["--duration", "-1"], ["--duration", "nan"],
            ["--duration", "inf"], ["--cloud-topic", ""], ["--cloud-topic", "   "],
            ["--costmap-topic", ""],
        ]
        for argv in cases:
            with self.subTest(argv=argv):
                with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as cm:
                    tool.parse_args(argv)
                self.assertEqual(cm.exception.code, 2)
                with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as cm:
                    tool.main(argv)
                self.assertEqual(cm.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
