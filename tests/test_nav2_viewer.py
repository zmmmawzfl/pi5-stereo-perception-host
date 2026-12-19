"""tools.nav2_viewer 的纯函数测试（不需要 ROS 2 环境）。"""
import base64
import math
import struct
import types
import unittest

import numpy as np

from tools import nav2_viewer as viewer


def _pc2(points, *, point_step=16, big_endian=False, extra_offset=12):
    endian = ">" if big_endian else "<"
    fields = [
        types.SimpleNamespace(name="x", offset=0, datatype=7),
        types.SimpleNamespace(name="y", offset=4, datatype=7),
        types.SimpleNamespace(name="z", offset=8, datatype=7),
        types.SimpleNamespace(name="intensity", offset=extra_offset, datatype=7),
    ]
    chunks = []
    for x, y, z in points:
        chunks.append(
            struct.pack(endian + "ffff", x, y, z, 0.0)
        )
    return types.SimpleNamespace(
        fields=fields,
        point_step=point_step,
        width=len(points),
        height=1,
        data=bytearray(b"".join(chunks)),
        is_bigendian=big_endian,
    )


class Nav2ViewerHelpersTests(unittest.TestCase):
    def test_quat_to_yaw(self):
        self.assertAlmostEqual(viewer.quat_to_yaw(0.0, 0.0, 0.0, 1.0), 0.0)
        s = math.sin(math.pi / 4)
        self.assertAlmostEqual(viewer.quat_to_yaw(0.0, 0.0, s, s), math.pi / 2)
        # 非单位四元数归一化
        self.assertAlmostEqual(viewer.quat_to_yaw(0.0, 0.0, 2 * s, 2 * s), math.pi / 2)
        self.assertEqual(viewer.quat_to_yaw(0.0, 0.0, 0.0, 0.0), 0.0)
        self.assertEqual(viewer.quat_to_yaw(float("nan"), 0.0, 0.0, 1.0), 0.0)

    def test_optical_to_base_mapping(self):
        pts = np.array([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]])
        base = viewer.optical_to_base_points(pts)
        np.testing.assert_allclose(base[0], [3.0, -1.0, -2.0])
        np.testing.assert_allclose(base[1], [0.0, 0.0, 0.0])

    def test_base_to_world_rotation_and_translation(self):
        base = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        out = viewer.base_to_world_xy(base, (2.0, 3.0, math.pi / 2))
        self.assertAlmostEqual(out[0][0], 2.0, places=3)
        self.assertAlmostEqual(out[0][1], 4.0, places=3)
        self.assertAlmostEqual(out[1][0], 1.0, places=3)
        self.assertAlmostEqual(out[1][1], 3.0, places=3)

    def test_pointcloud2_parse_offsets_and_big_endian(self):
        msg = _pc2([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])  # point_step=16
        base, total, raw = viewer.pointcloud2_to_base_xyz(msg, max_points=10)
        self.assertEqual((total, raw), (2, 2))
        np.testing.assert_allclose(base[0], [3.0, -1.0, -2.0])
        np.testing.assert_allclose(base[1], [6.0, -4.0, -5.0])
        msg_be = _pc2([[1.0, 2.0, 3.0]], big_endian=True)
        base_be, total_be, _ = viewer.pointcloud2_to_base_xyz(msg_be)
        self.assertEqual(total_be, 1)
        np.testing.assert_allclose(base_be[0], [3.0, -1.0, -2.0])

    def test_pointcloud2_filters_nonfinite_and_downsamples(self):
        msg = _pc2([[float("nan"), 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 2.0]], point_step=16)
        base, total, raw = viewer.pointcloud2_to_base_xyz(msg, max_points=1)
        self.assertEqual((total, raw), (2, 3))
        self.assertEqual(len(base), 1)
        self.assertEqual(viewer.pointcloud2_to_base_xyz(_pc2([]))[1], 0)

    def test_pointcloud2_rejects_bad_schema(self):
        msg = _pc2([[1.0, 2.0, 3.0]])
        msg.fields = [f for f in msg.fields if f.name != "z"]
        with self.assertRaises(ValueError):
            viewer.pointcloud2_to_base_xyz(msg)
        msg = _pc2([[1.0, 2.0, 3.0]])
        msg.fields[0].offset = 20
        with self.assertRaises(ValueError):
            viewer.pointcloud2_to_base_xyz(msg)

    def test_grid_payload_and_counts(self):
        payload = viewer.grid_to_payload(
            [-1, 0, 50, 100], 2, 2, 0.05, -6.0, -6.0, 0.0, "map", version=12.5
        )
        self.assertEqual(payload["width"], 2)
        self.assertEqual(payload["height"], 2)
        self.assertEqual(payload["version"], 12.5)
        raw = np.frombuffer(base64.b64decode(payload["data"]), dtype=np.int8)
        np.testing.assert_array_equal(raw, np.array([-1, 0, 50, 100], dtype=np.int8))
        counts = viewer.grid_counts(raw)
        self.assertEqual(counts["unknown"], 1)
        self.assertEqual(counts["free"], 1)
        self.assertEqual(counts["inflated"], 1)
        self.assertEqual(counts["lethal"], 1)
        self.assertEqual(counts["occ_ge_50"], 2)
        with self.assertRaises(ValueError):
            viewer.grid_to_payload([0, 0, 0], 2, 2, 0.05, 0, 0, 0, "map")

    def test_parse_args_validation(self):
        args = viewer.parse_args(["--host", "127.0.0.1", "--port", "8091"])
        self.assertEqual(args.host, "127.0.0.1")
        self.assertEqual(args.port, 8091)
        with self.assertRaises(SystemExit):
            viewer.parse_args(["--port", "0"])
        with self.assertRaises(SystemExit):
            viewer.parse_args(["--host", " "])

    def test_state_snapshot_shape_without_ros(self):
        class FakeLock:
            def __enter__(self): return self
            def __exit__(self, *a): return False
        v = object.__new__(viewer.Nav2Viewer)
        v.lock = FakeLock()
        v.pose = (1.0, 2.0, 0.0)
        v.odom_seen = True
        v.cmd = {"linear": 0.1, "angular": 0.0}
        v.goal = None
        v.global_plan = []
        v.local_plan = []
        v.cloud_base = np.array([[3.0, -1.0, -2.0]])
        v.cloud_total = 1
        v.cloud_raw_count = 1
        v.map_payload = {"width": 2, "height": 2, "data": "abc", "version": 1.0}
        v.local_costmap = None
        v.costmap_counts = {}
        s = v.state_snapshot()
        self.assertEqual(s["obstacles"], [[4.0, 1.0]])
        self.assertTrue(s["odom_seen"])
        self.assertNotIn("data", s["map"])
        self.assertEqual(v.map_snapshot()["data"], "abc")


if __name__ == "__main__":
    unittest.main()
