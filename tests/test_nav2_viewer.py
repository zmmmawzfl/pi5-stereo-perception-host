"""tools.nav2_viewer 的纯函数测试（不需要 ROS 2 环境）。"""
import base64
import json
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


class SemanticLayerTests(unittest.TestCase):
    def _viewer(self):
        class FakeLock:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        class Logger:
            def __init__(self):
                self.warns = []

            def warn(self, message):
                self.warns.append(message)

        class Node:
            def __init__(self):
                self.logger = Logger()

            def get_logger(self):
                return self.logger

        v = object.__new__(viewer.Nav2Viewer)
        v.lock = FakeLock()
        v.node = Node()
        v.semantic_grid = None
        v.semantic_counts = {}
        v.semantic_state = None
        v.semantic_landmarks = []
        return v

    @staticmethod
    def _grid_msg(data, width=2, height=2, resolution=0.05, ox=-6.0, oy=-6.0, frame="map"):
        return types.SimpleNamespace(
            data=data,
            info=types.SimpleNamespace(
                width=width, height=height, resolution=resolution,
                origin=types.SimpleNamespace(
                    position=types.SimpleNamespace(x=ox, y=oy, z=0.0),
                    orientation=types.SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0),
                ),
            ),
            header=types.SimpleNamespace(frame_id=frame),
        )

    @staticmethod
    def _str_msg(payload):
        return types.SimpleNamespace(data=payload if isinstance(payload, str) else json.dumps(payload))

    def test_semantic_snapshot_default(self):
        v = self._viewer()
        snap = v.semantic_snapshot()
        self.assertIsNone(snap["grid"])
        self.assertIsNone(snap["state"])
        self.assertEqual(snap["landmarks"], [])
        self.assertEqual(snap["counts"], {})
        json.dumps(snap)

    def test_on_semantic_grid(self):
        v = self._viewer()
        v._on_semantic_grid(self._grid_msg([-1, 0, 100, 0]))
        snap = v.semantic_snapshot()
        self.assertIsNotNone(snap["grid"])
        self.assertEqual(snap["grid"]["width"], 2)
        self.assertEqual(snap["grid"]["frame_id"], "map")
        self.assertEqual(snap["counts"], {"total": 4, "unknown": 1, "free": 2, "occupied": 1})
        raw = np.frombuffer(base64.b64decode(snap["grid"]["data"]), dtype=np.int8)
        np.testing.assert_array_equal(raw, np.array([-1, 0, 100, 0], dtype=np.int8))
        # 坏数据不覆盖已有快照，只记警告
        v._on_semantic_grid(self._grid_msg([1, 2, 3]))
        self.assertEqual(len(v.node.get_logger().warns), 1)
        self.assertEqual(v.semantic_snapshot()["counts"]["occupied"], 1)

    def test_on_semantic_state(self):
        v = self._viewer()
        payload = {"pose": {"x": 1.0, "y": 2.0, "yaw": 0.0}, "landmarks": {"static": 2}}
        v._on_semantic_state(self._str_msg(payload))
        self.assertEqual(v.semantic_snapshot()["state"], payload)
        v._on_semantic_state(self._str_msg("{bad"))
        self.assertEqual(v.semantic_snapshot()["state"], payload)
        v._on_semantic_state(self._str_msg("[1,2]"))
        self.assertEqual(v.semantic_snapshot()["state"], payload)
        self.assertEqual(len(v.node.get_logger().warns), 2)

    def test_on_semantic_landmarks_filters_and_sanitizes(self):
        v = self._viewer()
        snapshot = {
            "landmarks": [
                {"id": 0, "class": "person", "x": 2.0, "y": -0.2, "status": "static",
                 "observations": 3, "confidence": 0.95},
                {"id": 1, "class": "chair", "x": float("nan"), "y": 0.0, "status": "tentative"},
                {"id": "bad", "class": "thing", "x": 1.23456, "y": -3.45678, "status": "dynamic",
                 "observations": "x", "confidence": "bad"},
                "not-a-dict",
            ]
        }
        v._on_semantic_landmarks(self._str_msg(snapshot))
        lms = v.semantic_snapshot()["landmarks"]
        self.assertEqual(len(lms), 2)
        self.assertEqual(lms[0]["class"], "person")
        self.assertEqual(lms[0]["status"], "static")
        self.assertEqual(lms[1]["id"], -1)
        self.assertEqual(lms[1]["x"], 1.2346)
        self.assertEqual(lms[1]["y"], -3.4568)
        self.assertEqual(lms[1]["observations"], 0)
        self.assertEqual(lms[1]["confidence"], 0.0)
        # 坏 JSON 保留旧值
        v._on_semantic_landmarks(self._str_msg("not json"))
        self.assertEqual(len(v.semantic_snapshot()["landmarks"]), 2)
        self.assertEqual(len(v.node.get_logger().warns), 1)


if __name__ == "__main__":
    unittest.main()
