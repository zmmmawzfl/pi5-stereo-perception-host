"""Tests for pc.ros2.semantic_slam_node (no ROS runtime needed; FakeRos only)."""
from __future__ import annotations

import io
import importlib.util
import json
import math
import sys
import threading
import time
import types
import unittest
from collections import deque
from contextlib import redirect_stderr
from types import SimpleNamespace as NS
from unittest.mock import patch

from pathlib import Path

from pc.ros2 import semantic_slam_node as node

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Fake ROS 2 接口（只模拟节点用到的部分）
# ---------------------------------------------------------------------------
class FakeStamp:
    def __init__(self, sec=0, nanosec=0):
        self.sec = sec
        self.nanosec = nanosec


class FakeHeader:
    def __init__(self):
        self.frame_id = ""
        self.stamp = FakeStamp()


class FakeVec3:
    def __init__(self, x=0.0, y=0.0, z=0.0):
        self.x = x
        self.y = y
        self.z = z


class FakeQuat:
    def __init__(self, x=0.0, y=0.0, z=0.0, w=1.0):
        self.x = x
        self.y = y
        self.z = z
        self.w = w


class FakeOdometry:
    def __init__(self):
        self.header = FakeHeader()
        self.pose = NS(pose=NS(position=FakeVec3(), orientation=FakeQuat()))


class FakeImu:
    def __init__(self):
        self.header = FakeHeader()
        self.angular_velocity = FakeVec3()
        self.linear_acceleration = FakeVec3()


class FakeString:
    def __init__(self):
        self.data = ""


class FakeOccupancyGrid:
    def __init__(self):
        self.header = FakeHeader()
        self.info = NS(resolution=0.0, width=0, height=0,
                       origin=NS(position=FakeVec3(), orientation=FakeQuat()))
        self.data = []


class FakeTransformStamped:
    def __init__(self):
        self.header = FakeHeader()
        self.child_frame_id = ""
        self.transform = NS(translation=FakeVec3(), rotation=FakeQuat())


class FakePublisher:
    def __init__(self, topic):
        self.topic = topic
        self.messages = []

    def publish(self, msg):
        self.messages.append(msg)


class FakeSubscription:
    def __init__(self, msg_type, topic, callback, qos):
        self.msg_type = msg_type
        self.topic = topic
        self.callback = callback
        self.qos = qos


class FakeLogger:
    def __init__(self):
        self.infos = []
        self.warns = []

    def info(self, message):
        self.infos.append(message)

    def warn(self, message):
        self.warns.append(message)

    def warning(self, message):
        self.warns.append(message)


class FakeClock:
    def __init__(self, ros):
        self.ros = ros

    def now(self):
        return NS(nanoseconds=int(self.ros.clock_ns))


class FakeNode:
    def __init__(self, name, ros):
        self.name = name
        self.ros = ros
        self.publishers = []
        self.subscriptions = []
        self.destroyed = False
        self.logger = FakeLogger()
        self.clock = FakeClock(ros)

    def create_publisher(self, msg_type, topic, qos):
        pub = FakePublisher(topic)
        self.publishers.append(pub)
        self.ros.publishers.append(pub)
        return pub

    def create_subscription(self, msg_type, topic, callback, qos):
        sub = FakeSubscription(msg_type, topic, callback, qos)
        self.subscriptions.append(sub)
        self.ros.subscriptions.append(sub)
        return sub

    def get_clock(self):
        return self.clock

    def get_logger(self):
        return self.logger

    def destroy_node(self):
        self.destroyed = True


class FakeBroadcaster:
    def __init__(self, node, ros):
        self.node = node
        self.ros = ros
        self.transforms = []

    def sendTransform(self, msg):
        self.transforms.append(msg)
        self.ros.transforms.append(msg)


class FakeRclpy:
    def __init__(self, ros):
        self.ros = ros
        self.active = True
        self.init_calls = 0
        self.shutdown_calls = 0

    def init(self, args=None):
        self.init_calls += 1

    def ok(self):
        return self.active

    def shutdown(self):
        self.shutdown_calls += 1

    def spin_once(self, node, *, timeout_sec):
        self.ros.spin_count += 1
        if not self.ros.events:
            time.sleep(min(float(timeout_sec), 0.002))
            return
        topic, msg = self.ros.events.popleft()
        matches = [s for s in self.ros.subscriptions if s.topic == topic]
        for sub in matches:
            sub.callback(msg)
        self.ros.processed_count += 1


class FakeRos:
    def __init__(self):
        self.rclpy = FakeRclpy(self)
        self.Node = self.make_node
        self.Odometry = FakeOdometry
        self.Imu = FakeImu
        self.String = FakeString
        self.OccupancyGrid = FakeOccupancyGrid
        self.TransformStamped = FakeTransformStamped
        self.qos_profile_sensor_data = "sensor_qos"
        self.tf2_ros = NS(TransformBroadcaster=lambda n: FakeBroadcaster(n, self))
        self.nodes = []
        self.publishers = []
        self.subscriptions = []
        self.transforms = []
        self.events = deque()
        self.clock_ns = 0
        self.spin_count = 0
        self.processed_count = 0

    def make_node(self, name):
        n = FakeNode(name, self)
        self.nodes.append(n)
        return n

    def deliver(self, topic, msg):
        self.events.append((topic, msg))

    def publisher(self, topic):
        for pub in self.publishers:
            if pub.topic == topic:
                return pub
        raise AssertionError(f"未找到 publisher: {topic}")


def odom_msg(x, y, yaw, sec, nanosec=0):
    msg = FakeOdometry()
    msg.header.stamp = FakeStamp(sec, nanosec)
    msg.pose.pose.position = FakeVec3(x, y, 0.0)
    msg.pose.pose.orientation = FakeQuat(0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0))
    return msg


def imu_msg(gx, gy, gz, sec, ax=0.0, ay=0.0, az=9.8, nanosec=0):
    msg = FakeImu()
    msg.header.stamp = FakeStamp(sec, nanosec)
    msg.angular_velocity = FakeVec3(gx, gy, gz)
    msg.linear_acceleration = FakeVec3(ax, ay, az)
    return msg


def objects_msg(objects):
    msg = FakeString()
    msg.data = json.dumps({"pair_id": 1, "skew_ms": 0.0, "objects": objects})
    return msg


def obj_dict(x=0.2, y=0.1, z=2.0, cls="person", confidence=0.9, reliable=True, mad=0.02):
    return {
        "class": cls,
        "confidence": confidence,
        "bbox_2d": [100.0, 100.0, 200.0, 300.0],
        "center_3d": [x, y, z],
        "depth_m": z,
        "depth_mad_m": mad,
        "reliable": reliable,
    }


# ---------------------------------------------------------------------------
# 纯函数测试
# ---------------------------------------------------------------------------
class HelperTest(unittest.TestCase):
    def test_yaw_from_quaternion(self):
        self.assertAlmostEqual(node.yaw_from_quaternion(0.0, 0.0, 0.0, 1.0), 0.0)
        q = math.pi / 2.0
        self.assertAlmostEqual(node.yaw_from_quaternion(0.0, 0.0, math.sin(q / 2), math.cos(q / 2)), q)
        self.assertAlmostEqual(node.yaw_from_quaternion(0.0, 0.0, -math.sin(q / 2), math.cos(q / 2)), -q)
        # 非单位四元数内部归一化
        self.assertAlmostEqual(node.yaw_from_quaternion(0.0, 0.0, 2.0, 2.0), q)
        for args in [(0, 0, 0, 0), (float("nan"), 0, 0, 1), (0, 0, float("inf"), 1), (True, 0, 0, 1)]:
            with self.subTest(args=args):
                with self.assertRaises(ValueError):
                    node.yaw_from_quaternion(*args)

    def test_parse_odom(self):
        pose, stamp = node.parse_odom(odom_msg(1.5, -2.0, 0.3, 12, 500_000_000))
        self.assertAlmostEqual(pose.x, 1.5)
        self.assertAlmostEqual(pose.y, -2.0)
        self.assertAlmostEqual(pose.yaw, 0.3)
        self.assertAlmostEqual(stamp, 12.5)
        # 全零时间戳 -> None（由节点用节点时钟兜底）
        _, zero_stamp = node.parse_odom(odom_msg(0.0, 0.0, 0.0, 0, 0))
        self.assertIsNone(zero_stamp)
        bad = odom_msg(float("nan"), 0.0, 0.0, 1, 0)
        with self.assertRaises(ValueError):
            node.parse_odom(bad)
        bad2 = FakeOdometry()
        bad2.pose.pose.orientation = FakeQuat(0.0, 0.0, 0.0, 0.0)
        with self.assertRaises(ValueError):
            node.parse_odom(bad2)
        with self.assertRaises(ValueError):
            node.parse_odom(NS())

    def test_parse_imu(self):
        gyro, accel, stamp = node.parse_imu(imu_msg(0.1, -0.2, 0.3, 7, 0.5, -1.0, 9.7, 250_000_000))
        self.assertEqual(gyro, (0.1, -0.2, 0.3))
        self.assertEqual(accel, (0.5, -1.0, 9.7))
        self.assertAlmostEqual(stamp, 7.25)
        bad = imu_msg(0.0, 0.0, 0.0, 1)
        bad.linear_acceleration = FakeVec3(0.0, 0.0, float("inf"))
        with self.assertRaises(ValueError):
            node.parse_imu(bad)
        with self.assertRaises(ValueError):
            node.parse_imu(NS())

    def test_parse_objects_payload(self):
        objs = [obj_dict(), obj_dict(z=3.0, cls="chair")]
        payload = {"objects": objs}
        text = json.dumps(payload)
        for value in (payload, text, text.encode("utf-8"), {"objects": [objs[0], "bad", None]}):
            parsed = node.parse_objects_payload(value)
            self.assertTrue(all(isinstance(o, dict) for o in parsed))
            self.assertGreaterEqual(len(parsed), 1)
        self.assertEqual(node.parse_objects_payload({"objects": []}), [])
        bad_inputs = [
            "", "   ", b"\xff", "not json", "[]", "null", {"no_objects": []},
            {"objects": "bad"}, {"objects": None}, 123, None,
        ]
        for value in bad_inputs:
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    node.parse_objects_payload(value)

    def test_build_grid_message(self):
        class Grid:
            resolution = 0.05
            width = 4
            height = 3
            origin_x = -1.0
            origin_y = -2.0

            def occupancy(self):
                return [[-1, 0, 100, 0], [0, 0, 0, 0], [100, -1, 0, 0]]

        msg = node.build_grid_message(Grid(), frame_id="map", stamp_ns=1_500_000_000,
                                      msg_cls=FakeOccupancyGrid)
        self.assertEqual(msg.header.frame_id, "map")
        self.assertEqual((msg.header.stamp.sec, msg.header.stamp.nanosec), (1, 500_000_000))
        self.assertEqual((msg.info.resolution, msg.info.width, msg.info.height), (0.05, 4, 3))
        self.assertEqual((msg.info.origin.position.x, msg.info.origin.position.y), (-1.0, -2.0))
        self.assertEqual(msg.info.origin.orientation.w, 1.0)
        self.assertEqual(len(msg.data), 12)
        self.assertEqual(set(msg.data), {-1, 0, 100})
        for bad in ([[-1, 0]], [[200, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    node.build_grid_message(Grid(), frame_id="map", stamp_ns=0, msg_cls=FakeOccupancyGrid,
                                            occupancy=bad)
        with self.assertRaises(ValueError):
            node.build_grid_message(Grid(), frame_id="", stamp_ns=0, msg_cls=FakeOccupancyGrid)
        with self.assertRaises(ValueError):
            node.build_grid_message(Grid(), frame_id="map", stamp_ns=-1, msg_cls=FakeOccupancyGrid)

    def test_build_tf_message(self):
        from pc.semantic import Pose2D

        msg = node.build_tf_message(Pose2D(1.0, -2.0, 0.5), parent_frame="map", child_frame="odom",
                                    stamp_ns=2_000_000_000, msg_cls=FakeTransformStamped)
        self.assertEqual(msg.header.frame_id, "map")
        self.assertEqual(msg.child_frame_id, "odom")
        self.assertEqual((msg.header.stamp.sec, msg.header.stamp.nanosec), (2, 0))
        self.assertAlmostEqual(msg.transform.translation.x, 1.0)
        self.assertAlmostEqual(msg.transform.translation.y, -2.0)
        self.assertEqual(msg.transform.translation.z, 0.0)
        self.assertAlmostEqual(msg.transform.rotation.z, math.sin(0.25))
        self.assertAlmostEqual(msg.transform.rotation.w, math.cos(0.25))
        for bad_pose in (Pose2D(float("nan"), 0.0, 0.0), Pose2D(0.0, 0.0, float("inf"))):
            with self.assertRaises(ValueError):
                node.build_tf_message(bad_pose, parent_frame="map", child_frame="odom",
                                      stamp_ns=0, msg_cls=FakeTransformStamped)
        with self.assertRaises(ValueError):
            node.build_tf_message(Pose2D(), parent_frame=" ", child_frame="odom",
                                  stamp_ns=0, msg_cls=FakeTransformStamped)

    def test_build_state(self):
        snapshot = {
            "pose": {"x": 1.0, "y": 2.0, "yaw": 0.0},
            "odom_pose": {"x": 1.0, "y": 2.0, "yaw": 0.0},
            "map_to_odom": {"x": 0.0, "y": 0.0, "yaw": 0.0},
            "landmarks": [
                {"id": 0, "status": "static"}, {"id": 1, "status": "tentative"},
                {"id": 2, "status": "dynamic"}, {"id": 3, "status": "weird"},
            ],
            "stats": {"observations": 4},
        }
        state = node.build_state(
            snapshot, stamp_s=3.5, observe_count=2, skipped=1, invalid=2, errors=0,
            last_observe={"matched": 1}, grid_info={"occupied": 3},
        )
        self.assertEqual(state["landmarks"], {"total": 4, "static": 1, "tentative": 1, "dynamic": 1})
        self.assertEqual(state["stats"], {"observations": 4})
        self.assertEqual(state["observe_count"], 2)
        self.assertEqual(state["grid"], {"occupied": 3})
        self.assertEqual(state["last_observe"], {"matched": 1})
        json.dumps(state, allow_nan=False)
        empty = node.build_state({"landmarks": None}, stamp_s=0.0, observe_count=0, skipped=0,
                                 invalid=0, errors=0, last_observe=None)
        self.assertEqual(empty["landmarks"]["total"], 0)
        self.assertIsNone(empty["last_observe"])

    def test_cli_and_config(self):
        args = node.parse_args([])
        node.validate_args(args)
        self.assertEqual(args.objects_topic, "/stereo/objects")
        self.assertEqual(args.odom_topic, "/odom")
        self.assertEqual(args.imu_topic, "/imu/data")
        self.assertEqual(args.rate_hz, 5.0)
        self.assertTrue(args.use_imu)
        self.assertFalse(args.publish_map_to_odom)
        cfg = node.build_slam_config(args)
        self.assertEqual((cfg.camera_x, cfg.camera_y, cfg.camera_z), (0.0, 0.0, 0.0))
        self.assertTrue(cfg.use_imu)
        self.assertTrue(cfg.only_reliable)
        self.assertEqual((cfg.grid_resolution_m, cfg.landmark_radius_m, cfg.max_landmarks), (0.05, 0.15, 256))
        custom = node.parse_args([
            "--camera-x", "0.1", "--camera-y", "-0.2", "--camera-z", "0.3",
            "--camera-yaw", "0.4", "--camera-pitch", "-0.1", "--camera-roll", "0.05",
            "--imu-axis", "x", "--imu-sign", "-1", "--imu-yaw-weight", "0.5",
            "--imu-yaw-std", "0.01", "--dynamic-residual-m", "0.3",
            "--dynamic-confirm", "3", "--gate-chi2", "7.5", "--max-assoc-dist-m", "0.6",
            "--no-only-reliable", "--max-range-m", "4.5", "--landmark-radius-m", "0.2",
            "--grid-resolution-m", "0.1", "--max-landmarks", "32", "--no-imu",
        ])
        node.validate_args(custom)
        cfg2 = node.build_slam_config(custom)
        self.assertAlmostEqual(cfg2.camera_x, 0.1)
        self.assertAlmostEqual(cfg2.camera_y, -0.2)
        self.assertAlmostEqual(cfg2.camera_z, 0.3)
        self.assertAlmostEqual(cfg2.camera_yaw, 0.4)
        self.assertAlmostEqual(cfg2.camera_pitch, -0.1)
        self.assertAlmostEqual(cfg2.camera_roll, 0.05)
        self.assertEqual((cfg2.imu_axis, cfg2.imu_sign), ("x", -1.0))
        self.assertAlmostEqual(cfg2.imu_yaw_weight, 0.5)
        self.assertAlmostEqual(cfg2.imu_yaw_std, 0.01)
        self.assertAlmostEqual(cfg2.dynamic_residual_m, 0.3)
        self.assertEqual(cfg2.dynamic_confirm, 3)
        self.assertAlmostEqual(cfg2.gate_chi2, 7.5)
        self.assertAlmostEqual(cfg2.max_assoc_dist_m, 0.6)
        self.assertFalse(cfg2.only_reliable)
        self.assertAlmostEqual(cfg2.max_range_m, 4.5)
        self.assertAlmostEqual(cfg2.landmark_radius_m, 0.2)
        self.assertAlmostEqual(cfg2.grid_resolution_m, 0.1)
        self.assertEqual(cfg2.max_landmarks, 32)
        self.assertFalse(cfg2.use_imu)
        bad_cases = [
            ["--rate-hz", "0"], ["--rate-hz", "nan"], ["--max-range-m", "-1"],
            ["--max-landmarks", "0"], ["--max-landmarks", "-5"], ["--duration-s", "-1"],
            ["--stats-every", "nan"], ["--camera-x", "inf"], ["--objects-topic", "  "],
            ["--grid-resolution-m", "0"],
            ["--imu-sign", "0"], ["--imu-sign", "nan"], ["--imu-yaw-weight", "1.5"],
            ["--imu-yaw-std", "0"], ["--dynamic-residual-m", "0"],
            ["--dynamic-confirm", "0"], ["--gate-chi2", "-1"], ["--max-assoc-dist-m", "0"],
        ]
        for argv in bad_cases:
            with self.subTest(argv=argv):
                with self.assertRaises(ValueError):
                    node.validate_args(node.parse_args(argv))

    def test_main_bad_args_and_missing_ros(self):
        err = io.StringIO()
        with redirect_stderr(err):
            self.assertEqual(node.main(["--rate-hz", "0"]), 2)
        self.assertIn("参数错误", err.getvalue())
        err2 = io.StringIO()
        with patch.object(node, "_load_ros", side_effect=ImportError("no rclpy")), redirect_stderr(err2):
            self.assertEqual(node.main(["--duration-s", "0.01"]), 2)
        self.assertIn("需要 ROS", err2.getvalue())


# ---------------------------------------------------------------------------
# 节点循环测试（FakeRos）
# ---------------------------------------------------------------------------
class NodeLoopTest(unittest.TestCase):
    def setUp(self):
        self._ros = None
        self._thread = None
        self._stop = None
        self._result = {}
        self._nodes = []

    def tearDown(self):
        if self._ros is not None:
            self._ros.rclpy.active = False
        if self._stop is not None:
            self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self.assertFalse(self._thread.is_alive(), "节点线程未退出")

    def start_node(self, argv=()):
        ros = FakeRos()
        stop = threading.Event()
        result = {}
        args = node.parse_args(list(argv))
        node.validate_args(args)

        def worker():
            result["code"] = node.run(args, ros=ros, stop_event=stop)

        thread = threading.Thread(target=worker, name="semantic-slam-test", daemon=True)
        thread.start()
        self._ros, self._stop, self._thread, self._result = ros, stop, thread, result
        self.assertTrue(self._wait(lambda: len(ros.nodes) == 1 and len(ros.subscriptions) >= 2),
                        "节点未完成初始化")
        self.node = ros.nodes[0]
        return ros

    @staticmethod
    def _wait(predicate, timeout=3.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if predicate():
                return True
            time.sleep(0.003)
        return predicate()

    def wait_state(self, predicate=lambda s: True):
        state_pub = self._ros.publisher("/semantic/state")
        self.assertTrue(self._wait(lambda: bool(state_pub.messages) and predicate(
            json.loads(state_pub.messages[-1].data))), "state 未更新")
        return json.loads(state_pub.messages[-1].data)

    def deliver_and_wait(self, topic, msg, count=1):
        before = self._ros.processed_count
        self._ros.deliver(topic, msg)
        self.assertTrue(self._wait(lambda: self._ros.processed_count >= before + count),
                        f"{topic} 回调未处理")

    def set_clock(self, sec):
        self._ros.clock_ns = int(round(sec * 1e9))

    def test_odom_imu_objects_pipeline(self):
        ros = self.start_node(["--rate-hz", "5", "--stats-every", "0"])
        self.assertEqual([s.topic for s in self.node.subscriptions],
                         ["/odom", "/imu/data", "/stereo/objects"])
        self.set_clock(1.0)
        self.deliver_and_wait("/odom", odom_msg(0.0, 0.0, 0.0, 1, 0))
        self.deliver_and_wait("/imu/data", imu_msg(0.0, 0.0, 0.01, 1, 0))
        self.deliver_and_wait("/stereo/objects", objects_msg([obj_dict()]))
        state = self.wait_state(lambda s: s["observe_count"] == 1)
        self.assertEqual(state["stats"]["odom_updates"], 1)
        self.assertEqual(state["stats"]["imu_samples"], 1)
        self.assertEqual(state["stats"]["observations"], 1)
        self.assertEqual(state["landmarks"]["total"], 1)
        self.assertEqual(state["last_observe"]["created"], 1)
        self.assertEqual(state["grid"]["width"], 240)
        self.assertEqual(state["grid"]["height"], 240)
        self.assertEqual(state["grid"]["occupied"] + state["grid"]["free"] + state["grid"]["unknown"],
                         240 * 240)
        self.assertGreater(state["grid"]["occupied"], 0)

        lm_pub = ros.publisher("/semantic/landmarks")
        grid_pub = ros.publisher("/semantic/grid")
        self.assertEqual(len(lm_pub.messages), 1)
        self.assertEqual(len(grid_pub.messages), 1)
        snapshot = json.loads(lm_pub.messages[-1].data)
        self.assertEqual(set(snapshot), {"pose", "odom_pose", "map_to_odom", "landmarks", "stats"})
        self.assertEqual(len(snapshot["landmarks"]), 1)
        landmark = snapshot["landmarks"][0]
        self.assertEqual(landmark["class"], "person")
        # 光学系 (0.2, 0.1, 2.0) -> base (2.0, -0.2, -0.1)
        self.assertAlmostEqual(landmark["x"], 2.0, delta=0.15)
        self.assertAlmostEqual(landmark["y"], -0.2, delta=0.15)
        grid = grid_pub.messages[-1]
        self.assertEqual(grid.header.frame_id, "map")
        self.assertEqual((grid.info.resolution, grid.info.width, grid.info.height), (0.05, 240, 240))
        self.assertEqual((grid.info.origin.position.x, grid.info.origin.position.y), (-6.0, -6.0))
        self.assertEqual(len(grid.data), 240 * 240)
        self.assertTrue(set(grid.data) <= {-1, 0, 100})

    def test_rate_limit_skips_burst_then_observes(self):
        ros = self.start_node(["--rate-hz", "5", "--stats-every", "0"])
        self.set_clock(1.0)
        self.deliver_and_wait("/odom", odom_msg(0.0, 0.0, 0.0, 1, 0))
        self.deliver_and_wait("/stereo/objects", objects_msg([obj_dict()]))
        self.wait_state(lambda s: s["observe_count"] == 1)
        state_pub = ros.publisher("/semantic/state")
        self.assertEqual(len(state_pub.messages), 1)

        self.set_clock(1.05)  # 距上次 0.05s < 0.2s
        self.deliver_and_wait("/stereo/objects", objects_msg([obj_dict()]))
        self.assertEqual(len(state_pub.messages), 1)
        self.assertEqual(len(ros.publisher("/semantic/landmarks").messages), 1)

        self.set_clock(1.25)  # 0.25s >= 0.2s
        self.deliver_and_wait("/stereo/objects", objects_msg([obj_dict()]))
        state = self.wait_state(lambda s: s["observe_count"] == 2)
        self.assertEqual(state["skipped"], 1)
        self.assertEqual(len(ros.publisher("/semantic/landmarks").messages), 2)
        self.assertEqual(len(ros.publisher("/semantic/grid").messages), 2)
        self.assertEqual(state["last_observe"]["matched"], 1)

    def test_landmark_converges_along_trajectory(self):
        ros = self.start_node(["--rate-hz", "5", "--stats-every", "0"])
        # 第一次：机器人 (0,0,0) 看到 base (2,-0.2) -> map (2,-0.2)
        self.set_clock(1.0)
        self.deliver_and_wait("/odom", odom_msg(0.0, 0.0, 0.0, 1, 0))
        self.deliver_and_wait("/stereo/objects", objects_msg([obj_dict(x=0.2, z=2.0)]))
        state1 = self.wait_state(lambda s: s["observe_count"] == 1)
        self.assertEqual(state1["last_observe"]["created"], 1)
        # 第二次：机器人前进到 (0.5,0,0)，同一路标 base 相对变 (1.5,-0.2)
        self.set_clock(1.3)
        self.deliver_and_wait("/odom", odom_msg(0.5, 0.0, 0.0, 1, 300_000_000))
        self.deliver_and_wait("/stereo/objects", objects_msg([obj_dict(x=0.2, z=1.5)]))
        state2 = self.wait_state(lambda s: s["observe_count"] == 2)
        self.assertEqual(state2["landmarks"]["total"], 1)
        self.assertEqual(state2["last_observe"]["matched"], 1)
        snapshot = json.loads(ros.publisher("/semantic/landmarks").messages[-1].data)
        landmark = snapshot["landmarks"][0]
        self.assertAlmostEqual(landmark["x"], 2.0, delta=0.2)
        self.assertAlmostEqual(landmark["y"], -0.2, delta=0.2)
        self.assertEqual(landmark["status"], "static")
        self.assertAlmostEqual(snapshot["pose"]["x"], 0.5, delta=0.2)
        # 第三次同位置再看到 -> 路标保持稳定
        self.set_clock(1.6)
        self.deliver_and_wait("/odom", odom_msg(0.5, 0.0, 0.0, 1, 600_000_000))
        self.deliver_and_wait("/stereo/objects", objects_msg([obj_dict(x=0.2, z=1.5)]))
        state3 = self.wait_state(lambda s: s["observe_count"] == 3)
        self.assertEqual(state3["last_observe"]["matched"], 1)
        self.assertEqual(state3["landmarks"]["total"], 1)
        self.assertEqual(len(state3["last_observe"]["pose_correction"]), 3)
        self.assertTrue(all(math.isfinite(v) for v in state3["last_observe"]["pose_correction"]))

    def test_dynamic_object_excluded_from_grid(self):
        ros = self.start_node(["--rate-hz", "5", "--stats-every", "0"])
        self.set_clock(1.0)
        self.deliver_and_wait("/odom", odom_msg(0.0, 0.0, 0.0, 1, 0))
        self.deliver_and_wait("/stereo/objects", objects_msg([obj_dict(x=0.2, z=2.0)]))
        self.wait_state(lambda s: s["observe_count"] == 1)
        self.set_clock(1.3)
        self.deliver_and_wait("/stereo/objects", objects_msg([obj_dict(x=0.2, z=2.0)]))
        state = self.wait_state(lambda s: s["observe_count"] == 2)
        self.assertEqual(state["landmarks"]["static"], 1)
        self.assertGreater(state["grid"]["occupied"], 0)
        # 物体跳到 y=+0.4 => base y = -0.4? 需让 base y 从 -0.2 变到 +0.4（x_o=-0.4 -> base y=+0.4）
        self.set_clock(1.6)
        self.deliver_and_wait("/stereo/objects", objects_msg([obj_dict(x=-0.4, z=2.0)]))
        self.wait_state(lambda s: s["observe_count"] == 3)
        self.set_clock(1.9)
        self.deliver_and_wait("/stereo/objects", objects_msg([obj_dict(x=-0.4, z=2.0)]))
        state = self.wait_state(lambda s: s["observe_count"] == 4)
        self.assertEqual(state["landmarks"]["dynamic"], 1)
        self.assertEqual(state["landmarks"]["static"], 0)
        self.assertEqual(state["grid"]["occupied"], 0)
        self.assertGreaterEqual(state["last_observe"]["dynamic"], 1)
        snapshot = json.loads(ros.publisher("/semantic/landmarks").messages[-1].data)
        self.assertEqual(snapshot["landmarks"][0]["status"], "dynamic")

    def test_invalid_messages_are_counted_and_do_not_crash(self):
        ros = self.start_node(["--rate-hz", "5", "--stats-every", "0"])
        self.set_clock(1.0)
        bad_odom = odom_msg(float("nan"), 0.0, 0.0, 1, 0)
        self.deliver_and_wait("/odom", bad_odom)
        bad_imu = imu_msg(0.0, 0.0, 0.0, 1)
        bad_imu.linear_acceleration = FakeVec3(float("inf"), 0.0, 0.0)
        self.deliver_and_wait("/imu/data", bad_imu)
        bad_objects = FakeString()
        bad_objects.data = "{bad json"
        self.deliver_and_wait("/stereo/objects", bad_objects)
        self.deliver_and_wait("/odom", odom_msg(0.2, 0.1, 0.0, 1, 0))
        self.deliver_and_wait("/stereo/objects", objects_msg([obj_dict()]))
        state = self.wait_state(lambda s: s["observe_count"] == 1)
        self.assertEqual(state["invalid"], 3)
        self.assertEqual(state["stats"]["odom_updates"], 1)
        self.assertEqual(state["stats"]["imu_samples"], 0)
        self.assertAlmostEqual(state["odom_pose"]["x"], 0.2)

    def test_no_imu_flag_skips_imu_subscription(self):
        ros = self.start_node(["--no-imu", "--stats-every", "0"])
        self.assertEqual([s.topic for s in self.node.subscriptions], ["/odom", "/stereo/objects"])
        self.set_clock(2.0)
        self.deliver_and_wait("/odom", odom_msg(0.0, 0.0, 0.0, 2, 0))
        self.deliver_and_wait("/stereo/objects", objects_msg([obj_dict()]))
        state = self.wait_state(lambda s: s["observe_count"] == 1)
        self.assertEqual(state["stats"]["imu_samples"], 0)

    def test_publish_map_to_odom_tf(self):
        ros = self.start_node(["--publish-map-to-odom", "--map-frame", "world", "--odom-frame", "odom_x",
                               "--stats-every", "0"])
        self.set_clock(1.0)
        self.deliver_and_wait("/odom", odom_msg(0.0, 0.0, 0.0, 1, 0))
        self.deliver_and_wait("/stereo/objects", objects_msg([obj_dict()]))
        self.wait_state(lambda s: s["observe_count"] == 1)
        self.assertEqual(len(ros.transforms), 1)
        tf = ros.transforms[0]
        self.assertEqual(tf.header.frame_id, "world")
        self.assertEqual(tf.child_frame_id, "odom_x")
        self.assertEqual((tf.header.stamp.sec, tf.header.stamp.nanosec), (1, 0))
        self.assertTrue(math.isfinite(tf.transform.translation.x))
        self.assertAlmostEqual(tf.transform.rotation.z ** 2 + tf.transform.rotation.w ** 2, 1.0, places=6)

    def test_map_to_odom_tf_disabled_by_default(self):
        ros = self.start_node(["--stats-every", "0"])
        self.set_clock(1.0)
        self.deliver_and_wait("/odom", odom_msg(0.0, 0.0, 0.0, 1, 0))
        self.deliver_and_wait("/stereo/objects", objects_msg([obj_dict()]))
        self.wait_state(lambda s: s["observe_count"] == 1)
        self.assertEqual(ros.transforms, [])

    def test_duration_exits_cleanly(self):
        ros = self.start_node(["--duration-s", "0.05", "--stats-every", "0"])
        self.assertTrue(self._wait(lambda: not self._thread.is_alive(), timeout=3.0))
        self.assertEqual(self._result.get("code"), 0)
        self.assertTrue(self.node.destroyed)
        self.assertEqual(ros.rclpy.shutdown_calls, 1)
        self.assertEqual(ros.rclpy.init_calls, 1)

    def test_camera_extrinsic_applied(self):
        ros = self.start_node(["--camera-y", "0.5", "--stats-every", "0"])
        self.set_clock(1.0)
        self.deliver_and_wait("/odom", odom_msg(0.0, 0.0, 0.0, 1, 0))
        self.deliver_and_wait("/stereo/objects", objects_msg([obj_dict(x=0.2, z=2.0)]))
        state = self.wait_state(lambda s: s["observe_count"] == 1)
        self.assertEqual(state["landmarks"]["total"], 1)
        snapshot = json.loads(ros.publisher("/semantic/landmarks").messages[-1].data)
        lm = snapshot["landmarks"][0]
        # base y = -x_o + camera_y = -0.2 + 0.5 = 0.3
        self.assertAlmostEqual(lm["x"], 2.0, delta=0.15)
        self.assertAlmostEqual(lm["y"], 0.3, delta=0.15)

    def test_unreliable_object_rejected_by_default(self):
        ros = self.start_node(["--stats-every", "0"])
        self.set_clock(1.0)
        self.deliver_and_wait("/odom", odom_msg(0.0, 0.0, 0.0, 1, 0))
        self.deliver_and_wait("/stereo/objects", objects_msg([obj_dict(reliable=False)]))
        state = self.wait_state(lambda s: s["observe_count"] == 1)
        self.assertEqual(state["landmarks"]["total"], 0)
        self.assertEqual(state["last_observe"]["rejected"], 1)


class _FakeLaunchConfiguration:
    def __init__(self, name):
        self.name = name

    def perform(self, context):
        return context[self.name]


class _FakeDeclareLaunchArgument:
    def __init__(self, name, default_value=None, **kwargs):
        self.name = name
        self.default_value = default_value
        self.kwargs = kwargs


class _FakeExecuteProcess:
    def __init__(self, cmd=None, output=None, **kwargs):
        self.cmd = cmd
        self.output = output
        self.kwargs = kwargs


class _FakeOpaqueFunction:
    def __init__(self, function):
        self.function = function


class _FakeLaunchDescription:
    def __init__(self, entities):
        self.entities = list(entities)


class LaunchFileTest(unittest.TestCase):
    """Exercise ros2/launch/semantic_slam.launch.py without a ROS 2 install."""

    LAUNCH_PATH = ROOT / "ros2" / "launch" / "semantic_slam.launch.py"

    def _load(self):
        launch_mod = types.ModuleType("launch")
        launch_mod.LaunchDescription = _FakeLaunchDescription
        actions_mod = types.ModuleType("launch.actions")
        actions_mod.DeclareLaunchArgument = _FakeDeclareLaunchArgument
        actions_mod.ExecuteProcess = _FakeExecuteProcess
        actions_mod.OpaqueFunction = _FakeOpaqueFunction
        subs_mod = types.ModuleType("launch.substitutions")
        subs_mod.LaunchConfiguration = _FakeLaunchConfiguration
        stubs = {"launch": launch_mod, "launch.actions": actions_mod, "launch.substitutions": subs_mod}
        with patch.dict(sys.modules, stubs):
            spec = importlib.util.spec_from_file_location("semantic_launch_under_test", self.LAUNCH_PATH)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
        return module

    def _context(self, module):
        desc = module.generate_launch_description()
        declared = {
            e.name: e.default_value for e in desc.entities
            if isinstance(e, _FakeDeclareLaunchArgument)
        }
        opaque = [e for e in desc.entities if isinstance(e, _FakeOpaqueFunction)]
        self.assertEqual(len(opaque), 1)
        return declared, opaque[0]

    def test_defaults(self):
        module = self._load()
        declared, opaque = self._context(module)
        self.assertEqual(declared["objects_topic"], "/stereo/objects")
        self.assertEqual(declared["odom_topic"], "/odom")
        self.assertEqual(declared["imu_topic"], "/imu/data")
        self.assertEqual(declared["rate_hz"], "5.0")
        self.assertEqual(declared["use_imu"], "true")
        self.assertEqual(declared["publish_map_to_odom"], "false")
        self.assertEqual(declared["camera_x"], "0.0")
        self.assertEqual(declared["imu_axis"], "z")
        actions = opaque.function(dict(declared))
        self.assertEqual(len(actions), 1)
        proc = actions[0]
        self.assertIsInstance(proc, _FakeExecuteProcess)
        cmd = proc.cmd
        self.assertIn("pc.ros2.semantic_slam_node", cmd)
        for flag in ("--objects-topic", "--odom-topic", "--imu-topic", "--rate-hz",
                     "--camera-x", "--imu-axis", "--imu-sign", "--imu-yaw-weight",
                     "--dynamic-residual-m", "--gate-chi2", "--max-assoc-dist-m"):
            self.assertIn(flag, cmd)
        self.assertNotIn("--no-imu", cmd)
        self.assertNotIn("--no-only-reliable", cmd)
        self.assertNotIn("--publish-map-to-odom", cmd)

    def test_flags_forwarded(self):
        module = self._load()
        declared, opaque = self._context(module)
        ctx = dict(declared)
        ctx.update({
            "use_imu": "false", "publish_map_to_odom": "true", "only_reliable": "false",
            "camera_x": "0.12", "camera_z": "0.03", "rate_hz": "10",
            "imu_axis": "x", "imu_sign": "-1", "imu_yaw_weight": "0.4",
        })
        cmd = opaque.function(ctx)[0].cmd
        self.assertIn("--no-imu", cmd)
        self.assertIn("--publish-map-to-odom", cmd)
        self.assertIn("--no-only-reliable", cmd)
        for flag, val in (("--camera-x", "0.12"), ("--camera-z", "0.03"), ("--rate-hz", "10"),
                          ("--imu-axis", "x"), ("--imu-sign", "-1"), ("--imu-yaw-weight", "0.4")):
            self.assertEqual(cmd[cmd.index(flag) + 1], val)

    def test_bad_bool_rejected(self):
        module = self._load()
        declared, opaque = self._context(module)
        for key in ("use_imu", "publish_map_to_odom", "only_reliable"):
            ctx = dict(declared)
            ctx[key] = "maybe"
            with self.subTest(key=key):
                with self.assertRaises(ValueError):
                    opaque.function(ctx)


if __name__ == "__main__":
    unittest.main()
