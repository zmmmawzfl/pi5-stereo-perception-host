"""Tests for pc.ros2.imu_node (no ROS/Pi needed; ZMQ loopback only)."""
from __future__ import annotations

import io
import json
import math
import threading
import time
import unittest
from contextlib import redirect_stderr

from pc.ros2 import imu_node as node


class FakeTime:
    def __init__(self, sec=0, nanosec=0):
        self.sec = sec
        self.nanosec = nanosec


class FakeVec:
    def __init__(self):
        self.x = 0.0
        self.y = 0.0
        self.z = 0.0


class FakeHeader:
    def __init__(self):
        self.frame_id = ""
        self.stamp = None


class FakeImu:
    def __init__(self):
        self.header = FakeHeader()
        self.orientation = FakeVec()
        self.angular_velocity = FakeVec()
        self.linear_acceleration = FakeVec()
        self.orientation_covariance = [0.0] * 9
        self.angular_velocity_covariance = [0.0] * 9
        self.linear_acceleration_covariance = [0.0] * 9


class FakePublisher:
    def __init__(self, msg_type, topic, qos):
        self.msg_type = msg_type
        self.topic = topic
        self.qos = qos
        self.messages = []

    def publish(self, msg):
        self.messages.append(msg)


class FakeRclpy:
    def __init__(self):
        self.ok_ = True
        self.init_calls = 0
        self.shutdown_calls = 0

    def init(self, args=None):
        self.init_calls += 1

    def ok(self):
        return self.ok_

    def shutdown(self):
        self.shutdown_calls += 1


class FakeNode:
    def __init__(self, name, ros):
        self.name = name
        self.ros = ros
        self.publishers = []
        self.destroyed = False

    def create_publisher(self, msg_type, topic, qos):
        pub = FakePublisher(msg_type, topic, qos)
        self.publishers.append(pub)
        self.ros.publishers.append(pub)
        return pub

    def destroy_node(self):
        self.destroyed = True


class FakeRos:
    def __init__(self):
        self.rclpy = FakeRclpy()
        self.Imu = FakeImu
        self.Time = FakeTime
        self.qos_profile_sensor_data = "sensor_qos"
        self.publishers = []
        self.nodes = []
        self.Node = self._make_node

    def _make_node(self, name):
        n = FakeNode(name, self)
        self.nodes.append(n)
        return n


def make_sample(**overrides):
    data = {
        "v": 1,
        "type": "imu",
        "seq": 16,
        "t_ns": 1_000_000_000,
        "sensor_ts": 1234,
        "accel": [1.0, -2.0, 9.5],
        "gyro": [0.01, -0.02, 0.03],
        "temp_c": 21.5,
        "source": "icm45686",
        "odr_hz": 3200.0,
    }
    data.update(overrides)
    return data


class ParseTest(unittest.TestCase):
    def test_valid_bytes_str_dict(self):
        data = make_sample()
        for payload in (json.dumps(data).encode("utf-8"), json.dumps(data), data):
            s = node.parse_imu_message(payload)
            self.assertEqual(s.seq, 16)
            self.assertEqual(s.t_ns, 1_000_000_000)
            self.assertEqual(s.sensor_ts, 1234)
            self.assertEqual(s.accel, (1.0, -2.0, 9.5))
            self.assertEqual(s.gyro, (0.01, -0.02, 0.03))
            self.assertEqual(s.temp_c, 21.5)
            self.assertEqual(s.source, "icm45686")
            self.assertEqual(s.odr_hz, 3200.0)

    def test_optional_fields_may_be_null_or_missing(self):
        data = make_sample()
        data.pop("sensor_ts")
        data.pop("temp_c")
        s = node.parse_imu_message(data)
        self.assertIsNone(s.sensor_ts)
        self.assertIsNone(s.temp_c)
        data2 = make_sample(sensor_ts=None, temp_c=None)
        s2 = node.parse_imu_message(data2)
        self.assertIsNone(s2.sensor_ts)
        self.assertIsNone(s2.temp_c)

    def test_extra_fields_ignored(self):
        s = node.parse_imu_message(make_sample(extra="x", stride=16))
        self.assertEqual(s.seq, 16)

    def test_rejects_bad_json_and_types(self):
        bad = [
            b"not json", b"\xff\xfe", "[]", "null", 123,
            make_sample(v=2), make_sample(v=True), make_sample(type="imu2"),
            make_sample(seq=-1), make_sample(seq=True), make_sample(seq=1.5),
            make_sample(t_ns=0), make_sample(t_ns=None),
            make_sample(sensor_ts=-1), make_sample(sensor_ts=65536),
            make_sample(temp_c="21"), make_sample(temp_c=True),
            make_sample(source=""), make_sample(source=3),
            make_sample(odr_hz=0), make_sample(odr_hz=float("nan")),
            make_sample(accel=[1, 2]), make_sample(accel=[1, 2, 3, 4]),
            make_sample(accel=[1, 2, float("inf")]),
            make_sample(accel=[1, True, 3]),
            make_sample(gyro=[1, 2, "3"]), make_sample(gyro=None),
        ]
        for payload in bad:
            with self.subTest(payload=payload):
                with self.assertRaises(ValueError):
                    node.parse_imu_message(payload)


class StampAndMsgTest(unittest.TestCase):
    def setUp(self):
        self.sample = node.parse_imu_message(make_sample())

    def test_stamp_sources(self):
        self.assertEqual(node.stamp_ns_for(self.sample, "receive", 5_000_000_123), 5_000_000_123)
        self.assertEqual(node.stamp_ns_for(self.sample, "pi", 5_000_000_123), 1_000_000_000)
        with self.assertRaises(ValueError):
            node.stamp_ns_for(self.sample, "other", 1)

    def test_split_ns(self):
        self.assertEqual(node._split_ns(1_234_567_890), (1, 234_567_890))
        with self.assertRaises(ValueError):
            node._split_ns(-1)

    def test_covariance(self):
        for got, exp in zip(node.covariance_from_std(0.1), [0.01, 0, 0, 0, 0.01, 0, 0, 0, 0.01]):
            self.assertAlmostEqual(got, exp)
        self.assertEqual(node.covariance_from_std(0.0), [0.0] * 9)
        with self.assertRaises(ValueError):
            node.covariance_from_std(-0.1)
        with self.assertRaises(ValueError):
            node.covariance_from_std(float("nan"))

    def test_build_imu_msg_fields_and_covariance(self):
        msg = node.build_imu_msg(
            self.sample, frame_id="imu_link", stamp_ns=2_500_000_500,
            accel_std=0.2, gyro_std=0.02,
            imu_cls=FakeImu, time_cls=FakeTime,
        )
        self.assertEqual(msg.header.frame_id, "imu_link")
        self.assertEqual((msg.header.stamp.sec, msg.header.stamp.nanosec), (2, 500_000_500))
        self.assertEqual((msg.orientation.x, msg.orientation.y, msg.orientation.z, msg.orientation.w),
                         (0.0, 0.0, 0.0, 1.0))
        self.assertEqual(msg.orientation_covariance, [-1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        self.assertEqual((msg.linear_acceleration.x, msg.linear_acceleration.y, msg.linear_acceleration.z),
                         (1.0, -2.0, 9.5))
        self.assertEqual((msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z),
                         (0.01, -0.02, 0.03))
        for got, exp in zip(msg.linear_acceleration_covariance, [0.04, 0, 0, 0, 0.04, 0, 0, 0, 0.04]):
            self.assertAlmostEqual(got, exp)
        for got, exp in zip(msg.angular_velocity_covariance, [0.0004, 0, 0, 0, 0.0004, 0, 0, 0, 0.0004]):
            self.assertAlmostEqual(got, exp)

    def test_build_imu_msg_rejects_empty_frame(self):
        with self.assertRaises(ValueError):
            node.build_imu_msg(self.sample, frame_id="", stamp_ns=1,
                               accel_std=0.1, gyro_std=0.01,
                               imu_cls=FakeImu, time_cls=FakeTime)


class CliTest(unittest.TestCase):
    def test_defaults(self):
        args = node.parse_args([])
        self.assertEqual(args.endpoint, node.DEFAULT_ENDPOINT)
        self.assertEqual(args.topic, "/imu/data")
        self.assertEqual(args.frame_id, "imu_link")
        self.assertEqual(args.stamp_source, "receive")
        self.assertEqual(args.duration_s, 0.0)
        node.validate_args(args)

    def test_validate_rejects_bad_values(self):
        cases = [
            ["--endpoint", ""],
            ["--topic", "  "],
            ["--frame-id", ""],
            ["--accel-std", "-0.1"],
            ["--accel-std", "nan"],
            ["--gyro-std", "-1"],
            ["--stats-every", "-1"],
            ["--duration-s", "-1"],
        ]
        for argv in cases:
            with self.subTest(argv=argv):
                with self.assertRaises(ValueError):
                    node.validate_args(node.parse_args(argv))

    def test_parse_rejects_unknown_stamp_source(self):
        with self.assertRaises(SystemExit):
            node.parse_args(["--stamp-source", "bad"])

    def test_main_bad_args_returns_2(self):
        err = io.StringIO()
        with redirect_stderr(err):
            self.assertEqual(node.main(["--endpoint", "", "--duration-s", "0"]), 2)
        self.assertIn("参数错误", err.getvalue())


class LoopbackTest(unittest.TestCase):
    def test_loopback_publishes_valid_and_skips_bad(self):
        import zmq
        ctx = zmq.Context()
        pub = ctx.socket(zmq.PUB)
        port = pub.bind_to_random_port("tcp://127.0.0.1")
        endpoint = f"tcp://127.0.0.1:{port}"
        ros = FakeRos()
        args = node.parse_args(["--endpoint", endpoint, "--duration-s", "1.0",
                                "--stats-every", "0", "--accel-std", "0.2",
                                "--gyro-std", "0.03"])
        result = {}
        err = io.StringIO()

        def worker():
            with redirect_stderr(err):
                result["code"] = node.run(args, ros=ros)

        t = threading.Thread(target=worker, daemon=True)
        t.start()
        try:
            time.sleep(0.35)  # ZMQ PUB/SUB slow-joiner handshake
            pub.send_string(json.dumps(make_sample(seq=0, t_ns=100, accel=[1, 2, 3], gyro=[0.1, 0.2, 0.3])))
            pub.send_string("bad json")
            pub.send_string(json.dumps(make_sample(seq=16, t_ns=200, accel=[4, 5, 6], gyro=[0.4, 0.5, 0.6])))
            pub.send_string(json.dumps(make_sample(v=2)))
            t.join(3.0)
        finally:
            pub.close(linger=0)
            ctx.term()
        self.assertFalse(t.is_alive(), "imu_node 未在 duration 内退出")
        self.assertEqual(result.get("code"), 0)
        self.assertEqual(len(ros.publishers), 1)
        p = ros.publishers[0]
        self.assertEqual(p.topic, "/imu/data")
        self.assertEqual(p.qos, "sensor_qos")
        self.assertEqual(len(p.messages), 2, err.getvalue())
        self.assertEqual((p.messages[0].header.frame_id, p.messages[1].header.frame_id),
                         ("imu_link", "imu_link"))
        self.assertEqual(p.messages[0].linear_acceleration.x, 1.0)
        self.assertEqual(p.messages[0].linear_acceleration.z, 3.0)
        self.assertEqual(p.messages[1].angular_velocity.y, 0.5)
        self.assertGreater(p.messages[0].header.stamp.sec, 0)
        self.assertEqual(len(ros.nodes), 1)
        self.assertTrue(ros.nodes[0].destroyed)
        self.assertEqual(ros.rclpy.init_calls, 1)
        self.assertEqual(ros.rclpy.shutdown_calls, 1)
        self.assertIn("final", err.getvalue())
        self.assertIn("invalid", err.getvalue())

    def test_loopback_pi_stamp_source(self):
        import zmq
        ctx = zmq.Context()
        pub = ctx.socket(zmq.PUB)
        port = pub.bind_to_random_port("tcp://127.0.0.1")
        endpoint = f"tcp://127.0.0.1:{port}"
        ros = FakeRos()
        args = node.parse_args(["--endpoint", endpoint, "--duration-s", "0.8",
                                "--stats-every", "0", "--stamp-source", "pi"])
        result = {}
        t = threading.Thread(target=lambda: result.setdefault(
            "code", node.run(args, ros=ros)), daemon=True)
        with redirect_stderr(io.StringIO()):
            t.start()
            try:
                time.sleep(0.35)
                pub.send_string(json.dumps(make_sample(t_ns=7_000_000_123)))
                t.join(2.5)
            finally:
                pub.close(linger=0)
                ctx.term()
        self.assertFalse(t.is_alive())
        self.assertEqual(result.get("code"), 0)
        msgs = ros.publishers[0].messages
        self.assertEqual(len(msgs), 1)
        self.assertEqual((msgs[0].header.stamp.sec, msgs[0].header.stamp.nanosec),
                         (7, 123))

    def test_no_messages_exits_cleanly(self):
        import zmq
        # Reserve an endpoint no publisher uses.
        probe = zmq.Context()
        s = probe.socket(zmq.PUB)
        port = s.bind_to_random_port("tcp://127.0.0.1")
        endpoint = f"tcp://127.0.0.1:{port}"
        s.close(linger=0)
        probe.term()
        ros = FakeRos()
        args = node.parse_args(["--endpoint", endpoint, "--duration-s", "0.25",
                                "--stats-every", "0"])
        err = io.StringIO()
        with redirect_stderr(err):
            code = node.run(args, ros=ros)
        self.assertEqual(code, 0)
        self.assertEqual(len(ros.publishers[0].messages), 0)
        self.assertIn("未收到任何 IMU 消息", err.getvalue())

    def test_stop_event_exits(self):
        import zmq
        ctx = zmq.Context()
        pub = ctx.socket(zmq.PUB)
        port = pub.bind_to_random_port("tcp://127.0.0.1")
        endpoint = f"tcp://127.0.0.1:{port}"
        ros = FakeRos()
        stop = threading.Event()
        args = node.parse_args(["--endpoint", endpoint, "--duration-s", "0",
                                "--stats-every", "0"])
        result = {}
        with redirect_stderr(io.StringIO()):
            t = threading.Thread(target=lambda: result.setdefault(
                "code", node.run(args, ros=ros, stop_event=stop)), daemon=True)
            t.start()
            time.sleep(0.15)
            stop.set()
            t.join(2.0)
            pub.close(linger=0)
            ctx.term()
        self.assertFalse(t.is_alive())
        self.assertEqual(result.get("code"), 0)


if __name__ == "__main__":
    unittest.main()
