"""Tests for pc.ros2.imu_node (no ROS/Pi needed; ZMQ loopback only)."""
from __future__ import annotations

import io
import json
import math
import threading
import time
import unittest
from contextlib import redirect_stderr
from pathlib import Path

from pc.imu.attitude import gravity_direction_body, quaternion_to_rpy, rpy_to_quaternion
from pc.ros2 import imu_node as node

ROOT = Path(__file__).resolve().parents[1]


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


def static_accel(roll, pitch):
    """Accelerometer reading at rest for a tilted, non-moving IMU."""
    q = rpy_to_quaternion(roll, pitch, 0.0)
    return [9.80665 * v for v in gravity_direction_body(q)]


def run_loopback(argv, samples, *, send_sleep=0.001, join_s=4.0):
    """Publish samples from a local ZMQ PUB socket and run the node once."""
    import zmq
    ctx = zmq.Context()
    pub = ctx.socket(zmq.PUB)
    port = pub.bind_to_random_port("tcp://127.0.0.1")
    endpoint = f"tcp://127.0.0.1:{port}"
    ros = FakeRos()
    args = node.parse_args(list(argv) + ["--endpoint", endpoint])
    node.validate_args(args)
    result = {}
    err = io.StringIO()

    def worker():
        with redirect_stderr(err):
            result["code"] = node.run(args, ros=ros)

    t = threading.Thread(target=worker, daemon=True)
    t.start()
    try:
        time.sleep(0.35)  # ZMQ PUB/SUB slow-joiner handshake
        for payload in samples:
            pub.send_string(json.dumps(payload))
            if send_sleep:
                time.sleep(send_sleep)
        t.join(join_s)
    finally:
        pub.close(linger=0)
        ctx.term()
    return ros, result.get("code"), err.getvalue(), t.is_alive()


def final_stats(stderr_text):
    marker = "[imu_node] final "
    idx = stderr_text.index(marker) + len(marker)
    return json.loads(stderr_text[idx:].splitlines()[0])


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


class AttitudeCliTest(unittest.TestCase):
    def test_new_flags_default_off(self):
        args = node.parse_args([])
        self.assertFalse(args.estimate_orientation)
        self.assertFalse(args.remove_gyro_bias)
        self.assertEqual(args.calibrate_bias_s, 0.0)
        self.assertEqual(args.attitude_gain, 0.1)
        self.assertEqual(args.bias_tau_s, 10.0)
        node.validate_args(args)

    def test_new_flags_parse(self):
        args = node.parse_args([
            "--estimate-orientation", "--remove-gyro-bias",
            "--calibrate-bias-s", "1.5", "--attitude-gain", "0.5", "--bias-tau-s", "0",
        ])
        self.assertTrue(args.estimate_orientation)
        self.assertTrue(args.remove_gyro_bias)
        self.assertEqual(args.calibrate_bias_s, 1.5)
        self.assertEqual(args.attitude_gain, 0.5)
        self.assertEqual(args.bias_tau_s, 0.0)
        node.validate_args(args)

    def test_validate_rejects_bad_attitude_values(self):
        cases = [
            ["--calibrate-bias-s", "-0.1", "--estimate-orientation"],
            ["--calibrate-bias-s", "nan", "--estimate-orientation"],
            ["--attitude-gain", "-0.1"],
            ["--attitude-gain", "nan"],
            ["--attitude-gain", "inf"],
            ["--bias-tau-s", "-1"],
            ["--bias-tau-s", "inf"],
            ["--calibrate-bias-s", "1.0"],  # needs estimator enabled
        ]
        for argv in cases:
            with self.subTest(argv=argv):
                with self.assertRaises(ValueError):
                    node.validate_args(node.parse_args(argv))

    def test_calibrate_allowed_with_estimate_or_remove(self):
        for argv in (
            ["--calibrate-bias-s", "1.0", "--estimate-orientation"],
            ["--calibrate-bias-s", "1.0", "--remove-gyro-bias"],
        ):
            with self.subTest(argv=argv):
                node.validate_args(node.parse_args(argv))

    def test_main_bad_attitude_args_returns_2(self):
        for argv in (["--calibrate-bias-s", "1.0"], ["--attitude-gain", "-1"]):
            with self.subTest(argv=argv):
                err = io.StringIO()
                with redirect_stderr(err):
                    self.assertEqual(node.main(argv), 2)
                self.assertIn("参数错误", err.getvalue())

    def test_default_stats_keep_legacy_fields_only(self):
        stats = {
            "received": 2, "published": 2, "invalid": 0,
            "first_seq": 16, "last_seq": 32,
            "rx_hz": 12.3, "pub_hz": 12.3, "elapsed_s": 0.25,
        }
        self.assertEqual(
            list(node._stats_snapshot(stats)),
            ["received", "published", "invalid", "first_seq", "last_seq",
             "rx_hz", "pub_hz", "elapsed_s"],
        )


class BuildAttitudeMsgTest(unittest.TestCase):
    def setUp(self):
        self.sample = node.parse_imu_message(
            make_sample(accel=[0.5, -0.25, 9.7], gyro=[0.05, -0.03, 0.02])
        )

    def test_default_path_still_marks_orientation_unavailable(self):
        msg = node.build_imu_msg(
            self.sample, frame_id="imu_link", stamp_ns=1,
            accel_std=0.1, gyro_std=0.01, imu_cls=FakeImu, time_cls=FakeTime,
        )
        self.assertEqual(
            (msg.orientation.x, msg.orientation.y, msg.orientation.z, msg.orientation.w),
            (0.0, 0.0, 0.0, 1.0),
        )
        self.assertEqual(
            msg.orientation_covariance,
            [-1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        )
        self.assertEqual(
            (msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z),
            self.sample.gyro,
        )

    def test_estimated_orientation_normalized_with_covariance(self):
        q = rpy_to_quaternion(0.2, -0.1, 0.3)
        cov = [0.01, 0.0, 0.0, 0.0, 0.01, 0.0, 0.0, 0.0, 0.04]
        msg = node.build_imu_msg(
            self.sample, frame_id="imu_link", stamp_ns=1,
            accel_std=0.1, gyro_std=0.01, imu_cls=FakeImu, time_cls=FakeTime,
            orientation=tuple(2.0 * v for v in q), orientation_covariance=cov,
        )
        got = (msg.orientation.x, msg.orientation.y, msg.orientation.z, msg.orientation.w)
        self.assertAlmostEqual(sum(v * v for v in got), 1.0, places=12)
        roll, pitch, yaw = quaternion_to_rpy(got)
        self.assertAlmostEqual(roll, 0.2, places=9)
        self.assertAlmostEqual(pitch, -0.1, places=9)
        self.assertAlmostEqual(yaw, 0.3, places=9)
        self.assertEqual(msg.orientation_covariance, cov)
        # Raw accel/gyro stay raw even when orientation is estimated.
        self.assertEqual(
            (msg.linear_acceleration.x, msg.linear_acceleration.y, msg.linear_acceleration.z),
            (0.5, -0.25, 9.7),
        )
        self.assertEqual(
            (msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z),
            (0.05, -0.03, 0.02),
        )

    def test_debiased_angular_velocity_keeps_orientation_unavailable(self):
        msg = node.build_imu_msg(
            self.sample, frame_id="imu_link", stamp_ns=1,
            accel_std=0.1, gyro_std=0.01, imu_cls=FakeImu, time_cls=FakeTime,
            angular_velocity=(0.0, 0.0, 0.0),
        )
        self.assertEqual(msg.orientation_covariance[0], -1.0)
        self.assertEqual(
            (msg.orientation.x, msg.orientation.y, msg.orientation.z, msg.orientation.w),
            (0.0, 0.0, 0.0, 1.0),
        )
        self.assertEqual(
            (msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z),
            (0.0, 0.0, 0.0),
        )
        self.assertEqual(
            (msg.linear_acceleration.x, msg.linear_acceleration.y, msg.linear_acceleration.z),
            (0.5, -0.25, 9.7),
        )

    def test_build_rejects_bad_orientation_and_rate(self):
        bad_kwargs = [
            {"orientation": (1.0, 2.0, 3.0)},
            {"orientation": (1.0, 2.0, 3.0, 4.0)},  # covariance missing
            {"orientation": (0.0, 0.0, 0.0, 0.0), "orientation_covariance": [0.0] * 9},
            {"orientation": (float("nan"), 0.0, 0.0, 1.0),
             "orientation_covariance": [0.0] * 9},
            {"orientation": (0.0, 0.0, 0.0, 1.0), "orientation_covariance": [0.0] * 8},
            {"orientation": (0.0, 0.0, 0.0, 1.0),
             "orientation_covariance": [float("inf")] + [0.0] * 8},
            {"angular_velocity": (1.0, 2.0)},
            {"angular_velocity": (float("nan"), 0.0, 0.0)},
        ]
        for kwargs in bad_kwargs:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    node.build_imu_msg(
                        self.sample, frame_id="imu_link", stamp_ns=1,
                        accel_std=0.1, gyro_std=0.01,
                        imu_cls=FakeImu, time_cls=FakeTime, **kwargs,
                    )


class LoopbackAttitudeTest(unittest.TestCase):
    def _samples(self, count, roll=0.2, pitch=-0.1, gyro=(0.05, -0.03, 0.02)):
        accel = [round(v, 9) for v in static_accel(roll, pitch)]
        out = []
        for i in range(count):
            out.append(make_sample(
                seq=16 + i * 16,
                t_ns=1_000_000_000 + i * 5_000_000,
                accel=accel,
                gyro=list(gyro),
            ))
        return out

    def test_estimate_orientation_publishes_unit_quat_and_cov(self):
        samples = self._samples(80)
        ros, code, err, alive = run_loopback(
            ["--estimate-orientation", "--calibrate-bias-s", "0.25",
             "--bias-tau-s", "0", "--duration-s", "1.0", "--stats-every", "0"],
            samples,
        )
        self.assertFalse(alive, err)
        self.assertEqual(code, 0)
        msgs = ros.publishers[0].messages
        self.assertGreaterEqual(len(msgs), 60, err)
        last = msgs[-1]
        q = (last.orientation.x, last.orientation.y, last.orientation.z, last.orientation.w)
        self.assertAlmostEqual(sum(v * v for v in q), 1.0, places=9)
        roll, pitch, yaw = quaternion_to_rpy(q)
        self.assertAlmostEqual(roll, 0.2, delta=0.02)
        self.assertAlmostEqual(pitch, -0.1, delta=0.02)
        self.assertAlmostEqual(yaw, 0.0, delta=0.02)
        cov = last.orientation_covariance
        self.assertNotEqual(cov[0], -1.0)
        for i in (0, 4, 8):
            self.assertGreater(cov[i], 0.0)
        for i in (1, 2, 3, 5, 6, 7):
            self.assertEqual(cov[i], 0.0)
        # Without --remove-gyro-bias, published rates stay raw.
        self.assertAlmostEqual(last.angular_velocity.x, 0.05, places=9)
        self.assertAlmostEqual(last.angular_velocity.y, -0.03, places=9)
        self.assertAlmostEqual(last.angular_velocity.z, 0.02, places=9)
        raw_accel = static_accel(0.2, -0.1)
        self.assertAlmostEqual(last.linear_acceleration.x, raw_accel[0], places=6)
        self.assertAlmostEqual(last.linear_acceleration.z, raw_accel[2], places=6)
        self.assertIn("attitude=orientation", err)
        snap = final_stats(err)
        self.assertTrue(snap["estimating"])
        self.assertFalse(snap["calibrating"])
        for got, exp in zip(snap["gyro_bias"], [0.05, -0.03, 0.02]):
            self.assertAlmostEqual(got, exp, delta=1e-4)

    def test_remove_gyro_bias_with_calibration_subtracts_bias(self):
        samples = self._samples(80)
        ros, code, err, alive = run_loopback(
            ["--estimate-orientation", "--remove-gyro-bias",
             "--calibrate-bias-s", "0.25", "--bias-tau-s", "0",
             "--duration-s", "1.0", "--stats-every", "0"],
            samples,
        )
        self.assertFalse(alive, err)
        self.assertEqual(code, 0)
        msgs = ros.publishers[0].messages
        self.assertGreaterEqual(len(msgs), 60, err)
        last = msgs[-1]
        for got in (last.angular_velocity.x, last.angular_velocity.y, last.angular_velocity.z):
            self.assertAlmostEqual(got, 0.0, delta=1e-6)
        q = (last.orientation.x, last.orientation.y, last.orientation.z, last.orientation.w)
        self.assertAlmostEqual(sum(v * v for v in q), 1.0, places=9)
        self.assertNotEqual(last.orientation_covariance[0], -1.0)
        raw_accel = static_accel(0.2, -0.1)
        self.assertAlmostEqual(last.linear_acceleration.x, raw_accel[0], places=6)
        snap = final_stats(err)
        for got, exp in zip(snap["gyro_bias"], [0.05, -0.03, 0.02]):
            self.assertAlmostEqual(got, exp, delta=1e-4)
        self.assertIn("attitude=orientation+remove-gyro-bias", err)

    def test_remove_gyro_bias_alone_keeps_orientation_unavailable(self):
        samples = self._samples(80, roll=0.0, pitch=0.0)
        ros, code, err, alive = run_loopback(
            ["--remove-gyro-bias", "--calibrate-bias-s", "0.25",
             "--bias-tau-s", "0", "--duration-s", "1.0", "--stats-every", "0"],
            samples,
        )
        self.assertFalse(alive, err)
        self.assertEqual(code, 0)
        msgs = ros.publishers[0].messages
        self.assertGreaterEqual(len(msgs), 60, err)
        last = msgs[-1]
        self.assertEqual(last.orientation_covariance[0], -1.0)
        self.assertEqual(
            (last.orientation.x, last.orientation.y, last.orientation.z, last.orientation.w),
            (0.0, 0.0, 0.0, 1.0),
        )
        for got in (last.angular_velocity.x, last.angular_velocity.y, last.angular_velocity.z):
            self.assertAlmostEqual(got, 0.0, delta=1e-6)
        snap = final_stats(err)
        for got, exp in zip(snap["gyro_bias"], [0.05, -0.03, 0.02]):
            self.assertAlmostEqual(got, exp, delta=1e-4)
        self.assertIn("attitude=remove-gyro-bias", err)

    def test_no_samples_with_estimate_orientation_unchanged(self):
        import zmq
        probe = zmq.Context()
        s = probe.socket(zmq.PUB)
        port = s.bind_to_random_port("tcp://127.0.0.1")
        endpoint = f"tcp://127.0.0.1:{port}"
        s.close(linger=0)
        probe.term()
        ros = FakeRos()
        args = node.parse_args([
            "--endpoint", endpoint, "--duration-s", "0.25",
            "--stats-every", "0", "--estimate-orientation",
        ])
        node.validate_args(args)
        err = io.StringIO()
        with redirect_stderr(err):
            code = node.run(args, ros=ros)
        self.assertEqual(code, 0)
        self.assertEqual(ros.publishers[0].messages, [])
        self.assertIn("未收到任何 IMU 消息", err.getvalue())
        snap = final_stats(err.getvalue())
        self.assertEqual(snap["received"], 0)
        self.assertEqual(snap["published"], 0)
        self.assertIn("gyro_bias", snap)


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


class _FakeNode:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


class _FakeOpaqueFunction:
    def __init__(self, function):
        self.function = function


class _FakeLaunchDescription:
    def __init__(self, entities):
        self.entities = list(entities)


class LaunchFileTest(unittest.TestCase):
    """Exercise ros2/launch/imu.launch.py without a ROS 2 install (stubbed launch)."""

    LAUNCH_PATH = ROOT / "ros2" / "launch" / "imu.launch.py"

    def _load(self):
        import importlib.util
        import sys
        import types
        from unittest import mock
        launch_mod = types.ModuleType("launch")
        launch_mod.LaunchDescription = _FakeLaunchDescription
        actions_mod = types.ModuleType("launch.actions")
        actions_mod.DeclareLaunchArgument = _FakeDeclareLaunchArgument
        actions_mod.ExecuteProcess = _FakeExecuteProcess
        actions_mod.OpaqueFunction = _FakeOpaqueFunction
        subs_mod = types.ModuleType("launch.substitutions")
        subs_mod.LaunchConfiguration = _FakeLaunchConfiguration
        launch_ros_mod = types.ModuleType("launch_ros")
        launch_ros_actions = types.ModuleType("launch_ros.actions")
        launch_ros_actions.Node = _FakeNode
        stubs = {
            "launch": launch_mod, "launch.actions": actions_mod,
            "launch.substitutions": subs_mod, "launch_ros": launch_ros_mod,
            "launch_ros.actions": launch_ros_actions,
        }
        with mock.patch.dict(sys.modules, stubs):
            spec = importlib.util.spec_from_file_location(
                "imu_launch_under_test", self.LAUNCH_PATH)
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

    def test_defaults_keep_legacy_cli_and_no_tf(self):
        module = self._load()
        declared, opaque = self._context(module)
        for key, expected in (
            ("publish_tf", "false"), ("base_frame", "base_link"), ("imu_frame", "imu_link"),
            ("estimate_orientation", "false"), ("remove_gyro_bias", "false"),
            ("calibrate_bias_s", "0.0"), ("attitude_gain", "0.1"), ("bias_tau_s", "10.0"),
            ("imu_x", "0.0"), ("imu_y", "0.0"), ("imu_z", "0.0"),
            ("imu_yaw", "0.0"), ("imu_pitch", "0.0"), ("imu_roll", "0.0"),
        ):
            self.assertEqual(declared[key], expected, key)
        actions = opaque.function(dict(declared))
        self.assertEqual(len(actions), 1)
        proc = actions[0]
        self.assertIsInstance(proc, _FakeExecuteProcess)
        cmd = proc.cmd
        self.assertIn("pc.ros2.imu_node", cmd)
        for flag in ("--endpoint", "--topic", "--frame-id", "--stamp-source",
                     "--accel-std", "--gyro-std", "--stats-every", "--duration-s",
                     "--calibrate-bias-s", "--attitude-gain", "--bias-tau-s"):
            self.assertIn(flag, cmd)
        self.assertNotIn("--estimate-orientation", cmd)
        self.assertNotIn("--remove-gyro-bias", cmd)
        self.assertFalse(any(isinstance(a, _FakeNode) for a in actions))

    def test_estimator_flags_are_forwarded(self):
        module = self._load()
        declared, opaque = self._context(module)
        ctx = dict(declared)
        ctx.update({
            "estimate_orientation": "true", "remove_gyro_bias": "true",
            "calibrate_bias_s": "1.5", "attitude_gain": "0.5", "bias_tau_s": "4.0",
        })
        actions = opaque.function(ctx)
        ctx = dict(declared)
        ctx["estimate_orientation"] = "true"
        only_estimate = opaque.function(ctx)[0].cmd
        self.assertIn("--estimate-orientation", only_estimate)
        self.assertNotIn("--remove-gyro-bias", only_estimate)
        cmd = actions[0].cmd
        self.assertIn("--estimate-orientation", cmd)
        self.assertIn("--remove-gyro-bias", cmd)
        for flag, value in (
            ("--calibrate-bias-s", "1.5"), ("--attitude-gain", "0.5"), ("--bias-tau-s", "4.0"),
        ):
            self.assertEqual(cmd[cmd.index(flag) + 1], value)

    def test_publish_tf_builds_static_transform_from_rpy(self):
        module = self._load()
        declared, opaque = self._context(module)
        ctx = dict(declared)
        ctx.update({
            "publish_tf": "true", "base_frame": "base_link", "imu_frame": "imu_link",
            "imu_x": "0.1", "imu_y": "-0.2", "imu_z": "0.05",
            "imu_yaw": "0.3", "imu_pitch": "-0.2", "imu_roll": "0.4",
        })
        actions = opaque.function(ctx)
        self.assertEqual(len(actions), 2)
        tf = actions[1]
        self.assertIsInstance(tf, _FakeNode)
        self.assertEqual(tf.kwargs["package"], "tf2_ros")
        self.assertEqual(tf.kwargs["executable"], "static_transform_publisher")
        args = tf.kwargs["arguments"]
        self.assertEqual(args[7:], ["base_link", "imu_link"])
        expected = rpy_to_quaternion(0.4, -0.2, 0.3)
        got = [float(v) for v in args[3:7]]
        for g, e in zip(got, expected):
            self.assertAlmostEqual(g, e, places=8)
        self.assertAlmostEqual(float(args[0]), 0.1)
        self.assertAlmostEqual(float(args[1]), -0.2)
        self.assertAlmostEqual(float(args[2]), 0.05)
        # Non-zero rotation so a yaw/pitch/roll swap or identity would fail.
        self.assertGreater(abs(expected[2]), 0.1)
        for g, e in zip(module._rpy_to_quaternion(0.4, -0.2, 0.3), expected):
            self.assertAlmostEqual(g, e, places=12)

    def test_launch_rejects_bad_bool_or_number(self):
        module = self._load()
        declared, opaque = self._context(module)
        ctx = dict(declared)
        ctx["publish_tf"] = "maybe"
        with self.assertRaises(ValueError):
            opaque.function(ctx)
        ctx = dict(declared)
        ctx.update({"publish_tf": "true", "imu_x": "nan"})
        with self.assertRaises(ValueError):
            opaque.function(ctx)


if __name__ == "__main__":
    unittest.main()
