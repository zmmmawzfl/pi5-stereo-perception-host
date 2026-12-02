"""不安装 ROS：替换 ROS 接口，保留真正的接收线程与节点退出流程。"""
import io
import sys
import threading
import time
import unittest
from contextlib import redirect_stderr
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, Mock, patch

from pc.ros2 import pointcloud_node


class ExternalShutdown(Exception):
    pass


class RosLifecycleTest(unittest.TestCase):
    def setUp(self):
        self.active = True
        self.node = Mock()
        self.feed = MagicMock()
        self.feed.stats.as_dict.return_value = {"pairs": 0}
        self.processing = Mock(return_value=NS(objects=[], fused=NS(coverage=0.0), timings_ms={}))
        self.item = NS(left=None, right=None, pair_id=1, skew_ns=0)
        self.spinning = threading.Event()
        self.deadline = time.monotonic() + 5
        self.invalid_calls = []
        self.node.get_logger().info.side_effect = lambda msg: self.check_alive("log")
        self.node.create_publisher.return_value.publish.side_effect = lambda msg: self.check_alive("publish")
        self.ros = NS(init=Mock(), ok=lambda: self.active, spin_once=self.spin_once,
                      try_shutdown=Mock(side_effect=self.try_shutdown))

    def check_alive(self, action):
        if not self.active or self.node.destroy_node.called:
            self.invalid_calls.append(action)

    def try_shutdown(self):
        self.active = False

    def spin_once(self, node, *, timeout_sec):
        self.assertIs(node, self.node)
        self.assertGreater(timeout_sec, 0)
        self.assertLess(time.monotonic(), self.deadline, "工作线程结束后还在 spin")
        self.spinning.set()
        time.sleep(min(timeout_sec, 0.01))

    def run_node(self, *args):
        messages = MagicMock()
        modules = {"rclpy": self.ros, "rclpy.node": NS(Node=Mock(return_value=self.node)),
                   "rclpy.executors": NS(ExternalShutdownException=ExternalShutdown),
                   "rclpy.qos": NS(qos_profile_sensor_data=object()), "sensor_msgs.msg": messages,
                   "std_msgs.msg": NS(String=NS)}
        with (
            patch.dict(sys.modules, modules),
            patch.object(pointcloud_node.CalibrationResult, "load"),
            patch.object(pointcloud_node, "build_pipeline", return_value=NS(process=self.processing)),
            patch.object(pointcloud_node, "PairFeed", return_value=self.feed),
            patch.object(pointcloud_node, "cloud_from_result", return_value=([], [])),
        ):
            rc = pointcloud_node.main(["--calib", "unused", "--no-images", "--publish-hz", "1000", *args])
        self.node.destroy_node.assert_called_once_with()
        self.ros.try_shutdown.assert_called_once_with()
        self.assertEqual(self.invalid_calls, [])
        return rc

    def test_bounded_replay_exits_and_publishes_last_pair(self):
        def pairs():
            self.assertTrue(self.spinning.wait(2))
            yield self.item

        self.feed.__iter__.side_effect = pairs
        self.assertEqual(self.run_node("--max-pairs", "1"), 0)
        self.assertEqual(self.node.create_publisher.return_value.publish.call_count, 2)  # cloud + objects

    def test_idle_feed_exits_without_signal(self):
        self.feed.__iter__.return_value = []
        self.assertEqual(self.run_node("--idle-timeout", "0.01"), 0)
        self.processing.assert_not_called()

    def test_worker_failure_is_reported(self):
        self.feed.__iter__.return_value = [self.item]
        self.processing.side_effect = ValueError("bad frame")
        errors = io.StringIO()
        with redirect_stderr(errors):
            self.assertNotEqual(self.run_node(), 0)
        self.assertIn("bad frame", errors.getvalue())

    def interrupt_during_process(self, exc, already_closed):
        entered, resume = threading.Event(), threading.Event()
        self.feed.__iter__.return_value = [self.item]

        def process(*_, **__):
            entered.set()
            self.assertTrue(resume.wait(5))

        def signal(*_, **__):
            self.assertTrue(entered.wait(2))
            self.active = not already_closed
            if exc is not None:
                raise exc

        self.processing.side_effect = process
        self.ros.spin_once = signal
        # 模拟尚未返回的 process 耗尽 join 时限；退出后再让它继续，不能再碰节点。
        with patch.object(threading.Thread, "join", autospec=True) as timed_join:
            try:
                self.assertEqual(self.run_node(), 0)
            finally:
                resume.set()
        thread = timed_join.call_args.args[0]
        thread.join(timeout=2)
        self.assertFalse(thread.is_alive())
        self.node.get_clock.assert_not_called()
        self.node.create_publisher.return_value.publish.assert_not_called()
        self.assertEqual(self.invalid_calls, [])

    def test_keyboard_interrupt_before_context_shutdown(self):
        self.interrupt_during_process(KeyboardInterrupt(), already_closed=False)

    def test_external_shutdown_exception(self):
        self.interrupt_during_process(ExternalShutdown(), already_closed=True)

    def test_context_closed_while_spin_builds_wait_set(self):
        self.interrupt_during_process(RuntimeError("context is invalid"), already_closed=True)

    def test_context_already_closed_without_exception(self):
        self.interrupt_during_process(None, already_closed=True)

    def test_context_closed_in_publish_is_not_a_worker_failure(self):
        def closed(_msg):
            self.active = False
            raise RuntimeError("publisher's context is invalid")

        self.node.create_publisher.return_value.publish.side_effect = closed
        self.feed.__iter__.return_value = [self.item]
        self.assertEqual(self.run_node(), 0)


if __name__ == "__main__":
    unittest.main()
