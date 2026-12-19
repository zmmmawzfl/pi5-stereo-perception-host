"""独立 ROS 节拍用事件时钟精确验证；节点集成不需 ROS、相机或外部网络。"""
import io
import json
import math
import socket
import threading
import time
import unittest
from collections import deque
from contextlib import redirect_stderr, redirect_stdout
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, Mock, patch
from urllib.request import ProxyHandler, build_opener

from pc.ros2 import pointcloud_node as node
from tests import test_ros_lifecycle as lifecycle
from tests.test_preview import fake_result


class RosCadenceTest(unittest.TestCase):
    def test_has_subscribers_handles_none_zero_and_missing_counter(self):
        self.assertFalse(node._has_subscribers(None))
        zero = Mock()
        zero.get_subscription_count.return_value = 0
        self.assertFalse(node._has_subscribers(zero))
        two = Mock()
        two.get_subscription_count.return_value = 2
        self.assertTrue(node._has_subscribers(two))
        self.assertTrue(node._has_subscribers(Mock()))
        broken = Mock()
        broken.get_subscription_count.side_effect = RuntimeError("x")
        self.assertTrue(node._has_subscribers(broken))

    def simulate(self, *, source_hz, count, ros_hz=10, work_s=.021):
        """输入到达、条件变量等待、发送耗时共享同一虚拟单调时钟，不 sleep。"""
        slot = node._LatestForRos(1 / ros_hz)
        events = deque([(i / source_hz, i) for i in range(count)] + [(count / source_hz, None)])
        now = 0.0

        def advance(end):
            nonlocal now
            while events and events[0][0] <= end:
                now, seq = events.popleft()
                if seq is None:
                    slot.finish()
                else:
                    slot.offer(seq, seq)
            now = end

        def wait(timeout):
            deadline = now + timeout if timeout is not None else math.inf
            wake = min(deadline, events[0][0]) if events else deadline
            self.assertTrue(math.isfinite(wake), '到了 EOF 仍无限等')
            advance(wake)

        slot.ready = MagicMock()
        slot.ready.wait.side_effect = wait
        sends = []
        with patch.object(node, 'time', NS(monotonic=lambda: now)):
            while (entry := slot.take()) is not None:
                self.assertEqual(*entry)
                sends.append((now, entry[0]))
                advance(now + work_s)
        return sends

    def test_15_inputs_10_ros_no_quantization_or_work_time_drift(self):
        sends = self.simulate(source_hz=15, count=150)
        self.assertEqual(len(sends), 101)  # t=0 即发首帧，t=10.0 刷出最后一帧
        self.assertEqual((sends[0][1], sends[-1][1]), (0, 149))
        self.assertEqual(len({seq for _, seq in sends}), len(sends))
        for i, (t, _) in enumerate(sends):
            self.assertAlmostEqual(t, i * .1, places=8)

    def test_overrun_skips_to_latest_and_slow_input_is_not_duplicated(self):
        sends = self.simulate(source_hz=100, count=100, work_s=.248)
        self.assertEqual([seq for _, seq in sends], [0, 24, 49, 74, 99])
        self.assertTrue(all(b[0] - a[0] >= .24 for a, b in zip(sends, sends[1:])))
        slow = self.simulate(source_hz=3, count=5)
        self.assertEqual([seq for _, seq in slow], list(range(5)))
        # publish_hz < 1 时 EOF 立即刷出 pending：首帧立即发、最后一帧在 EOF 时发出；
        # 旧实现用写死的 delay > 1.0 判定，会静默丢掉最后一帧。
        self.assertEqual(self.simulate(source_hz=15, count=15, ros_hz=.001),
                         [(0.0, 0), (1.0, 14)])


class SharedPreviewTest(unittest.TestCase):
    def setUp(self):
        self.h = lifecycle.RosLifecycleTest()  # 真线程，替身 ROS context/publisher
        self.h.setUp()
        self.server = Mock(url='http://127.0.0.1:8080/')
        self.built = []

        def process(left, right, pair_id=None):
            self.assertEqual(right, ~left)
            result = fake_result(frame_id=left)  # 内部帧号故意不同于来源 ID
            self.built.append(result)
            self.cloud = node.cloud_from_result  # run_node 的云构造替身；检查对象同一性
            return result

        self.h.processing.side_effect = process

    @staticmethod
    def frame(i):
        return NS(left=i, right=~i, pair_id=511 + 3 * i, skew_ns=(i + 1) * 10**6)

    def run_shared(self, *args):
        with redirect_stdout(io.StringIO()):
            return self.h.run_node('--preview-port', '8080', *args)

    def test_blocked_ros_does_not_block_fast_preview_or_queue_old_results(self):
        busy, previews_done = threading.Event(), threading.Event()
        items = [self.frame(i) for i in range(8)]
        messages = []

        def publish(msg):
            self.h.check_alive('publish')
            if not isinstance(msg.data, str):  # 忽略 PointCloud2
                return
            if not messages:
                busy.set()
                self.assertTrue(previews_done.wait(2), '慢 ROS 阻塞了后续预览')
            messages.append(json.loads(msg.data))

        def feed():
            yield items[0]
            self.assertTrue(busy.wait(2))
            yield from items[1:]

        def update(_, stats):
            if stats['pair_id'] == items[-1].pair_id:
                previews_done.set()

        self.h.feed.__iter__.side_effect = feed
        self.h.node.create_publisher.return_value.publish.side_effect = publish
        self.server.update.side_effect = update
        ticks = iter(100 + i / 15 for i in range(len(items)))
        clock = lambda: next(ticks) if threading.current_thread().name == 'stereo-receive' else time.monotonic()
        with (
            patch.object(node, 'time', NS(monotonic=clock, perf_counter=time.perf_counter)),
            patch.object(node.web_preview, 'PreviewServer', return_value=self.server) as server_type,
            patch.object(node.web_preview, 'composite', side_effect=lambda result, *_a, **_k: result) as render,
        ):
            self.assertEqual(self.run_shared('--publish-hz', '10', '--preview-quality', '91',
                                             '--preview-depth-range', '0.4', '5', '--max-pairs', '8'), 0)
        server_type.assert_called_once_with(host='127.0.0.1', port=8080, quality=91)
        self.server.start.assert_called_once_with()
        self.server.close.assert_called_once_with()
        self.assertEqual(self.h.processing.call_count, len(items))
        # 预览在独立线程中只保留最新帧；慢 ROS 不能阻塞接收/预览，允许丢中间帧。
        self.assertGreaterEqual(render.call_count, 1)
        self.assertLessEqual(render.call_count, len(items))
        self.assertEqual(self.server.update.call_count, render.call_count)
        for render_call in render.call_args_list:
            self.assertEqual(render_call.kwargs['depth_range_m'], (.4, 5.0))
        frame, stats = self.server.update.call_args_list[-1].args
        self.assertIs(frame, self.built[-1])
        self.assertEqual((stats['pair_id'], stats['processed_pairs']), (items[-1].pair_id, len(items)))
        self.assertAlmostEqual(stats['fps'], 15)
        self.assertEqual((stats['ros_pairs'], stats['ros_pair_id'], stats['ros_fps']), (0, None, 0))
        self.assertEqual([(m['pair_id'], m['skew_ms']) for m in messages], [(511, 1), (532, 8)])
        self.assertEqual(len(self.cloud.call_args_list), 2)
        self.assertIs(self.cloud.call_args_list[0].args[0], self.built[0])
        self.assertIs(self.cloud.call_args_list[-1].args[0], self.built[-1])

    def test_default_also_uses_latest_queue_and_rate_limit_without_preview(self):
        # 无预览也走 latest + 独立发布线程：publish_rate_hz 是上限，不反压接收。
        items = [self.frame(i) for i in range(4)]

        def feed():
            for i, item in enumerate(items):
                if i:
                    time.sleep(0.06)  # 慢于 30Hz 节拍：每帧都在下一个节拍发出
                yield item

        published = []
        self.h.feed.__iter__.side_effect = feed
        self.h.node.create_publisher.return_value.publish.side_effect = (
            lambda msg: published.append(json.loads(msg.data)) if isinstance(msg.data, str) else None
        )
        with patch.object(node.web_preview, 'PreviewServer') as server:
            self.assertEqual(self.h.run_node('--max-pairs', '4', '--publish-hz', '30'), 0)
        server.assert_not_called()
        self.assertEqual(self.h.processing.call_count, 4)
        self.assertEqual(self.cloud.call_count, 4)
        self.assertEqual([m['pair_id'] for m in published], [511, 514, 517, 520])

    def test_default_no_preview_drops_old_when_publish_slower_and_flushes_last(self):
        # 发布上限 0.001Hz：首帧立即发；中间 pending 被最新帧覆盖；EOF 立即刷最后一帧。
        items = [self.frame(i) for i in range(4)]
        published = []
        first_published = threading.Event()

        def publish(msg):
            if isinstance(msg.data, str):
                published.append(json.loads(msg.data))
                first_published.set()

        def feed():
            yield items[0]
            self.assertTrue(first_published.wait(2.0), '首帧未及时发布')
            yield from items[1:]

        self.h.feed.__iter__.side_effect = feed
        self.h.node.create_publisher.return_value.publish.side_effect = publish
        with patch.object(node.web_preview, 'PreviewServer') as server:
            self.assertEqual(self.h.run_node('--max-pairs', '4', '--publish-hz', '0.001'), 0)
        server.assert_not_called()
        self.assertEqual(self.h.processing.call_count, 4)
        self.assertEqual([m['pair_id'] for m in published], [511, 520])
        self.assertEqual(self.cloud.call_count, 2)

    def test_real_loopback_has_source_stats_and_jpeg_then_closes_at_eof(self):
        real = node.web_preview.PreviewServer
        http = build_opener(ProxyHandler({}))
        opened, snapshots = [], []

        def server(host, port, quality):
            self.assertEqual((host, port), ('127.0.0.1', 8080))
            srv = real(host=host, port=0, quality=quality)  # OS 选空闲回环端口
            opened.append(srv)
            return srv

        def feed():
            yield self.frame(0)
            port = opened[0].port
            stats = None
            deadline = time.time() + 2.0
            while time.time() < deadline:
                try:
                    with http.open(f'http://127.0.0.1:{port}/stats.json', timeout=2) as r:
                        stats = json.load(r)
                except Exception:
                    time.sleep(0.01)
                    continue
                if stats.get('pair_id') == 511:
                    break
                time.sleep(0.01)
            with http.open(f'http://127.0.0.1:{port}/snapshot.jpg', timeout=2) as r:
                snapshots.append((port, stats, r.read(2)))

        self.h.feed.__iter__.side_effect = feed
        with patch.object(node.web_preview, 'PreviewServer', side_effect=server):
            self.assertEqual(self.run_shared(), 0)
        port, stats, jpeg = snapshots[0]
        self.assertEqual((stats['pair_id'], stats['processed_pairs'], stats['fps'], jpeg), (511, 1, 0, bytes.fromhex('ff d8')))
        with socket.socket() as sock:
            sock.settimeout(.3)
            self.assertNotEqual(sock.connect_ex(('127.0.0.1', port)), 0)

    def test_bind_failure_cleans_up_without_starting_workers(self):
        self.server.start.side_effect = OSError('address in use')
        with patch.object(node.web_preview, 'PreviewServer', return_value=self.server), redirect_stderr(io.StringIO()) as err:
            self.assertEqual(self.run_shared(), 2)
        self.assertIn('address in use', err.getvalue())
        self.h.processing.assert_not_called()
        self.server.close.assert_called_once_with()

    def test_preview_worker_error_closes_server_and_fails_node(self):
        self.h.feed.__iter__.return_value = [self.frame(0)]
        self.server.update.side_effect = ValueError('encode error')
        with patch.object(node.web_preview, 'PreviewServer', return_value=self.server), redirect_stderr(io.StringIO()) as err:
            self.assertNotEqual(self.run_shared(), 0)
        self.assertIn('encode error', err.getvalue())
        self.server.close.assert_called_once_with()

    def test_ros_worker_error_closes_preview_and_fails_node(self):
        self.h.feed.__iter__.return_value = [self.frame(0)]
        self.h.node.create_publisher.return_value.publish.side_effect = RuntimeError('ROS send failed')
        with patch.object(node.web_preview, 'PreviewServer', return_value=self.server), redirect_stderr(io.StringIO()) as err:
            self.assertNotEqual(self.run_shared(), 0)
        self.assertIn('ROS send failed', err.getvalue())
        self.server.close.assert_called_once_with()

    def test_ctrl_c_cancels_ros_wait_and_closes_preview(self):
        entered, interrupted = threading.Event(), threading.Event()

        def feed():
            entered.set()
            self.assertTrue(interrupted.wait(2))
            yield self.frame(0)

        def sigint(*_, **__):
            self.assertTrue(entered.wait(2))
            self.h.active = False
            interrupted.set()
            raise KeyboardInterrupt

        self.h.feed.__iter__.side_effect = feed
        self.h.ros.spin_once = sigint
        with patch.object(node.web_preview, 'PreviewServer', return_value=self.server):
            self.assertEqual(self.run_shared(), 0)
        self.server.close.assert_called_once_with()
        self.server.update.assert_not_called()
        self.h.processing.assert_not_called()

    def test_cli_defaults_and_invalid_options(self):
        with patch.object(node, 'run', return_value=0) as run, redirect_stderr(io.StringIO()):
            self.assertEqual(node.main(['--calib', 'unused']), 0)
            args = run.call_args.args[0]
            self.assertEqual((args.preview_port, args.preview_host, args.preview_quality, args.preview_depth_range),
                             (0, '127.0.0.1', 80, None))
            self.assertEqual(args.opencv_threads, 2)
            run.reset_mock()
            for args in (['--preview-port', '-1'], ['--preview-port', '65536'], ['--preview-host', ''],
                         ['--preview-quality', '0'], ['--preview-quality', '101'], ['--publish-hz', '0'],
                         ['--publish-hz', 'inf'], ['--publish-hz', 'nan'], ['--preview-depth-range', '0', '2'],
                         ['--preview-depth-range', '3', '2'], ['--preview-depth-range', '1', 'nan'],
                         ['--opencv-threads', '0']):
                with self.subTest(args=args), self.assertRaises(SystemExit) as exc:
                    node.main(['--calib', 'unused', *args])
                self.assertEqual(exc.exception.code, 2)
            run.assert_not_called()
