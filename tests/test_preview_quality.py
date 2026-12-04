"""预览颜色/状态条与旧实现逐像素对照，并检查仅本机回环的 MJPEG 停机。"""
import contextlib
import http.client
import io
import select
import socket
import threading
import unittest
from http.server import ThreadingHTTPServer
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from pc.receive.preview import PreviewServer, composite, depth_colormap, validate_depth_range
from pc.validate.visualize import draw_objects
from tests.helpers import make_fake_calib


def result_for(d, valid, left=None, objects=()):
    if left is None:
        left = np.zeros((*d.shape, 3), np.uint8)
    return SimpleNamespace(depth=d, rectified_left=left, objects=objects, frame_id=17,
                           fused=SimpleNamespace(valid=valid, coverage=0.349),
                           timings_ms={"total": 13.75})


def legacy_color(depth, valid):
    d = np.asarray(depth, dtype=np.float32)
    vis = np.zeros((*d.shape, 3), np.uint8)
    mask = np.isfinite(d) & (d > 0)
    if valid is not None:
        mask &= np.asarray(valid, dtype=bool)
    if mask.any():
        lo, hi = np.percentile(d[mask], (2, 98))
        if not np.isfinite(lo) or not np.isfinite(hi) or hi - lo < 1e-3:
            hi = lo + 1e-3
        norm = np.clip((d - lo) / (hi - lo), 0.0, 1.0)
        norm = np.where(mask, norm, 0.0)
        color = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
        vis[mask] = color[mask]
    return vis


def legacy_composite(r, calib, scale):
    def percentile(q):
        d = np.asarray(r.depth, np.float32)
        mask = np.isfinite(d) & (d > 0)
        return float(np.percentile(d[mask], q)) if mask.any() else 0.0

    left = r.rectified_left
    if left.ndim == 2:
        left = cv2.cvtColor(left, cv2.COLOR_GRAY2BGR)
    if r.objects:
        left = draw_objects(left, r.objects, calib)
    depth = legacy_color(r.depth, r.fused.valid)
    if depth.shape[:2] != left.shape[:2]:
        depth = cv2.resize(depth, (left.shape[1], left.shape[0]), interpolation=cv2.INTER_NEAREST)
    if scale and abs(scale - 1.0) > 1e-3:
        sw = max(1, int(round(left.shape[1] * scale)))
        sh = max(1, int(round(left.shape[0] * scale)))
        left = cv2.resize(left, (sw, sh), interpolation=cv2.INTER_AREA)
        depth = cv2.resize(depth, (sw, sh), interpolation=cv2.INTER_AREA)
    panel = np.hstack([left, depth])
    bar = np.zeros((28, panel.shape[1], 3), np.uint8)
    text = ("pair {} | objects {} | coverage {:.1f}% | {:.0f} ms | Z 2-98%: {:.2f}-{:.2f} m"
            .format(r.frame_id, len(r.objects), r.fused.coverage * 100, r.timings_ms['total'],
                    percentile(2), percentile(98)))
    cv2.putText(bar, text, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 230, 230), 1, cv2.LINE_AA)
    panel = np.vstack([panel, bar])
    return panel


class TestPreviewQuality(unittest.TestCase):
    def test_default_exact_full_composite_and_inputs_unmodified(self):
        rng = np.random.default_rng(1703)
        # 宽度足以让旧状态条的最后两个分位数都可见；非连续负步长和整型掩码。
        d = rng.uniform(0.2, 8, (9, 1000)).astype('f4')[:, ::-2]
        d[::2, :5] = [np.nan, np.inf, -np.inf, -1, 0]
        d.setflags(write=False)
        mask = (d < 3).astype(np.uint8) * 255  # 大量有限正深度只进状态条、不进着色分位数
        mask.setflags(write=False)
        gray = rng.integers(0, 256, (17, 450), dtype=np.uint8)
        gray.setflags(write=False)
        obj = SimpleNamespace(bbox_2d=(23, 4, 63, 14), center_3d=(0.02, 0.01, 2.0),
                              class_name='box', depth_source='sgbm')
        calib = make_fake_calib(450, 17)
        inputs = [(d, mask, gray, 1.0, (obj,)), (d.astype('f8'), None, gray, 0.5, ()),
                  (d, np.zeros_like(mask), gray, 1.0, ()),
                  (np.zeros_like(d), mask, gray, 1.0, ()),
                  (np.ones_like(d), None, gray, 1.0, ()),
                  (np.linspace(1.232, 1.2324, d.size, dtype='f4').reshape(d.shape),
                   None, gray.astype(np.uint16), 1.0, ())]
        for n, (depth, valid, left, scale, objects) in enumerate(inputs):
            with self.subTest(case=n):
                r = result_for(depth, valid, left, objects)
                snapshots = [depth.tobytes(), left.tobytes()]
                valid_before = None if valid is None else valid.tobytes()
                expected = legacy_composite(r, calib, scale)
                actual = composite(r, calib, scale)
                self.assertEqual(actual.dtype, expected.dtype)
                np.testing.assert_array_equal(actual, expected)
                np.testing.assert_array_equal(depth_colormap(depth, valid), legacy_color(depth, valid))
                self.assertEqual([depth.tobytes(), left.tobytes()], snapshots)
                self.assertEqual(None if valid is None else valid.tobytes(), valid_before)

    def test_default_exact_quantizer_at_bin_edges(self):
        for lo, hi in [(0.7, 4.3), (1e-20, np.float32(3.4000224656190243e38)),
                       (1e-20, np.finfo('f4').max)]:
            with self.subTest(max_z=hi):
                lo, hi = np.float32(lo), np.float32(hi)
                thresholds = np.linspace(float(lo), float(hi), 256, dtype='f4')
                d = np.concatenate((np.full(40, lo), np.nextafter(thresholds, lo), thresholds,
                                    np.nextafter(thresholds, hi), np.full(40, hi)))[None, :]
                np.testing.assert_array_equal(depth_colormap(d), legacy_color(d, None))

    def test_percentiles_computed_per_distinct_sample_set_only(self):
        d = np.arange(12, dtype=np.float32).reshape(2, 6)
        valid = d > 0
        for mask, bounds, expected in ((valid, None, 1), (valid & (d < 6), None, 2),
                                       (valid, (0.4, 4), 0)):
            with self.subTest(expected=expected), patch('pc.receive.preview.np.percentile',
                                                        wraps=np.percentile) as p:
                composite(result_for(d, mask), None, depth_range_m=bounds)
                self.assertEqual(p.call_count, expected)

    def test_fixed_color_stable_default_adapts_and_bar_labels_bounds(self):
        a = np.linspace(1.0, 3.0, 300, dtype='f4').reshape(3, 100)
        b = np.linspace(1.0, 12.0, a.size, dtype='f4').reshape(a.shape)
        a[1, 10] = b[1, 10] = 2.0
        fixed_colors, automatic_colors = [], []
        for d in (a, b):
            d.setflags(write=False)
            r = result_for(d, None)
            before = d.tobytes()
            with patch('pc.receive.preview.cv2.putText', wraps=cv2.putText) as put:
                fixed_colors.append(composite(r, None, depth_range_m=[0.5, 4])[1, 110])
                self.assertIn('Z fixed: min=0.5 m max=4.0 m', put.call_args.args[1])
            automatic_colors.append(composite(r, None)[1, 110])
            self.assertEqual(before, d.tobytes())
        np.testing.assert_array_equal(*fixed_colors)
        self.assertFalse(np.array_equal(*automatic_colors))

    def test_fixed_endpoints_clip_invalid_black_and_small_or_extreme_span(self):
        d = np.array([[0.125, 0.5, 2.25, 4.0, 8.0, 0, np.nan, -np.inf, np.inf, -3, 1]], np.float32)
        mask = np.ones(d.shape, bool)
        mask[0, -1] = False
        # 显式给成 256×1 图，避免不同 OpenCV 把一维输入当成 1×256 行向量
        lut = cv2.applyColorMap(np.arange(256, dtype='u1').reshape(256, 1),
                                cv2.COLORMAP_TURBO)[:, 0]
        view = depth_colormap(d, mask, depth_range_m=(0.5, 4))
        np.testing.assert_array_equal(view[0, :5], lut[[0, 0, 127, 255, 255]])
        self.assertFalse(view[0, 5:].any())
        self.assertFalse(depth_colormap(d, np.zeros_like(mask), depth_range_m=(1, 2)).any())
        hi = np.nextafter(np.float32(1), np.float32(2))
        for bounds, idx in [((1, float(hi)), [0, 255]), ((1e100, 2e100), [0, 0]),
                            ((1e-320, 2e-320), [255, 255])]:
            actual = depth_colormap(np.array([[1, hi]], 'f4'), depth_range_m=bounds)
            np.testing.assert_array_equal(actual[0], lut[idx])

    def test_invalid_depth_ranges_rejected_before_live_opens_input(self):
        self.assertIsNone(validate_depth_range(None))
        self.assertEqual(validate_depth_range([0.1, 4]), (0.1, 4.0))
        for args in ((0, 1), (2, 1), (1, 1), (1, np.inf), (np.nan, 4), (-1, 1),
                     (), [1], [1, 2, 3], '12', ('wrong', 3)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                composite(None, None, depth_range_m=args)
        from pc.receive import live
        err = io.StringIO()
        with patch.object(live, 'load_config', side_effect=AssertionError('unexpected I/O')), \
                contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as exc:
            live.main(['--calib', 'unused', '--preview-depth-range', 'nan', '42'])
        self.assertEqual(exc.exception.code, 2)
        self.assertIn('--preview-depth-range:', err.getvalue())


class TestPreviewShutdown(unittest.TestCase):
    def connect(self):
        srv = PreviewServer(host='127.0.0.1', port=0).start()
        self.addCleanup(srv.close)
        with patch('pc.receive.preview._local_ip', side_effect=AssertionError('not needed on loopback')):
            self.assertEqual(srv.url, f'http://127.0.0.1:{srv.port}/')
        conn = http.client.HTTPConnection('127.0.0.1', srv.port, timeout=2.0)
        self.addCleanup(conn.close)
        conn.connect()
        conn.sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
        conn.request('GET', '/stream')
        resp = conn.getresponse()
        self.addCleanup(resp.close)
        self.assertEqual(resp.status, 200)
        return srv, resp

    def test_current_frame_sent_once_waiter_gets_eof_on_close(self):
        srv, resp = self.connect()
        srv.update(np.zeros((8, 16, 3), np.uint8))
        self.assertEqual(resp.readline(), b'--frame\r\n')
        self.assertEqual(resp.readline(), b'Content-Type: image/jpeg\r\n')
        size = int(resp.readline().split(b':')[1])
        self.assertEqual(resp.readline(), b'\r\n')
        self.assertTrue(resp.read(size).startswith(b'\xff\xd8'))
        self.assertEqual(resp.read(2), b'\r\n')
        with srv._cond:  # 唤醒不等于发布新帧
            srv._cond.notify_all()
        self.assertFalse(select.select([resp.fp], [], [], 0.08)[0])
        srv.close()
        self.assertEqual(resp.read(1), b'')

    def test_close_unblocks_a_slow_writer_without_draining_client(self):
        done = threading.Event()
        run_handler = ThreadingHTTPServer.process_request_thread

        def small_buffer(server, client, address):
            client.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4096)
            try:
                run_handler(server, client, address)
            finally:
                done.set()

        with patch.object(ThreadingHTTPServer, 'process_request_thread', small_buffer):
            srv, resp = self.connect()
            # 随机 JPEG 远大于两端小缓冲，读到首个边界即停止消费。
            image = np.random.default_rng(9).integers(0, 256, (512, 512, 3), dtype=np.uint8)
            srv.update(image)
            self.assertEqual(resp.readline(), b'--frame\r\n')
            srv.close()
            self.assertTrue(done.wait(1.0), 'blocked writer did not exit on close')
