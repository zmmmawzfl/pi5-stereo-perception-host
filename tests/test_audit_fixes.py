"""审计修复回归测试（H1–H6 / M1–M8）：预取/池/预览/live/点云/ROS 边界与可观测性。

覆盖：预取 EOF 不丢帧、max_pairs 语义、ZMQ 停止事件与 stats、PipelinePool
submit/close 竞态与超时重试、CloudWorker 错误、Preview 生命周期/错误、
live 云调度与 overlay 计数/关闭、CLI 校验、点云 PLY/bbox/深度可视化、ROS
打包校验/is_dense/_LatestForRos EOF。
"""
from __future__ import annotations

import contextlib
import io
import json
import math
import socket
import struct
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import cv2
import numpy as np

from pc.depth import pointcloud as pcl
from pc.receive import live, preview
from pc.receive.live import _OverlaySaver, _cloud_schedule
from pc.receive.pool import CloudWorker, PipelinePool
from pc.receive.sources import PairFeed, PairFrame
from pc.ros2 import pointcloud_node as node
from shared.messages import PairingStats

REPO = Path(__file__).resolve().parents[1]
RUNS = REPO.parent / "runs"


def _frame(i: int) -> PairFrame:
    return PairFrame(pair_id=i, skew_ns=0, left=i, right=i)


class _FakeFeed(PairFeed):
    def __init__(self, prefetch: int = 0, count: int = 60, *, fail_at=None, gate=None) -> None:
        super().__init__(replay_root="fake", prefetch=prefetch)
        self.count = count
        self.fail_at = fail_at
        self.gate = gate

    def _iter_replay(self):
        for i in range(self.count):
            if self.fail_at is not None and i == self.fail_at:
                raise ValueError(f"decode boom {i}")
            if self.gate is not None and i == 1:
                self.gate.wait(2.0)  # 让消费者先拿到第 0 帧，再让生产者跑满队列
            yield _frame(i)


def _fake_replay(count: int):
    return [(NS(pair_id=i, ts_diff_ns=0), f"L{i}", f"R{i}") for i in range(count)]


class PrefetchFixesTest(unittest.TestCase):
    def test_eof_does_not_drop_pending_frame(self):
        # 旧实现 finally 里 sentinel 挤满队列会 get_nowait 丢掉一个真实待消费帧。
        gate = threading.Event()
        feed = _FakeFeed(prefetch=2, count=3, gate=gate)
        it = iter(feed)
        first = next(it)
        gate.set()
        time.sleep(0.1)  # 生产者放好剩余两帧并 EOF
        rest = list(it)
        ids = [first.pair_id] + [f.pair_id for f in rest]
        self.assertEqual(ids, [0, 1, 2])
        self.assertEqual(feed.prefetch_dropped, 0)

    def test_prefetch_keeps_exactly_queue_capacity_at_eof(self):
        gate = threading.Event()
        feed = _FakeFeed(prefetch=2, count=5, gate=gate)
        it = iter(feed)
        first = next(it)
        gate.set()
        time.sleep(0.35)  # 生产者在消费者取帧前跑完：队列保留最后 2 帧
        rest = list(it)
        self.assertEqual([first.pair_id] + [f.pair_id for f in rest], [0, 3, 4])
        self.assertEqual(feed.prefetch_dropped, 2)

    def test_max_pairs_semantics_and_validation(self):
        with patch("pc.receive.sources.PairReplay", side_effect=lambda root: iter(_fake_replay(4))):
            for mp in (None, 0):
                feed = PairFeed(replay_root="x", max_pairs=mp)
                self.assertEqual([f.pair_id for f in feed], [0, 1, 2, 3])
            feed = PairFeed(replay_root="x", max_pairs=3)
            self.assertEqual([f.pair_id for f in feed], [0, 1, 2])
        with self.assertRaises(ValueError):
            PairFeed(replay_root="x", max_pairs=-1)
        with self.assertRaises(ValueError):
            PairFeed(replay_root="x", idle_timeout_s=0)
        with self.assertRaises(ValueError):
            PairFeed(replay_root="x", idle_timeout_s=float("nan"))
        with self.assertRaises(ValueError):
            PairFeed(replay_root="x", stale_s=-1)

    def test_prefetch_with_max_pairs_delivers_last_queued(self):
        gate = threading.Event()

        def replay(root):
            yield (NS(pair_id=0, ts_diff_ns=0), "L0", "R0")
            gate.wait(2.0)
            for i in range(1, 6):
                yield (NS(pair_id=i, ts_diff_ns=0), f"L{i}", f"R{i}")

        with patch("pc.receive.sources.PairReplay", side_effect=replay):
            feed = PairFeed(replay_root="x", max_pairs=5, prefetch=2)
            it = iter(feed)
            first = next(it)
            gate.set()
            time.sleep(0.35)  # 生产者跑完 5 帧后队列保留最后两帧
            rest = list(it)
        self.assertEqual([first.pair_id] + [f.pair_id for f in rest], [0, 3, 4])
        self.assertEqual(feed.prefetch_dropped, 2)
        self.assertEqual(len(rest) + 1, 3)  # max_pairs=5 且前 2 帧被更新帧挤掉

    def test_prefetch_error_propagates_after_draining(self):
        feed = _FakeFeed(prefetch=2, count=4, fail_at=2)
        with self.assertRaises(ValueError) as ctx:
            list(feed)
        self.assertIn("decode boom 2", str(ctx.exception))
        self.assertIsNotNone(feed._prefetch_error)

    def test_close_unblocks_zmq_prefetch_and_keeps_stats(self):
        feed = PairFeed(endpoint="tcp://127.0.0.1:9", prefetch=2, idle_timeout_s=15.0)
        errors = []

        def consume():
            try:
                for _ in feed:
                    pass
            except Exception as exc:  # pragma: no cover
                errors.append(exc)

        thread = threading.Thread(target=consume, daemon=True)
        thread.start()
        time.sleep(0.2)
        t0 = time.monotonic()
        feed.close()
        thread.join(timeout=2.0)
        elapsed = time.monotonic() - t0
        self.assertFalse(thread.is_alive(), "close 未在合理时间内停止预取/ZMQ poll")
        self.assertLess(elapsed, 1.5)
        self.assertEqual(errors, [])
        self.assertTrue(feed.closed)
        self.assertIsInstance(feed.stats, PairingStats)
        feed.close()  # 幂等

    def test_zmq_pairs_stop_event_validation_and_idempotent_close(self):
        from pc.receive.subscriber import ZmqPairSource

        src = ZmqPairSource("tcp://127.0.0.1:9", poll_ms=20)
        stop = threading.Event()
        done = []

        def consume():
            done.extend(list(src.pairs(stop_event=stop, idle_timeout_s=15.0)))

        thread = threading.Thread(target=consume, daemon=True)
        thread.start()
        time.sleep(0.08)
        t0 = time.monotonic()
        stop.set()
        thread.join(timeout=2.0)
        self.assertFalse(thread.is_alive())
        self.assertLess(time.monotonic() - t0, 1.0)
        self.assertEqual(done, [])
        self.assertIsNone(src.sock)
        self.assertIsInstance(src.stats, PairingStats)
        src.close()  # 幂等

        src2 = ZmqPairSource("tcp://127.0.0.1:9", poll_ms=20)
        try:
            with self.assertRaises(ValueError):
                list(src2.pairs(max_pairs=-1, idle_timeout_s=1.0))
            with self.assertRaises(ValueError):
                list(src2.pairs(max_pairs=1, idle_timeout_s=0))
            self.assertEqual(list(src2.pairs(max_pairs=0, idle_timeout_s=0.05)), [])
        finally:
            src2.close()


class _SlowPipeline:
    def __init__(self, entered=None, release=None, error=None) -> None:
        self.entered = entered
        self.release = release
        self.error = error

    def process(self, left, right, pair_id=None):
        if self.entered is not None:
            self.entered.set()
        if self.release is not None:
            self.release.wait(3.0)
        if self.error is not None:
            raise self.error
        return {"pair_id": pair_id}


class PoolFixesTest(unittest.TestCase):
    def test_submit_after_close_raises(self):
        pool = PipelinePool([_SlowPipeline()]).start()
        pool.close()
        with self.assertRaises(RuntimeError):
            pool.submit(_frame(1))

    def test_worker_error_makes_submit_raise_instead_of_blocking(self):
        pool = PipelinePool([_SlowPipeline(error=RuntimeError("boom"))], queue_depth=1).start()
        try:
            submitted = 0
            with self.assertRaises(RuntimeError):
                t0 = time.monotonic()
                for i in range(20):
                    pool.submit(_frame(i))
                    submitted += 1
                self.fail("submit 未感知到 worker 失败而返回")
            self.assertLess(time.monotonic() - t0, 1.0)
            self.assertLess(submitted, 20)
            with self.assertRaises(RuntimeError) as ctx:
                pool.get(timeout_s=1.0)
            self.assertEqual(str(ctx.exception), "boom")
        finally:
            pool.close()

    def test_close_timeout_keeps_thread_ref_and_retry_joins(self):
        entered, release = threading.Event(), threading.Event()
        pipe = _SlowPipeline(entered=entered, release=release)
        pool = PipelinePool([pipe]).start()
        pool.submit(_frame(1))
        self.assertTrue(entered.wait(1.0))
        pool.close(timeout_s=0.05)
        self.assertEqual(pool.threads_alive(), 1)  # 超时不丢线程引用
        self.assertEqual(len(pool._threads), 1)
        release.set()
        pool.close(timeout_s=2.0)
        self.assertEqual(pool.threads_alive(), 0)
        pool.close()  # 幂等

    def test_close_after_worker_error_does_not_hang(self):
        pool = PipelinePool([_SlowPipeline(error=ValueError("bad"))]).start()
        pool.submit(_frame(1))
        with self.assertRaises(ValueError):
            pool.get(timeout_s=1.0)
        t0 = time.monotonic()
        pool.close()
        pool.close()
        self.assertLess(time.monotonic() - t0, 1.0)

    def test_cloud_error_is_observable_rejects_submit_and_clears_latest(self):
        err = io.StringIO()

        def fn(result):
            if result == "bad":
                raise ValueError("cloud boom")
            return (result, "cloud")

        with contextlib.redirect_stderr(err):
            worker = CloudWorker(fn, queue_depth=2).start()
            try:
                self.assertTrue(worker.submit(1, "ok"))
                self.assertEqual(worker.get(1, timeout_s=1.0), ("ok", "cloud"))
                self.assertEqual(worker.latest(), (1, ("ok", "cloud")))
                self.assertTrue(worker.submit(2, "bad"))
                with self.assertRaises(ValueError) as ctx:
                    worker.get(2, timeout_s=2.0)
                self.assertIsInstance(ctx.exception, ValueError)
                self.assertIn("cloud boom", str(ctx.exception))
                self.assertIsNotNone(worker.error)
                self.assertIsNone(worker.latest())  # 不返回旧云
                self.assertFalse(worker.submit(3, "late"))  # 失败后拒绝 submit
                self.assertTrue(worker.close())
                self.assertTrue(worker.close())
            finally:
                worker.close()
        self.assertIn("点云线程失败", err.getvalue())
        self.assertIn("cloud boom", err.getvalue())

    def test_cloud_close_timeout_retry_and_latest_retained(self):
        entered, release = threading.Event(), threading.Event()

        def fn(result):
            entered.set()
            release.wait(2.0)
            return result

        worker = CloudWorker(fn).start()
        worker.submit(7, "r7")
        self.assertTrue(entered.wait(1.0))
        self.assertFalse(worker.close(timeout_s=0.05))
        release.set()
        self.assertTrue(worker.close(timeout_s=2.0))
        self.assertEqual(worker.latest(), (7, "r7"))
        self.assertEqual(worker.get(7), "r7")


class PreviewFixesTest(unittest.TestCase):
    def test_worker_error_is_exposed_and_next_job_runs(self):
        updates = []

        class FakeServer:
            def update(self, view, stats):
                updates.append((view, dict(stats)))

        calls = [ValueError("compose boom"), "view2"]
        err = io.StringIO()
        with patch.object(preview, "composite", side_effect=calls), \
                contextlib.redirect_stderr(err):
            worker = preview.PreviewWorker(FakeServer()).start()
            try:
                worker.submit(result="r1", calib=None, stats={"pair_id": 1})
                deadline = time.time() + 2.0
                while worker.error is None and time.time() < deadline:
                    time.sleep(0.01)
                self.assertIsInstance(worker.error, ValueError)
                worker.submit(result="r2", calib=None, stats={"pair_id": 2})
                deadline = time.time() + 2.0
                while not updates and time.time() < deadline:
                    time.sleep(0.01)
                self.assertEqual([u[0] for u in updates], ["view2"])
                self.assertEqual(updates[0][1]["pair_id"], 2)
                self.assertTrue(worker.close())
                self.assertTrue(worker.close())
            finally:
                worker.close()
        self.assertIn("compose boom", err.getvalue())

    def test_worker_close_timeout_retry_and_counts_pending_drop(self):
        entered, release = threading.Event(), threading.Event()

        def compose(*args, **kwargs):
            entered.set()
            release.wait(2.0)
            return "view"

        with patch.object(preview, "composite", side_effect=compose):
            worker = preview.PreviewWorker(type("S", (), {"update": lambda self, v, s: None})()).start()
            worker.submit(result="a", calib=None, stats={})
            self.assertTrue(entered.wait(1.0))
            worker.submit(result="b", calib=None, stats={})  # 排队等待
            dropped_before = worker.dropped
            self.assertFalse(worker.close(timeout_s=0.05))
            self.assertGreaterEqual(worker.dropped, dropped_before + 1)  # close 丢弃未开始帧
            release.set()
            self.assertTrue(worker.close(timeout_s=2.0))

    def test_composite_rejects_bad_scale(self):
        for bad in (0.0, -0.5, float("nan"), float("inf")):
            with self.subTest(scale=bad), self.assertRaises(ValueError):
                preview.composite(None, None, bad)

    def test_server_close_joins_http_thread_and_is_idempotent(self):
        srv = preview.PreviewServer(host="127.0.0.1", port=0, quality=70).start()
        thread = srv._thread
        self.assertIsNotNone(thread)
        srv.close()
        self.assertFalse(thread.is_alive())
        self.assertIsNone(srv._thread)
        srv.close()

    def test_cloud_view_failure_is_reported(self):
        err = io.StringIO()
        with patch.object(pcl, "cloud_from_result", side_effect=RuntimeError("pc boom")), \
                contextlib.redirect_stderr(err):
            out = preview._cloud_view(NS(), object(), 8, 6, cloud=None)
        self.assertEqual(out.shape, (6, 8, 3))
        self.assertEqual(int(out.sum()), 0)
        self.assertIn("点云视图计算失败", err.getvalue())
        self.assertIn("pc boom", err.getvalue())


def _ply_header(n: int) -> bytes:
    return (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {n}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "end_header\n"
    ).encode("ascii")


class PointcloudFixesTest(unittest.TestCase):
    def test_write_ply_validation(self):
        pts = np.zeros((2, 3), np.float32)
        cols = np.zeros((2, 3), np.uint8)
        bad_cases = [
            (pts.reshape(3, 2), cols),
            (pts, cols[:1]),
            (pts, np.full((2, 3), 1.0)),            # 浮点颜色：不再静默截断
            (pts, np.full((2, 3), 300, np.int32)),  # 越界
            (pts, np.full((2, 3), -1, np.int32)),
            (np.array([[np.nan, 0, 0], [0, 0, 0]], np.float32), cols),
            (np.array([[np.inf, 0, 0], [0, 0, 0]], np.float32), cols),
            (np.array([[1e39, 0, 0], [0, 0, 0]], np.float64), cols),  # cast float32 溢出
            ([[0, 0]], cols),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            for i, (p, c) in enumerate(bad_cases):
                path = Path(tmp) / f"bad_{i}.ply"
                with self.subTest(i=i), self.assertRaises(ValueError):
                    pcl.write_ply(path, p, c)
                self.assertFalse(path.exists())

    def test_write_read_roundtrip_and_read_ply_strictness(self):
        base = _ply_header(1)
        raw = struct.pack("<fffBBB", 1.0, 2.0, 3.0, 10, 20, 30)

        def write(tmp, name, data):
            path = Path(tmp) / name
            path.write_bytes(data)
            return path

        with tempfile.TemporaryDirectory() as tmp:
            # 合法文件 + comment/obj_info 头行
            good = write(tmp, "good.ply",
                         b"ply\ncomment made by test\nobj_info hi\n" + _ply_header(1)[4:] + raw)
            pts, cols = pcl.read_ply(good)
            self.assertEqual(pts.tolist(), [[1.0, 2.0, 3.0]])
            self.assertEqual(cols.tolist(), [[30, 20, 10]])  # BGR
            # write_ply → read_ply
            p2 = pcl.write_ply(Path(tmp) / "w.ply", pts, cols)
            got_p, got_c = pcl.read_ply(p2)
            self.assertEqual(got_p.tobytes(), pts.tobytes())
            self.assertEqual(got_c.tobytes(), cols.tobytes())

            face_first = write(tmp, "face_first.ply", (
                b"ply\nformat binary_little_endian 1.0\n"
                b"element face 1\nproperty list uchar int vertex_indices\n"
                b"element vertex 1\nproperty float x\nproperty float y\nproperty float z\n"
                b"property uchar red\nproperty uchar green\nproperty uchar blue\n"
                b"end_header\n" + b"\x03\x00\x00\x00" + b"\x00" * 12
            ))
            trailing = write(tmp, "trailing.ply", base + raw + b"EXTRA")
            neg = write(tmp, "neg.ply", base.replace(b"vertex 1", b"vertex -1") + raw)
            ascii_doc = write(tmp, "ascii.ply", (
                b"ply\nformat ascii 1.0\ncomment format binary_little_endian 1.0\n"
                b"element vertex 1\nproperty float x\nproperty float y\nproperty float z\n"
                b"property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n1 2 3 10 20 30\n"
            ))
            extra_elem = write(tmp, "face_after.ply", (
                _ply_header(1) + raw +
                b"element face 1\nproperty list uchar int vertex_indices\nend_header\n"
            ).replace(b"end_header\n", b"element face 1\nproperty list uchar int vertex_indices\nend_header\n", 1)
             if False else (
                b"ply\nformat binary_little_endian 1.0\n"
                b"element vertex 1\nproperty float x\nproperty float y\nproperty float z\n"
                b"property uchar red\nproperty uchar green\nproperty uchar blue\n"
                b"element face 1\nproperty list uchar int vertex_indices\n"
                b"end_header\n" + raw
            ))
            short = write(tmp, "short.ply", base + raw[:-2])
            bad_prop = write(tmp, "badprop.ply", base.replace(b"property uchar red", b"property float red") + raw)
            for name, path in [("face-first", face_first), ("trailing", trailing),
                               ("neg", neg), ("ascii-doc", ascii_doc),
                               ("extra element", extra_elem), ("short", short),
                               ("bad prop", bad_prop)]:
                with self.subTest(case=name), self.assertRaises(ValueError):
                    pcl.read_ply(path)

    def test_depth_visualization_rejects_nonpositive_or_nonfinite_range(self):
        d = np.array([[0.5, 0.0]], np.float32)
        for bad in (0.0, -1.0, float("nan"), float("inf"), float("-inf")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                pcl.depth_visualization(d, bad)
        out = pcl.depth_visualization(d, 2.0)
        self.assertEqual(out.shape, (1, 2, 3))
        self.assertEqual(out[0, 1].tolist(), [0, 0, 0])

    def test_exclude_points_in_boxes_accepts_ndarray_and_none(self):
        rng = np.random.default_rng(3)
        pts = rng.uniform(0.2, 4.0, (200, 3)).astype(np.float32)
        cols = rng.integers(0, 256, (200, 3), dtype=np.uint8)
        calib = NS(focal_px=500.0, cx=320.0, cy=240.0)
        boxes = np.array([[50.0, 40.0, 120.0, 110.0]], dtype=np.float64)
        p1, c1 = pcl.exclude_points_in_boxes(pts, cols, calib, boxes)
        p2, c2 = pcl.exclude_points_in_boxes(pts, cols, calib, [tuple(boxes[0])])
        self.assertEqual(p1.tobytes(), p2.tobytes())
        self.assertEqual(c1.tobytes(), c2.tobytes())
        # 空 ndarray / None 不再抛 truth value ambiguous
        for empty in (np.empty((0, 4)), None, []):
            pe, ce = pcl.exclude_points_in_boxes(pts, cols, calib, empty)
            self.assertEqual(pe.tobytes(), pts.tobytes())
            self.assertEqual(ce.tobytes(), cols.tobytes())
            self.assertIsNot(pe, pts)


class LiveFixesTest(unittest.TestCase):
    def test_cloud_schedule_aligns_save_frames(self):
        for cloud_every, save_every in ((3, 2), (1, 30), (4, 30), (3, 0), (3, 1), (3, 30)):
            for frames in range(60):
                submit, save = _cloud_schedule(frames, cloud_every, save_every)
                expected_save = bool(save_every and (frames + 1) % save_every == 0)
                self.assertEqual(save, expected_save, (cloud_every, save_every, frames))
                if save:
                    self.assertTrue(submit, f"保存帧未提交云: save_every={save_every} frames={frames}")
                if frames % cloud_every == 0:
                    self.assertTrue(submit)

    def test_overlay_saver_imwrite_false_and_close_timeout(self):
        rng = np.random.default_rng(21)
        entered, release = threading.Event(), threading.Event()

        def slow_imwrite(path, img):
            if "overlay_00030" in str(path):
                entered.set()
                release.wait(2.0)
            return True

        with tempfile.TemporaryDirectory() as tmp, \
                patch("pc.receive.live.cv2.imwrite", side_effect=slow_imwrite):
            saver = _OverlaySaver(tmp)
            saver.submit(30, _overlay_result(rng), None)
            self.assertTrue(entered.wait(1.0))
            self.assertFalse(saver.close(timeout_s=0.05))
            release.set()
            self.assertTrue(saver.close(timeout_s=2.0))
            self.assertFalse(saver.submit(60, _overlay_result(rng), None))  # 已关闭拒绝
            self.assertEqual(saver.saved, 1)

    def test_invalid_args_rejected_before_config_load(self):
        cases = [
            ["--workers", "-1"], ["--preview-scale", "0"], ["--preview-scale", "-0.5"],
            ["--preview-scale", "nan"], ["--preview-scale", "inf"],
            ["--cloud-every", "0"], ["--save-every", "-1"], ["--save-cloud-every", "-1"],
            ["--preview-every", "0"], ["--preview-quality", "0"], ["--preview-quality", "101"],
            ["--preview-port", "-1"], ["--preview-port", "70000"], ["--max-pairs", "-1"],
            ["--idle-timeout", "0"], ["--idle-timeout", "-1"], ["--idle-timeout", "nan"],
            ["--prefetch", "-1"], ["--opencv-threads", "-1"],
        ]
        with patch("pc.receive.live.load_config") as load_cfg, \
                contextlib.redirect_stderr(io.StringIO()):
            for argv in cases:
                with self.subTest(argv=argv):
                    with self.assertRaises(SystemExit) as ctx:
                        live.main(argv)
                    self.assertEqual(ctx.exception.code, 2)
            load_cfg.assert_not_called()

    def test_preview_bind_failure_returns_2_before_opening_input(self):
        sock = socket.socket()
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", 0))
        sock.listen(1)
        port = sock.getsockname()[1]
        err = io.StringIO()
        try:
            with tempfile.TemporaryDirectory() as tmp, \
                    patch("pc.receive.live.load_config", return_value=NS(camera=NS(fps=30))), \
                    patch("pc.receive.live.CalibrationResult.load", return_value=object()), \
                    patch("pc.receive.live.build_pipeline", return_value=NS(temporal=None)), \
                    patch("pc.receive.live.PairFeed") as pair_feed, \
                    contextlib.redirect_stderr(err):
                out = Path(tmp) / "out"
                rc = live.main([
                    "--replay-root", "fake", "--out", str(out), "--workers", "1",
                    "--preview-host", "127.0.0.1", "--preview-port", str(port),
                ])
            self.assertEqual(rc, 2)
            self.assertIn("启动失败", err.getvalue())
            self.assertFalse(out.exists())
            pair_feed.assert_not_called()
        finally:
            sock.close()

    @unittest.skipUnless(
        (RUNS / "weak_wall_20261213" / "wall_174").is_dir()
        and (REPO / "configs/pc640_live.yaml").is_file()
        and (REPO / "data/calib/stereo_calib_640.npz").is_file(),
        "需要本地回放数据与标定文件",
    )
    def test_real_replay_save_cloud_aligned_and_stale_artifacts_cleaned(self):
        out = Path(tempfile.mkdtemp(prefix="audit_live_"))
        out.mkdir(parents=True, exist_ok=True)
        (out / "overlay_99999.png").write_bytes(b"stale")
        (out / "source_99999.png").write_bytes(b"stale")
        (out / "cloud_99999.ply").write_bytes(b"stale")
        err, stdout = io.StringIO(), io.StringIO()
        try:
            with contextlib.redirect_stderr(err), contextlib.redirect_stdout(stdout):
                rc = live.main([
                    "--replay-root", str(RUNS / "weak_wall_20261213" / "wall_174"),
                    "--config", str(REPO / "configs/pc640_live.yaml"),
                    "--calib", str(REPO / "data/calib/stereo_calib_640.npz"),
                    "--out", str(out), "--max-pairs", "4", "--workers", "1",
                    "--opencv-threads", "1", "--prefetch", "0", "--preview-port", "0",
                    "--save-cloud-every", "2", "--cloud-every", "3", "--save-every", "0",
                ])
            self.assertEqual(rc, 0, err.getvalue())
            self.assertNotIn("保存点云失败", err.getvalue())
            self.assertFalse((out / "overlay_99999.png").exists())
            self.assertFalse((out / "source_99999.png").exists())
            self.assertFalse((out / "cloud_99999.ply").exists())
            self.assertFalse((out / "overlay_00001.png").exists())
            for name in ("cloud_00002.ply", "cloud_00004.ply"):
                pts, cols = pcl.read_ply(out / name)
                self.assertGreater(len(pts), 0, name)
                self.assertEqual(cols.shape, (len(pts), 3))
            summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["pairs"], 4)
            self.assertEqual(summary["prefetch"], {"queue": 0, "dropped": 0, "drain_latest": True})
            self.assertEqual(summary["cloud"]["save_failed"], 0)
            self.assertIsNone(summary["cloud"]["error"])
            self.assertEqual(summary["overlay"], {"workers": 0})
            self.assertEqual(len((out / "objects.jsonl").read_text(encoding="utf-8").splitlines()), 4)
        finally:
            import shutil
            shutil.rmtree(out, ignore_errors=True)


def _overlay_result(rng, h=12, w=16):
    left = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
    disp = rng.uniform(0.3, 2.0, (h, w)).astype(np.float32)
    source = rng.integers(0, 3, (h, w), dtype=np.uint8)
    return NS(rectified_left=left, objects=(),
              fused=NS(disp=disp, source=source))


class RosFixesTest(unittest.TestCase):
    def test_pipeline_config_validation(self):
        good = NS(pointcloud=NS(max_depth_m=6.0, object_cloud_stride=2,
                                obstacle_box_margin_px=0.0))
        self.assertIsNone(node._validate_pipeline_config(good, 0.005, 1))
        self.assertIsNone(node._validate_pipeline_config(good, 0.0, 2))
        for voxel, stride in ((-0.01, 1), (float("nan"), 1), (float("inf"), 1),
                              (0.005, 0), (0.005, -2)):
            self.assertIsNotNone(node._validate_pipeline_config(good, voxel, stride))
        for bad in (NS(max_depth_m=0.0, object_cloud_stride=2, obstacle_box_margin_px=0.0),
                    NS(max_depth_m=6.0, object_cloud_stride=0, obstacle_box_margin_px=0.0),
                    NS(max_depth_m=6.0, object_cloud_stride=2, obstacle_box_margin_px=-1.0),
                    NS(max_depth_m=float("nan"), object_cloud_stride=2, obstacle_box_margin_px=0.0)):
            self.assertIsNotNone(node._validate_pipeline_config(NS(pointcloud=bad), 0.005, 1))

    def test_pack_current_shape_and_dtype_validation(self):
        pts = np.zeros((3, 3), np.float32)
        cols = np.zeros((3, 3), np.uint8)
        Msg = node._pack_pointcloud2
        with self.assertRaises(ValueError):
            Msg(_PackMsg, _PackField, np.zeros((3, 4), np.float32), cols, "c", "s")
        with self.assertRaises(ValueError):
            Msg(_PackMsg, _PackField, pts, np.zeros((3, 4), np.uint8), "c", "s")
        with self.assertRaises(ValueError):
            Msg(_PackMsg, _PackField, pts, np.zeros((2, 3), np.uint8), "c", "s")
        with self.assertRaises(ValueError):
            Msg(_PackMsg, _PackField, pts, cols, "c", "s", "bgr")
        # 空输入保持兼容（[] 可接受）
        self.assertEqual(Msg(_PackMsg, _PackField, [], [], "c", "s").width, 0)
        # object cloud
        ids = np.zeros(3, np.uint16)
        with self.assertRaises(ValueError):
            node._pack_object_cloud2(_PackMsg, _PackField, pts, cols,
                                     np.zeros(3, np.float32), "c", "s")
        with self.assertRaises(ValueError):
            node._pack_object_cloud2(_PackMsg, _PackField, pts, cols,
                                     np.array([0, 1, 70000], np.int64), "c", "s")
        with self.assertRaises(ValueError):
            node._pack_object_cloud2(_PackMsg, _PackField, pts, cols,
                                     np.zeros(2, np.uint16), "c", "s")
        self.assertEqual(node._pack_object_cloud2(
            _PackMsg, _PackField, pts, cols, ids, "c", "s").width, 3)

    def test_pack_image_shape_dtype_validation(self):
        with self.assertRaises(ValueError):
            node._pack_image(_PackImage, np.zeros((4, 4, 4), np.uint8), "bgr8", "c", None)
        with self.assertRaises(ValueError):
            node._pack_image(_PackImage, np.zeros((4, 4), np.uint8), "bgr8", "c", None)
        with self.assertRaises(ValueError):
            node._pack_image(_PackImage, np.zeros((4, 4), bool), "mono8", "c", None)
        with self.assertRaises(ValueError):
            node._pack_image(_PackImage, np.zeros((4, 4), np.uint16), "mono8", "c", None)
        with self.assertRaises(ValueError):
            node._pack_image(_PackImage, np.zeros((4, 4, 3), np.uint8), "mono8", "c", None)
        mask = np.array([[0, 255]], np.uint8)
        msg = node._pack_image(_PackImage, mask, "mono8", "c", None)
        self.assertEqual(bytes(msg.data), b"\x00\xff")

    def test_latest_eof_flushes_last_and_discard_drops(self):
        slot = node._LatestForRos(0.05)
        slot.offer("a", 1)
        self.assertEqual(slot.take(), ("a", 1))
        slot.offer("b", 2)
        t0 = time.monotonic()
        slot.finish()  # EOF：pending 立即到期，不等 50ms 节拍
        self.assertEqual(slot.take(), ("b", 2))
        self.assertLess(time.monotonic() - t0, 0.04)
        self.assertIsNone(slot.take())
        slot.offer("c", 3)  # finish 后忽略
        self.assertIsNone(slot.take())

        slot2 = node._LatestForRos(0.05)
        slot2.offer("x", 9)
        slot2.finish(discard=True)
        self.assertIsNone(slot2.take())

    def test_main_rejects_new_invalid_args_before_run(self):
        cases = [["--max-pairs", "-1"], ["--idle-timeout", "0"],
                 ["--idle-timeout", "nan"], ["--voxel-size", "-0.1"],
                 ["--voxel-size", "nan"], ["--stride", "0"], ["--stride", "-1"]]
        with patch.object(node, "run") as run:
            for extra in cases:
                with self.subTest(argv=extra), contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit) as ctx:
                        node.main(["--calib", "unused", *extra])
                    self.assertEqual(ctx.exception.code, 2)
            run.assert_not_called()


# 复用 test_ros_packed_rgb 里的轻量消息替身名称
class _PackField:
    FLOAT32, UINT8, UINT16, UINT32 = 7, 2, 4, 6

    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


class _PackMsg:
    def __init__(self):
        self.header = NS(stamp=None, frame_id="")


class _PackImage:
    def __init__(self):
        self.header = NS(stamp=None, frame_id="")


if __name__ == "__main__":
    unittest.main()
