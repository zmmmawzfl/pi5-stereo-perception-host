"""第二轮 live 优化回归测试：结果消费线程/异步落盘/非阻塞队列、voxel 大点云与预览像素等价。"""
from __future__ import annotations

import contextlib
import io
import math
import sys
import tempfile
import threading
import time
import unittest
from array import array
from pathlib import Path
from types import SimpleNamespace as NS
from types import SimpleNamespace
from typing import Any, Optional
from unittest.mock import MagicMock, Mock, patch

import cv2
import numpy as np

from pc.depth.pointcloud import voxel_downsample
from pc.fuse.router import SOURCE_LEARNED, SOURCE_SGBM
from pc.receive.live import _OverlaySaver, _pump
from pc.receive.pool import CloudWorker, PipelinePool
from pc.receive.preview import _cloud_view, composite
from pc.receive.sources import PairFrame
from pc.validate.visualize import draw_objects, source_map
from tests.test_voxel_equivalence import check_pair, reference_voxel


class _FakePool:
    """最小 pool 替身：get 支持 timeout；可选在 get 时抛错。"""

    def __init__(self, *, get_error: Optional[BaseException] = None,
                 produce: bool = True) -> None:
        self._cond = threading.Condition()
        self._ready: list = []
        self._get_error = get_error
        self._produce = produce
        self.submitted = 0
        self.max_inflight = 0
        self._finished = 0
        self._lock = threading.Lock()

    def submit(self, item) -> None:
        with self._lock:
            self.submitted += 1
            self.max_inflight = max(self.max_inflight, self.submitted - self._finished)
        if self._produce:
            with self._cond:
                self._ready.append(item)
                self._cond.notify()

    def mark_handled(self) -> None:
        with self._lock:
            self._finished += 1

    def get(self, timeout_s=None):
        if self._get_error is not None:
            raise self._get_error
        deadline = None if timeout_s is None else time.monotonic() + timeout_s
        with self._cond:
            while not self._ready:
                if deadline is None:
                    self._cond.wait()
                else:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        return None
                    self._cond.wait(remaining)
            return self._ready.pop(0)


def _pair(i: int) -> PairFrame:
    return PairFrame(pair_id=i, skew_ns=0, left=i, right=i)


class PumpTest(unittest.TestCase):
    def test_order_and_inflight_limit(self):
        handled: list[int] = []
        pool = _FakePool()

        def handle(item) -> None:
            time.sleep(0.004)
            handled.append(item)
            pool.mark_handled()

        _pump(range(9), pool, handle, 3)
        self.assertEqual(handled, list(range(9)))
        self.assertEqual(pool.submitted, 9)
        self.assertLessEqual(pool.max_inflight, 3)
        self.assertEqual(pool.max_inflight, 3)

    def test_result_is_handled_while_feed_stalls(self):
        # 旧主循环在 pending<limit 时会先阻塞取下一帧；输入抖动时已完成结果
        # 只能干等。这里 feed 等“结果 0 已处理”后才继续，验证新实现不依赖它。
        handled: list[str] = []
        handled0 = threading.Event()
        stalled = threading.Event()

        def feed():
            yield "a"
            stalled.set()
            if not handled0.wait(2.0):
                raise AssertionError("feed 停顿时结果没有被及时处理")
            yield "b"

        def handle(item) -> None:
            handled.append(item)
            if item == "a":
                handled0.set()

        _pump(feed(), _FakePool(), handle, 3)
        self.assertTrue(stalled.is_set())
        self.assertEqual(handled, ["a", "b"])

    def test_next_frame_is_not_pulled_before_a_slot_frees(self):
        # 回归：若先 next(feed) 攥住下一帧再等空位，输入线程会继续解码丢旧帧，
        # 手里那帧反而更旧。取第 i 帧时（i>=limit）至少已有 i-limit+1 个结果处理完。
        limit = 2
        handled: list[int] = []
        pulled_at: dict[int, int] = {}
        pool = _FakePool()

        def feed():
            for i in range(6):
                pulled_at[i] = len(handled)
                yield i

        def handle(item) -> None:
            time.sleep(0.01)
            handled.append(item)
            pool.mark_handled()

        _pump(feed(), pool, handle, limit)
        self.assertEqual(handled, list(range(6)))
        for i in range(limit, 6):
            self.assertGreaterEqual(
                pulled_at[i], i - limit + 1,
                f"pulled frame {i} too early: handled={pulled_at[i]}")

    def test_on_first_is_called_once_before_submit(self):
        events: list[str] = []
        pool = _FakePool()

        def handle(item) -> None:
            events.append(f"handle-{item}")
            pool.mark_handled()

        _pump(range(3), pool, handle, 2,
              on_first=lambda item: events.append(f"first-{item}"))
        self.assertEqual(events.count("first-0"), 1)
        self.assertEqual([e for e in events if e.startswith("first-")], ["first-0"])
        self.assertLess(events.index("first-0"), events.index("handle-0"))

    def test_handle_error_propagates_and_stops_submitting(self):
        handled: list[int] = []
        boom = ValueError("handle boom")
        pool = _FakePool()

        def handle(item) -> None:
            handled.append(item)
            pool.mark_handled()
            if item == 2:
                raise boom

        with self.assertRaises(ValueError) as ctx:
            _pump(range(100), pool, handle, 2)
        self.assertIs(ctx.exception, boom)
        self.assertEqual(handled, [0, 1, 2])
        self.assertLessEqual(pool.submitted, 4)
        self.assertFalse(any(t.name == "live-handler" and t.is_alive()
                             for t in threading.enumerate()))

    def test_pool_error_propagates(self):
        boom = RuntimeError("pool boom")
        pool = _FakePool(get_error=boom)
        with self.assertRaises(RuntimeError) as ctx:
            _pump(range(10), pool, lambda item: None, 2)
        self.assertIs(ctx.exception, boom)
        self.assertFalse(any(t.name == "live-handler" and t.is_alive()
                             for t in threading.enumerate()))

    def test_feed_keyboard_interrupt_propagates_and_joins_consumer(self):
        handled: list[int] = []

        def feed():
            yield 0
            raise KeyboardInterrupt

        with self.assertRaises(KeyboardInterrupt):
            _pump(feed(), _FakePool(), handled.append, 3)
        self.assertIn(handled, ([], [0]))
        self.assertFalse(any(t.name == "live-handler" and t.is_alive()
                             for t in threading.enumerate()))

    def test_empty_feed_returns_without_handling(self):
        handled: list[int] = []
        t0 = time.monotonic()
        _pump([], _FakePool(), handled.append, 3)
        self.assertEqual(handled, [])
        self.assertLess(time.monotonic() - t0, 0.5)

    def test_limit_one_processes_in_order(self):
        handled: list[int] = []
        pool = _FakePool()

        def handle(item) -> None:
            handled.append(item)
            pool.mark_handled()

        _pump(range(5), pool, handle, 1)
        self.assertEqual(handled, list(range(5)))
        self.assertEqual(pool.max_inflight, 1)


def _overlay_result(rng, h=12, w=16):
    left = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
    disp = rng.uniform(0.3, 2.0, (h, w)).astype(np.float32)
    source = rng.integers(0, 3, (h, w), dtype=np.uint8)
    source[0, :] = SOURCE_SGBM
    source[-1, :] = SOURCE_LEARNED
    return SimpleNamespace(rectified_left=left, objects=(),
                           fused=SimpleNamespace(disp=disp, source=source))


class OverlaySaverTest(unittest.TestCase):
    def test_async_files_match_sync_write_and_order(self):
        rng = np.random.default_rng(7)
        results = {frame: _overlay_result(rng) for frame in (0, 30, 60)}
        with tempfile.TemporaryDirectory() as tmp:
            async_out = Path(tmp) / "async"
            sync_out = Path(tmp) / "sync"
            async_out.mkdir()
            sync_out.mkdir()
            saver = _OverlaySaver(async_out)
            for frame, result in results.items():
                saver.submit(frame, result, None)
            saver.close()
            for frame, result in results.items():
                cv2.imwrite(str(sync_out / f"overlay_{frame:05d}.png"),
                            draw_objects(result.rectified_left, result.objects, None))
                cv2.imwrite(str(sync_out / f"source_{frame:05d}.png"),
                            source_map(result.fused))
            names = sorted(p.name for p in async_out.iterdir())
            self.assertEqual(names, [
                "overlay_00000.png", "overlay_00030.png", "overlay_00060.png",
                "source_00000.png", "source_00030.png", "source_00060.png",
            ])
            for name in names:
                self.assertEqual((async_out / name).read_bytes(),
                                 (sync_out / name).read_bytes(), name)

    def test_writes_happen_in_fifo_order(self):
        rng = np.random.default_rng(11)
        calls: list[str] = []

        def record(path, image):
            calls.append(Path(path).name)
            return True

        with tempfile.TemporaryDirectory() as tmp, \
                patch("pc.receive.live.cv2.imwrite", side_effect=record):
            saver = _OverlaySaver(tmp)
            for frame in (0, 30, 60):
                saver.submit(frame, _overlay_result(rng), None)
            saver.close()
        self.assertEqual(calls, [
            "overlay_00000.png", "source_00000.png",
            "overlay_00030.png", "source_00030.png",
            "overlay_00060.png", "source_00060.png",
        ])

    def test_write_error_is_reported_and_does_not_trip_later_frames(self):
        # H3：单帧失败只报错/计数，不熔断后续帧；不再静默 continue。
        rng = np.random.default_rng(13)
        err = io.StringIO()
        with tempfile.TemporaryDirectory() as tmp, \
                patch("pc.receive.live.cv2.imwrite",
                      side_effect=[RuntimeError("disk full"), True, True, True, True, True]) as mocked, \
                contextlib.redirect_stderr(err):
            saver = _OverlaySaver(tmp)
            for frame in (0, 30, 60):
                saver.submit(frame, _overlay_result(rng), None)
            t0 = time.monotonic()
            saver.close()
            elapsed = time.monotonic() - t0
        self.assertLess(elapsed, 2.0)
        # frame0 overlay 抛错（1 次），source 仍写（1 次）；frame30/60 各 2 次 → 共 6 次写尝试。
        self.assertEqual(mocked.call_count, 6)
        self.assertEqual((saver.saved, saver.failed), (2, 1))
        self.assertIn("disk full", saver.error or "")
        text = err.getvalue()
        self.assertIn("保存 overlay 失败", text)
        self.assertIn("disk full", text)

    def test_imwrite_false_is_counted_and_source_still_written(self):
        rng = np.random.default_rng(14)
        err = io.StringIO()
        with tempfile.TemporaryDirectory() as tmp, \
                patch("pc.receive.live.cv2.imwrite",
                      side_effect=[False, True, True, True]) as mocked, \
                contextlib.redirect_stderr(err):
            saver = _OverlaySaver(tmp)
            for frame in (0, 30):
                saver.submit(frame, _overlay_result(rng), None)
            saver.close()
        # frame0: overlay imwrite 返回 False，source 仍写；frame30: 两张都成功。
        self.assertEqual(mocked.call_count, 4)
        self.assertEqual((saver.saved, saver.failed), (1, 1))
        self.assertIn("imwrite 返回 False", err.getvalue())


class _Pipe:
    def __init__(self, error: Optional[BaseException] = None) -> None:
        self.error = error

    def process(self, left, right, pair_id=None):
        if self.error is not None:
            raise self.error
        return {"pair_id": pair_id}


class PoolTimeoutTest(unittest.TestCase):
    def test_get_timeout_returns_none_then_still_gets_result(self):
        pool = PipelinePool([_Pipe()], queue_depth=1).start()
        try:
            t0 = time.monotonic()
            self.assertIsNone(pool.get(timeout_s=0.03))
            elapsed = time.monotonic() - t0
            self.assertGreaterEqual(elapsed, 0.02)
            self.assertLess(elapsed, 0.5)
            self.assertIsNone(pool.get(timeout_s=0))
            pool.submit(_pair(5))
            item = pool.get(timeout_s=2.0)
            self.assertIsNotNone(item)
            self.assertEqual(item.pair.pair_id, 5)
            # 默认阻塞行为保持不变。
            pool.submit(_pair(6))
            self.assertEqual(pool.get().pair.pair_id, 6)
        finally:
            pool.close()

    def test_get_timeout_still_raises_pipeline_error(self):
        boom = RuntimeError("boom")
        pool = PipelinePool([_Pipe(boom)]).start()
        try:
            pool.submit(_pair(1))
            with self.assertRaises(RuntimeError) as ctx:
                pool.get(timeout_s=2.0)
            self.assertIs(ctx.exception, boom)
        finally:
            pool.close()


class CloudWorkerDropTest(unittest.TestCase):
    def test_submit_never_blocks_and_drops_oldest(self):
        entered = threading.Event()
        release = threading.Event()

        def fn(result):
            entered.set()
            release.wait(2.0)
            return (result, result)

        worker = CloudWorker(fn, queue_depth=2).start()
        try:
            worker.submit(0, "r0")
            self.assertTrue(entered.wait(2.0))
            worker.submit(1, "r1")
            worker.submit(2, "r2")
            t0 = time.monotonic()
            worker.submit(3, "r3")
            elapsed = time.monotonic() - t0
            self.assertLess(elapsed, 0.03)  # 旧实现满队列会阻塞 up to 50 ms
            self.assertEqual(worker.dropped, 1)
        finally:
            release.set()
            try:
                self.assertEqual(worker.get(3, timeout_s=2.0), ("r3", "r3"))
                self.assertIsNone(worker.get(1))  # 最旧的待算帧被丢
            finally:
                worker.close()


class VoxelLargeTest(unittest.TestCase):
    def test_large_cloud_multi_group_matches_reference(self):
        rng = np.random.default_rng(20261218)
        n = 52000
        pts = np.empty((n, 3), np.float32)
        pts[:, 0] = rng.uniform(-2.5, 2.5, n)
        pts[:, 1] = rng.uniform(-1.5, 1.5, n)
        pts[:, 2] = rng.uniform(0.3, 5.0, n)
        # 刻意制造大量同体素点（重复 + 亚毫米抖动）与带并列的色值。
        pts[1000:1600] = pts[0]
        pts[1600:2200] = pts[1] + np.float32(0.0004)
        cols = rng.integers(0, 256, (n, 3), dtype=np.uint8)
        out = voxel_downsample(pts, cols, 0.005)
        self.assertLess(len(out[0]), n)
        check_pair(reference_voxel(pts, cols, 0.005), out, "large 5mm")

    def test_large_cloud_int64_packed_tier_matches_reference(self):
        # 键超出旧 int32 快路径 [-512,512)，但仍在 ±2^20 内：走 int64 packed 档。
        rng = np.random.default_rng(31)
        n = 51000
        keys = rng.integers(-700000, 700001, (n, 3), dtype=np.int64)
        pts = (keys * 0.005 + rng.uniform(0.0002, 0.0048, (n, 3))).astype(np.float32)
        cols = rng.integers(0, 256, (n, 3), dtype=np.uint8)
        out = voxel_downsample(pts, cols, 0.005)
        check_pair(reference_voxel(pts, cols, 0.005), out, "int64 packed")

    def test_large_cloud_out_of_packed_range_falls_back_to_lexsort(self):
        # keys 超出 ±2^20：必须回落旧的 int64 lexsort 路径，结果仍逐字节一致。
        rng = np.random.default_rng(32)
        n = 51000
        keys = rng.integers(-1300000, 1300001, (n, 3), dtype=np.int64)
        pts = (keys * 0.005 + rng.uniform(0.0002, 0.0048, (n, 3))).astype(np.float32)
        cols = rng.integers(0, 256, (n, 3), dtype=np.uint8)
        out = voxel_downsample(pts, cols, 0.005)
        check_pair(reference_voxel(pts, cols, 0.005), out, "lexsort fallback")

    def test_large_cloud_bin_boundaries_match_reference(self):
        # 分档边界：-2^20-1, -2^20, -513, -512, 511, 512, 2^20-1, 2^20 等。
        boundary = [-2**20 - 1, -2**20, -2**20 + 1, -513, -512, -511,
                    0, 511, 512, 1023, 1024, 2**20 - 1, 2**20, 2**20 + 1]
        rng = np.random.default_rng(33)
        per = 4000
        keys = np.repeat(np.array(boundary, np.int64), per)
        order = rng.permutation(len(keys))
        keys = keys[order]
        # 三元组拼成 n>=50000 的点；每个体素内加随机抖动与重复点。
        xyz_keys = np.stack([keys, keys % 977 - 488, (keys // 7) % 977 - 488], axis=1)
        jitter = rng.uniform(0.0002, 0.0048, xyz_keys.shape)
        pts = (xyz_keys.astype(np.float64) * 0.005 + jitter).astype(np.float32)
        cols = rng.integers(0, 256, pts.shape, dtype=np.uint8)
        pts = np.concatenate([pts, pts[:500]], axis=0)
        cols = np.concatenate([cols, cols[:500]], axis=0)
        out = voxel_downsample(pts, cols, 0.005)
        check_pair(reference_voxel(pts, cols, 0.005), out, "bin boundaries")

    def test_large_cloud_noncontiguous_inputs_not_modified(self):
        rng = np.random.default_rng(34)
        base = np.empty((104000, 3), np.float32)
        base[:, 0] = rng.uniform(-2.0, 2.0, 104000)
        base[:, 1] = rng.uniform(-1.0, 1.0, 104000)
        base[:, 2] = rng.uniform(0.4, 4.0, 104000)
        pts = base[::2]  # 非连续
        cols = rng.integers(0, 256, (104000, 3), dtype=np.uint8)[::2]
        pts_before, cols_before = pts.tobytes(), cols.tobytes()
        out = voxel_downsample(pts, cols, 0.005)
        self.assertEqual(pts.tobytes(), pts_before)
        self.assertEqual(cols.tobytes(), cols_before)
        check_pair(reference_voxel(pts, cols, 0.005), out, "noncontiguous")

    def test_small_cloud_30mm_matches_reference(self):
        rng = np.random.default_rng(35)
        n = 4000
        pts = np.empty((n, 3), np.float32)
        pts[:, 0] = rng.uniform(-2.0, 2.0, n)
        pts[:, 1] = rng.uniform(-1.0, 1.0, n)
        pts[:, 2] = rng.uniform(0.4, 4.0, n)
        cols = rng.integers(0, 256, (n, 3), dtype=np.uint8)
        out = voxel_downsample(pts, cols, 0.03)
        self.assertLess(len(out[0]), n)
        check_pair(reference_voxel(pts, cols, 0.03), out, "small 30mm")

    def test_large_cloud_single_group_special_values_match_reference(self):
        # 大点云全部为单点体素：sNaN 在旧路径会经 float64→float32 被 quiet，
        # 新快路径必须逐字节复现（含 qNaN payload、±Inf、-0.0、次正规、极值）。
        n = 51000
        special_bits = [0x7FC12345, 0x7F800001, 0xFF80002A, 0x7F800000,
                        0xFF800000, 0x80000000, 0x00000001, 0x007FFFFF,
                        0x7F7FFFFF, 0xFF7FFFFF, 0x00000000, 0x7FC00000,
                        0xFFC00001, 0x00000002]
        idx = np.arange(n, dtype=np.int64)
        pts = np.empty((n, 3), np.float32)
        pts[:, 0] = np.float32(1.5)
        pts[:, 0][:len(special_bits)] = np.array(special_bits, np.uint32).view(np.float32)
        pts[:, 1] = (idx % 300) * np.float32(10.0)
        pts[:, 2] = (idx // 300) * np.float32(10.0)
        rng = np.random.default_rng(36)
        cols = rng.integers(0, 256, (n, 3), dtype=np.uint8)
        with np.errstate(invalid="ignore"):
            out = voxel_downsample(pts, cols, 1.0)
            ref = reference_voxel(pts, cols, 1.0)
        self.assertEqual(len(out[0]), n)  # 每点一个体素
        check_pair(ref, out, "single specials large")

    def test_large_cloud_multi_group_special_values_match_reference(self):
        # 特殊值（含 sNaN/±Inf/-0.0/次正规/极值）落在同一个多点体素内，
        # 与普通单点体素混合：多点组走原 reduceat 语义，单点组走快路径。
        n = 51000
        special_bits = [0x7FC12345, 0x7F800001, 0xFF80002A, 0x7F800000,
                        0xFF800000, 0x80000000, 0x00000001, 0x007FFFFF,
                        0x7F7FFFFF, 0xFF7FFFFF]
        idx = np.arange(n, dtype=np.int64)
        pts = np.empty((n, 3), np.float32)
        pts[:, 0] = np.float32(1.5)
        pts[:, 1] = (idx % 300) * np.float32(10.0)
        pts[:, 2] = (idx // 300) * np.float32(100.0)
        special = np.array(special_bits, np.uint32).view(np.float32)
        for base in (0, 20, 40):  # 每个特殊值 3 个重复点 → 同体素
            pts[base:base + 10, 0] = special
            pts[base:base + 10, 1] = np.arange(10, dtype=np.float32) * np.float32(10.0)
            pts[base:base + 10, 2] = np.float32(0.0)
        rng = np.random.default_rng(37)
        cols = rng.integers(0, 256, (n, 3), dtype=np.uint8)
        with np.errstate(invalid="ignore"):
            out = voxel_downsample(pts, cols, 1.0)
            ref = reference_voxel(pts, cols, 1.0)
        self.assertEqual(len(out[0]), n - 20)  # 10 组各合并 3→1
        check_pair(ref, out, "multi specials large")


class PreviewEquivalenceTest(unittest.TestCase):
    def test_cloud_view_matches_legacy_pixels(self):
        rng = np.random.default_rng(99)

        def cloud(n, zlo=0.4, zhi=5.5, xlo=-2.5, xhi=2.5, ylo=-1.7, yhi=1.7):
            pts = np.empty((n, 3), np.float32)
            pts[:, 0] = rng.uniform(xlo, xhi, n)
            pts[:, 1] = rng.uniform(ylo, yhi, n)
            pts[:, 2] = rng.uniform(zlo, zhi, n)
            cols = rng.integers(0, 256, (n, 3), dtype=np.uint8)
            return pts, cols

        boundary = np.array([
            [2.8, 0.0, 1.0], [-2.8, 0.0, 1.0], [0.0, 2.0, 1.0], [0.0, -2.0, 1.0],
            [0.0, 0.0, 0.2], [0.0, 0.0, 6.0], [0.0, 0.0, 0.21], [0.0, 0.0, 5.99],
            [np.nan, 0.0, 1.0], [0.0, np.inf, 1.0], [0.0, 0.0, -1.0],
            [0.1, 0.0, 0.5], [-0.1, 0.0, 0.5], [0.1, 0.15, 1.5], [-0.1, -0.15, 1.5],
            [0.2, 0.1, 2.0], [-0.2, -0.1, 2.0], [0.0, 0.0, 3.0], [0.05, 0.02, 4.0],
            [1.0, 0.5, 2.5], [-1.0, -0.5, 2.5], [1.5, 0.8, 3.5], [-1.5, -0.8, 3.5],
        ], dtype=np.float32)
        boundary_cols = rng.integers(0, 256, (len(boundary), 3), dtype=np.uint8)
        same = np.tile(np.array([[0.3, 0.1, 1.2]], np.float32), (40, 1))
        same_cols = rng.integers(0, 256, (40, 3), dtype=np.uint8)
        dark = cloud(20000)
        bright_pts, _ = cloud(20000)
        bright_cols = np.full((20000, 3), 250, np.uint8)
        cases = [
            ("large>30k", cloud(36000), (320, 240)),
            ("20k->2x2", dark, (320, 240)),
            ("wide", cloud(25000, zlo=0.5, zhi=3.0, xlo=-2.0, xhi=2.0), (480, 160)),
            ("boundary", (boundary, boundary_cols), (320, 240)),
            ("all-out", (np.array([[5.0, 0.0, 1.0], [0.0, 0.0, 9.0]], np.float32),
                         np.zeros((2, 3), np.uint8)), (320, 240)),
            ("few", (boundary[:5], boundary_cols[:5]), (320, 240)),
            ("duplicate-depth", (same, same_cols), (320, 240)),
            ("bright-gain1", (bright_pts, bright_cols), (320, 240)),
            ("narrow-span", (np.tile(np.array([[0.05, 0.03, 1.5]], np.float32), (20, 1)),
                             same_cols[:20]), (160, 120)),
        ]
        for name, cloud_data, (w, h) in cases:
            with self.subTest(case=name):
                expected = legacy_cloud_view(None, None, w, h, cloud=cloud_data)
                actual = _cloud_view(None, None, w, h, cloud=cloud_data)
                self.assertEqual(actual.dtype, expected.dtype)
                self.assertEqual(actual.shape, expected.shape)
                np.testing.assert_array_equal(actual, expected)

    def test_show_raw_mask_single_channel_resize_matches_legacy(self):
        # composite 旧实现：valid>0 → 0/255 单通道 → GRAY2BGR → INTER_NEAREST resize；
        # 新实现先 resize 单通道再 GRAY2BGR。逐通道 NEAREST 独立，应逐像素相同。
        rng = np.random.default_rng(303)
        valid_cases = [
            rng.integers(0, 2, (9, 17), dtype=np.uint8) * 255,
            rng.integers(0, 3, (12, 20), dtype=np.uint8),
            np.array([[0, 255, 0], [255, 0, 255]], np.uint8),
        ]
        sizes = [(20, 12), (6, 4), (40, 24), (1, 1)]
        for valid in valid_cases:
            for w, h in sizes:
                with self.subTest(valid=valid.shape, size=(w, h)):
                    old = np.where(valid > 0, 255, 0).astype(np.uint8)
                    old = cv2.cvtColor(old, cv2.COLOR_GRAY2BGR)
                    if old.shape[:2] != (h, w):
                        old = cv2.resize(old, (w, h), interpolation=cv2.INTER_NEAREST)
                    new = (valid > 0).astype(np.uint8)
                    new *= 255
                    if new.shape[:2] != (h, w):
                        new = cv2.resize(new, (w, h), interpolation=cv2.INTER_NEAREST)
                    new = cv2.cvtColor(new, cv2.COLOR_GRAY2BGR)
                    np.testing.assert_array_equal(new, old)


def legacy_cloud_view(result: Any, calib: Any, w: int, h: int, *,
                stride: int = 4, voxel_size_m: float = 0.03,
                cloud: Optional[tuple[np.ndarray, np.ndarray]] = None) -> np.ndarray:
    """把点云画成有透视的场景图；没有标定/点时返回黑图。

    之前的 XZ 俯视图只能看平面位置，墙上/桌上的结构看不出来。这里用
    正视 + 轻微俯视的透视投影，不做 yaw，避免地面和整幅点云被拧斜；
    保留 RGB，远处先画、近处后画；水平网格线给深度参照。
    """
    canvas = np.zeros((h, w, 3), np.uint8)
    if cloud is not None:
        pts, colors = cloud
    else:
        if calib is None:
            return canvas
        try:
            from pc.depth.pointcloud import cloud_from_result

            pts, colors = cloud_from_result(
                result, calib,
                stride=max(1, int(stride)),
                max_depth_m=6.0,
                voxel_size_m=float(voxel_size_m),
            )
        except Exception:
            return canvas
    pts = np.asarray(pts, np.float32)
    colors = np.asarray(colors, np.uint8)
    if len(pts) == 0:
        return canvas
    # 5 mm 点云可能有几万到十几万点，而预览面板只有几百像素宽；
    # 全量排序/绘制会拖慢主循环。预览抽稀到 3 万点即可，PLY 和 ROS 输出不受影响。
    if len(pts) > 30000:
        step = int(math.ceil(len(pts) / 30000.0))
        pts, colors = pts[::step], colors[::step]
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    ok = (np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
          & (z > 0.2) & (z < 6.0) & (np.abs(x) < 2.8) & (np.abs(y) < 2.0))
    if not ok.any():
        return canvas
    x, y, z, colors = x[ok], y[ok], z[ok], colors[ok]
    # 低光场景的 RGB 很暗，但直接乘 3 再加 50 会把颜色洗成灰白。
    # 用同一个增益乘 BGR，再在 HSV 里补饱和度，亮度上来但色相还在。
    cf = colors.astype(np.float32)
    hi = float(np.percentile(cf, 95)) if cf.size else 0.0
    gain = float(np.clip(220.0 / max(hi, 1.0), 1.0, 6.0))
    cf = np.clip(cf * gain, 0, 255).astype(np.uint8).reshape(-1, 1, 3)
    hsv = cv2.cvtColor(cf, cv2.COLOR_BGR2HSV)
    hsv[..., 1] = np.clip(hsv[..., 1].astype(np.float32) * 1.5 + 12, 0, 255).astype(np.uint8)
    hsv[..., 2] = np.clip(hsv[..., 2].astype(np.float32) * 1.15, 0, 255).astype(np.uint8)
    colors = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR).reshape(-1, 3)

    # 不做 yaw：yaw 会让地面参考线和整幅点云倾斜；轻微俯视保留纵深。
    yaw, pitch = 0.0, np.radians(10.0)
    xp = x * np.cos(yaw) + z * np.sin(yaw)
    zp = -x * np.sin(yaw) + z * np.cos(yaw)
    yp = y * np.cos(pitch) - zp * np.sin(pitch)
    dep = y * np.sin(pitch) + zp * np.cos(pitch)
    ok = dep > 0.2
    xp, yp, zp, dep, colors = xp[ok], yp[ok], zp[ok], dep[ok], colors[ok]
    if len(dep) < 8:
        return canvas
    u = xp / dep
    v = yp / dep
    ulo, uhi = np.percentile(u, [1, 99])
    vlo, vhi = np.percentile(v, [1, 99])
    if uhi - ulo < 1e-6:
        uhi = ulo + 1.0
    if vhi - vlo < 1e-6:
        vhi = vlo + 1.0

    # 关键：u/v 用同一个像素比例，而不是各自铺满宽度/高度。
    # 底部点云格是 3:1 的横条；分别归一化会把点云横向拉扁。
    span_u = max(uhi - ulo, 1e-6)
    span_v = max(vhi - vlo, 1e-6)
    scale = min((w * 0.94) / span_u, (h * 0.88) / span_v)
    cu, cv = (ulo + uhi) * 0.5, (vlo + vhi) * 0.5

    def to_px(uu, vv):
        return (np.asarray(uu) - cu) * scale + w * 0.5, (np.asarray(vv) - cv) * scale + h * 0.5

    def project(px, py, pz):
        qx = px * np.cos(yaw) + pz * np.sin(yaw)
        qz = -px * np.sin(yaw) + pz * np.cos(yaw)
        qy = py * np.cos(pitch) - qz * np.sin(pitch)
        qd = py * np.sin(pitch) + qz * np.cos(pitch)
        return qx / np.maximum(qd, 1e-6), qy / np.maximum(qd, 1e-6)

    # 1 m 间隔的地面参考线（相机坐标 y=1 m，只作视觉参照）。
    for gz in (1.0, 2.0, 3.0, 4.0, 5.0):
        uu, vv = project(np.array([-1.5, 1.5]), np.array([1.0, 1.0]), np.array([gz, gz]))
        xx, yy = to_px(uu, vv)
        p1 = (int(xx[0]), int(yy[0]))
        p2 = (int(xx[1]), int(yy[1]))
        cv2.line(canvas, p1, p2, (45, 45, 45), 1)
        # 小号灰字，只做距离参照；放在线中点并夹在画面内，不压过点云。
        mx = (xx[0] + xx[1]) * 0.5
        my = (yy[0] + yy[1]) * 0.5
        lx = int(min(max(4, mx - 12), w - 26))
        ly = int(min(max(12, my + 4), h - 6))
        cv2.putText(canvas, f"{gz:.0f}m", (lx, ly),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (120, 120, 120), 1, cv2.LINE_AA)

    ux, vy = to_px(u, v)
    px = ux.astype(np.int32)
    py = vy.astype(np.int32)
    ok = (px >= 0) & (px < w) & (py >= 0) & (py < h)
    if not ok.any():
        return canvas
    order = np.argsort(dep[ok])[::-1]
    canvas[py[ok][order], px[ok][order]] = colors[ok][order]
    kernel = np.ones((2, 2), np.uint8) if len(dep) < 30000 else np.ones((1, 1), np.uint8)
    if kernel.shape[0] > 1:
        canvas = cv2.dilate(canvas, kernel)
    cv2.rectangle(canvas, (0, 0), (w - 1, h - 1), (40, 40, 40), 1)
    # 标出实际点云视口：宽底栏里它可能只占中间一条，左右留黑，但点云本身不缩放变形。
    bx0 = max(0, int(w * 0.5 - span_u * scale * 0.5) - 2)
    bx1 = min(w - 1, int(w * 0.5 + span_u * scale * 0.5) + 2)
    by0 = max(0, int(h * 0.5 - span_v * scale * 0.5) - 2)
    by1 = min(h - 1, int(h * 0.5 + span_v * scale * 0.5) + 2)
    cv2.rectangle(canvas, (bx0, by0), (bx1, by1), (55, 55, 55), 1)
    cv2.putText(canvas, f"cloud 3D | {int(ok.sum())} pts | z 0.2-6 m", (8, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 230, 230), 1, cv2.LINE_AA)
    return canvas


def _reference_pack_pointcloud2(PointCloud2, PointField, points, colors,
                                frame_id, stamp, cloud_colors="separate"):
    """旧实现（结构化 dtype 逐字段赋值）作为打包字节的参考。"""
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    cols = np.asarray(colors, dtype=np.uint8).reshape(-1, 3)
    n = len(pts)
    msg = _PackMsg()
    msg.header.stamp = stamp
    msg.header.frame_id = frame_id
    msg.height = 1
    msg.width = n
    fields = [
        _PackField(name="x", offset=0, datatype=7, count=1),
        _PackField(name="y", offset=4, datatype=7, count=1),
        _PackField(name="z", offset=8, datatype=7, count=1),
    ]
    if cloud_colors == "separate":
        first, last = "r", "b"
        fields.extend([
            _PackField(name="r", offset=12, datatype=2, count=1),
            _PackField(name="g", offset=13, datatype=2, count=1),
            _PackField(name="b", offset=14, datatype=2, count=1),
        ])
    elif cloud_colors == "packed-rgb":
        first, last = "b", "r"
        fields.append(_PackField(name="rgb", offset=12, datatype=6, count=1))
    else:
        raise ValueError(f"不支持的点云颜色格式 {cloud_colors!r}")
    msg.fields = fields
    msg.is_bigendian = False
    msg.point_step = 16
    msg.row_step = msg.point_step * n
    msg.is_dense = bool(np.isfinite(pts).all())  # 与生产实现一致：按实际有限性
    if n:
        data = np.zeros(n, dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                                  (first, "u1"), ("g", "u1"), (last, "u1"), ("pad", "u1")])
        data["x"], data["y"], data["z"] = pts[:, 0], pts[:, 1], pts[:, 2]
        data["r"], data["g"], data["b"] = cols[:, 2], cols[:, 1], cols[:, 0]
        payload = array("B")
        payload.frombytes(memoryview(data).cast("B"))
        msg.data = payload
    else:
        msg.data = array("B")
    return msg


class _PackField:
    FLOAT32, UINT8, UINT16, UINT32 = 7, 2, 4, 6

    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


class _PackMsg:
    def __init__(self):
        self.header = SimpleNamespace(stamp=None, frame_id="")


class _PackImage:
    def __init__(self):
        self.header = SimpleNamespace(stamp=None, frame_id="")


def _field_layout(msg):
    return [(f.name, f.offset, f.datatype, f.count) for f in msg.fields]


class RosPackTest(unittest.TestCase):
    def test_fast_pointcloud2_pack_matches_reference_bytes(self):
        from pc.ros2 import pointcloud_node as node

        rng = np.random.default_rng(4242)
        pts = rng.uniform(-3, 3, (257, 3)).astype(np.float32)
        cols = rng.integers(0, 256, (257, 3), dtype=np.uint8)
        raw = np.array([[0x7FC12345, 1, 0x80000000, 2, 0xFF800000, 3],
                        [0x00000001, 4, 0x7F800000, 5, 0x3F800000, 6]], dtype=">u4")
        xyz_be = raw.view(">f4")[::-1, ::2]
        rgb = np.array([[7, 18, 29], [255, 1, 0]], dtype=np.uint8)
        bgr_be = rgb[::-1, ::-1]
        xyz_be.setflags(write=False)
        bgr_be.setflags(write=False)
        cases = [
            ("random", pts, cols),
            ("zero", np.zeros((0, 3), np.float32), np.zeros((0, 3), np.uint8)),
            ("one", pts[:1], cols[:1]),
            ("noncontig", pts[::2], cols[::2]),
            ("big-endian-nan", xyz_be, bgr_be),
            ("coerce", np.array([[1.5, -2.5, 3.5]], np.float64),
             np.array([[1, 2, 3]], np.int64)),
            ("special", np.array([[np.nan, np.inf, -np.inf], [-0.0, 0.0, 1e-45]],
                                 np.float32),
             np.array([[0, 0, 0], [255, 128, 1]], np.uint8)),
        ]
        for mode in ("separate", "packed-rgb"):
            for name, p, c in cases:
                with self.subTest(mode=mode, case=name):
                    ref = _reference_pack_pointcloud2(_PackMsg, _PackField, p, c,
                                                      "camera_left", "STAMP", mode)
                    actual = node._pack_pointcloud2(_PackMsg, _PackField, p, c,
                                                    "camera_left", "STAMP", cloud_colors=mode)
                    self.assertEqual(_field_layout(actual), _field_layout(ref))
                    self.assertEqual((actual.height, actual.width, actual.point_step,
                                      actual.row_step, actual.is_dense),
                                     (ref.height, ref.width, ref.point_step,
                                      ref.row_step, ref.is_dense))
                    self.assertIsInstance(actual.data, array)
                    self.assertEqual(actual.data.typecode, "B")
                    self.assertEqual(actual.data, ref.data)

    def test_clone_pointcloud2_copies_payload_independently(self):
        from pc.ros2 import pointcloud_node as node

        pts = np.arange(30, dtype=np.float32).reshape(10, 3)
        cols = np.arange(30, dtype=np.uint8).reshape(10, 3)
        src = node._pack_pointcloud2(_PackMsg, _PackField, pts, cols, "cam", "STAMP")
        clone = node._clone_pointcloud2(_PackMsg, src)
        self.assertEqual(clone.data, src.data)
        self.assertIsNot(clone.data, src.data)
        self.assertIsNot(clone.fields, src.fields)
        self.assertEqual(_field_layout(clone), _field_layout(src))
        self.assertEqual((clone.header.frame_id, clone.header.stamp), ("cam", "STAMP"))
        self.assertEqual((clone.height, clone.width, clone.point_step, clone.row_step,
                          clone.is_dense), (1, 10, 16, 160, True))
        clone.data[0] = 0xFF
        self.assertNotEqual(clone.data[0], src.data[0])

    def _run_publish(self, objects):
        from pc.ros2 import pointcloud_node as node
        from tests import test_ros_lifecycle as lifecycle
        from tests.helpers import make_fake_calib

        h = lifecycle.RosLifecycleTest()
        h.setUp()
        pts = np.array([[1.0, 0.0, 1.0], [2.0, 0.1, 1.5], [0.5, -0.2, 2.0],
                        [1.2, 0.3, 2.5]], np.float32)
        cols = np.array([[10, 20, 30], [40, 50, 60], [70, 80, 90], [1, 2, 3]],
                        np.uint8)
        h.processing.return_value = SimpleNamespace(
            objects=objects, fused=SimpleNamespace(coverage=0.25),
            timings_ms={"total": 1.0})
        h.feed.__iter__.return_value = [NS(left=None, right=None, pair_id=7, skew_ns=0)]
        published = []
        h.node.create_publisher.return_value.publish.side_effect = published.append
        calib = make_fake_calib(640, 480)
        exclude_calls = []

        def fake_exclude(points, colors, c, boxes, margin=0.0):
            exclude_calls.append((boxes, margin))
            return np.array([[0.5, -0.2, 2.0]], np.float32), np.array([[70, 80, 90]], np.uint8)

        modules = {
            "rclpy": h.ros,
            "rclpy.node": NS(Node=Mock(return_value=h.node)),
            "rclpy.executors": NS(ExternalShutdownException=lifecycle.ExternalShutdown),
            "rclpy.qos": NS(qos_profile_sensor_data=object()),
            "sensor_msgs.msg": NS(PointCloud2=_PackMsg, PointField=_PackField,
                                   Image=_PackImage, CameraInfo=_PackMsg),
            "std_msgs.msg": NS(String=NS),
        }
        with (
            contextlib.redirect_stdout(io.StringIO()),
            patch.dict(sys.modules, modules),
            patch.object(node.CalibrationResult, "load", return_value=calib),
            patch.object(node, "build_pipeline",
                         return_value=SimpleNamespace(process=h.processing)),
            patch.object(node, "PairFeed", return_value=h.feed),
            patch.object(node, "cloud_from_result", return_value=(pts, cols)),
            patch.object(node, "exclude_points_in_boxes", side_effect=fake_exclude),
        ):
            rc = node.main(["--calib", "unused", "--config", "configs/pc640_live.yaml",
                            "--no-images", "--publish-hz", "1000", "--max-pairs", "1"])
        self.assertEqual(rc, 0)
        clouds = [m for m in published if isinstance(getattr(m, "data", None), array)]
        payloads = [m for m in published if isinstance(getattr(m, "data", None), str)]
        self.assertEqual(len(clouds), 2)
        self.assertEqual(len(payloads), 1)
        return clouds, exclude_calls, pts, cols

    def test_publish_reuses_full_payload_for_obstacle_when_no_bad_boxes(self):
        from pc.ros2 import pointcloud_node as node

        objects = [
            SimpleNamespace(reliable=True, bbox_2d=(1.0, 2.0, 3.0, 4.0),
                            to_dict=lambda: {"class": "a"}),
            SimpleNamespace(reliable=True, bbox_2d=(5.0, 6.0, 7.0, 8.0),
                            to_dict=lambda: {"class": "b"}),
        ]
        clouds, exclude_calls, pts, cols = self._run_publish(objects)
        self.assertEqual(exclude_calls, [])  # 无不可靠框时不调用 exclude
        full, obstacle = clouds
        # 两份消息逐字节相同，但 data 是独立拷贝。
        self.assertEqual(full.data, obstacle.data)
        self.assertIsNot(full.data, obstacle.data)
        self.assertEqual(full.data, node._pack_pointcloud2(
            _PackMsg, _PackField, pts, cols, full.header.frame_id, full.header.stamp).data)

    def test_publish_excludes_bad_boxes_and_repacks_obstacle(self):
        from pc.ros2 import pointcloud_node as node

        objects = [
            SimpleNamespace(reliable=True, bbox_2d=(1.0, 2.0, 3.0, 4.0),
                            to_dict=lambda: {"class": "a"}),
            SimpleNamespace(reliable=False, bbox_2d=(5.0, 6.0, 7.0, 8.0),
                            to_dict=lambda: {"class": "b"}),
        ]
        clouds, exclude_calls, pts, cols = self._run_publish(objects)
        self.assertEqual(exclude_calls, [([(5.0, 6.0, 7.0, 8.0)], 0.0)])
        full, obstacle = clouds
        self.assertNotEqual(full.data, obstacle.data)
        expected_obs = node._pack_pointcloud2(
            _PackMsg, _PackField,
            np.array([[0.5, -0.2, 2.0]], np.float32), np.array([[70, 80, 90]], np.uint8),
            full.header.frame_id, full.header.stamp)
        self.assertEqual(obstacle.data, expected_obs.data)


if __name__ == "__main__":
    unittest.main()