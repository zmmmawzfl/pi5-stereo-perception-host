"""Bit-exact regression tests for the round-5 subpixel scratch optimizations."""
from __future__ import annotations

import unittest
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from pc.stereo.subpixel import (
    _three_right_shifts,
    refine_disparity_subpixel,
)
from tests.test_post_opt import (
    _ref_right_shifts,
    ref_refine_disparity_subpixel,
)


def _nan32(bits: int) -> np.float32:
    return np.array([bits], dtype=np.uint32).view(np.float32)[0]


def _assert_same(case, actual, expected, msg=""):
    case.assertEqual(actual.shape, expected.shape, msg=msg)
    case.assertEqual(actual.dtype, expected.dtype, msg=msg)
    case.assertEqual(actual.tobytes(), expected.tobytes(), msg=msg)


def _frame(shape=(480, 640), seed=0):
    """Realistic deterministic stereo frame: textured noise + smooth gradient."""
    h, w = shape
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    base = (xx * 0.35 + yy * 0.2).astype(np.float32)
    left = np.clip(base + rng.normal(0.0, 28.0, (h, w)), 0, 255).astype(np.uint8)
    right = np.clip(np.roll(left, -3, axis=1).astype(np.float32) + rng.normal(0.0, 6.0, (h, w)), 0, 255).astype(np.uint8)
    disp = rng.uniform(0.0, 42.0, (h, w)).astype(np.float32)
    valid = rng.random((h, w)) < 0.36
    return left, right, disp, valid


class TestSubpixelScratch(unittest.TestCase):
    def test_refine_bit_exact_on_realistic_frames(self):
        for seed in (0, 1):
            left, right, disp, valid = _frame(seed=seed)
            snap = [a.tobytes() for a in (left, right, disp, valid)]
            with np.errstate(all="ignore"):
                expected = ref_refine_disparity_subpixel(left, right, disp, valid)
                actual = refine_disparity_subpixel(left, right, disp, valid)
            _assert_same(self, actual, expected, msg=f"seed={seed}")
            for arr, before in zip((left, right, disp, valid), snap):
                self.assertEqual(arr.tobytes(), before)
            for arr in (left, right, disp, valid):
                self.assertFalse(np.shares_memory(actual, arr))
            self.assertTrue(actual.flags.writeable)

    def test_refine_special_values_and_zeroing(self):
        rng = np.random.default_rng(11)
        h, w = 37, 53
        left = rng.integers(0, 256, (h, w), np.uint8)
        right = rng.integers(0, 256, (h, w), np.uint8)
        disp_base = rng.uniform(-3.0, 30.0, (h, w)).astype(np.float32)
        disp_base[0, :8] = [0.5, -0.5, 1.5, 0.0, -0.0, np.nan, np.inf, -np.inf]
        disp_base[1, 0] = _nan32(0x7FC00123)
        for valid in (
            rng.random((h, w)) < 0.6,
            np.ones((h, w), dtype=bool),
            np.zeros((h, w), dtype=bool),
        ):
            # 无效像素填非零/NaN，覆盖 where 掩码与原地清零两条路径。
            disp = disp_base.copy()
            disp[~valid] = np.float32(123.5)
            disp[~valid & (np.arange(h * w).reshape(h, w) % 3 == 0)] = np.nan
            with np.errstate(all="ignore"):
                expected = ref_refine_disparity_subpixel(left, right, disp, valid)
                actual = refine_disparity_subpixel(left, right, disp, valid)
            _assert_same(self, actual, expected, msg=f"cov={valid.mean():.2f}")

    def test_refine_outputs_stay_independent_across_calls(self):
        left, right, disp, valid = _frame(shape=(120, 160), seed=3)
        with np.errstate(all="ignore"):
            expected = ref_refine_disparity_subpixel(left, right, disp, valid)
            out1 = refine_disparity_subpixel(left, right, disp, valid)
            snap = out1.tobytes()
        _assert_same(self, out1, expected)
        # 同 shape 连续调用（复用 scratch）与不同 shape 调用都不得改写旧结果。
        disp2 = np.full_like(disp, 7.25)
        valid2 = np.ones_like(valid)
        refine_disparity_subpixel(left, right, disp2, valid2)
        left2, right2, disp3, valid3 = _frame(shape=(37, 53), seed=4)
        refine_disparity_subpixel(left2, right2, disp3, valid3)
        refine_disparity_subpixel(left, right, disp, valid)
        self.assertEqual(out1.tobytes(), snap)

    def test_refine_scratch_cache_eviction(self):
        shapes = [(37, 53), (120, 160), (23, 31), (15, 19), (8, 11), (31, 17)]
        cases = []
        for i, shape in enumerate(shapes):
            left, right, disp, valid = _frame(shape=shape, seed=100 + i)
            with np.errstate(all="ignore"):
                expected = ref_refine_disparity_subpixel(left, right, disp, valid)
            cases.append((left, right, disp, valid, expected))
        # 超过缓存形状上限后回访：不得读到旧 shape 的 scratch。
        for _ in range(2):
            for i, (left, right, disp, valid, expected) in enumerate(cases):
                with np.errstate(all="ignore"):
                    actual = refine_disparity_subpixel(left, right, disp, valid)
                _assert_same(self, actual, expected, msg=f"case={i}")

    def test_three_right_shifts_returns_fresh_arrays(self):
        rng = np.random.default_rng(5)
        h, w = 37, 53
        right_f = np.ascontiguousarray(rng.integers(0, 256, (h, w), np.uint8), dtype=np.float32)
        d1 = rng.uniform(-4.0, 30.0, (h, w)).astype(np.float32)
        d2 = rng.uniform(-4.0, 30.0, (h, w)).astype(np.float32)
        got1 = _three_right_shifts(right_f, d1)
        snap1 = [g.tobytes() for g in got1]
        want1 = [next(_ref_right_shifts(right_f, d1, (delta,))) for delta in (-1.0, 0.0, 1.0)]
        for g, e in zip(got1, want1):
            _assert_same(self, g, e)
            self.assertFalse(np.shares_memory(g, right_f))
            self.assertFalse(np.shares_memory(g, d1))
        # 第二次调用复用 mapx scratch；不得覆盖第一次已返回的输出。
        got2 = _three_right_shifts(right_f, d2)
        for g, before in zip(got1, snap1):
            self.assertEqual(g.tobytes(), before)
            self.assertFalse(np.shares_memory(g, got2[0]))
        want2 = [next(_ref_right_shifts(right_f, d2, (delta,))) for delta in (-1.0, 0.0, 1.0)]
        for g, e in zip(got2, want2):
            _assert_same(self, g, e)

    def test_empty_shapes_match_reference_behaviour(self):
        for shape in [(0, 5), (5, 0), (0, 0), (1, 0), (0, 1)]:
            left = np.zeros(shape, np.uint8)
            right = np.zeros(shape, np.uint8)
            disp = np.zeros(shape, np.float32)
            valid = np.zeros(shape, bool)
            outcomes = []
            for fn in (ref_refine_disparity_subpixel, refine_disparity_subpixel):
                try:
                    with np.errstate(all="ignore"):
                        out = fn(left, right, disp, valid)
                    outcomes.append(("ok", out.shape, out.dtype.str, out.tobytes()))
                except Exception as exc:  # noqa: BLE001 - compare failure mode
                    outcomes.append(("error", type(exc).__name__, str(exc)))
            self.assertEqual(outcomes[0], outcomes[1], msg=f"shape={shape}")

    def test_thread_local_scratch_isolation(self):
        cases = []
        for i, shape in enumerate([(120, 160), (37, 53), (60, 80)]):
            left, right, disp, valid = _frame(shape=shape, seed=200 + i)
            with np.errstate(all="ignore"):
                expected = ref_refine_disparity_subpixel(left, right, disp, valid)
            cases.append((left, right, disp, valid, expected))

        def work(idx):
            left, right, disp, valid, expected = cases[idx % len(cases)]
            outs = []
            for _ in range(4):
                with np.errstate(all="ignore"):
                    outs.append(refine_disparity_subpixel(left, right, disp, valid))
            return [o.tobytes() == expected.tobytes() for o in outs]

        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(work, range(8)))
        self.assertTrue(all(all(r) for r in results))


if __name__ == "__main__":
    unittest.main()
