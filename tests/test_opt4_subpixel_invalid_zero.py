"""Round-4 opt4: subpixel invalid_is_zero shortcut bit-exactness tests.

refine_disparity_subpixel(..., invalid_is_zero=True) is only allowed when the
caller guarantees disp is 0 on invalid pixels (fuse with learned=None).  These
tests compare it bytewise against the default path and the frozen pre-opt
reference from tests.test_post_opt on realistic frames, edge shapes, broadcast
valid masks, non-contiguous disp, alternate image dtypes and non-fast params.
"""
from __future__ import annotations

import unittest

import numpy as np

from pc.stereo.subpixel import refine_disparity_subpixel
from tests.test_post_opt import ref_refine_disparity_subpixel


def _assert_same(case, actual, expected, msg=""):
    case.assertEqual(actual.shape, expected.shape, msg=msg)
    case.assertEqual(actual.dtype, expected.dtype, msg=msg)
    case.assertEqual(actual.tobytes(), expected.tobytes(), msg=msg)


def _make(left, right, h, w, seed=0, valid_ratio=0.4):
    rng = np.random.default_rng(seed)
    disp = rng.uniform(0.3, 42.0, (h, w)).astype(np.float32)
    valid = rng.random((h, w)) < valid_ratio
    # 调用方前置条件：无效处为 0（fuse 在 learned=None 时的输出形态）。
    disp = np.where(valid, disp, np.float32(0.0))
    return left, right, disp, valid


def _frame(shape=(480, 640), seed=0):
    h, w = shape
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    left = np.clip((xx * 0.35 + yy * 0.2) + rng.normal(0.0, 28.0, (h, w)), 0, 255).astype(np.uint8)
    right = np.clip(np.roll(left, -3, axis=1).astype(np.float32) + rng.normal(0.0, 6.0, (h, w)), 0, 255).astype(np.uint8)
    return _make(left, right, h, w, seed=seed)


class SubpixelInvalidZeroTest(unittest.TestCase):
    def compare_all(self, left, right, disp, valid, window=5, max_offset=0.5, msg="",
                    use_ref=True):
        disp_before = disp.tobytes()
        valid_before = valid.tobytes() if isinstance(valid, np.ndarray) else valid
        with np.errstate(all="ignore"):
            default = refine_disparity_subpixel(left, right, disp, valid, window=window, max_offset=max_offset)
            fast = refine_disparity_subpixel(
                left, right, disp, valid, window=window, max_offset=max_offset,
                invalid_is_zero=True,
            )
            if use_ref:
                # 旧参考实现只支持数组掩码；标量/可广播 valid 只做新旧路径对照。
                ref = ref_refine_disparity_subpixel(left, right, disp, valid, window, max_offset)
        if use_ref:
            _assert_same(self, default, ref, msg + " default-vs-ref")
        _assert_same(self, fast, default, msg + " fast-vs-default")
        self.assertEqual(disp.tobytes(), disp_before, msg + " disp mutated")
        if isinstance(valid, np.ndarray):
            self.assertEqual(valid.tobytes(), valid_before, msg + " valid mutated")
        self.assertFalse(np.shares_memory(fast, disp), msg + " output aliases disp")
        return fast

    def test_realistic_frames(self):
        for seed in (0, 1):
            left, right, disp, valid = _frame(seed=seed)
            fast = self.compare_all(left, right, disp, valid, msg=f"frame seed={seed}")
            # 无效位置输出必须为 +0.0（与默认路径 np.where 的屏蔽一致）。
            self.assertTrue(np.all(fast[~valid].view(np.uint32) == 0))
            self.assertTrue(np.all(disp[~valid].view(np.uint32) == 0))

    def test_all_valid_and_signed_zero_invalid(self):
        left, right, disp, valid = _frame(shape=(64, 96), seed=3)
        all_valid = np.ones_like(valid)
        self.compare_all(left, right, disp, all_valid, msg="all valid")
        self.compare_all(left, right, disp, True, msg="scalar True", use_ref=False)
        # 无效处为 -0.0：结果应与 +0.0 输入相同（IEEE -0 + +0 = +0）。
        disp_neg = disp.copy()
        disp_neg[~valid] = np.float32(-0.0)
        fast_neg = self.compare_all(left, right, disp_neg, valid, msg="invalid -0.0")
        self.assertTrue(np.all(fast_neg[~valid].view(np.uint32) == 0))

    def test_scalar_and_broadcast_valid(self):
        left, right, disp, valid = _frame(shape=(32, 48), seed=5)
        self.compare_all(left, right, disp, False, msg="scalar False", use_ref=False)
        self.compare_all(left, right, disp, valid.astype(np.uint8), msg="uint8 valid",
                         use_ref=False)
        self.compare_all(left, right, disp, valid[:, :1], msg="broadcast (h,1)", use_ref=False)
        # 无法广播的 valid 形状在两条路径上都保留原 ValueError。
        bad_valid = valid[None, :]
        for kwargs in ({}, {"invalid_is_zero": True}):
            with self.assertRaises(ValueError):
                refine_disparity_subpixel(left, right, disp, bad_valid, **kwargs)

    def test_noncontiguous_disp_and_images(self):
        left, right, disp, valid = _frame(shape=(48, 64), seed=7)
        disp_base = np.zeros((96, 128), dtype=np.float32)
        disp_base[::2, ::2] = disp
        valid_base = np.zeros((96, 128), dtype=bool)
        valid_base[::2, ::2] = valid
        # 非连续 disp/valid 视图（同一 (h,w) 形状）必须与连续输入逐字节一致。
        self.compare_all(left, right, disp_base[::2, ::2], valid_base[::2, ::2],
                         msg="strided disp")
        self.compare_all(left, right, np.asfortranarray(disp), valid,
                         msg="fortran disp")
        # 非 uint8/非有限图像走 np.subtract 分支（finite_images=False）。
        lf = left.astype(np.float32) + 0.25
        rf = right.astype(np.float32) + 0.5
        self.compare_all(lf, rf, disp, valid, msg="float images")
        lf[0, 0] = np.nan
        self.compare_all(lf, rf, disp, valid, msg="nan image")

    def test_small_grid_and_alt_params(self):
        for i, (shape, window, max_offset) in enumerate([
            ((1, 1), 5, 0.5), ((2, 3), 5, 0.5), ((7, 9), 3, 0.5),
            ((16, 24), 5, 0.0), ((19, 17), 5, -0.5), ((21, 13), 5, 1.0),
            ((20, 26), 4, 0.25),
        ]):
            left, right, disp, valid = _frame(shape=shape, seed=100 + i)
            self.compare_all(left, right, disp, valid, window=window,
                             max_offset=max_offset, msg=f"grid {i} {shape} w={window}")
            # 全无效（valid 全 False）也走同一条 d=disp 捷径。
            self.compare_all(left, right, np.zeros_like(disp), np.zeros_like(valid),
                             window=window, max_offset=max_offset,
                             msg=f"grid {i} all-invalid")

    def test_default_still_clears_nonzero_invalid(self):
        left, right, disp, valid = _frame(shape=(32, 48), seed=9)
        dirty = disp.copy()
        dirty[~valid] = 3.75
        with np.errstate(all="ignore"):
            ref = ref_refine_disparity_subpixel(left, right, dirty, valid)
            default = refine_disparity_subpixel(left, right, dirty, valid)
        _assert_same(self, default, ref, "default clears dirty invalid")
        self.assertTrue(np.all(default[~valid].view(np.uint32) == 0))

    def test_invalid_is_zero_non_f32_disp_falls_back(self):
        left, right, disp, valid = _frame(shape=(24, 32), seed=11)
        disp64 = np.where(valid, disp.astype(np.float64), 0.0)
        self.compare_all(left, right, disp64, valid, msg="float64 disp")


if __name__ == "__main__":
    unittest.main()
