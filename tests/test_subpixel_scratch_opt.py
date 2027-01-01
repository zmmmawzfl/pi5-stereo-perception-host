"""第七轮 subpixel scratch 缓冲复用：逐位等价与输出所有权回归测试。"""
from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np

from pc.stereo import subpixel as sp
from tests.test_opt2_pipe_subpixel import _frame
from tests.test_post_opt import ref_refine_disparity_subpixel


class SubpixelScratchOutTest(unittest.TestCase):
    def test_three_right_shifts_out_matches_fresh_and_reuses_out(self):
        rng = np.random.default_rng(19)
        h, w = 37, 53
        right_f = rng.integers(0, 256, (h, w), np.uint8).astype(np.float32)
        d1 = rng.uniform(-4.0, 30.0, (h, w)).astype(np.float32)
        d2 = rng.uniform(-4.0, 30.0, (h, w)).astype(np.float32)
        sc = sp._scratch(h, w)
        fresh = sp._three_right_shifts(right_f, d1)
        snap_fresh = [x.tobytes() for x in fresh]
        for a in fresh:
            self.assertFalse(np.shares_memory(a, sc.warped))
        got = sp._three_right_shifts(right_f, d1, _out=sc.warped)
        for a, b in zip(got, fresh):
            self.assertEqual(a.tobytes(), b.tobytes())
            self.assertTrue(np.shares_memory(a, sc.warped))
        # 复写同一个 _out 不得改写此前默认路径返回的新数组。
        sp._three_right_shifts(right_f, d2, _out=sc.warped)
        for a, before in zip(fresh, snap_fresh):
            self.assertEqual(a.tobytes(), before)

    def test_refine_writes_scratch_dst_and_keeps_old_output(self):
        left, right, disp, valid = _frame(shape=(120, 160), seed=31)
        sc = sp._scratch(120, 160)
        # 先把 scratch 填成脏值，确保结果不是侥幸残留。
        sc.warped.fill(np.nan)
        sc.sad.fill(np.nan)
        sc.cost1.fill(np.nan)
        sc.cost2.fill(np.nan)
        seen_remap = []
        seen_box = []
        orig_remap = sp.cv2.remap
        orig_box = sp.cv2.boxFilter

        def remap_spy(*args, **kwargs):
            seen_remap.append(kwargs.get("dst"))
            return orig_remap(*args, **kwargs)

        def box_spy(*args, **kwargs):
            seen_box.append(kwargs.get("dst"))
            return orig_box(*args, **kwargs)

        with patch.object(sp.cv2, "remap", side_effect=remap_spy), patch.object(
            sp.cv2, "boxFilter", side_effect=box_spy
        ):
            out = sp.refine_disparity_subpixel(left, right, disp, valid)

        expected = ref_refine_disparity_subpixel(left, right, disp, valid)
        self.assertEqual(out.tobytes(), expected.tobytes())
        self.assertEqual(len(seen_remap), 1)
        self.assertIs(seen_remap[0], sc.warped)
        self.assertEqual(len(seen_box), 3)
        self.assertIsNone(seen_box[0])
        self.assertIs(seen_box[1], sc.cost1)
        self.assertIs(seen_box[2], sc.cost2)
        # 输出仍为私有数组，不与任何复用缓冲/输入共享。
        for buf in (sc.warped, sc.sad, sc.cost1, sc.cost2, left, right, disp, valid):
            self.assertFalse(np.shares_memory(out, buf))

    def test_invalid_is_zero_fast_path_is_stable_across_calls(self):
        left, right, disp, valid = _frame(shape=(60, 80), seed=41)
        disp = np.where(valid, disp, 0.0).astype(np.float32, copy=False)
        first = sp.refine_disparity_subpixel(
            left, right, disp, valid, invalid_is_zero=True
        )
        snap = first.tobytes()
        second = sp.refine_disparity_subpixel(
            left, right, disp, valid, invalid_is_zero=True
        )
        self.assertEqual(first.tobytes(), snap)
        self.assertEqual(first.tobytes(), second.tobytes())
        self.assertFalse(np.shares_memory(first, second))
        for buf in (left, right, disp, valid):
            self.assertFalse(np.shares_memory(first, buf))
            self.assertFalse(np.shares_memory(second, buf))

    def test_nonfinite_float32_path_matches_reference_and_keeps_output(self):
        left, right, disp, valid = _frame(shape=(72, 96), seed=77)
        left_f = left.astype(np.float32)
        right_f = right.astype(np.float32)
        left_f[3, 4] = np.nan
        right_f[8, 9] = np.inf
        h, w = disp.shape
        sc = sp._scratch(h, w)
        for arr in (sc.warped, sc.sad, sc.cost1, sc.cost2):
            arr.fill(np.nan)
        with patch.object(
            sp.cv2,
            "absdiff",
            side_effect=AssertionError("non-finite path must keep NumPy subtract"),
        ):
            got = sp.refine_disparity_subpixel(left_f, right_f, disp, valid)
        expected = ref_refine_disparity_subpixel(left_f, right_f, disp, valid)
        self.assertEqual(got.dtype, np.float32)
        self.assertEqual(got.tobytes(), expected.tobytes())
        for buf in (sc.warped, sc.sad, sc.cost1, sc.cost2, left_f, right_f, disp, valid):
            self.assertFalse(np.shares_memory(got, buf))
        snap = got.tobytes()
        sp.refine_disparity_subpixel(left_f, right_f, np.clip(disp + 1.0, 0, 42), valid)
        self.assertEqual(got.tobytes(), snap)

    def test_broadcast_left_shape_matches_reference_with_scratch_dst(self):
        left, right, disp, valid = _frame(shape=(48, 64), seed=61)
        left_row = left[:1]
        h, w = disp.shape
        sc = sp._scratch(h, w)
        for arr in (sc.warped, sc.sad, sc.cost1, sc.cost2):
            arr.fill(np.nan)
        seen_remap = []
        seen_box = []
        orig_remap = sp.cv2.remap
        orig_box = sp.cv2.boxFilter

        def remap_spy(*args, **kwargs):
            seen_remap.append(kwargs.get("dst"))
            return orig_remap(*args, **kwargs)

        def box_spy(*args, **kwargs):
            seen_box.append(kwargs.get("dst"))
            return orig_box(*args, **kwargs)

        with patch.object(sp.cv2, "remap", side_effect=remap_spy), patch.object(
            sp.cv2, "boxFilter", side_effect=box_spy
        ):
            got = sp.refine_disparity_subpixel(left_row, right, disp, valid)
        expected = ref_refine_disparity_subpixel(left_row, right, disp, valid)
        self.assertEqual(got.tobytes(), expected.tobytes())
        self.assertEqual(len(seen_remap), 1)
        self.assertIs(seen_remap[0], sc.warped)
        self.assertEqual(len(seen_box), 3)
        self.assertIsNone(seen_box[0])
        self.assertIs(seen_box[1], sc.cost1)
        self.assertIs(seen_box[2], sc.cost2)
        for buf in (sc.warped, sc.sad, sc.cost1, sc.cost2, left_row, right, disp, valid):
            self.assertFalse(np.shares_memory(got, buf))

if __name__ == "__main__":
    unittest.main()
