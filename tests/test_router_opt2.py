"""Regression tests for the third-round FuseRouter fast LR path."""
import unittest

import numpy as np

from pc.fuse.router import FuseRouter


def _reference_lr(left, left_valid, right, right_valid, lr_max_diff):
    h, w = left.shape
    ys, xs = np.ogrid[:h, :w]
    xr = np.rint(xs - left).astype(np.int32, order="C")
    evaluated = left_valid & (xr >= 0) & (xr < w)
    xr_clip = np.clip(xr, 0, w - 1)
    d_r = right[ys, xr_clip]
    v_r = right_valid[ys, xr_clip]
    ok = evaluated & v_r & (np.abs(left - d_r) <= lr_max_diff)
    return ok, evaluated


def _assert_mask_equal(test, got, expected, msg=""):
    test.assertEqual(got.shape, expected.shape, msg)
    test.assertEqual(got.dtype, np.bool_, msg)
    test.assertEqual(got.tobytes(), expected.tobytes(), msg)


class RouterFastPathRegressionTests(unittest.TestCase):
    def test_abs_threshold_matches_legacy_comparisons_with_nan_inf(self):
        rng = np.random.default_rng(3201)
        special = np.array(
            [0.0, -0.0, np.nan, np.inf, -np.inf, 1.0, -1.0, 0.5, -0.5,
             1e-7, -1e-7, np.finfo(np.float32).max, np.finfo(np.float32).tiny],
            dtype=np.float32,
        )
        for dtype in (np.float32, np.float64):
            for h, w in ((16, 21), (37, 53), (1, 1), (3, 0)):
                left = rng.normal(6, 4, (h, w)).astype(dtype)
                right = rng.normal(6, 4, (h, w)).astype(dtype)
                if left.size:
                    k = min(left.size, special.size)
                    left.flat[:k] = special[:k].astype(dtype)
                    right.flat[-k:] = special[:k][::-1].astype(dtype)
                left_valid = rng.random((h, w)) < 0.7
                right_valid = rng.random((h, w)) < 0.7
                for threshold in (0.0, 0.5, 1.0, 2.0, 1e-7):
                    router = FuseRouter(lr_max_diff=threshold)
                    snap = [a.tobytes() for a in (left, right, left_valid, right_valid)]
                    got_ok, got_eval, available = router.lr_consistent(
                        left, left_valid, right, right_valid
                    )
                    exp_ok, exp_eval = _reference_lr(
                        left, left_valid, right, right_valid, threshold
                    )
                    msg = f"dtype={dtype} shape={(h, w)} thr={threshold}"
                    self.assertTrue(available, msg)
                    _assert_mask_equal(self, got_ok, exp_ok, msg + " ok")
                    _assert_mask_equal(self, got_eval, exp_eval, msg + " eval")
                    for arr, before in zip((left, right, left_valid, right_valid), snap):
                        self.assertEqual(arr.tobytes(), before, msg + " mutated input")
                    self.assertFalse(np.shares_memory(got_ok, left_valid))
                    self.assertFalse(np.shares_memory(got_ok, right_valid))
                    self.assertFalse(np.shares_memory(got_eval, left_valid))

    def test_noncontiguous_views_match_reference(self):
        rng = np.random.default_rng(3202)
        for dtype in (np.float32, np.float64):
            base_l = rng.normal(5, 3, (24, 40)).astype(dtype)
            base_r = rng.normal(5, 3, (24, 40)).astype(dtype)
            left = base_l[:, ::2]
            right = base_r[::-1, 1::2]
            left_valid = rng.random(left.shape) < 0.8
            right_valid = rng.random(right.shape) < 0.8
            for threshold in (0.25, 1.0):
                got = FuseRouter(lr_max_diff=threshold).lr_consistent(
                    left, left_valid, right, right_valid
                )
                exp_ok, exp_eval = _reference_lr(
                    left, left_valid, right, right_valid, threshold
                )
                _assert_mask_equal(self, got[0], exp_ok)
                _assert_mask_equal(self, got[1], exp_eval)


if __name__ == "__main__":
    unittest.main()