"""Regression tests for third-round aggregator optimizations (median/IQR fast paths and RANSAC ratio early-out)."""
import struct
import unittest
from unittest import mock

import numpy as np

import pc.objects.aggregator as aggregator_module
from pc.fuse.router import FusedDisparity
from pc.objects.aggregator import (
    ObjectAggregator,
    _fast_median,
    _fast_median_iqr,
    _fit_plane_core,
    _percentile_iqr,
)
from shared.config import ObjectConfig
from tests.helpers import make_fake_calib
from tests.test_aggregator_opt2 import _reference_fit_ground


def _bits(value) -> bytes:
    return struct.pack(">d", float(value))


def _f32_bits(value) -> bytes:
    return struct.pack(">f", float(value))


def _ground_disparity(calib, h=240, w=320, p=0.05, q=-0.03, r=0.35):
    vv, uu = np.mgrid[0:h, 0:w].astype(np.float64)
    denom = (
        (vv - calib.cy) / calib.focal_px
        - p * (uu - calib.cx) / calib.focal_px
        - q
    )
    z = r / denom
    return (calib.focal_px * calib.baseline_m / z).astype(np.float32)


def _fused(disp, valid):
    return FusedDisparity(
        disp=disp,
        valid=valid,
        source=np.zeros(disp.shape, dtype=np.uint8),
        stats={},
    )


class FastMedianTests(unittest.TestCase):
    def test_fast_median_matches_numpy_and_preserves_zero_signs(self):
        rng = np.random.default_rng(3101)
        arrays = [
            np.array([-0.0], np.float32),
            np.array([0.0], np.float32),
            np.array([-0.0, 0.0], np.float32),
            np.array([np.finfo(np.float32).max, -np.finfo(np.float32).max], np.float64),
            np.array([np.nextafter(np.float32(0), np.float32(1))], np.float32),
        ]
        for dtype in (np.float32, np.float64):
            for n in range(1, 13):
                for _ in range(8):
                    base = rng.normal(0, 5, n).astype(dtype)
                    if n >= 3:
                        base[0] = dtype(-0.0)
                        base[-1] = dtype(0.0)
                    arrays.append(base)
        for arr in arrays:
            expected = np.median(arr)
            for overwrite in (False, True):
                work = arr.copy()
                got = _fast_median(work, overwrite_input=overwrite)
                msg = f"dtype={arr.dtype} n={arr.size} overwrite={overwrite}"
                self.assertEqual(type(got), type(expected), msg)
                self.assertEqual(got.tobytes(), expected.tobytes(), msg)
                self.assertEqual(_f32_bits(got), _f32_bits(expected), msg)
        # Non-finite/other dtypes fall back to np.median.
        for arr in (
            np.array([], np.float32),
            np.array([np.nan, 1.0], np.float32),
            np.array([np.inf, 1.0], np.float32),
            np.array([1, 2, 3], np.int32),
            np.array([[1.0, 2.0]], np.float32),
        ):
            expected = np.median(arr)
            got = _fast_median(arr)
            if np.ndim(expected) == 0 and not (isinstance(expected, float) and np.isnan(expected)):
                self.assertEqual(_bits(got), _bits(expected))
            else:
                np.testing.assert_array_equal(got, expected)

    def test_fast_median_iqr_matches_legacy_and_falls_back(self):
        rng = np.random.default_rng(3102)
        for dtype in (np.float32, np.float64):
            for n in list(range(1, 45)) + [64, 127, 300]:
                for _ in range(3):
                    arr = rng.normal(10, 4, n).astype(dtype)
                    if n >= 2:
                        arr[0] = dtype(-0.0)
                    got = _fast_median_iqr(arr.copy(), overwrite_input=True)
                    self.assertIsNotNone(got)
                    med, iqr = got
                    self.assertEqual(type(med).__name__, dtype.__name__)
                    self.assertEqual(med.tobytes(), np.median(arr).tobytes())
                    self.assertEqual(_bits(iqr), _bits(_percentile_iqr(arr)))
        for arr in (
            np.array([], np.float32),
            np.array([np.nan], np.float32),
            np.array([1.0, np.inf], np.float64),
            np.array([1, 2], np.int32),
        ):
            self.assertIsNone(_fast_median_iqr(arr))


class RatioEarlyExitTests(unittest.TestCase):
    def test_early_ratio_exit_only_skips_implausible_planes(self):
        rng = np.random.default_rng(3103)
        n = 400
        x = rng.normal(0, 2, n)
        z = rng.uniform(0.5, 4, n)
        y = rng.normal(0, 0.3, n)
        k = 70
        sel = rng.choice(n, k, replace=False)
        y[sel] = 0.1 * x[sel] + 0.05 * z[sel] + 0.5 + rng.normal(0, 0.003, k)
        idx = np.array([rng.choice(sel, 3, replace=False) for _ in range(80)], np.int64)
        full = _fit_plane_core(x, y, z, idx, 80, 0.01, min_inlier_ratio=0.0)
        fast = _fit_plane_core(x, y, z, idx, 80, 0.01, min_inlier_ratio=0.25)
        self.assertIsNotNone(full)
        self.assertLess(full.inlier_ratio, 0.25)
        self.assertFalse(full.is_plausible())
        self.assertIsNone(fast)
        # A plausible plane (ratio >= 0.25) returns the identical result.
        y2 = y.copy()
        y2[:] = 0.1 * x + 0.05 * z + 0.5 + rng.normal(0, 0.001, n)
        full2 = _fit_plane_core(x, y2, z, idx, 80, 0.01, min_inlier_ratio=0.0)
        fast2 = _fit_plane_core(x, y2, z, idx, 80, 0.01, min_inlier_ratio=0.25)
        self.assertIsNotNone(full2)
        self.assertTrue(full2.is_plausible())
        self.assertIsNotNone(fast2)
        self.assertEqual(fast2.to_dict(), full2.to_dict())

    def test_patched_is_plausible_forces_full_path(self):
        calib = make_fake_calib()
        cfg = ObjectConfig(ransac_iters=40, min_ground_points=50)
        disp = _ground_disparity(calib, h=480, w=640)
        valid = np.zeros(disp.shape, dtype=bool)
        valid[300:320, 100:140] = True
        fused = _fused(disp, valid)
        agg = ObjectAggregator(calib, cfg)
        expected = _reference_fit_ground(calib, cfg, fused)
        self.assertIsNotNone(expected)
        original = aggregator_module.GroundPlane.is_plausible
        with mock.patch.object(
            aggregator_module.GroundPlane, "is_plausible",
            lambda self: original(self),
        ):
            with mock.patch.object(
                agg, "_fit_ground_lazy",
                side_effect=AssertionError("lazy fast path must be disabled"),
            ) as lazy:
                got = agg.fit_ground(fused)
        self.assertEqual(lazy.call_count, 0)
        self.assertIsNotNone(got)
        self.assertEqual(got.to_dict(), expected.to_dict())


if __name__ == "__main__":
    unittest.main()