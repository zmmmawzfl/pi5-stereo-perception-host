"""fit_ground_plane 逐位等价、RANSAC 索引缓存与 fit_ground 边界测试。"""
import struct
import unittest

import numpy as np

from pc.fuse.router import SOURCE_SGBM, FusedDisparity
from pc.objects.aggregator import (
    _HYP_CACHE_MAXSIZE,
    ObjectAggregator,
    _cached_hypotheses,
    _draw_hypotheses,
    fit_ground_plane,
)
from shared.config import ObjectConfig
from shared.synthetic import default_scene
from tests.helpers import make_fake_calib


def _reference_fit_ground_plane(
    points, iters=250, thresh_m=0.02, seed=0, max_points=4000
):
    """优化前的实现（逐块二维广播），作为逐位等价的 oracle。"""
    pts = np.asarray(points, np.float64)
    pts = pts[np.isfinite(pts).all(axis=1)]
    if len(pts) < 50:
        return None
    rng = np.random.default_rng(seed)
    if len(pts) > max_points:
        idx = rng.choice(len(pts), max_points, replace=False)
        pts = pts[idx]
    x, y, z = pts[:, :3].T
    design = np.column_stack([x, z, np.ones(len(pts))])
    n_hyp = int(iters)
    if n_hyp <= 0:
        return None
    idxs = np.empty((n_hyp, 3), dtype=np.int64)
    for k in range(n_hyp):
        idxs[k] = rng.choice(len(pts), 3, replace=False)
    A_all = design[idxs]
    dets = np.linalg.det(A_all)
    ok = np.abs(dets) >= 1e-9
    coefs = np.full((n_hyp, 3), np.nan, dtype=np.float64)
    if ok.any():
        try:
            coefs[ok] = np.linalg.solve(A_all[ok], y[idxs[ok]][..., None])[..., 0]
        except np.linalg.LinAlgError:
            for k in np.flatnonzero(ok):
                try:
                    coefs[k] = np.linalg.solve(A_all[k], y[idxs[k]])
                except np.linalg.LinAlgError:
                    ok[k] = False
    counts = np.full(n_hyp, -1, dtype=np.int64)
    chunk = 32
    for start in range(0, n_hyp, chunk):
        c = coefs[start : start + chunk]
        pred = c[:, 0, None] * x[None, :] + c[:, 1, None] * z[None, :] + c[:, 2, None]
        counts[start : start + chunk] = np.count_nonzero(
            np.abs(y[None, :] - pred) <= thresh_m, axis=1
        )
    counts[~ok] = -1
    best = int(np.argmax(counts))
    if counts[best] < 50:
        return None
    pred_best = coefs[best, 0] * x + coefs[best, 1] * z + coefs[best, 2]
    best_inliers = np.abs(y - pred_best) <= thresh_m
    best_count = int(np.count_nonzero(best_inliers))
    if best_count < 50:
        return None
    A = design[best_inliers]
    inlier_y = y[best_inliers]
    coef, *_ = np.linalg.lstsq(A, inlier_y, rcond=None)
    pred = A @ coef
    residual = inlier_y - pred
    rms = float(np.sqrt(np.mean(residual**2)))
    inlier_ratio = float(best_count / len(pts))
    from pc.objects.aggregator import GroundPlane

    return GroundPlane(
        p=float(coef[0]),
        q=float(coef[1]),
        r=float(coef[2]),
        inlier_ratio=inlier_ratio,
        rms_m=rms,
        n_points=int(best_count),
    )


def _reference_indices(n, iters, max_points, seed):
    """旧实现的 RNG 抽样序列，用于校验缓存内容。"""
    rng = np.random.default_rng(seed)
    idx = None
    m = n
    if n > max_points:
        idx = rng.choice(n, max_points, replace=False)
        m = max_points
    idxs = np.empty((iters, 3), dtype=np.int64)
    for k in range(iters):
        idxs[k] = rng.choice(m, 3, replace=False)
    return idx, idxs


def _plane_points(n, seed=0, noise=0.002, outliers=0):
    rng = np.random.default_rng(seed)
    X = rng.uniform(-1.0, 1.0, n)
    Z = rng.uniform(0.6, 3.0, n)
    Y = 0.25 + 0.05 * X - 0.03 * Z + rng.normal(0.0, noise, n)
    pts = np.column_stack([X, Y, Z])
    if outliers:
        pts[:outliers, 1] += rng.uniform(0.3, 1.0, outliers)
    return pts


def _cloud_from_fused(calib, cfg, fused):
    h = fused.disp.shape[0]
    band_top = max(0, min(h, int((1.0 - cfg.ground_band) * h)))
    ys, xs = np.nonzero(fused.valid[band_top:])
    ys += band_top
    d = fused.disp[ys, xs]
    Z = calib.focal_px * calib.baseline_m / np.maximum(d, 1e-6)
    X = (xs - calib.cx) * Z / calib.focal_px
    Y = (ys - calib.cy) * Z / calib.focal_px
    return np.column_stack([X, Y, Z])


class _PlaneAssertions(unittest.TestCase):
    def assert_plane_bit_equal(self, got, expected):
        if expected is None:
            self.assertIsNone(got)
            return
        self.assertIsNotNone(got)
        for name in ("p", "q", "r", "inlier_ratio", "rms_m"):
            g, e = getattr(got, name), getattr(expected, name)
            self.assertEqual(
                struct.pack(">d", g),
                struct.pack(">d", e),
                f"{name}: {g!r} != {e!r}",
            )
        self.assertEqual(got.n_points, expected.n_points)


class TestHypothesisCache(unittest.TestCase):
    def setUp(self):
        _cached_hypotheses.cache_clear()

    def tearDown(self):
        _cached_hypotheses.cache_clear()

    def test_cache_hit_and_miss(self):
        a = _cached_hypotheses(4500, 9, 4000, 0)
        info = _cached_hypotheses.cache_info()
        self.assertEqual((info.hits, info.misses, info.currsize), (0, 1, 1))
        b = _cached_hypotheses(4500, 9, 4000, 0)
        info = _cached_hypotheses.cache_info()
        self.assertEqual((info.hits, info.misses, info.currsize), (1, 1, 1))
        np.testing.assert_array_equal(a[0], b[0])
        self.assertEqual(a[1].tobytes(), b[1].tobytes())
        # 不同 n / seed / max_points / iters 都必须是未命中。
        _cached_hypotheses(4501, 9, 4000, 0)
        _cached_hypotheses(4500, 9, 4000, 1)
        _cached_hypotheses(4500, 9, 3000, 0)
        _cached_hypotheses(4500, 10, 4000, 0)
        info = _cached_hypotheses.cache_info()
        self.assertEqual((info.hits, info.misses, info.currsize), (1, 5, 5))

    def test_cache_is_bounded(self):
        for i in range(_HYP_CACHE_MAXSIZE + 5):
            _cached_hypotheses(2000 + i, 2, 1500, 0)
        info = _cached_hypotheses.cache_info()
        self.assertEqual(info.currsize, _HYP_CACHE_MAXSIZE)
        self.assertEqual(info.misses, _HYP_CACHE_MAXSIZE + 5)
        self.assertEqual(info.hits, 0)

    def test_cached_indices_match_reference_rng_sequence(self):
        cases = [
            (5000, 17, 4000, 0),  # 触发初始 4000 抽样分支
            (4000, 7, 4000, 0),  # 恰好等于 max_points
            (51, 5, 4000, 0),  # 不抽样分支
            (10000, 11, 4000, 3),
            (5000, 9, 4096, 0),
            (100, 12, 50, 5),
        ]
        for n, iters, max_points, seed in cases:
            _cached_hypotheses.cache_clear()
            idx, idxs = _cached_hypotheses(n, iters, max_points, seed)
            r_idx, r_idxs = _reference_indices(n, iters, max_points, seed)
            if r_idx is None:
                self.assertIsNone(idx)
            else:
                np.testing.assert_array_equal(idx, r_idx)
            self.assertEqual(idxs.tobytes(), r_idxs.tobytes())
            idx2, idxs2 = _cached_hypotheses(n, iters, max_points, seed)
            info = _cached_hypotheses.cache_info()
            self.assertEqual((info.hits, info.misses), (1, 1))
            self.assertEqual(idxs2.tobytes(), r_idxs.tobytes())
            if r_idx is not None:
                np.testing.assert_array_equal(idx2, r_idx)

    def test_draw_and_cached_agree(self):
        for n, iters, max_points, seed in (
            (5000, 13, 4000, 0),
            (300, 5, 4000, 2),
            (4100, 6, 4100, 0),
        ):
            d_idx, d_idxs = _draw_hypotheses(n, iters, max_points, seed)
            c_idx, c_idxs = _cached_hypotheses(n, iters, max_points, seed)
            if d_idx is None:
                self.assertIsNone(c_idx)
            else:
                self.assertEqual(d_idx.tobytes(), c_idx.tobytes())
            self.assertEqual(d_idxs.tobytes(), c_idxs.tobytes())


class TestFitGroundPlaneEquivalence(_PlaneAssertions):
    def setUp(self):
        _cached_hypotheses.cache_clear()

    def tearDown(self):
        _cached_hypotheses.cache_clear()

    def _check(self, points, **kwargs):
        got = fit_ground_plane(points, **kwargs)
        expected = _reference_fit_ground_plane(points, **kwargs)
        self.assert_plane_bit_equal(got, expected)
        # 再调用一次走缓存命中的路径，输出仍需逐位相等。
        self.assert_plane_bit_equal(fit_ground_plane(points, **kwargs), expected)
        return got

    def test_n_above_below_and_equal_to_max_points(self):
        pts_above = _plane_points(4500, seed=1, outliers=8)
        self._check(pts_above, iters=100, thresh_m=0.02, seed=0, max_points=4000)
        self._check(pts_above, iters=80, thresh_m=0.02, seed=0, max_points=1000)
        self._check(_plane_points(1200, seed=2), iters=80, thresh_m=0.02, max_points=4000)
        self._check(_plane_points(4000, seed=3), iters=60, thresh_m=0.02, max_points=4000)

    def test_mixed_nonfinite_rows(self):
        pts = _plane_points(3000, seed=4, outliers=5)
        pts[::7, 1] = np.nan
        pts[::11, 0] = np.inf
        self._check(pts, iters=70, thresh_m=0.02, max_points=4000)

    def test_edge_inputs(self):
        pts = _plane_points(4500, seed=5)
        self.assertIsNone(self._check(pts[:49], iters=50))
        self._check(pts[:50], iters=50, thresh_m=0.01)
        self.assertIsNone(self._check(np.empty((0, 3)), iters=50))
        self.assertIsNone(self._check(pts, iters=0, seed=0, max_points=4000))
        self.assertIsNone(self._check(pts, iters=-3, seed=0, max_points=4000))
        self.assertIsNone(self._check(np.zeros((120, 3)), iters=40, seed=0))
        # 不可信平面由 fit_ground_plane 负责返回平面，由调用方判断 is_plausible。
        tilted = _plane_points(120, seed=6, noise=0.0)
        tilted[:, 1] = 2.0 * tilted[:, 0] + 0.3
        self._check(tilted, iters=80, thresh_m=0.02, seed=0)
        # 随机离群点 + 极小阈值：内点数不足 50，应返回 None。
        rng = np.random.default_rng(9)
        noisy = rng.uniform(-2.0, 2.0, (1500, 3))
        self.assertIsNone(
            self._check(noisy, iters=60, thresh_m=1e-5, seed=0, max_points=800)
        )
        # 非默认 seed、numpy 整数参数与 list 输入走非缓存路径。
        self._check(pts, iters=40, thresh_m=0.02, seed=7)
        self._check(pts, iters=40, thresh_m=0.02, seed=np.int64(7))
        self._check(pts, iters=40, thresh_m=0.02, seed=0, max_points=np.int64(1000))
        self._check(pts.tolist(), iters=40, thresh_m=0.02, seed=0, max_points=1000)
        self._check(pts, iters=10.9, thresh_m=0.02, seed=0, max_points=1000)
        # 多于 3 列时按旧语义对所有列做有限性过滤，只用前 3 列拟合。
        extra = np.column_stack([pts, np.ones(len(pts))])
        extra[::9, 3] = np.nan
        self._check(extra, iters=40, thresh_m=0.02, seed=0, max_points=1000)

    def test_fuzz_matches_reference(self):
        rng = np.random.default_rng(20261218)
        for case in range(12):
            n = int(rng.choice([50, 51, 500, 3999, 4000, 4001, 5000]))
            iters = int(rng.choice([1, 7, 17, 32, 33, 64]))
            max_points = int(rng.choice([500, 4000]))
            thresh = float(rng.choice([0.005, 0.02]))
            seed = int(rng.integers(0, 5))
            noise = float(rng.choice([0.0, 0.002, 0.05]))
            outliers = int(rng.integers(0, max(1, min(30, n // 10))))
            pts = _plane_points(n, seed=100 + case, noise=noise, outliers=outliers)
            if case % 4 == 0:
                pts = np.vstack([pts, _plane_points(3, seed=777, noise=0.5)])
                pts[0, 2] = np.nan
            self._check(
                pts,
                iters=iters,
                thresh_m=thresh,
                seed=seed,
                max_points=max_points,
            )

    def test_same_n_different_points_hits_cache_and_matches_reference(self):
        a = _plane_points(4500, seed=10)
        b = _plane_points(4500, seed=11, noise=0.01, outliers=100)
        got_a = fit_ground_plane(a, iters=60, thresh_m=0.02)
        info = _cached_hypotheses.cache_info()
        self.assertEqual((info.hits, info.misses), (0, 1))
        got_b = fit_ground_plane(b, iters=60, thresh_m=0.02)
        info = _cached_hypotheses.cache_info()
        self.assertEqual((info.hits, info.misses), (1, 1))
        self.assert_plane_bit_equal(
            got_a, _reference_fit_ground_plane(a, iters=60, thresh_m=0.02)
        )
        self.assert_plane_bit_equal(
            got_b, _reference_fit_ground_plane(b, iters=60, thresh_m=0.02)
        )

    def test_changing_n_misses_cache(self):
        a = _plane_points(4500, seed=12)
        b = _plane_points(4501, seed=13)
        fit_ground_plane(a, iters=40, thresh_m=0.02)
        fit_ground_plane(b, iters=40, thresh_m=0.02)
        info = _cached_hypotheses.cache_info()
        self.assertEqual((info.hits, info.misses, info.currsize), (0, 2, 2))


class TestFitGroundBoundary(_PlaneAssertions):
    @classmethod
    def setUpClass(cls):
        cls.calib = make_fake_calib()
        cls.cfg = ObjectConfig()
        cls.render = default_scene().render(seed=4)
        cls.agg = ObjectAggregator(cls.calib, cls.cfg)

    def tearDown(self):
        _cached_hypotheses.cache_clear()

    def _fused(self, disp, valid):
        return FusedDisparity(
            disp=disp,
            valid=valid,
            source=np.full(disp.shape, SOURCE_SGBM, np.uint8),
            stats={},
        )

    def test_fit_ground_plausible_matches_reference_cloud(self):
        fused = self._fused(self.render.disp.copy(), self.render.valid.copy())
        got = self.agg.fit_ground(fused)
        pts = _cloud_from_fused(self.calib, self.cfg, fused)
        expected = _reference_fit_ground_plane(
            pts, iters=self.cfg.ransac_iters, thresh_m=self.cfg.ransac_thresh_m
        )
        self.assertIsNotNone(expected)
        self.assertTrue(expected.is_plausible())
        self.assert_plane_bit_equal(got, expected)

    def test_fit_ground_rejects_implausible_plane(self):
        h, w = self.render.disp.shape
        f, b = self.calib.focal_px, self.calib.baseline_m
        cx, cy = self.calib.cx, self.calib.cy
        band_top = max(0, min(h, int((1.0 - self.cfg.ground_band) * h)))
        ys, xs = np.mgrid[band_top:h, 0:w]
        p0, q0, r0 = 2.0, 0.0, 0.3
        denom = (ys - cy) / f - p0 * (xs - cx) / f - q0
        valid_band = (denom > 0.05) & (denom < 0.8)
        Z = r0 / denom
        disp = np.zeros((h, w), np.float32)
        band_disp = np.zeros((h - band_top, w), np.float32)
        band_disp[valid_band] = (f * b / Z)[valid_band]
        disp[band_top:] = band_disp
        valid = np.zeros((h, w), bool)
        valid[band_top:] = valid_band
        fused = self._fused(disp, valid)
        self.assertIsNone(self.agg.fit_ground(fused))
        pts = _cloud_from_fused(self.calib, self.cfg, fused)
        raw = fit_ground_plane(
            pts, iters=self.cfg.ransac_iters, thresh_m=self.cfg.ransac_thresh_m
        )
        expected = _reference_fit_ground_plane(
            pts, iters=self.cfg.ransac_iters, thresh_m=self.cfg.ransac_thresh_m
        )
        self.assertIsNotNone(raw)
        self.assert_plane_bit_equal(raw, expected)
        self.assertFalse(expected.is_plausible())

    def test_fit_ground_too_few_bottom_points(self):
        h, w = self.render.disp.shape
        band_top = max(0, min(h, int((1.0 - self.cfg.ground_band) * h)))
        valid = np.zeros((h, w), bool)
        valid[band_top : band_top + 10, :20] = True  # 200 点 < min_ground_points=800
        fused = self._fused(self.render.disp.copy(), valid)
        self.assertIsNone(self.agg.fit_ground(fused))

    def test_aggregate_ground_matches_reference_cloud(self):
        fused = self._fused(self.render.disp.copy(), self.render.valid.copy())
        from pc.detect.base import Detection

        dets = [
            Detection("object", tuple(o["bbox_xyxy"]), 0.9)
            for o in self.render.objects
        ]
        result = self.agg.aggregate(dets, fused)
        pts = _cloud_from_fused(self.calib, self.cfg, fused)
        expected = _reference_fit_ground_plane(
            pts, iters=self.cfg.ransac_iters, thresh_m=self.cfg.ransac_thresh_m
        )
        self.assertIsNotNone(result.ground_plane)
        self.assert_plane_bit_equal(result.ground_plane, expected)
        self.assertEqual(result.diagnostics["ground_plane"], expected.to_dict())


if __name__ == "__main__":
    unittest.main()
