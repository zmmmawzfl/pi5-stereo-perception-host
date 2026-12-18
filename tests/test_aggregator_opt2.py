"""第二轮逐位等价优化测试：状态三元组缓存、惰性 fit_ground 点云、精确分位数快路径。"""
import math
import struct
import types
import unittest
from unittest import mock

import numpy as np

import pc.objects.aggregator as aggregator_module
from pc.detect.base import Detection
from pc.fuse.router import SOURCE_SGBM, FusedDisparity
from pc.objects.aggregator import (
    _TRIPLE_CACHE_MAXSIZE,
    ObjectAggregator,
    _cached_hypotheses,
    _cached_triples,
    _count_valid,
    _draw_hypotheses,
    _draw_hypotheses_cached,
    _fast_linear_quantiles,
    _lazy_cloud_is_safe,
    _percentile_25,
    _percentile_iqr,
    _resolve_hypotheses,
    _rng_from_state_key,
    _rng_state_key,
)
from shared.config import ObjectConfig
from shared.synthetic import default_scene
from tests.helpers import make_fake_calib
from tests.test_aggregator_opt import (
    _reference_fit_ground_plane,
    _reference_indices,
)


def _fused(disp, valid):
    return FusedDisparity(
        disp=disp,
        valid=valid,
        source=np.full(disp.shape, SOURCE_SGBM, dtype=np.uint8),
        stats={},
    )


def _assert_same_plane(testcase, got, expected):
    if expected is None:
        testcase.assertIsNone(got)
        return
    testcase.assertIsNotNone(got)
    for name in ("p", "q", "r", "inlier_ratio", "rms_m"):
        testcase.assertEqual(
            struct.pack(">d", getattr(got, name)),
            struct.pack(">d", getattr(expected, name)),
            name,
        )
    testcase.assertEqual(got.n_points, expected.n_points)


def _reference_fit_ground(calib, cfg, fused):
    """优化前的整幅建云 + fit_ground_plane 路径，作为逐位等价 oracle。"""
    h = fused.disp.shape[0]
    band_top = max(0, min(h, int((1.0 - cfg.ground_band) * h)))
    ys, xs = np.nonzero(fused.valid[band_top:])
    if len(ys) < cfg.min_ground_points:
        return None
    ys = ys + band_top
    d = fused.disp[ys, xs]
    z = calib.focal_px * calib.baseline_m / np.maximum(d, 1e-6)
    x = (xs - calib.cx) * z / calib.focal_px
    y = (ys - calib.cy) * z / calib.focal_px
    pts = np.column_stack([x, y, z])
    plane = _reference_fit_ground_plane(
        pts, iters=cfg.ransac_iters, thresh_m=cfg.ransac_thresh_m
    )
    if plane is None or not plane.is_plausible():
        return None
    return plane


def _ground_disparity(calib, h=480, w=640, p=0.05, q=-0.03, r=0.35):
    """生成与 y=p*x+q*z+r 地面平面完全一致的视差图。"""
    vv, uu = np.mgrid[0:h, 0:w].astype(np.float64)
    denom = (
        (vv - calib.cy) / calib.focal_px
        - p * (uu - calib.cx) / calib.focal_px
        - q
    )
    z = r / denom
    return (calib.focal_px * calib.baseline_m / z).astype(np.float32)


def _block_valid(shape, rows, cols):
    valid = np.zeros(shape, dtype=bool)
    valid[rows, cols] = True
    return valid


class TripleStateCacheTests(unittest.TestCase):
    def setUp(self):
        _cached_hypotheses.cache_clear()
        _cached_triples.cache_clear()

    def tearDown(self):
        _cached_hypotheses.cache_clear()
        _cached_triples.cache_clear()

    def test_state_key_roundtrip_replays_same_stream(self):
        rng = np.random.default_rng(0)
        rng.choice(87447, 4000, replace=False)
        key = _rng_state_key(rng)
        self.assertIsNotNone(key)
        restored = _rng_from_state_key(key)
        for _ in range(8):
            self.assertEqual(
                tuple(rng.choice(4000, 3, replace=False)),
                tuple(restored.choice(4000, 3, replace=False)),
            )

    def test_cached_draw_matches_reference_across_branches(self):
        cases = [
            (1000, 7, 4000, 0),   # n <= max_points, 无初始抽样
            (4000, 5, 4000, 0),   # n == max_points 边界
            (87447, 7, 4000, 0),  # n > max_points，走状态三元组缓存
            (87447, 7, 4000, 7),  # 非默认 seed
            (5000, 7, 100, 0),    # 自定义 max_points
            (1000, 7, 100, 0),    # n > max_points 的小规模情形
        ]
        for n, iters, max_points, seed in cases:
            ref_idx, ref_idxs = _reference_indices(n, iters, max_points, seed)
            idx, idxs = _draw_hypotheses_cached(n, iters, max_points, seed)
            self.assertEqual(idx is None, ref_idx is None)
            if idx is not None:
                self.assertTrue(np.array_equal(idx, ref_idx))
            self.assertTrue(np.array_equal(idxs, ref_idxs))
            idx2, idxs2 = _resolve_hypotheses(n, iters, max_points, seed)
            self.assertEqual(idx2 is None, ref_idx is None)
            if idx2 is not None:
                self.assertTrue(np.array_equal(idx2, ref_idx))
            self.assertTrue(np.array_equal(idxs2, ref_idxs))

    def test_resolve_hypotheses_fallbacks_match_reference(self):
        cases = [
            (1000, 0, 4000, 0),
            (5000, 5, 8193, 0),
            (1000, 5, 4000, np.int64(0)),
            (1000, 1025, 4000, 0),
        ]
        for n, n_hyp, max_points, seed in cases:
            ref_idx, ref_idxs = _reference_indices(n, n_hyp, max_points, seed)
            idx, idxs = _resolve_hypotheses(n, n_hyp, max_points, seed)
            self.assertEqual(idx is None, ref_idx is None)
            if idx is not None:
                self.assertTrue(np.array_equal(idx, ref_idx))
            self.assertTrue(np.array_equal(idxs, ref_idxs))
        info = _cached_hypotheses.cache_info()
        self.assertEqual(info.misses, 0)
        self.assertEqual(info.currsize, 0)
        # 旧实现同样把非整数 seed 交给 default_rng，float seed 仍应抛 TypeError
        with self.assertRaises(TypeError):
            _resolve_hypotheses(1000, 5, 4000, 0.0)
        # 布尔 iters 旧实现本身会抛 TypeError；缓存入口保持同一行为
        with self.assertRaises(TypeError):
            _draw_hypotheses(1000, True, 4000, 0)
        with self.assertRaises(TypeError):
            _draw_hypotheses_cached(1000, True, 4000, 0)

    def test_triple_cache_cross_n_reuse(self):
        candidates = [
            87447, 87743, 71643, 90000, 84757, 89850, 88339,
            5000, 10001, 12345, 60000,
        ]
        groups = {}
        for n in candidates:
            rng = np.random.default_rng(0)
            if n > 4000:
                rng.choice(n, 4000, replace=False)
            key = _rng_state_key(rng)
            if key is not None:
                groups.setdefault(key, []).append(n)
        pair = next((ns for ns in groups.values() if len(ns) >= 2), None)
        if pair is None:
            self.skipTest("当前 NumPy 构建未出现跨 n 的相同 RNG 状态")
        n1, n2 = pair[0], pair[1]
        idx1, idxs1 = _cached_hypotheses(n1, 5, 4000, 0)
        idx2, idxs2 = _cached_hypotheses(n2, 5, 4000, 0)
        ref_idx1, ref_idxs1 = _reference_indices(n1, 5, 4000, 0)
        ref_idx2, ref_idxs2 = _reference_indices(n2, 5, 4000, 0)
        self.assertTrue(np.array_equal(idx1, ref_idx1))
        self.assertTrue(np.array_equal(idx2, ref_idx2))
        self.assertTrue(np.array_equal(idxs1, ref_idxs1))
        self.assertTrue(np.array_equal(idxs2, ref_idxs2))
        self.assertTrue(np.array_equal(idxs1, idxs2))
        self.assertFalse(np.array_equal(idx1, idx2))
        info = _cached_triples.cache_info()
        self.assertEqual(info.misses, 1)
        self.assertEqual(info.hits, 1)
        self.assertEqual(info.currsize, 1)

    def test_triple_cache_is_bounded(self):
        for seed in range(_TRIPLE_CACHE_MAXSIZE + 4):
            rng = np.random.default_rng(seed)
            key = _rng_state_key(rng)
            self.assertIsNotNone(key)
            _cached_triples(key, 2, 16)
        info = _cached_triples.cache_info()
        self.assertEqual(info.misses, _TRIPLE_CACHE_MAXSIZE + 4)
        self.assertEqual(info.hits, 0)
        self.assertEqual(info.currsize, _TRIPLE_CACHE_MAXSIZE)
        self.assertEqual(info.maxsize, _TRIPLE_CACHE_MAXSIZE)

    def test_triple_cache_key_includes_iters_and_m(self):
        rng = np.random.default_rng(0)
        rng.choice(87447, 4000, replace=False)
        key = _rng_state_key(rng)
        a = _cached_triples(key, 3, 100)
        b = _cached_triples(key, 2, 100)
        c = _cached_triples(key, 3, 200)
        info = _cached_triples.cache_info()
        self.assertEqual(info.misses, 3)
        self.assertEqual(info.currsize, 3)
        self.assertTrue(np.array_equal(a[:2], b))
        self.assertFalse(np.array_equal(a, c))
        replay = _rng_from_state_key(key)
        expected = np.array(
            [replay.choice(100, 3, replace=False) for _ in range(3)],
            dtype=np.int64,
        )
        self.assertTrue(np.array_equal(a, expected))

    def test_full_cache_hit_avoids_triple_draw(self):
        r1 = _cached_hypotheses(87447, 5, 4000, 0)
        r2 = _cached_hypotheses(87447, 5, 4000, 0)
        self.assertTrue(np.array_equal(r1[0], r2[0]))
        self.assertTrue(np.array_equal(r1[1], r2[1]))
        hyp = _cached_hypotheses.cache_info()
        tri = _cached_triples.cache_info()
        self.assertEqual(hyp.hits, 1)
        self.assertEqual(hyp.misses, 1)
        self.assertEqual(tri.misses, 1)
        self.assertEqual(tri.hits, 0)


class QuantileHelperTests(unittest.TestCase):
    def _assert_scalar_bits(self, got, expected, dtype, msg=""):
        self.assertEqual(
            np.asarray(got, dtype=dtype).tobytes().hex(),
            np.asarray(expected, dtype=dtype).tobytes().hex(),
            msg,
        )

    def test_fast_quantiles_match_scalar_percentile(self):
        rng = np.random.default_rng(123)
        quantile_sets = (
            (0.0, 0.5, 1.0),
            (0.25, 0.75),
            (0.125, 0.375),
        )
        for dtype in (np.float32, np.float64):
            for n in (1, 2, 3, 7, 32, 101, 517):
                for _ in range(3):
                    arr = (
                        rng.normal(size=n) * rng.uniform(1.0, 50.0)
                        + rng.uniform(-10.0, 10.0)
                    ).astype(dtype)
                    if n >= 3:
                        arr[::5] = arr[0]
                    for quantiles in quantile_sets:
                        got = _fast_linear_quantiles(arr, quantiles)
                        self.assertIsNotNone(got)
                        for q, value in zip(quantiles, got):
                            expected = np.percentile(arr, q * 100.0)
                            self._assert_scalar_bits(
                                value, expected, dtype, f"{dtype} n={n} q={q}"
                            )

    def test_fast_quantiles_fallback_conditions(self):
        self.assertIsNone(
            _fast_linear_quantiles(np.array([1, 2, 3], np.int32), (0.25, 0.75))
        )
        self.assertIsNone(
            _fast_linear_quantiles(np.array([1.0, 2.0], np.float16), (0.25,))
        )
        self.assertIsNone(
            _fast_linear_quantiles(np.array([1.0, np.nan], np.float64), (0.25,))
        )
        self.assertIsNone(
            _fast_linear_quantiles(np.array([1.0, np.inf], np.float32), (0.5,))
        )
        self.assertIsNone(
            _fast_linear_quantiles(np.zeros((2, 3), np.float32), (0.25,))
        )
        self.assertIsNone(
            _fast_linear_quantiles(np.empty(0, np.float32), (0.25,))
        )
        single = _fast_linear_quantiles(np.array([7.5], np.float32), (0.25, 0.75))
        self.assertIsNotNone(single)
        for value in single:
            self._assert_scalar_bits(value, np.float32(7.5), np.float32)

    def test_iqr_and_p25_match_legacy_formulas(self):
        rng = np.random.default_rng(7)
        for dtype in (np.float32, np.float64):
            for n in (2, 17, 256, 1024):
                arr = (rng.normal(size=n) * 3.0 + 10.0).astype(dtype)
                got_iqr = _percentile_iqr(arr)
                exp_iqr = float(
                    np.percentile(arr, 75) - np.percentile(arr, 25)
                )
                self.assertEqual(
                    struct.pack(">d", got_iqr),
                    struct.pack(">d", exp_iqr),
                    f"iqr {dtype} n={n}",
                )
                got_25 = float(_percentile_25(arr))
                exp_25 = float(np.percentile(arr, 25))
                self.assertEqual(
                    struct.pack(">d", got_25),
                    struct.pack(">d", exp_25),
                    f"p25 {dtype} n={n}",
                )
        ints = np.array([1, 2, 2, 5, 9, 13], dtype=np.int32)
        exp_iqr = float(np.percentile(ints, 75) - np.percentile(ints, 25))
        self.assertEqual(
            struct.pack(">d", _percentile_iqr(ints)),
            struct.pack(">d", exp_iqr),
        )
        self.assertEqual(
            struct.pack(">d", float(_percentile_25(ints))),
            struct.pack(">d", float(np.percentile(ints, 25))),
        )
        nan_arr = np.array([1.0, np.nan, 3.0], dtype=np.float64)
        self.assertTrue(math.isnan(_percentile_iqr(nan_arr)))
        self.assertTrue(math.isnan(float(_percentile_25(nan_arr))))

    def test_count_valid(self):
        cases = [
            (np.array([], dtype=bool), 0),
            (np.array([True, False, True, True], dtype=bool), 3),
            (np.zeros((3, 4), dtype=bool), 0),
            (np.ones((3, 4), dtype=bool), 12),
            (np.array([0, 1, 1, 0], dtype=np.uint8), 2),
            (np.array([False, True, False], dtype=bool), 1),
        ]
        for mask, expected in cases:
            self.assertEqual(_count_valid(mask), expected)


class LazyFitGroundEquivalenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.calib = make_fake_calib()

    def _check(self, cfg, fused):
        agg = ObjectAggregator(self.calib, cfg)
        got = agg.fit_ground(fused)
        expected = _reference_fit_ground(self.calib, cfg, fused)
        _assert_same_plane(self, got, expected)
        return got

    def test_lazy_cloud_safety_predicate(self):
        calib = types.SimpleNamespace(
            focal_px=530.0, baseline_m=0.083, cx=319.5, cy=239.5
        )
        self.assertTrue(
            _lazy_cloud_is_safe(calib, np.dtype(np.float32), (480, 640))
        )
        self.assertTrue(
            _lazy_cloud_is_safe(calib, np.dtype(np.float64), (480, 640))
        )
        self.assertFalse(
            _lazy_cloud_is_safe(calib, np.dtype(np.float16), (480, 640))
        )
        self.assertFalse(
            _lazy_cloud_is_safe(calib, np.dtype(np.int32), (480, 640))
        )
        cases = [
            dict(focal_px=0.0, baseline_m=0.083, cx=319.5, cy=239.5),
            dict(focal_px=float("nan"), baseline_m=0.083, cx=319.5, cy=239.5),
            dict(focal_px=float("inf"), baseline_m=0.083, cx=319.5, cy=239.5),
            dict(focal_px=530.0, baseline_m=float("nan"), cx=319.5, cy=239.5),
            dict(focal_px=530.0, baseline_m=float("inf"), cx=319.5, cy=239.5),
            dict(focal_px=530.0, baseline_m=0.083, cx=float("inf"), cy=239.5),
            dict(focal_px=530.0, baseline_m=0.083, cx=319.5, cy=float("nan")),
            dict(focal_px=530.0, baseline_m=1e30, cx=319.5, cy=239.5),
        ]
        for kwargs in cases:
            bad = types.SimpleNamespace(**kwargs)
            self.assertFalse(
                _lazy_cloud_is_safe(bad, np.dtype(np.float32), (480, 640)),
                str(kwargs),
            )

    def test_lazy_matches_reference_above_max_points(self):
        render = default_scene().render(seed=4)
        fused = _fused(render.disp.copy(), render.valid.copy())
        cfg = ObjectConfig(ransac_iters=60)
        h = fused.disp.shape[0]
        band_top = max(0, min(h, int((1.0 - cfg.ground_band) * h)))
        n_band = int(np.count_nonzero(fused.valid[band_top:]))
        self.assertGreater(n_band, 4000)
        self.assertTrue(fused.valid.dtype == np.bool_)
        self.assertTrue(
            _lazy_cloud_is_safe(self.calib, fused.disp.dtype, fused.disp.shape)
        )
        got = self._check(cfg, fused)
        self.assertIsNotNone(got)

    def test_lazy_matches_reference_below_max_points(self):
        disp = _ground_disparity(self.calib)
        valid = _block_valid(disp.shape, slice(300, 320), slice(0, 20))
        fused = _fused(disp, valid)
        cfg = ObjectConfig(ransac_iters=40, min_ground_points=50)
        got = self._check(cfg, fused)
        self.assertIsNotNone(got)
        self.assertEqual(got.n_points, 400)

    def test_lazy_matches_reference_with_nonfinite_disparities(self):
        disp = _ground_disparity(self.calib)
        valid = _block_valid(disp.shape, slice(300, 320), slice(0, 20))
        disp[300, 0] = np.nan
        disp[300, 1] = np.inf
        disp[300, 2] = -np.inf
        disp[300, 3] = 0.0
        disp[300, 4] = -5.0
        disp[301, 0] = np.nan
        fused = _fused(disp, valid)
        cfg = ObjectConfig(ransac_iters=40, min_ground_points=50)
        got = self._check(cfg, fused)
        self.assertIsNotNone(got)

    def test_lazy_matches_reference_with_nan_above_max_points(self):
        render = default_scene().render(seed=4)
        disp = render.disp.copy()
        valid = render.valid.copy()
        cfg = ObjectConfig(ransac_iters=60)
        h, w = disp.shape
        band_top = max(0, min(h, int((1.0 - cfg.ground_band) * h)))
        band_valid = np.flatnonzero(valid[band_top:].ravel())
        self.assertGreater(len(band_valid), 4000)
        disp[band_top:].ravel()[band_valid[:40]] = np.nan
        fused = _fused(disp, valid)
        got = self._check(cfg, fused)
        self.assertIsNotNone(got)

    def test_few_points_and_min_ground_points_boundaries(self):
        disp = _ground_disparity(self.calib)
        # 40 个有效点：即使 min_ground_points 很低，也因点数 < 50 返回 None
        valid40 = _block_valid(disp.shape, slice(300, 302), slice(0, 20))
        fused40 = _fused(disp, valid40)
        cfg_low = ObjectConfig(ransac_iters=20, min_ground_points=10)
        self.assertIsNone(self._check(cfg_low, fused40))
        self.assertIsNone(self._check(ObjectConfig(ransac_iters=20), fused40))
        # 60 个有效点（两行各 30 个）刚好越过 50 阈值，应得到同一平面
        valid60 = _block_valid(disp.shape, slice(300, 302), slice(0, 30))
        fused60 = _fused(disp, valid60)
        _cached_hypotheses.cache_clear()
        _cached_triples.cache_clear()
        got = self._check(cfg_low, fused60)
        self.assertIsNotNone(got)
        self.assertEqual(got.n_points, 60)

    def test_fit_ground_nonpositive_iters(self):
        disp = _ground_disparity(self.calib)
        valid = _block_valid(disp.shape, slice(300, 320), slice(0, 20))
        fused = _fused(disp, valid)
        for iters in (0, -3):
            cfg = ObjectConfig(ransac_iters=iters, min_ground_points=50)
            self.assertIsNone(self._check(cfg, fused))

    def test_patched_fit_ground_plane_keeps_legacy_call_contract(self):
        disp = _ground_disparity(self.calib)
        valid = _block_valid(disp.shape, slice(300, 320), slice(0, 20))
        fused = _fused(disp, valid)
        cfg = ObjectConfig(ransac_iters=40, min_ground_points=50)
        agg = ObjectAggregator(self.calib, cfg)
        h, w = disp.shape
        band_top = max(0, min(h, int((1.0 - cfg.ground_band) * h)))
        ys, xs = np.nonzero(valid[band_top:])
        ys = ys + band_top
        z = self.calib.focal_px * self.calib.baseline_m / np.maximum(
            disp[ys, xs], 1e-6
        )
        x = (xs - self.calib.cx) * z / self.calib.focal_px
        y = (ys - self.calib.cy) * z / self.calib.focal_px
        expected_pts = np.column_stack([x, y, z])
        with mock.patch.object(
            aggregator_module, "fit_ground_plane", return_value=None
        ) as fit:
            self.assertIsNone(agg.fit_ground(fused))
        fit.assert_called_once()
        got_pts = fit.call_args.args[0]
        self.assertEqual(got_pts.shape, expected_pts.shape)
        self.assertEqual(got_pts.dtype, expected_pts.dtype)
        self.assertEqual(got_pts.tobytes(), expected_pts.tobytes())
        self.assertEqual(
            fit.call_args.kwargs,
            dict(iters=cfg.ransac_iters, thresh_m=cfg.ransac_thresh_m),
        )

    def test_fallback_paths_match_lazy_and_reference(self):
        disp = _ground_disparity(self.calib)
        valid = _block_valid(disp.shape, slice(300, 320), slice(0, 20))
        cfg = ObjectConfig(ransac_iters=40, min_ground_points=50)
        fused_bool = _fused(disp.copy(), valid.copy())
        fused_u8 = _fused(disp.copy(), valid.astype(np.uint8))
        got_bool = self._check(cfg, fused_bool)
        self.assertIsNotNone(got_bool)
        # valid 非 bool：走旧全量建云回退路径，结果仍需与惰性路径逐位一致
        got_u8 = self._check(cfg, fused_u8)
        _assert_same_plane(self, got_u8, got_bool)
        # 非 float32/64 视差：_lazy_cloud_is_safe 拒绝，回退旧路径
        for dtype in (np.float16, np.int16):
            disp_cast = disp.astype(dtype)
            fused_cast = _fused(disp_cast, valid.copy())
            self.assertFalse(
                _lazy_cloud_is_safe(self.calib, disp_cast.dtype, disp_cast.shape)
            )
            self._check(cfg, fused_cast)

    def test_aggregate_lazy_vs_fallback_paths_bit_equal(self):
        render = default_scene().render(seed=4)
        cfg = ObjectConfig()
        agg = ObjectAggregator(self.calib, cfg)
        dets = [
            Detection("object", tuple(o["bbox_xyxy"]), 0.9)
            for o in render.objects
        ]
        fused_bool = _fused(render.disp.copy(), render.valid.copy())
        self.assertTrue(
            _lazy_cloud_is_safe(self.calib, fused_bool.disp.dtype, fused_bool.disp.shape)
        )
        res_lazy = agg.aggregate(dets, fused_bool)
        # 强制关闭惰性建云（同一 bool valid 语义），验证惰性/全量两条路径结果一致
        with mock.patch.object(
            aggregator_module, "_lazy_cloud_is_safe", return_value=False
        ):
            res_fb = agg.aggregate(dets, fused_bool)
        _assert_same_plane(self, res_lazy.ground_plane, res_fb.ground_plane)
        self.assertIsNotNone(res_lazy.ground_plane)
        self.assertEqual(len(res_lazy.objects), len(res_fb.objects))
        self.assertGreater(len(res_lazy.objects), 0)
        for got, exp in zip(res_lazy.objects, res_fb.objects):
            self.assertEqual(got.to_dict(), exp.to_dict())
        self.assertEqual(res_lazy.diagnostics, res_fb.diagnostics)
        self.assertTrue(any(o.ground_applied for o in res_lazy.objects))


class AuditFixRegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.calib = make_fake_calib(640, 480)

    def test_extreme_calibration_falls_back_and_matches_legacy_reference(self):
        """F1: 极端标定下 lazy 上界必须拒绝并回退旧路径，输出与旧实现逐字段一致。"""
        import warnings

        calib = types.SimpleNamespace(
            focal_px=1e12, baseline_m=1e21, cx=319.5, cy=239.5
        )
        h, w = 480, 640
        v = np.arange(h, dtype=np.float32)[:, None]
        disp = np.zeros((h, w), np.float32)
        # 正常平面点（Z 有限）+ d=0 的坏点（float32 下 Z 溢出为 inf）
        disp[300:304, 0:25] = (1e21 * (v - calib.cy) / 0.35).astype(np.float32)[300:304, :]
        valid = np.zeros((h, w), bool)
        valid[300:304, 0:25] = True
        valid[310:326, 0:20] = True
        fused = _fused(disp, valid)
        cfg = ObjectConfig(ransac_iters=500, min_ground_points=50)

        self.assertFalse(_lazy_cloud_is_safe(calib, disp.dtype, disp.shape))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            got = ObjectAggregator(calib, cfg).fit_ground(fused)
            expected = _reference_fit_ground(calib, cfg, fused)
        self.assertIsNotNone(expected)
        _assert_same_plane(self, got, expected)

    def test_lazy_bound_normal_calibration_still_safe(self):
        self.assertTrue(
            _lazy_cloud_is_safe(self.calib, np.dtype(np.float32), (480, 640))
        )

    def test_percentile_empty_inputs_are_safe(self):
        for dtype in (np.float32, np.float64):
            empty = np.empty(0, dtype=dtype)
            self.assertTrue(math.isnan(_percentile_iqr(empty)))
            self.assertTrue(math.isnan(float(_percentile_25(empty))))
            self.assertIsNone(_fast_linear_quantiles(empty, (0.25,)))

    def test_quantile_boundaries_and_nonbinary_fallback(self):
        arr32 = np.array([7.5], np.float32)
        for bad_q in (-0.1, 1.1, float("nan"), 2.0):
            with self.subTest(bad_q=bad_q):
                self.assertIsNone(_fast_linear_quantiles(arr32, (bad_q,)))
                with self.assertRaises(ValueError):
                    np.percentile(arr32, bad_q * 100.0)
        # 非二进制精确 q 回退 np.percentile，避免 1 ulp 偏差
        rng = np.random.default_rng(5)
        for dtype in (np.float32, np.float64):
            arr = (rng.normal(size=17) * 10.0).astype(dtype)
            for q in (0.1, 0.123, 0.3):
                self.assertIsNone(_fast_linear_quantiles(arr, (q,)))
            self.assertIsNotNone(_fast_linear_quantiles(arr, (0.25, 0.75)))

    def _simple_agg(self, calib, cfg):
        return ObjectAggregator(calib, cfg)

    def test_aggregate_skips_nonfinite_disparity_objects(self):
        """F7: valid=True 但 ROI 视差 NaN/Inf 时必须跳过，不输出 NaN 对象。"""
        calib = make_fake_calib(100, 100)
        cfg = ObjectConfig(ransac_iters=0, min_ground_points=0)
        det = Detection("object", (10.0, 10.0, 50.0, 50.0), 0.9)
        for bad in (np.nan, np.inf, -np.inf):
            with self.subTest(bad=bad):
                disp = np.full((100, 100), 10.0, np.float32)
                disp[20:30, 20:30] = bad
                fused = _fused(disp, np.ones((100, 100), bool))
                res = self._simple_agg(calib, cfg).aggregate([det], fused)
                self.assertEqual(res.objects, [])
                self.assertEqual(res.diagnostics["skipped"][0]["reason"], "bad_disparity")
                self.assertGreater(res.diagnostics["skipped"][0]["nonfinite_pixels"], 0)
        # 对照：全部有效且有限时仍正常产出对象
        fused_ok = _fused(np.full((100, 100), 10.0, np.float32), np.ones((100, 100), bool))
        res_ok = self._simple_agg(calib, cfg).aggregate([det], fused_ok)
        self.assertEqual(len(res_ok.objects), 1)
        self.assertTrue(all(math.isfinite(v) for v in res_ok.objects[0].center_3d))

    def test_aggregate_n_valid_zero_short_circuits_without_percentile_crash(self):
        """F6: 万一配置边界被绕过（min_pixels=0），n_valid==0 也必须安全跳过。"""
        calib = make_fake_calib(40, 40)
        cfg = ObjectConfig(
            ransac_iters=0, min_ground_points=0, min_valid_ratio=0.0, min_pixels=1
        )
        cfg.min_pixels = 0  # 直接模拟绕过校验后的极端配置
        det = Detection("object", (5.0, 5.0, 30.0, 30.0), 0.9)
        fused = _fused(np.zeros((40, 40), np.float32), np.zeros((40, 40), bool))
        res = self._simple_agg(calib, cfg).aggregate([det], fused)
        self.assertEqual(res.objects, [])
        self.assertEqual(
            res.diagnostics["skipped"][0]["reason"], "insufficient_valid_pixels"
        )

    def test_aggregate_nonbool_valid_uses_bool_semantics(self):
        """F8: uint8/非 0-1 掩码必须按 bool 真值语义处理，结果与 bool 掩码逐字段一致。"""
        calib = make_fake_calib(80, 80)
        cfg = ObjectConfig(ransac_iters=0, min_ground_points=0)
        rows, cols = np.mgrid[0:80, 0:80]
        disp = (10.0 + rows * 0.2 + cols * 0.1).astype(np.float32)
        valid = np.zeros((80, 80), bool)
        valid[15:65, 15:65] = True
        det = Detection("object", (15.0, 15.0, 65.0, 65.0), 0.9)
        agg = self._simple_agg(calib, cfg)
        res_bool = agg.aggregate([det], _fused(disp.copy(), valid.copy()))
        for u8 in (valid.astype(np.uint8), (valid.astype(np.uint8) * 255)):
            with self.subTest(dtype=u8.dtype, nonzero=int(u8.max())):
                res_u8 = agg.aggregate([det], _fused(disp.copy(), u8.copy()))
                self.assertEqual(len(res_u8.objects), len(res_bool.objects))
                self.assertEqual(
                    [o.to_dict() for o in res_u8.objects],
                    [o.to_dict() for o in res_bool.objects],
                )
                self.assertEqual(res_u8.diagnostics, res_bool.diagnostics)

    def test_aggregate_nonbool_valid_with_ground_constraint(self):
        render = default_scene().render(seed=4)
        cfg = ObjectConfig()
        agg = ObjectAggregator(self.calib, cfg)
        dets = [
            Detection("object", tuple(o["bbox_xyxy"]), 0.9) for o in render.objects
        ]
        fused_bool = _fused(render.disp.copy(), render.valid.copy())
        fused_u8 = _fused(render.disp.copy(), render.valid.astype(np.uint8))
        res_bool = agg.aggregate(dets, fused_bool)
        res_u8 = agg.aggregate(dets, fused_u8)
        _assert_same_plane(self, res_u8.ground_plane, res_bool.ground_plane)
        self.assertEqual(
            [o.to_dict() for o in res_u8.objects],
            [o.to_dict() for o in res_bool.objects],
        )
        self.assertEqual(res_u8.diagnostics, res_bool.diagnostics)
        self.assertTrue(any(o.ground_applied for o in res_u8.objects))


if __name__ == "__main__":
    unittest.main()
