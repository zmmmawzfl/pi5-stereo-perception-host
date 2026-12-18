"""和原投影、逐次 RANSAC 路径逐位对照；不依赖 git 或固定平台的 LAPACK 系数。"""
import unittest
from unittest.mock import patch

import numpy as np

from pc.depth.pointcloud import colored_pointcloud, depth_from_fused, points_in_bbox, voxel_downsample
from pc.fuse.router import FusedDisparity
from pc.objects.aggregator import GroundPlane, ObjectAggregator, fit_ground_plane
from shared.config import ObjectConfig
from tests.helpers import make_fake_calib


def reference_plane(points, iters, thresh_m, seed, max_points):
    pts = np.asarray(points, np.float64)
    pts = pts[np.isfinite(pts).all(axis=1)]
    if len(pts) < 50:
        return None
    rng = np.random.default_rng(seed)
    if len(pts) > max_points:
        pts = pts[rng.choice(len(pts), max_points, replace=False)]
    best, count = None, 0
    for _ in range(iters):
        s = pts[rng.choice(len(pts), 3, replace=False)]
        a = np.column_stack([s[:, 0], s[:, 2], np.ones(3)])
        if abs(np.linalg.det(a)) < 1e-9:
            continue
        try:
            coef = np.linalg.solve(a, s[:, 1])
        except np.linalg.LinAlgError:
            continue
        pred = coef[0] * pts[:, 0] + coef[1] * pts[:, 2] + coef[2]
        inliers = np.abs(pts[:, 1] - pred) <= thresh_m
        n = int(inliers.sum())
        if n > count:
            best, count = inliers, n
    if count < 50:
        return None
    inl = pts[best]
    a = np.column_stack([inl[:, 0], inl[:, 2], np.ones(len(inl))])
    pqr, *_ = np.linalg.lstsq(a, inl[:, 1], rcond=None)
    rms = float(np.sqrt(np.mean((inl[:, 1] - a @ pqr) ** 2)))
    return GroundPlane(*map(float, pqr), count / len(pts), rms, count)


def reference_cloud(image, disp, valid, calib, stride, max_depth, voxel=0.0):
    h, w = disp.shape
    ys, xs = np.mgrid[0:h:stride, 0:w:stride]
    d = disp[::stride, ::stride]
    valid = valid[::stride, ::stride] & (d > 0)
    z = calib.focal_px * calib.baseline_m / d[valid]
    x = (xs[valid] - calib.cx) * z / calib.focal_px
    y = (ys[valid] - calib.cy) * z / calib.focal_px
    keep = z <= max_depth
    pts = np.column_stack([x[keep], y[keep], z[keep]]).astype(np.float32)
    bgr = image[::stride, ::stride][valid][keep].reshape(-1, 3)
    return voxel_downsample(pts, bgr, voxel) if voxel else (pts, bgr)


class TestGeometryEquivalence(unittest.TestCase):
    def assert_bits_equal(self, actual, expected):
        self.assertEqual(actual.shape, expected.shape)
        self.assertEqual(actual.dtype, expected.dtype)
        self.assertEqual(actual.tobytes(), expected.tobytes())

    def test_ransac_raw_coefficients_rms_and_winner(self):
        rng = np.random.default_rng(78)
        x, z = rng.uniform(-1, 1, (2, 900))
        y = x * 0.09 - z * 0.16 + 0.32 + rng.normal(0, 0.003, len(x))
        y[::5] += 0.25
        x[1::37] = np.nan
        z[2::89] = np.inf
        noisy = np.column_stack([x, y, z])[::-1]
        # 两个并列的 60 点平面，换种子时各自都有机会先获胜。
        x, z = rng.uniform(-1, 1, (2, 60))
        tied = np.column_stack([np.tile(x, 2), np.repeat([0.25, 0.5], 60), np.tile(z, 2)])
        cases = [(noisy, 85, 0.006, 7, 173), (noisy, 0, 0.006, 7, 173),
                 (np.zeros((60, 3)), 8, 0.01, 4, 80), (noisy[:49], 85, 0.01, 1, 71)]
        cases += [(tied, 80, 1e-12, seed, 120) for seed in (0, 1, 5)]
        for pts, iters, threshold, seed, cap in cases:
            with self.subTest(n=len(pts), seed=seed, iters=iters):
                args = (pts, iters, threshold, seed, cap)
                actual, expected = fit_ground_plane(*args), reference_plane(*args)
                self.assertEqual(actual, expected)  # 比对未四舍五入的所有公开字段
                if expected is not None:
                    self.assertIs(type(actual.n_points), int)  # to_dict() 的 JSON 契约
                    self.assert_bits_equal(np.array([actual.p, actual.q, actual.r, actual.rms_m]),
                                           np.array([expected.p, expected.q, expected.r, expected.rms_m]))

    def test_ransac_includes_points_exactly_at_threshold(self):
        rng = np.random.default_rng(56)
        x, z = rng.normal(size=(2, 80))
        y = np.full(80, 0.125)
        # 唯一假设正好为 Y=0，其余 77 点的残差恰为阈值。
        y[np.random.default_rng(9).choice(80, 3, replace=False)] = 0.0
        args = (np.column_stack([x, y, z]), 1, 0.125, 9, 80)
        expected = reference_plane(*args)
        self.assertEqual(expected.n_points, 80)
        self.assertEqual(fit_ground_plane(*args), expected)

    def setUp(self):
        rng = np.random.default_rng(451)
        # 负步长视图、奇数尺寸、精确截止深度及特殊视差；各通道的颜色可标识采样顺序。
        d = rng.uniform(0.01, 13, (19, 54)).astype(np.float32)[:, ::-2]
        self.calib = make_fake_calib(d.shape[1], d.shape[0], fx=35.25, baseline=0.125)
        edge = np.float32(self.calib.focal_px * self.calib.baseline_m)
        d[0, :8] = [edge, np.nextafter(edge, np.float32(0)), np.nextafter(edge, np.float32(10)),
                    0.0, -0.0, -1.0, np.inf, np.nan]
        valid = (rng.random((19, 54)) > 0.27)[::-1, ::2]
        valid[0, :8] = True
        self.fused = FusedDisparity(d, valid, np.ones(d.shape, np.uint8))
        self.bgr = rng.integers(0, 256, (19, 54, 3), dtype=np.uint8)[:, ::-2]

    def test_ground_band_point_order_and_cutoffs(self):
        fused, c = self.fused, self.calib
        h, w = fused.disp.shape
        ys, xs = np.mgrid[0:h, 0:w]
        # ground_band 由 ObjectConfig.__post_init__ 限制在 [0,1]（F5）；越界值必须报错。
        for band, minimum in ((0.45, 1), (0.45, h * w), (0, 1), (1, 1)):
            with self.subTest(band=band, minimum=minimum):
                cfg = ObjectConfig(ground_band=band, min_ground_points=minimum)
                sel = fused.valid & (ys >= int((1.0 - band) * h))
                with patch('pc.objects.aggregator.fit_ground_plane', return_value=None) as fit:
                    self.assertIsNone(ObjectAggregator(c, cfg).fit_ground(fused))
                if int(sel.sum()) < minimum:
                    fit.assert_not_called()
                    continue
                z = c.focal_px * c.baseline_m / np.maximum(fused.disp[sel], 1e-6)
                x = (xs[sel] - c.cx) * z / c.focal_px
                y = (ys[sel] - c.cy) * z / c.focal_px
                self.assert_bits_equal(fit.call_args.args[0], np.column_stack([x, y, z]))
                self.assertEqual(fit.call_args.kwargs,
                                 dict(iters=cfg.ransac_iters, thresh_m=cfg.ransac_thresh_m))
        for bad_band in (-0.25, 1.25):
            with self.subTest(bad_band=bad_band):
                with self.assertRaises(ValueError):
                    ObjectConfig(ground_band=bad_band, min_ground_points=0)

    def test_depth_and_cloud_bytes(self):
        c = self.calib
        for dtype in (np.float32, np.float64):
            d = self.fused.disp.astype(dtype, copy=False)
            fused = FusedDisparity(d, self.fused.valid, self.fused.source)
            v = fused.valid & (d > 0)
            depth = np.full(d.shape, np.nan, np.float32)
            depth[v] = c.focal_px * c.baseline_m / d[v]
            self.assert_bits_equal(depth_from_fused(fused, c), depth)
            for stride, limit, voxel in ((1, 1.0, 0), (3, 8.25, 0.15), (2, -1, 0), (53, 2.0, 0)):
                with self.subTest(dtype=dtype, stride=stride, limit=limit, voxel=voxel):
                    expected = reference_cloud(self.bgr, d, fused.valid, c, stride, limit, voxel)
                    actual = colored_pointcloud(self.bgr, fused, c, stride, limit, voxel)
                    for a, e in zip(actual, expected):
                        self.assert_bits_equal(a, e)

    def test_empty_images_keep_shapes_and_dtypes(self):
        for shape in ((0, 7), (9, 0), (0, 0)):
            with self.subTest(shape=shape):
                fused = FusedDisparity(np.empty(shape, np.float32), np.empty(shape, bool),
                                       np.empty(shape, np.uint8))
                image = np.empty((*shape, 3), np.uint8)
                expected = reference_cloud(image, fused.disp, fused.valid, self.calib, 2, 6.0)
                actual = colored_pointcloud(image, fused, self.calib)
                for a, e in zip(actual, expected):
                    self.assert_bits_equal(a, e)
                self.assert_bits_equal(depth_from_fused(fused, self.calib), np.empty(shape, np.float32))

    def test_roi_offset_uses_global_float64_projection_and_is_frame_independent(self):
        # ROI 子图的投影偏移在 float64 阶段把局部像素坐标加回整幅坐标
        # （与整幅 colored_pointcloud 同一公式），不再用 float32 后补偏移。
        fused, c = self.fused, self.calib
        x1, y1, x2, y2 = 5, 3, 17, 15
        box = (x1, y1, x2, y2)
        roi = np.s_[y1:y2, x1:x2]
        # 直接按整幅坐标计算期望：采样网格为 ROI 局部 [::2] 对应全局 (x1+2k, y1+2j)。
        disp = fused.disp[roi][::2, ::2]
        valid = fused.valid[roi][::2, ::2] & (disp > 0)
        z = c.focal_px * c.baseline_m / disp[valid]
        near = z <= 8.0
        keep = np.zeros_like(valid)
        keep[valid] = near
        ys_l, xs_l = np.broadcast_arrays(*np.ogrid[0:y2 - y1:2, 0:x2 - x1:2])
        X = (xs_l[keep] + x1 - c.cx) * z[near] / c.focal_px
        Y = (ys_l[keep] + y1 - c.cy) * z[near] / c.focal_px
        pts = np.stack((X, Y, z[near]), axis=1, dtype=np.float32)
        colors = self.bgr[roi][::2, ::2][keep].reshape(-1, 3)
        got_pts, got_colors = points_in_bbox(self.bgr, fused, c, box, 2, 8.0)
        depth = depth_from_fused(fused, c)
        old_depth = depth.copy()
        # 模拟原地填入下一帧；先前返回的点、颜色、深度仍应独立。
        self.bgr.fill(0)
        fused.disp.fill(7.0)
        points_in_bbox(self.bgr, fused, c, box, 2, 8.0)
        depth_from_fused(fused, c)
        self.assert_bits_equal(got_pts, pts)
        self.assert_bits_equal(got_colors, colors)
        self.assert_bits_equal(depth, old_depth)

    def test_points_in_bbox_matches_full_cloud_bits(self):
        # stride=1 时 ROI 内同一点的 X/Y/Z 与整幅点云逐位一致。
        fused, c = self.fused, self.calib
        x1, y1, x2, y2 = 5, 3, 40, 30
        full_pts, full_cols = colored_pointcloud(self.bgr, fused, c, stride=1, max_depth_m=8.0)
        valid = fused.valid & (fused.disp > 0)
        z = c.focal_px * c.baseline_m / fused.disp[valid]
        near = z <= 8.0
        keep = np.zeros_like(valid)
        keep[valid] = near
        flat = np.flatnonzero(keep)
        ys, xs = flat // self.bgr.shape[1], flat % self.bgr.shape[1]
        in_box = (xs >= x1) & (xs < x2) & (ys >= y1) & (ys < y2)
        exp_pts = full_pts[in_box]
        exp_cols = full_cols[in_box]
        got_pts, got_cols = points_in_bbox(self.bgr, fused, c, (x1, y1, x2, y2), 1, 8.0)
        self.assert_bits_equal(got_pts, exp_pts)
        self.assert_bits_equal(got_cols, exp_cols)
        # 与全量点云按全局坐标筛选的结果严格一致（包括颜色）。
        self.assertEqual(len(got_pts), int(in_box.sum()))


if __name__ == '__main__':
    unittest.main()
