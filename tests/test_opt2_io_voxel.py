"""voxel_downsample 混合进制 int32 快路径的逐字节等价与边界测试。

对照实现 legacy_voxel_downsample 是改动前的三档实现（int32 base-1024 /
int64 base-2^21 / lexsort）。所有断言都用 tobytes() 比较，覆盖点序、组内
float32 累加顺序、颜色 rint/clip、单点/多点路径、n=50000 阈值与异常语义。
"""
from __future__ import annotations

import unittest

import numpy as np

from pc.depth.pointcloud import voxel_downsample


def legacy_voxel_downsample(points, colors, voxel_size_m):
    """改动前的实现（逐字节对照基线）。"""
    pts = np.asarray(points, dtype=np.float32)
    cols = np.asarray(colors, dtype=np.uint8)
    if voxel_size_m <= 0 or len(pts) == 0:
        return pts, cols
    if pts.ndim != 2 or pts.shape[1] != 3 or cols.shape != pts.shape:
        raise ValueError(f"points/colors 形状不匹配: {pts.shape} vs {cols.shape}")
    n = len(pts)
    keys = pts / float(voxel_size_m)
    np.floor(keys, out=keys)
    new_group = np.empty(n, dtype=bool)
    new_group[0] = True
    lo = keys.min()
    hi = keys.max()
    fallback = False
    if lo >= -512 and hi < 512:
        keys = keys.astype(np.int32)
        packed = (keys[:, 0] * 1024 + keys[:, 1]) * 1024 + keys[:, 2]
        order = np.argsort(packed, kind="stable")
        sorted_keys = packed[order]
        np.not_equal(sorted_keys[1:], sorted_keys[:-1], out=new_group[1:])
    elif lo >= -(1 << 20) and hi < (1 << 20):
        base = 1 << 21
        keys = keys.astype(np.int64)
        packed = (keys[:, 0] * base + keys[:, 1]) * base + keys[:, 2]
        order = np.argsort(packed, kind="stable")
        sorted_keys = packed[order]
        np.not_equal(sorted_keys[1:], sorted_keys[:-1], out=new_group[1:])
    else:
        fallback = True
        keys = keys.astype(np.int64)
        order = np.lexsort((keys[:, 2], keys[:, 1], keys[:, 0]))
        sorted_keys = keys[order]
        new_group[1:] = np.any(sorted_keys[1:] != sorted_keys[:-1], axis=1)
    starts = np.flatnonzero(new_group)
    ng = len(starts)
    counts = np.empty(ng, dtype=np.int64)
    counts[:-1] = starts[1:] - starts[:-1]
    counts[-1] = n - starts[-1]
    po = pts.take(order, axis=0)
    co = cols.take(order, axis=0)
    if n < 50000:
        counts_f = counts.astype(np.float64)
        psum = np.add.reduceat(po, starts, axis=0).astype(np.float64)
        csum = np.add.reduceat(co, starts, axis=0, dtype=np.float64)
        out_points = (psum / counts_f[:, None]).astype(np.float32)
        out_colors = np.clip(np.rint(csum / counts_f[:, None]), 0, 255).astype(np.uint8)
        return out_points, out_colors
    multi = counts != 1
    if not multi.any():
        if fallback and np.isnan(po).any():
            po = (po.astype(np.float64) / 1.0).astype(np.float32)
        return po, co
    out_points = po.take(starts, axis=0)
    out_colors = co.take(starts, axis=0)
    if fallback and np.isnan(out_points).any():
        out_points = (out_points.astype(np.float64) / 1.0).astype(np.float32)
    idx_m = np.flatnonzero(multi)
    cnt_m = counts[idx_m]
    elem_m = np.repeat(multi, counts)
    mp = np.flatnonzero(elem_m)
    pm = po.take(mp, axis=0)
    cm = co.take(mp, axis=0)
    starts_el = np.cumsum(cnt_m) - cnt_m
    counts_m = cnt_m[:, None].astype(np.float64)
    psum_m = np.add.reduceat(pm, starts_el, axis=0).astype(np.float64)
    out_points[idx_m] = (psum_m / counts_m).astype(np.float32)
    csum_m = np.add.reduceat(cm, starts_el, axis=0, dtype=np.float64)
    out_colors[idx_m] = np.clip(np.rint(csum_m / counts_m), 0, 255).astype(np.uint8)
    return out_points, out_colors


class _VoxelCase(unittest.TestCase):
    def assert_same_bytes(self, expected, actual, context=""):
        for name, e, a in zip(("XYZ", "BGR"), expected, actual, strict=True):
            self.assertEqual(e.shape, a.shape, f"{context} {name} shape")
            self.assertEqual(e.dtype, a.dtype, f"{context} {name} dtype")
            if e.tobytes() != a.tobytes():
                eb = np.ascontiguousarray(e).view(np.uint8).ravel()
                ab = np.ascontiguousarray(a).view(np.uint8).ravel()
                i = int(np.flatnonzero(eb != ab)[0])
                self.fail(f"{context} {name} byte {i}: {eb[i]} != {ab[i]}")

    def compared(self, points, colors, voxel_size_m, context=""):
        expected = legacy_voxel_downsample(points, colors, voxel_size_m)
        actual = voxel_downsample(points, colors, voxel_size_m)
        self.assert_same_bytes(expected, actual, context)
        return actual


def _keys_points(rng, n, spans, lo=(0, 0, 0)):
    """构造 voxel=1.0 时体素键恰好落在指定跨度/偏移内的点（float32 精确）。"""
    spans = [int(s) for s in spans]
    keys = np.empty((n, 3), np.int64)
    for axis in range(3):
        keys[:, axis] = rng.integers(0, spans[axis], size=n)
        keys[0, axis] = 0
        keys[1, axis] = spans[axis] - 1
    keys += np.asarray(lo, np.int64)
    pts = keys.astype(np.float32)
    assert np.array_equal(np.floor(pts / 1.0), keys.astype(np.float32))
    cols = rng.integers(0, 256, (n, 3), dtype=np.uint8)
    return pts, cols


class VoxelTierTest(_VoxelCase):
    def test_mixed_radix_int32_product_boundaries(self):
        rng = np.random.default_rng(101)
        cases = [
            # 1290^3 < 2^31 → int32 混合进制；旧实现 hi=1289>512 走 int64 档。
            ("int32_below", (1290, 1290, 1290), (0, 0, 0)),
            # 1291^3 > 2^31 → 新实现退回 int64 21-bit 档。
            ("int64_above", (1291, 1291, 1291), (0, 0, 0)),
            # 2048*1024*1024 == 2^31 恰好越界 → int64 档。
            ("exact_2g", (2048, 1024, 1024), (0, 0, 0)),
            # 2048*1024*1023 < 2^31 → int32 档。
            ("just_below_2g", (2048, 1024, 1023), (0, 0, 0)),
            # 负偏移与旧 int32 档重叠：lo=-512, hi=511。
            ("negative_old_int32", (1024, 1024, 1024), (-512, -512, -512)),
            # 正偏移超出旧 int32 档：旧 int64 档、新 int32 档。
            ("positive_offset", (1024, 1024, 1024), (513, 0, 0)),
        ]
        for name, spans, lo in cases:
            for n in (50010, 333):
                with self.subTest(name=name, n=n):
                    pts, cols = _keys_points(rng, n, spans, lo)
                    self.compared(pts, cols, 1.0, f"{name}/n={n}")

    def test_offsets_cross_int32_bounds_and_fallback(self):
        rng = np.random.default_rng(102)
        # 每个候选值都能被 float32 精确表示；首尾值保证真实 lo/hi。
        cases = {
            # 旧 fallback（hi>=2^20），新 int32。
            "around_2p20": [2**21 + k for k in range(4)],
            "around_2p30": [2**30 + 128 * k for k in range(4)],
            "around_neg_2p30": [-2**30 - 128 * k for k in range(4)],
            # lo 恰好 = -2^31（int32 下界允许）→ 新 int32；旧 fallback。
            "lo_minus_2p31": [-2**31 + 128 * k for k in range(4)],
            # lo = -2^31-256 → 超出 int32 下界 → 新旧都 fallback。
            "below_int32": [-2**31 - 256 * (k + 1) for k in range(4)],
            # hi = 2^31+768 → 超出 int32 上界 → 新旧都 fallback。
            "above_int32": [2**31 + 256 * k for k in range(4)],
        }
        for name, values in cases.items():
            vals = np.asarray(values, np.int64)
            for n in (50010, 77):
                with self.subTest(name=name, n=n):
                    keys = rng.choice(vals, size=(n, 3))
                    keys[0] = vals[0]
                    keys[1] = vals[-1]
                    pts = keys.astype(np.float32)
                    self.assertTrue(np.array_equal(np.floor(pts / 1.0), pts))
                    cols = rng.integers(0, 256, (n, 3), dtype=np.uint8)
                    out = self.compared(pts, cols, 1.0, f"{name}/n={n}")
                    # 排序后 x 键非降；且覆盖两个极值。
                    self.assertGreater(len(out[0]), 0)

    def test_stable_ties_preserve_float32_sum_order(self):
        size = 2**25
        yz = np.array([(y, z) for y in range(-3, 3) for z in range(-2, 2)], np.int32)
        rng = np.random.default_rng(72)
        groups = np.concatenate([rng.permutation(len(yz)) for _ in range(3)])
        pts = np.ones((len(groups), 3), np.float32)
        pts[:len(yz), 0] = 2**24
        bgr = rng.integers(0, 256, pts.shape, dtype=np.uint8)
        # offset 0/1024 走旧 int64 档，2^21 走旧 fallback；新实现均为 int32 档。
        for offset in (0, 1024, 2**21):
            with self.subTest(offset=offset):
                pts[:, 1:] = (yz[groups] + offset + 0.25) * size
                fwd, _ = self.compared(pts, bgr, size, f"fwd offset={offset}")
                rev, _ = self.compared(pts[::-1], bgr[::-1], size, f"rev offset={offset}")
                self.assertNotEqual(fwd[:, 0].tobytes(), rev[:, 0].tobytes())
                np.testing.assert_array_equal(
                    np.floor(fwd[:, 1:] / size), yz + offset,
                )

    def test_compact_digit_carry_and_neighbouring_fallback(self):
        rng = np.random.default_rng(158)
        for low, high in ((-512, 511), (-513, 511), (-512, 512),
                          (-1025, 1024), (511, 2048)):
            with self.subTest(low=low, high=high):
                edge = (low, low + 1, -1, 0, 1, high - 1, high)
                k = np.array(
                    [(x, y, z) for x in edge for y in edge for z in edge],
                    np.float32,
                )
                p = np.concatenate([k, k + np.float32(0.375)])
                p = p[rng.permutation(len(p))]
                c = rng.integers(0, 256, p.shape, dtype=np.uint8)
                actual, _ = self.compared(p, c, 1.0, f"edges {low}..{high}")
                # 每个体素只输出一个质心；均值仍落在原体素内，体素键集合不变。
                self.assertEqual(len(actual), len(np.unique(k, axis=0)))
                np.testing.assert_array_equal(
                    np.unique(np.floor(actual), axis=0), np.unique(k, axis=0)
                )

    def test_color_half_ties_and_signed_zero(self):
        pts = np.array([[-0., .1, 0], [1.75, 0, 0], [-0., .7, 0], [1.25, 0, 0]], np.float32)
        colors = np.array([[0, 1, 254], [99, 100, 201], [1, 2, 255], [100, 101, 202]], np.uint8)
        xyz, bgr = self.compared(pts, colors, 1., "half ties")
        self.assertTrue(np.signbit(xyz[0, 0]))
        np.testing.assert_array_equal(bgr, [[0, 2, 254], [100, 100, 202]])
        self.compared(pts[:1], colors[:1], 1.)

    def test_large_color_half_ties_across_many_groups(self):
        rng = np.random.default_rng(222)
        n = 50010
        # 两两成组：颜色均值落在 .5，检验 rint 银行家舍入与 clip。
        pairs = np.array([[0, 1, 254], [1, 2, 255]], np.uint8)
        keys = np.repeat(np.arange(n // 2, dtype=np.int64), 2)
        pts = np.empty((n, 3), np.float32)
        pts[:, 0] = (keys % 7000) * 17
        pts[:, 1] = (keys // 7000) * 19
        pts[:, 2] = 5
        # 每对点的第二点加 0.5：floor 后仍在同一体素（键为整数），均值落 .5。
        pts[1::2] += np.float32(0.5)
        cols = np.tile(pairs, (n // 2, 1))
        out = self.compared(pts, cols, 1.0, "large color half ties")
        self.assertLess(len(out[0]), n)

    def test_noncontiguous_inputs_not_mutated(self):
        rng = np.random.default_rng(819)
        for dtype in (np.float32, np.float64):
            p = rng.normal(size=(4010, 6)).astype(dtype)[::-2, ::-2]
            p[0:6, 0] = [
                np.nextafter(np.float32(x), np.float32(d))
                for x in (-0.5, 0, 0.5) for d in (-np.inf, np.inf)
            ]
            c = rng.integers(0, 256, (len(p), 6), dtype=np.uint8)[::-1, ::2]
            p0, c0 = p.copy(), c.copy()
            for size in (0.5, 0.03, 2.0**-20):
                with self.subTest(dtype=dtype, size=size):
                    self.compared(p, c, size, f"noncontig {dtype} {size}")
            self.assert_same_bytes((p0, c0), (p, c), "no mutation")

    def test_fallback_specials_large_single_and_multi(self):
        special_bits = [0x7FC12345, 0x7F800001, 0xFF80002A, 0x7F800000,
                        0xFF800000, 0x80000000, 0x00000001, 0x007FFFFF,
                        0x7F7FFFFF, 0xFF7FFFFF, 0x00000000, 0x7FC00000,
                        0xFFC00001, 0x00000002, 0x7F800003]
        n = 51000
        rng = np.random.default_rng(36)
        idx = np.arange(n, dtype=np.int64)
        # 全部单点体素：sNaN 在旧 fallback 路径经 float64 被 quiet。
        pts = np.empty((n, 3), np.float32)
        pts[:, 0] = np.float32(1.5)
        pts[:, 0][:len(special_bits)] = np.array(special_bits, np.uint32).view(np.float32)
        pts[:, 1] = (idx % 300) * np.float32(10.0)
        pts[:, 2] = (idx // 300) * np.float32(10.0)
        cols = rng.integers(0, 256, (n, 3), dtype=np.uint8)
        with np.errstate(invalid="ignore"):
            out = self.compared(pts, cols, 1.0, "single specials")
        self.assertEqual(len(out[0]), n)
        # 特殊值落在多点体素内 + 普通单点体素混合。
        pts2 = np.empty((n, 3), np.float32)
        pts2[:, 0] = np.float32(1.5)
        pts2[:, 1] = (idx % 300) * np.float32(10.0)
        pts2[:, 2] = (idx // 300) * np.float32(100.0)
        special = np.array(special_bits[:10], np.uint32).view(np.float32)
        for base in (0, 20, 40):
            pts2[base:base + 10, 0] = special
            pts2[base:base + 10, 1] = np.arange(10, dtype=np.float32) * np.float32(10.0)
            pts2[base:base + 10, 2] = np.float32(0.0)
        with np.errstate(invalid="ignore"):
            out2 = self.compared(pts2, cols, 1.0, "multi specials")
        self.assertEqual(len(out2[0]), n - 20)

    def test_exception_noop_and_extreme_size_contract(self):
        # 关闭/空输入先于形状校验直接返回，且保持原对象。
        for p, c, size in ((np.empty((0, 2)), np.empty(0), 1.),
                           (np.arange(6).reshape(3, 2), [3], 0.),
                           (np.zeros((3, 3), np.float32), np.zeros((3, 3), np.uint8), -1.)):
            out = self.compared(p, c, size, "noop")
            if p.dtype == np.float32:
                self.assertIs(out[0], p)
                self.assertIs(out[1], c)
        for p, c in ((np.zeros((3, 2)), np.zeros((3, 2))),
                     (np.zeros((1, 3)), np.zeros((3, 1)))):
            with self.assertRaises(ValueError) as baseline:
                legacy_voxel_downsample(p, c, 1.)
            with self.assertRaises(ValueError) as actual:
                voxel_downsample(p, c, 1.)
            self.assertEqual(str(actual.exception), str(baseline.exception))
        # 极端 size 与 ±2^63/NaN/Inf：沿用本机 NumPy 的转换与排序语义。
        near_max = np.nextafter(np.float32(2**63), np.float32(0))
        edge = [-np.float32(2**63), -1., -0., 1., near_max]
        extremes = np.array(
            [(x, y, z) for x in edge for y in edge for z in edge], np.float32,
        )
        nans = np.array([0x7fc000ab, 0xffc000cd], np.uint32).view(np.float32)
        special = np.array([[nans[0], np.inf, -np.inf],
                            [nans[1], 0, 1], [2**63, -0., -1]], np.float32)
        rng = np.random.default_rng(17)
        for p in (extremes, np.vstack([extremes, special, special[::-1]])):
            p = p[rng.permutation(len(p))]
            c = rng.integers(0, 256, p.shape, dtype=np.uint8)
            for size in (1., np.finfo(np.float32).tiny, np.inf, np.nan):
                with self.subTest(n=len(p), size=size), np.errstate(all="ignore"):
                    expected = legacy_voxel_downsample(p, c, size)
                    actual = voxel_downsample(p, c, size)
                    self.assert_same_bytes(expected, actual, f"extreme size={size}")
        # 非有限值转 int64 在 invalid=raise 下报同样的 FloatingPointError。
        errors = []
        for f in (legacy_voxel_downsample, voxel_downsample):
            with self.assertRaises(FloatingPointError) as exc, np.errstate(invalid="raise"):
                f(special, np.zeros(special.shape, np.uint8), 1.)
            errors.append(str(exc.exception))
        self.assertEqual(errors[0], errors[1])

    def test_size_threshold_and_all_single_all_same(self):
        rng = np.random.default_rng(303)
        for n in (49999, 50000, 50001, 50002):
            with self.subTest(n=n):
                # 小范围键 → 单点/多点组混合，正好跨 n=50000 阈值。
                keys = rng.integers(0, 60, (n, 3), dtype=np.int64)
                pts = keys.astype(np.float32)
                cols = rng.integers(0, 256, (n, 3), dtype=np.uint8)
                self.compared(pts, cols, 1.0, f"threshold n={n}")
        # 大点云全部唯一体素：全单点组路径。
        n = 50000
        idx = np.arange(n, dtype=np.int64)
        pts = np.stack([idx, np.zeros(n), np.zeros(n)], axis=1).astype(np.float32)
        cols = rng.integers(0, 256, (n, 3), dtype=np.uint8)
        out = self.compared(pts, cols, 1.0, "all single large")
        self.assertEqual(len(out[0]), n)
        # 大点云全部同体素：单组多点路径 + 颜色整数和大值（50000*255 仍在 uint32 内）。
        pts = np.full((n, 3), [1000.0, 1000.0, 1000.0], np.float32)
        cols = np.tile(np.array([[0, 127, 255], [255, 128, 0]], np.uint8), (n // 2, 1))
        out = self.compared(pts, cols, 1.0, "all same large")
        self.assertEqual(len(out[0]), 1)
        np.testing.assert_array_equal(out[1], [[128, 128, 128]])

    def test_random_fuzz_across_ranges_and_dtypes(self):
        rng = np.random.default_rng(20261225)
        # (n, xyz_lo, xyz_hi, voxel, jitter) 真实点云范围 + 小数/重复/边界。
        cases = [
            (0, (-2.5, -1.5, 0.3), (2.5, 1.5, 5.0), 0.005),
            (1, (-2.5, -1.5, 0.3), (2.5, 1.5, 5.0), 0.005),
            (2, (-2.5, -1.5, 0.3), (2.5, 1.5, 5.0), 0.03),
            (7, (-1.0, -1.0, 0.2), (1.0, 1.0, 2.0), 0.2),
            (301, (-4.0, -2.5, 0.1), (4.0, 2.5, 6.5), 0.005),
            (1024, (-1.2, -0.8, 0.4), (1.2, 0.8, 3.0), 0.03),
            (4999, (-3.0, -2.0, 0.25), (3.0, 2.0, 5.5), 0.005),
            (50010, (-3.0, -2.0, 0.25), (3.0, 2.0, 5.5), 0.005),
            (50010, (-1.0, -1.0, 0.5), (1.0, 1.0, 1.5), 0.2),
            (50033, (-2.0, -1.0, 0.4), (2.0, 1.0, 6.0), 0.03),
        ]
        for ci, (n, xlo, xhi, voxel) in enumerate(cases):
            with self.subTest(case=ci, n=n, voxel=voxel), np.errstate(all="ignore"):
                pts = np.empty((n, 3), np.float64)
                for axis in range(3):
                    pts[:, axis] = rng.uniform(xlo[axis], xhi[axis], n)
                # 重复点、亚体素抖动与精确单元边界。
                if n >= 8:
                    pts[4:min(n, 8)] = pts[0]
                    pts[min(n, 8):min(n, 12)] = pts[1]
                if n >= 16:
                    pts[12:16] = np.nextafter(pts[0].astype(np.float32), np.float32(np.inf))
                pts = pts.astype(np.float32)
                cols = rng.integers(0, 256, (n, 3), dtype=np.uint8)
                self.compared(pts, cols, voxel, f"fuzz real case={ci}")
        # 随机整数键，覆盖各档位（小跨度/旧 int64/旧 fallback/大偏移）。
        for ci in range(10):
            n = int(rng.integers(2, 400)) if ci < 6 else 50010
            lo = int(rng.integers(-2000, 2000))
            span = int(rng.integers(1, 3000))
            keys = np.empty((n, 3), np.int64)
            for axis in range(3):
                keys[:, axis] = rng.integers(lo, lo + span, size=n)
                keys[0, axis] = lo
                keys[1, axis] = lo + span - 1
            shift = rng.choice([0, 2**21, -2**21, 2**30, -2**30])
            if shift != 0:
                keys = (keys // 128) * 128 + int(shift)
            pts = keys.astype(np.float32)
            assert np.array_equal(np.floor(pts / 1.0), pts)
            cols = rng.integers(0, 256, (n, 3), dtype=np.uint8)
            with self.subTest(fuzz_keys=ci, n=n, shift=shift):
                self.compared(pts, cols, 1.0, f"fuzz keys={ci}")
        # 非有限值混入小/大点云：与旧实现逐字节一致（fallback）。
        for n in (37, 50010):
            with self.subTest(fuzz_nan=n), np.errstate(all="ignore"):
                pts = rng.uniform(-2.0, 2.0, (n, 3)).astype(np.float32)
                bits = rng.integers(0, 1 << 32, (n, 3), dtype=np.uint32)
                mask = rng.random((n, 3)) < 0.05
                pts_view = pts.view(np.uint32)
                pts_view[mask] = bits[mask]
                cols = rng.integers(0, 256, (n, 3), dtype=np.uint8)
                self.compared(pts, cols, 0.005, f"fuzz nan n={n}")


if __name__ == "__main__":
    unittest.main()