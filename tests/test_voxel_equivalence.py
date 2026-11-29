"""按 cc88db9 验证有序 XYZ/BGR 的每个字节；--benchmark 可在同一进程做只读回放 A/B。"""
from __future__ import annotations

import sys
import unittest
from itertools import product

import numpy as np

from pc.depth.pointcloud import voxel_downsample


def reference_voxel(points, colors, voxel_size_m):
    """cc88db9 的 int64/lexsort 路径，不使用被测实现。"""
    pts = np.asarray(points, dtype=np.float32)
    cols = np.asarray(colors, dtype=np.uint8)
    if voxel_size_m <= 0 or len(pts) == 0:
        return pts, cols
    if pts.ndim != 2 or pts.shape[1] != 3 or cols.shape != pts.shape:
        raise ValueError(f"points/colors 形状不匹配: {pts.shape} vs {cols.shape}")
    keys = np.floor(pts / float(voxel_size_m)).astype(np.int64)
    order = np.lexsort((keys[:, 2], keys[:, 1], keys[:, 0]))
    sorted_keys = keys[order]
    new_group = np.empty(len(sorted_keys), dtype=bool)
    new_group[0] = True
    new_group[1:] = np.any(sorted_keys[1:] != sorted_keys[:-1], axis=1)
    starts = np.flatnonzero(new_group)
    counts = np.diff(np.append(starts, len(sorted_keys))).astype(np.float64)
    psum = np.add.reduceat(pts[order], starts, axis=0).astype(np.float64)
    csum = np.add.reduceat(cols[order].astype(np.float64), starts, axis=0)
    return ((psum / counts[:, None]).astype(np.float32),
            np.clip(np.rint(csum / counts[:, None]), 0, 255).astype(np.uint8))


def check_pair(expected, actual, context=""):
    for name, e, a in zip(("XYZ", "BGR"), expected, actual, strict=True):
        if e.shape != a.shape or e.dtype != a.dtype:
            raise AssertionError(f"{context} {name}: {e.shape}/{e.dtype} != {a.shape}/{a.dtype}")
        if e.tobytes() != a.tobytes():  # 包含正负零、NaN payload；不会隐藏重排
            eb, ab = (np.ascontiguousarray(x).view(np.uint8).ravel() for x in (e, a))
            i = np.flatnonzero(eb != ab)[0]
            raise AssertionError(f"{context} {name}: byte {i}: {eb[i]} != {ab[i]}")


def compared(points, colors, size):
    result = voxel_downsample(points, colors, size)
    check_pair(reference_voxel(points, colors, size), result)
    return result


class TestVoxelEquivalence(unittest.TestCase):
    def test_stable_ties_preserve_float32_sum_and_lexicographic_order(self):
        # 同体素内的 2**24,1,1：调换次序会改变 float32 reduceat 的最低位。
        size = 2**25
        yz = np.array(list(product(range(-3, 3), range(-2, 2))), np.int32)
        rng = np.random.default_rng(72)
        groups = np.concatenate([rng.permutation(len(yz)) for _ in range(3)])
        pts = np.ones((len(groups), 3), np.float32)
        pts[:len(yz), 0] = 2**24
        bgr = rng.integers(0, 256, pts.shape, dtype=np.uint8)
        for offset in (0, 1024):  # 紧密键、宽范围回退各自验证
            with self.subTest(offset=offset):
                pts[:, 1:] = (yz[groups] + offset + 0.25) * size
                fwd, _ = compared(pts, bgr, size)
                rev, _ = compared(pts[::-1], bgr[::-1], size)
                self.assertNotEqual(fwd[:, 0].tobytes(), rev[:, 0].tobytes())
                np.testing.assert_array_equal(np.floor(fwd[:, 1:] / size), yz + offset)

    def test_extreme_compact_digits_and_neighbouring_fallback(self):
        # 尤其是低位 511 -> -512 的进位；范围外一个格子也不能碰撞或错序。
        rng = np.random.default_rng(158)
        for low, high in ((-512, 511), (-513, 511), (-512, 512)):
            with self.subTest(low=low, high=high):
                edge = (low, low + 1, -1, 0, 1, high - 1, high)
                k = np.array(list(product(edge, repeat=3)), np.float32)
                p = np.concatenate([k, k + np.float32(0.375)])[rng.permutation(len(k) * 2)]
                c = rng.integers(0, 256, p.shape, dtype=np.uint8)
                actual, _ = compared(p, c, 1.0)
                np.testing.assert_array_equal(np.floor(actual), k)

    def test_large_spans_nonfinite_and_invalid_casts(self):
        # 单轴跨度可超过 int64；NaN、Inf 和越界 float -> int 必须沿用本机 NumPy 的语义。
        near_max = np.nextafter(np.float32(2**63), np.float32(0))
        edge = [-np.float32(2**63), -1., -0., 1., near_max]
        extremes = np.array(list(product(edge, repeat=3)), np.float32)
        nans = np.array([0x7fc000ab, 0xffc000cd], np.uint32).view(np.float32)
        special = np.array([[nans[0], np.inf, -np.inf], [nans[1], 0, 1], [2**63, -0., -1]],
                           np.float32)
        rng = np.random.default_rng(17)
        for p in (extremes, np.vstack([extremes, special, special[::-1]])):
            p = p[rng.permutation(len(p))]
            c = rng.integers(0, 256, p.shape, dtype=np.uint8)
            for size in (1., np.finfo(np.float32).tiny, np.inf, np.nan):
                with self.subTest(n=len(p), size=size), np.errstate(all="ignore"):
                    compared(p, c, size)
        errors = []
        for f in (reference_voxel, voxel_downsample):
            with self.assertRaises(FloatingPointError) as exc, np.errstate(invalid="raise"):
                f(special, np.zeros(special.shape, np.uint8), 1.)
            errors.append(str(exc.exception))
        self.assertEqual(errors[0], errors[1])

    def test_color_half_ties_and_signed_zero(self):
        pts = np.array([[-0., .1, 0], [1.75, 0, 0], [-0., .7, 0], [1.25, 0, 0]], np.float32)
        colors = np.array([[0, 1, 254], [99, 100, 201], [1, 2, 255], [100, 101, 202]], np.uint8)
        xyz, bgr = compared(pts, colors, 1.)
        self.assertTrue(np.signbit(xyz[0, 0]))
        np.testing.assert_array_equal(bgr, [[0, 2, 254], [100, 100, 202]])
        compared(pts[:1], colors[:1], 1.)

    def test_noncontiguous_inputs_cell_boundaries_and_no_mutation(self):
        rng = np.random.default_rng(819)
        for dtype in (np.float32, np.float64):
            p = rng.normal(size=(4010, 6)).astype(dtype)[::-2, ::-2]
            p[0:6, 0] = [np.nextafter(np.float32(x), np.float32(d))
                         for x in (-0.5, 0, 0.5) for d in (-np.inf, np.inf)]
            c = rng.integers(0, 256, (len(p), 6), dtype=np.uint8)[::-1, ::2]
            p0, c0 = p.copy(), c.copy()
            for size in (0.5, 0.03, 2.0**-20):
                with self.subTest(dtype=dtype, size=size):
                    compared(p, c, size)
            check_pair((p0, c0), (p, c))

    def test_noop_and_shape_error_contract(self):
        # 原实现先转换 dtype，再于关闭/空输入时直接返回，提前于形状验证。
        for p, c, size in ((np.empty((0, 2)), np.empty(0), 1.),
                           (np.arange(6).reshape(3, 2), [3], 0.),
                           (np.zeros((3, 3), np.float32), np.zeros((3, 3), np.uint8), -1.)):
            out = compared(p, c, size)
            if p.dtype == np.float32:
                self.assertIs(out[0], p)
                self.assertIs(out[1], c)
        for p, c in ((np.zeros((3, 2)), np.zeros((3, 2))), (np.zeros((1, 3)), np.zeros((3, 1)))):
            with self.assertRaises(ValueError) as baseline:
                reference_voxel(p, c, 1.)
            with self.assertRaises(ValueError) as actual:
                voxel_downsample(p, c, 1.)
            self.assertEqual(str(actual.exception), str(baseline.exception))


def benchmark(argv):
    """只在显式调用时加载已录制的帧对；预先投影，A/B 只测 voxel_downsample。"""
    import argparse
    import platform
    from itertools import islice
    from time import perf_counter_ns

    from pc.calib.calibrate import CalibrationResult
    from pc.depth.pointcloud import cloud_from_result
    from pc.pipeline import build_pipeline
    from shared.config import load_config
    from shared.recording import PairReplay

    ap = argparse.ArgumentParser(description=benchmark.__doc__)
    ap.add_argument("--replay-root", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--calib", required=True)
    ap.add_argument("--max-pairs", type=int, default=32)
    ap.add_argument("--repeats", type=int, default=5)
    args = ap.parse_args(argv)
    if min(args.max_pairs, args.repeats) < 1:
        ap.error("max-pairs 和 repeats 必须为正数")
    cfg, calib = load_config(args.config), CalibrationResult.load(args.calib)
    pc = cfg.pointcloud
    if not (np.isfinite(pc.voxel_size_m) and pc.voxel_size_m > 0):
        ap.error("回放微基准需要配置正数、有限的 voxel_size_m")
    pipe = build_pipeline(cfg, calib)
    clouds, groups = [], []
    for rec, left, right in islice(PairReplay(args.replay_root), args.max_pairs):
        xyz, bgr = cloud_from_result(pipe.process(left, right), calib, stride=pc.stride,
                                     max_depth_m=pc.max_depth_m, voxel_size_m=0.)
        call = (xyz, bgr, pc.voxel_size_m)
        baseline = reference_voxel(*call)
        check_pair(baseline, voxel_downsample(*call), f"pair_id={rec.pair_id}")
        clouds.append(call)
        groups.append(len(baseline[0]))
    if not clouds:
        ap.error("没有回放帧对")
    print(f"{platform.system()}/{platform.machine()}, Python {platform.python_version()}, "
          f"NumPy {np.__version__}; ordered XYZ/BGR bytes match on {len(clouds)} frames; "
          f"points {min(len(c[0]) for c in clouds)}..{max(len(c[0]) for c in clouds)}, "
          f"voxels {min(groups)}..{max(groups)}, voxel={pc.voxel_size_m:g}m")
    funcs = [("cc88db9", reference_voxel), ("candidate", voxel_downsample)]
    times = {name: [] for name, _ in funcs}
    for rep in range(args.repeats):
        for i, call in enumerate(clouds):
            # 同帧 AB/BA 交错；读盘、投影、校验、统计均在计时区外。
            for name, fn in (funcs if (rep + i) % 2 == 0 else reversed(funcs)):
                t = perf_counter_ns()
                out = fn(*call)
                dt = perf_counter_ns() - t
                times[name].append(dt * 1e-6)
                del out
    for name, ms in times.items():
        p50, p95 = np.percentile(ms, [50, 95])
        print(f"{name}: n={len(ms)} p50={p50:.3f} p95={p95:.3f} mean={np.mean(ms):.3f} ms")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--benchmark"]:
        benchmark(sys.argv[2:])
    else:
        unittest.main()
