"""优化版 FuseRouter 与旧参考实现逐位/逐项一致的聚焦回归测试。

参考实现是优化前 pc/fuse/router.py 的 lr_consistent / fuse 逐行副本；
所有比较都是精确比较（disp 比 uint32 位模式），不使用容差。
"""
import unittest
import warnings
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from pc.fuse.router import (
    SOURCE_INVALID,
    SOURCE_LEARNED,
    SOURCE_SGBM,
    FusedDisparity,
    FuseRouter,
)
from pc.stereo.base import DisparityResult


# --------------------------------------------------------------------------- #
# 旧实现参考副本（优化前逻辑；仅用于逐位对照）
# --------------------------------------------------------------------------- #
def _reference_lr(left_disp, left_valid, right_disp, right_valid, lr_max_diff):
    if right_disp is None or right_valid is None:
        return left_valid.copy(), left_valid.copy(), False
    h, w = left_disp.shape
    ys, xs = np.ogrid[:h, :w]
    xr = np.rint(xs - left_disp).astype(np.int32, order="C")
    evaluated = left_valid & (xr >= 0) & (xr < w)
    np.clip(xr, 0, w - 1, out=xr)
    d_r = right_disp[ys, xr]
    v_r = right_valid[ys, xr]
    ok = evaluated & v_r & (np.abs(left_disp - d_r) <= lr_max_diff)
    return ok, evaluated, True


def _reference_fuse(sgbm, learned, left_bgr, lr_max_diff, texture_threshold):
    texture = None
    if texture_threshold is not None:
        gray = left_bgr if left_bgr.ndim == 2 else cv2.cvtColor(left_bgr, cv2.COLOR_BGR2GRAY)
        texture = FuseRouter.texture_score(gray)
    lr_ok, lr_eval, lr_available = _reference_lr(
        sgbm.disp, sgbm.valid, sgbm.right_disp, sgbm.right_valid, lr_max_diff
    )
    sgbm_ok = sgbm.valid & lr_ok
    lr_accepted_px = int(np.count_nonzero(sgbm_ok))
    if texture is None:
        sgbm_accepted_px = lr_accepted_px
    else:
        sgbm_ok &= texture >= texture_threshold
        sgbm_accepted_px = int(np.count_nonzero(sgbm_ok))

    disp = np.zeros_like(sgbm.disp, dtype=np.float32)
    source = np.zeros(sgbm.disp.shape, dtype=np.uint8)
    if learned is None:
        valid = sgbm_ok
        learned_valid_px = learned_used_px = 0
    else:
        fill = ~sgbm_ok & learned.valid
        np.copyto(disp, learned.disp, where=fill)
        source[fill] = SOURCE_LEARNED
        valid = sgbm_ok | fill
        learned_valid_px = int(np.count_nonzero(learned.valid))
        learned_used_px = int(np.count_nonzero(fill))
    np.copyto(disp, sgbm.disp, where=sgbm_ok)
    source[sgbm_ok] = SOURCE_SGBM

    total = np.float64(sgbm.valid.size)
    stats = {
        "texture_gate": texture_threshold,
        "lr_available": lr_available,
        "lr_evaluated_px": int(np.count_nonzero(lr_eval)),
        "lr_rejected_px": int(np.count_nonzero(sgbm.valid)) - lr_accepted_px,
        "low_texture_rejected_px": lr_accepted_px - sgbm_accepted_px,
        "sgbm_accepted_px": sgbm_accepted_px,
        "learned_present": learned is not None,
        "learned_valid_px": learned_valid_px,
        "learned_used_px": learned_used_px,
        "learned_overlap_px": learned_valid_px - learned_used_px,
        "sgbm_share": float(sgbm_accepted_px / total),
        "learned_share": float(learned_used_px / total),
        "coverage": float((sgbm_accepted_px + learned_used_px) / total),
        "policy": "sgbm_priority_no_average",
    }
    if learned is not None:
        stats["learned_source"] = learned.source
        stats["learned_latency_ms"] = learned.latency_ms
    return FusedDisparity(disp=disp, valid=valid, source=source, stats=stats)


# --------------------------------------------------------------------------- #
# 夹具
# --------------------------------------------------------------------------- #
_ABOVE_HALF = np.nextafter(np.float32(0.5), np.float32(1.0))
_BELOW_HALF = np.nextafter(np.float32(0.5), np.float32(0.0))


def _edge_lr_inputs(h, w, seed=0, ld_dtype=np.float32, rd_dtype=np.float32):
    rng = np.random.default_rng(seed)
    scale = max(w, 4) / 4.0
    left = rng.normal(0.0, scale, (h, w)).astype(ld_dtype)
    flat = left.reshape(-1)
    specials = [
        0.5, -0.5, 1.5, -1.5, float(_ABOVE_HALF), float(_BELOW_HALF),
        2.5, -2.5, 0.0, -0.0, w - 0.5, -w + 0.5, w + 0.5, -w - 0.5, w + 1.5, -w - 1.5,
    ]
    for i in range(min(flat.size, len(specials))):
        flat[i] = specials[i]
    right = rng.normal(0.0, scale, (h, w)).astype(rd_dtype)
    rflat = right.reshape(-1)
    for i, v in enumerate([0.0, 0.5, 1.5, 2.5, -0.0][: rflat.size]):
        rflat[i] = v
    lv = rng.random((h, w)) < 0.8
    rv = rng.random((h, w)) < 0.65
    return left, lv, right, rv


def _nan_payload32():
    return np.array([0x7FC00001], dtype=np.uint32).view(np.float32)[0]


def _nan_payload64():
    return np.array([0x7FF8000000000001], dtype=np.uint64).view(np.float64)[0]


def _fuse_inputs(shape, seed=0, disp_dtype=np.float32, with_right=True):
    h, w = shape
    rng = np.random.default_rng(seed)
    gray = rng.integers(0, 256, (h, w), dtype=np.uint8)
    if h >= 2 and w >= 2:
        gray[: max(1, h // 3), : max(1, w // 2)] = 100  # 平灰区，供纹理门扣点
    bgr = np.repeat(gray[:, :, None], 3, axis=2)
    if h >= 2 and w >= 3:
        bgr[: max(1, h // 4), : max(1, w // 3)] = (0, 170, 0)  # 转为灰度应得 100

    disp = rng.normal(0.0, max(w, 4) / 4.0, shape).astype(disp_dtype)
    flat = disp.reshape(-1)
    for i, v in enumerate([0.5, -0.5, 1.5, float(_ABOVE_HALF), 0.0, -0.0][: flat.size]):
        flat[i] = v
    lv = rng.random(shape) < 0.78
    right = rng.normal(0.0, max(w, 4) / 4.0, shape).astype(disp_dtype)
    if right.size >= 4:
        right.reshape(-1)[:4] = [0.0, 0.5, 1.5, 2.5]
    rv = rng.random(shape) < 0.7
    if not with_right:
        right = None
        rv = None
    sgbm = DisparityResult(disp, lv, "sgbm", 0.0, right, rv)
    return gray, bgr, sgbm


def _learned_fixture(shape, seed=0, dtype=np.float32):
    rng = np.random.default_rng(seed)
    disp = rng.normal(0.0, max(shape[1], 4) / 4.0, shape).astype(dtype)
    valid = rng.random(shape) < 0.55
    flat = disp.reshape(-1)
    vflat = valid.reshape(-1)
    # 强制前 4 个像素有效并放入极端值，保证 fill 会拷贝到这些位模式。
    for i in range(min(4, flat.size)):
        vflat[i] = True
    if flat.size:
        flat[0] = -0.0
    if flat.size > 1:
        flat[1] = _nan_payload32() if dtype == np.float32 else _nan_payload64()
    if flat.size > 2:
        flat[2] = np.inf
    if flat.size > 3:
        flat[3] = -np.inf
    return DisparityResult(disp, valid, "fixture", 12.75)


class TestFuseOptimization(unittest.TestCase):
    # ------------------------------------------------------------------ #
    # lr_consistent
    # ------------------------------------------------------------------ #
    def test_lr_edge_shapes_and_dtypes_match_reference(self):
        shapes = [(1, 1), (1, 7), (2, 3), (7, 11), (31, 47), (123, 45)]
        dtypes = [
            (np.float32, np.float32),
            (np.float32, np.float64),
            (np.float64, np.float32),
            (np.float64, np.float64),
        ]
        for si, shape in enumerate(shapes):
            for ld_dtype, rd_dtype in dtypes:
                left, lv, right, rv = _edge_lr_inputs(*shape, seed=si, ld_dtype=ld_dtype, rd_dtype=rd_dtype)
                for order in ("C", "F"):
                    args = [np.array(a, order=order) for a in (left, lv, right, rv)]
                    for threshold in (0.0, 0.5, 1.0, 1.5, 2.0, 0.1, 3.0):
                        router = FuseRouter(lr_max_diff=threshold)
                        got = router.lr_consistent(*args)
                        exp = _reference_lr(*args, threshold)
                        label = f"{shape} {order} {ld_dtype.__name__}/{rd_dtype.__name__} thr={threshold}"
                        self.assertEqual(got[2], exp[2], label)
                        for gi, ei, name in zip(got[:2], exp[:2], ("ok", "evaluated")):
                            self.assertEqual(gi.dtype, ei.dtype, f"{label} {name} dtype")
                            self.assertEqual(gi.shape, ei.shape, f"{label} {name} shape")
                            self.assertEqual(gi.strides, ei.strides, f"{label} {name} strides")
                            np.testing.assert_array_equal(gi, ei, strict=True, err_msg=f"{label} {name}")
                        # 返回值必须是新数组，不能与输入共享。
                        for out in got[:2]:
                            for src in args:
                                self.assertFalse(np.shares_memory(out, src), label)
                        self.assertFalse(np.shares_memory(got[0], got[1]), label)

    def test_lr_half_integer_boundaries_and_out_of_range(self):
        # 每行只点亮一个左像素和它应读到的右像素，读错列不会碰巧通过。
        w = 10
        cases = [  # (x, left_disp, right_disp, right_valid)
            (0, 0.5, 0.5, True),          # -0.5 -> 0，diff=0
            (0, _ABOVE_HALF, 0.5, True),   # 0 - above_half = -0.50000006 -> -1 越界；clip 不得放行
            (1, 0.5, 0.5, True),          # 0.5 -> 0（半整数取偶）
            (2, 0.5, 0.5, True),          # 1.5 -> 2（半整数取偶）
            (4, _ABOVE_HALF, 0.5, True),   # 4-0.50000006=3.4999999 -> 3；float32 相减会误算成 4
            (4, 1.0, 2.0, True),          # diff 恰为 1.0
            (4, 1.0, np.nextafter(np.float32(2.0), np.float32(3.0)), True),  # diff > 1.0
            (5, 1.0, 2.5, True),          # diff 恰为 1.5（半整数阈值边界）
            (5, 1.0, 2.5, False),         # 右掩码无效
            (5, 3.0, 1.0, True),          # diff 恰为 2.0
            (5, -0.5, 0.0, True),         # 5.5 -> 6（半整数取偶），diff 0.5
            (7, -1.5, 0.0, True),         # 8.5 -> 8（半整数取偶），diff 1.5
            (8, -0.5, 0.0, True),         # 8.5 -> 8
            (9, -1.5, 0.0, True),         # 10.5 -> 10 越界（xr == w）
            (0, -1.5, 0.0, True),         # 1.5 -> 2
            (0, -10.5, 0.0, True),        # xr = -10 越界
            (9, 1.5, 2.0, True),          # 7.5 -> 8；diff 0.5
            (3, 4.5, 2.0, True),          # -1.5 -> -2 越界
        ]
        h = len(cases)
        left = np.zeros((h, w), np.float32)
        right = np.zeros((h, w), np.float32)
        lv = np.zeros((h, w), bool)
        rv = np.zeros((h, w), bool)
        expected_info = []
        for y, (x, d, dr, rvalid) in enumerate(cases):
            left[y, x] = np.float32(d)
            lv[y, x] = True
            xr = int(np.rint(np.float64(x) - np.float64(np.float32(d))))
            in_range = 0 <= xr < w
            col = min(w - 1, max(0, xr))
            right[y, col] = np.float32(dr)
            rv[y, col] = bool(rvalid)
            expected_info.append((x, np.float32(d), np.float32(dr), rvalid, in_range))

        thresholds = [0.0, 0.5, 1.0, 1.5, float(np.nextafter(np.float32(1.5), np.float32(0.0))), 2.0, 2.5, 3.0]
        for threshold in thresholds:
            got_ok, got_eval, got_avail = FuseRouter(lr_max_diff=threshold).lr_consistent(left, lv, right, rv)
            ref_ok, ref_eval, ref_avail = _reference_lr(left, lv, right, rv, threshold)
            self.assertIs(got_avail, True)
            self.assertIs(ref_avail, True)
            np.testing.assert_array_equal(got_ok, ref_ok, strict=True, err_msg=f"thr={threshold}")
            np.testing.assert_array_equal(got_eval, ref_eval, strict=True, err_msg=f"thr={threshold}")
            self.assertEqual(got_ok.strides, ref_ok.strides)
            self.assertEqual(got_eval.strides, ref_eval.strides)

            exp_ok = np.zeros((h, w), bool)
            exp_eval = np.zeros((h, w), bool)
            for y, (x, d, dr, rvalid, in_range) in enumerate(expected_info):
                exp_eval[y, x] = in_range
                if in_range and rvalid:
                    # 与旧实现同 dtype 的 float32 相减 + 数组 <= Python 标量（NEP 50 弱标量）。
                    abs_diff = np.abs(np.array([d - dr], dtype=np.float32))
                    exp_ok[y, x] = bool(abs_diff <= threshold)
            np.testing.assert_array_equal(got_ok, exp_ok, strict=True, err_msg=f"expected ok thr={threshold}")
            np.testing.assert_array_equal(got_eval, exp_eval, strict=True, err_msg=f"expected eval thr={threshold}")
        # 明确覆盖：x=4 且 above_half 在 lr_max_diff=0 时因 |diff|>0 被拒；lr_max_diff=1 时通过。
        ok0, _, _ = FuseRouter(lr_max_diff=0.0).lr_consistent(left, lv, right, rv)
        ok1, _, _ = FuseRouter(lr_max_diff=1.0).lr_consistent(left, lv, right, rv)
        self.assertFalse(ok0[4, 4])
        self.assertTrue(ok1[4, 4])
        # 半整数阈值 1.5 与紧邻下方值：diff 恰为 1.5 的两行应通过 1.5、拒 1.4999999。
        ok15, _, _ = FuseRouter(lr_max_diff=1.5).lr_consistent(left, lv, right, rv)
        below_15 = float(np.nextafter(np.float32(1.5), np.float32(0.0)))
        ok_below, _, _ = FuseRouter(lr_max_diff=below_15).lr_consistent(left, lv, right, rv)
        self.assertTrue(ok15[11, 7])  # (7, -1.5, 0.0) -> diff=1.5
        self.assertFalse(ok_below[11, 7])  # 1.5 严格大于 1.4999999
        self.assertTrue(ok15[7, 5])  # (5, 1.0, 2.5) -> diff=1.5
        self.assertFalse(ok_below[7, 5])

    def test_lr_right_valid_all_false_and_partial(self):
        for shape in [(1, 1), (3, 5), (16, 21)]:
            left, lv, right, rv = _edge_lr_inputs(*shape, seed=7)
            # 固定一个必在范围内且左右一致的位置，保证 frac>0 时至少有一个 ok 像素。
            left.reshape(-1)[0] = 0.0
            lv.reshape(-1)[0] = True
            right.reshape(-1)[0] = 0.0
            h, w = shape
            ys, xs = np.ogrid[:h, :w]
            xr = np.rint(xs - left).astype(np.int32, order="C")
            expected_eval = lv & (xr >= 0) & (xr < w)
            for frac, seed in [(0.0, 1), (0.25, 2), (0.6, 3), (1.0, 4)]:
                rng = np.random.default_rng(seed)
                rvv = rng.random(shape) < frac if 0.0 < frac < 1.0 else np.full(shape, frac == 1.0, bool)
                rvv.reshape(-1)[0] = frac > 0.0
                got = FuseRouter(lr_max_diff=1.0).lr_consistent(left, lv, right, rvv)
                exp = _reference_lr(left, lv, right, rvv, 1.0)
                label = f"{shape} right_valid_frac={frac}"
                self.assertIs(got[2], exp[2], label)
                np.testing.assert_array_equal(got[0], exp[0], strict=True, err_msg=f"{label} ok")
                np.testing.assert_array_equal(got[1], exp[1], strict=True, err_msg=f"{label} eval")
                # evaluated 只取决于 left_valid 与 xr 是否在 [0, w) 内，与 right_valid 无关。
                np.testing.assert_array_equal(got[1], expected_eval, strict=True, err_msg=f"{label} eval formula")
                self.assertTrue(got[1].any(), label)
                if frac == 0.0:
                    self.assertFalse(got[0].any(), label)
                else:
                    self.assertTrue(got[0][0, 0], label)
                    self.assertTrue(got[0].any(), label)

    def test_lr_missing_right_returns_independent_masks(self):
        disp = np.ones((3, 4), np.float32)
        mask = np.array([[1, 0, 1, 1], [0, 1, 1, 0], [1, 1, 0, 1]], bool)
        for right, rv in ((None, None), (disp, None), (None, mask)):
            for order in ("C", "F"):
                m = np.array(mask, order=order)
                d = np.array(disp, order=order)
                got = FuseRouter().lr_consistent(d, m, None if right is None else d, None if rv is None else m)
                exp = _reference_lr(d, m, None if right is None else d, None if rv is None else m, 1.0)
                self.assertIs(got[2], False)
                self.assertEqual(got[0].strides, exp[0].strides)
                self.assertEqual(got[1].strides, exp[1].strides)
                np.testing.assert_array_equal(got[0], exp[0], strict=True)
                np.testing.assert_array_equal(got[1], exp[1], strict=True)
                for out in got[:2]:
                    self.assertFalse(np.shares_memory(out, m))
                    self.assertFalse(np.shares_memory(out, d))
                self.assertFalse(np.shares_memory(got[0], got[1]))

    def test_lr_special_float_values_and_strided_inputs(self):
        rng = np.random.default_rng(11)
        specials = [np.nan, np.inf, -np.inf, 1e20, -1e20, 1e30, -0.0, 0.0, 0.5, -0.5, 1.5, 2.5, 1e-45]
        for dtype in (np.float32, np.float64):
            h, w = 5, 6
            left = rng.normal(0, 2, (h, w)).astype(dtype)
            right = rng.normal(0, 2, (h, w)).astype(dtype)
            for i, v in enumerate(specials[: h * w]):
                left.reshape(-1)[i] = v
                right.reshape(-1)[(i * 7) % (h * w)] = v
            lv = rng.random((h, w)) < 0.8
            rv = rng.random((h, w)) < 0.7
            for threshold in (0.0, 1.0, 1.5):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    got = FuseRouter(lr_max_diff=threshold).lr_consistent(left, lv, right, rv)
                    exp = _reference_lr(left, lv, right, rv, threshold)
                np.testing.assert_array_equal(got[0], exp[0], strict=True, err_msg=f"{dtype} thr={threshold} ok")
                np.testing.assert_array_equal(got[1], exp[1], strict=True, err_msg=f"{dtype} thr={threshold} eval")
                self.assertEqual(got[0].strides, exp[0].strides)
        # 非连续视图（步长切片）也必须走同一条精确路径。
        base = rng.normal(0, 3, (20, 23)).astype(np.float32)
        left = base[::2, ::3]
        right = base[1::2, ::3]
        lv = rng.random(left.shape) < 0.8
        rv = rng.random(left.shape) < 0.7
        got = FuseRouter(lr_max_diff=1.0).lr_consistent(left, lv, right, rv)
        exp = _reference_lr(left, lv, right, rv, 1.0)
        np.testing.assert_array_equal(got[0], exp[0], strict=True)
        np.testing.assert_array_equal(got[1], exp[1], strict=True)
        self.assertEqual(got[0].strides, exp[0].strides)
        # 广播 left_valid 走旧回退路径。
        left = rng.normal(0, 2, (6, 8)).astype(np.float32)
        right = rng.normal(0, 2, (6, 8)).astype(np.float32)
        rv = rng.random((6, 8)) < 0.7
        for lv_b in (np.ones((6, 1), bool), np.ones((1, 8), bool), np.ones((1, 1), bool)):
            got = FuseRouter(lr_max_diff=1.0).lr_consistent(left, lv_b, right, rv)
            exp = _reference_lr(left, lv_b, right, rv, 1.0)
            self.assertEqual(got[0].shape, exp[0].shape)
            np.testing.assert_array_equal(got[0], exp[0], strict=True)
            np.testing.assert_array_equal(got[1], exp[1], strict=True)

    # ------------------------------------------------------------------ #
    # fuse
    # ------------------------------------------------------------------ #
    def _assert_fused_matches(self, got, exp, sgbm, learned, label):
        self.assertEqual(got.disp.dtype, np.float32, label)
        self.assertEqual(got.disp.shape, exp.disp.shape, label)
        np.testing.assert_array_equal(
            got.disp.view(np.uint32), exp.disp.view(np.uint32), strict=True, err_msg=f"{label} disp bits"
        )
        self.assertEqual(got.valid.dtype, exp.valid.dtype, label)
        self.assertEqual(got.source.dtype, exp.source.dtype, label)
        np.testing.assert_array_equal(got.valid, exp.valid, strict=True, err_msg=f"{label} valid")
        np.testing.assert_array_equal(got.source, exp.source, strict=True, err_msg=f"{label} source")
        self.assertEqual(list(got.stats.items()), list(exp.stats.items()), label)
        self.assertEqual(
            [type(v) for v in got.stats.values()],
            [type(v) for v in exp.stats.values()],
            label,
        )
        self.assertEqual(got.coverage, exp.coverage, label)
        for sid in (SOURCE_INVALID, SOURCE_SGBM, SOURCE_LEARNED):
            self.assertEqual(got.source_coverage(sid), exp.source_coverage(sid), label)
        # 返回数组必须互相独立、且不与输入共享可写内存（内部 scratch 不得泄漏）。
        outs = [got.disp, got.valid, got.source]
        inputs = [sgbm.disp, sgbm.valid]
        if sgbm.right_disp is not None:
            inputs += [sgbm.right_disp, sgbm.right_valid]
        if learned is not None:
            inputs += [learned.disp, learned.valid]
        for i, a in enumerate(outs):
            for b in inputs:
                self.assertFalse(np.shares_memory(a, b), f"{label}: output shares input")
            for b in outs[i + 1 :]:
                self.assertFalse(np.shares_memory(a, b), f"{label}: outputs share memory")

    def test_fuse_branches_match_reference(self):
        for shape in [(1, 1), (2, 3), (7, 11), (31, 47)]:
            gray, bgr, _ = _fuse_inputs(shape, seed=3)
            for with_right in (True, False):
                _, _, sgbm = _fuse_inputs(shape, seed=4 + int(with_right), with_right=with_right)
                learned = _learned_fixture(shape, seed=5)
                for gate in (None, 40.0, 10.0):
                    images = (None, gray, bgr) if gate is None else (gray, bgr)
                    for aux in (None, learned):
                        for image in images:
                            for lr_max_diff in (0.0, 1.0):
                                router = FuseRouter(lr_max_diff=lr_max_diff, texture_threshold=gate)
                                got = router.fuse(sgbm, aux, image)
                                exp = _reference_fuse(sgbm, aux, image, lr_max_diff, gate)
                                label = (
                                    f"{shape} right={with_right} gate={gate} learned={aux is not None} "
                                    f"ndim={None if image is None else image.ndim} thr={lr_max_diff}"
                                )
                                self._assert_fused_matches(got, exp, sgbm, aux, label)
                                # 常见分支也检查统计量确实走到了预期路径。
                                if gate is None and image is None:
                                    self.assertIsNone(got.stats["texture_gate"], label)
                                    self.assertEqual(
                                        got.stats["low_texture_rejected_px"], 0, label
                                    )
                                if not with_right:
                                    self.assertFalse(got.stats["lr_available"], label)
                                    self.assertEqual(got.stats["lr_rejected_px"], 0, label)
                                if gate is not None and shape != (1, 1):
                                    self.assertEqual(got.stats["texture_gate"], gate, label)

    def test_fuse_float64_and_noncontiguous_inputs_match_reference(self):
        for shape in [(5, 7), (23, 17)]:
            gray, bgr, sgbm64 = _fuse_inputs(shape, seed=9, disp_dtype=np.float64)
            learned64 = _learned_fixture(shape, seed=10, dtype=np.float64)
            for aux in (None, learned64):
                for gate in (None, 40.0):
                    image = bgr if gate is not None else None
                    got = FuseRouter(lr_max_diff=1.0, texture_threshold=gate).fuse(sgbm64, aux, image)
                    exp = _reference_fuse(sgbm64, aux, image, 1.0, gate)
                    label = f"f64 {shape} gate={gate} learned={aux is not None}"
                    self._assert_fused_matches(got, exp, sgbm64, aux, label)
            # F-order float32 输入：lr 与 fuse 的 values 都必须逐位一致。
            gray, bgr, sgbm = _fuse_inputs(shape, seed=12)
            learned = _learned_fixture(shape, seed=13)
            f32 = DisparityResult(
                np.array(sgbm.disp, order="F"),
                np.array(sgbm.valid, order="F"),
                "sgbm",
                0.0,
                np.array(sgbm.right_disp, order="F"),
                np.array(sgbm.right_valid, order="F"),
            )
            got = FuseRouter(lr_max_diff=1.0, texture_threshold=40.0).fuse(f32, learned, bgr)
            exp = _reference_fuse(f32, learned, bgr, 1.0, 40.0)
            self._assert_fused_matches(got, exp, f32, learned, f"F-order {shape}")

    def test_fuse_right_valid_all_false_partial_and_missing_right(self):
        shape = (12, 17)
        gray, bgr, sgbm = _fuse_inputs(shape, seed=21)
        learned = _learned_fixture(shape, seed=22)
        base_right, base_rv = sgbm.right_disp.copy(), sgbm.right_valid.copy()
        for frac, seed in [(0.0, 1), (0.3, 2), (1.0, 3)]:
            rng = np.random.default_rng(seed)
            if frac == 0.0:
                rv = np.zeros(shape, bool)
            elif frac == 1.0:
                rv = np.ones(shape, bool)
            else:
                rv = rng.random(shape) < frac
            sgbm.right_disp, sgbm.right_valid = base_right, rv
            for aux in (None, learned):
                got = FuseRouter(lr_max_diff=1.0).fuse(sgbm, aux, gray)
                exp = _reference_fuse(sgbm, aux, gray, 1.0, None)
                label = f"rv_frac={frac} learned={aux is not None}"
                self._assert_fused_matches(got, exp, sgbm, aux, label)
                if frac == 0.0:
                    self.assertEqual(got.stats["sgbm_accepted_px"], 0, label)
                    self.assertEqual(got.stats["lr_rejected_px"], int(np.count_nonzero(sgbm.valid)), label)
                    if aux is not None:
                        self.assertEqual(got.stats["learned_used_px"], int(np.count_nonzero(aux.valid)), label)
                        np.testing.assert_array_equal(got.valid, aux.valid, strict=True)
                        self.assertTrue(np.all(got.source[aux.valid] == SOURCE_LEARNED), label)
        # 右目缺失：lr_available=False，lr_rejected=0，low_texture=0。
        sgbm.right_disp, sgbm.right_valid = None, None
        for aux in (None, learned):
            got = FuseRouter(lr_max_diff=1.0).fuse(sgbm, aux, None)
            exp = _reference_fuse(sgbm, aux, None, 1.0, None)
            self._assert_fused_matches(got, exp, sgbm, aux, f"no-right learned={aux is not None}")
            self.assertFalse(got.stats["lr_available"])
            self.assertEqual(got.stats["lr_rejected_px"], 0)
            self.assertEqual(got.stats["lr_evaluated_px"], int(np.count_nonzero(sgbm.valid)))
        sgbm.right_disp, sgbm.right_valid = base_right, base_rv

    def test_fuse_retained_frames_and_buffer_cache_eviction(self):
        router = FuseRouter(lr_max_diff=1.0)
        retained = []
        # 6 种 shape 超过内部 4 个缓存槽，强制淘汰并反复复用；结果都必须与参考一致。
        for i, shape in enumerate([(9, 13), (5, 8), (11, 7), (4, 9), (9, 13), (6, 6), (5, 8)]):
            gray, _, sgbm = _fuse_inputs(shape, seed=30 + i)
            learned = _learned_fixture(shape, seed=40 + i) if i % 2 else None
            image = gray if i % 2 else None
            out = router.fuse(sgbm, learned, image)
            exp = _reference_fuse(sgbm, learned, image, 1.0, None)
            self._assert_fused_matches(out, exp, sgbm, learned, f"iter={i} shape={shape}")
            retained.append((out, out.disp.copy(), out.valid.copy(), out.source.copy(), out.stats.copy()))
            # 篡改输入，确认已返回的帧不受影响。
            sgbm.disp[:] = 99.0
            sgbm.valid[:] = False
            if learned is not None:
                learned.disp[:] = -7.0
                learned.valid[:] = False
        for out, disp, valid, source, stats in retained:
            np.testing.assert_array_equal(out.disp, disp, strict=True)
            np.testing.assert_array_equal(out.valid, valid, strict=True)
            np.testing.assert_array_equal(out.source, source, strict=True)
            self.assertEqual(out.stats, stats)
        for i in range(len(retained)):
            for j in range(i + 1, len(retained)):
                for name in ("disp", "valid", "source"):
                    self.assertFalse(
                        np.shares_memory(getattr(retained[i][0], name), getattr(retained[j][0], name)),
                        f"retained[{i}] and retained[{j}] share {name}",
                    )

    def test_shared_router_threads_are_isolated(self):
        router = FuseRouter(lr_max_diff=1.0)
        shape = (97, 131)
        work = []
        for t in range(2):
            gray, _, sgbm = _fuse_inputs(shape, seed=50 + t)
            learned = _learned_fixture(shape, seed=60 + t)
            exp_fused = _reference_fuse(sgbm, learned, gray, 1.0, None)
            exp_lr = _reference_lr(sgbm.disp, sgbm.valid, sgbm.right_disp, sgbm.right_valid, 1.0)
            work.append((gray, sgbm, learned, exp_fused, exp_lr))

        def run(t):
            gray, sgbm, learned, exp_fused, exp_lr = work[t]
            for _ in range(12):
                got = router.fuse(sgbm, learned, gray)
                ok, evaluated, available = router.lr_consistent(
                    sgbm.disp, sgbm.valid, sgbm.right_disp, sgbm.right_valid
                )
                if not np.array_equal(got.disp.view(np.uint32), exp_fused.disp.view(np.uint32)):
                    raise AssertionError("thread fuse disp mismatch")
                if not np.array_equal(got.valid, exp_fused.valid):
                    raise AssertionError("thread fuse valid mismatch")
                if not np.array_equal(got.source, exp_fused.source):
                    raise AssertionError("thread fuse source mismatch")
                if list(got.stats.items()) != list(exp_fused.stats.items()):
                    raise AssertionError("thread fuse stats mismatch")
                if not np.array_equal(ok, exp_lr[0]) or not np.array_equal(evaluated, exp_lr[1]):
                    raise AssertionError("thread lr mismatch")
            return True

        with ThreadPoolExecutor(max_workers=2) as pool:
            self.assertEqual(list(pool.map(run, range(2))), [True, True])


if __name__ == "__main__":
    unittest.main()
