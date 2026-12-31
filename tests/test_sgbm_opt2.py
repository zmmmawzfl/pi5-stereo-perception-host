"""SGBM 包装层无拷贝/少掩码快路径的逐位等价测试（默认 md=0/RHS 无符号区间）。

覆盖：
  * int16 全码域左/右目输出与旧公式逐位一致；
  * min_disparity>0、num_disparities 边界、非连续输入、nd 超出快捷路径范围的回退；
  * ROI / scale / lr_scale 组合与 float 回退路径逐位一致；
  * 默认快路径仍向 _restore 传 prevalidated=True，WLS 失败时回退 validate 且结果不变；
  * 输出所有权：不修改输入、不复用上次输出缓冲、所有输出 C 连续。
"""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np

from pc.stereo.sgbm import SGBMMatcher
from shared.config import SgbmConfig


def _matcher_with_raw(cfg, raw_l, raw_r, compute_right=True):
    m = SGBMMatcher(cfg, compute_right=False)
    m.matcher, m.right_matcher = Mock(), Mock()
    m.matcher.compute.return_value = raw_l
    m.right_matcher.compute.return_value = raw_r
    return m


def _assert_bit_exact(test, actual, expected):
    test.assertEqual(actual.shape, expected.shape)
    test.assertEqual(actual.dtype, expected.dtype)
    test.assertTrue(actual.flags.c_contiguous)
    np.testing.assert_array_equal(actual.view(np.uint8), expected.view(np.uint8))


def _assert_results_exact(test, actual, expected):
    for attr in ("disp", "valid", "right_disp", "right_valid"):
        _assert_bit_exact(test, getattr(actual, attr), getattr(expected, attr))


def _old_left(raw, md):
    """优化前的左目换算 + 无效清零（与 _restore 之后的输出一致）。"""
    disp = raw.astype(np.float32)
    disp *= np.float32(1.0 / 16.0)
    valid = raw >= md * 16 if md > 0 else raw > 0
    disp[~valid] = 0.0
    return disp, valid


def _old_right(raw, md, nd):
    """优化前的右目换算 + 无效清零。"""
    rd = raw.astype(np.float32)
    rd *= np.float32(-1.0 / 16.0)
    rv = (raw < 0) & (raw > -16 * (md + nd))
    if md > 0:
        rv &= raw <= -16 * md
    rd[~rv] = 0.0
    return rd, rv


def _reference_full(raw_l, raw_r, md, nd):
    disp, valid = _old_left(raw_l, md)
    rd, rv = _old_right(raw_r, md, nd)
    return disp, valid, rd, rv


def _raw_block(shape, seed, nd):
    rng = np.random.default_rng(seed)
    raw = rng.integers(-16 * nd, 16 * nd + 1, size=shape, dtype=np.int32).astype(np.int16)
    edges = np.array(
        [-16 * nd - 1, -16 * nd, -16 * nd + 1, -1, 0, 1, 15, 16, -32768, 32767],
        dtype=np.int32,
    ).astype(np.int16)
    flat = raw.reshape(-1)
    flat[: len(edges)] = edges
    flat[-len(edges):] = edges[::-1]
    return raw


class Int16ConversionEquivalenceTest(unittest.TestCase):
    def test_exhaustive_int16_codes_default_md0(self):
        raw = np.arange(-32768, 32768, dtype=np.int32).astype(np.int16).reshape(256, 256)
        image = np.zeros(raw.shape, np.uint8)
        # 2048 是右目 uint16 快路径的精确上界；2064/4080 覆盖 >2048 时
        # 正 int16 原始值越过阈值被误判有效的回归（必须走旧比较路径）。
        for nd in (16, 80, 256, 2048, 2064, 4080):
            with self.subTest(num_disparities=nd):
                cfg = SgbmConfig(num_disparities=nd)
                res = _matcher_with_raw(cfg, raw, raw).compute(image, image)
                disp, valid, rd, rv = _reference_full(raw, raw, 0, nd)
                _assert_results_exact(self, res, SimpleNamespace(
                    disp=disp, valid=valid, right_disp=rd, right_valid=rv))
                self.assertEqual(res.meta["num_disparities"], nd)
                self.assertFalse(res.meta["used_wls"])

    def test_right_unsigned_range_boundaries_across_num_disparities(self):
        # 覆盖快捷路径内外的全部边界码；右目有效区间为 [-16*nd+1, -1]。
        vals = np.array(
            [-32768, -65535, -4096, -2049, -2048, -2047, -1281, -1280, -1279,
             -257, -256, -255, -17, -16, -15, -1, 0, 1, 15, 16, 255, 256, 32767],
            dtype=np.int32,
        ).astype(np.int16)
        image = np.zeros((4, len(vals)), np.uint8)
        raw = np.tile(vals, (4, 1))
        for nd in (16, 32, 48, 64, 80, 96, 128, 256):
            with self.subTest(num_disparities=nd):
                res = _matcher_with_raw(SgbmConfig(num_disparities=nd), raw, raw).compute(image, image)
                _, _, rd, rv = _reference_full(raw, raw, 0, nd)
                _assert_bit_exact(self, res.right_disp, rd)
                _assert_bit_exact(self, res.right_valid, rv)

    def test_md_positive_matches_old_reference(self):
        cfg = SgbmConfig(num_disparities=16, min_disparity=2)
        shape = (24, 32)
        raw_l = _raw_block(shape, 101, cfg.num_disparities)
        raw_r = _raw_block(shape, 102, cfg.num_disparities)
        edges = np.array(
            [-16 * (2 + 16), -16 * 2 + 1, -16 * 2, -16 * 2 - 1, -1, 0, 1,
             2 * 16 - 1, 2 * 16, 2 * 16 + 1, 32767], dtype=np.int32
        ).astype(np.int16)
        raw_l.reshape(-1)[: len(edges)] = edges
        raw_r.reshape(-1)[: len(edges)] = edges
        image = np.zeros(shape, np.uint8)
        res = _matcher_with_raw(cfg, raw_l, raw_r).compute(image, image)
        disp, valid, rd, rv = _reference_full(raw_l, raw_r, 2, 16)
        ref = SimpleNamespace(disp=disp, valid=valid, right_disp=rd, right_valid=rv)
        _assert_results_exact(self, res, ref)

    def test_non_contiguous_int16_inputs_match_reference(self):
        cfg = SgbmConfig(num_disparities=80)
        h, w = 32, 48
        base_l = _raw_block((h, 2 * w), 111, 80)
        base_r = _raw_block((h, 2 * w), 112, 80)
        raw_l = base_l[:, ::2]
        raw_r = base_r[:, ::2]
        self.assertFalse(raw_l.flags.c_contiguous)
        self.assertFalse(raw_r.flags.c_contiguous)
        raw_l_copy, raw_r_copy = raw_l.copy(), raw_r.copy()
        image = np.zeros((h, w), np.uint8)
        res = _matcher_with_raw(cfg, raw_l, raw_r).compute(image, image)
        disp, valid, rd, rv = _reference_full(raw_l, raw_r, 0, 80)
        ref = SimpleNamespace(disp=disp, valid=valid, right_disp=rd, right_valid=rv)
        _assert_results_exact(self, res, ref)
        np.testing.assert_array_equal(raw_l, raw_l_copy)
        np.testing.assert_array_equal(raw_r, raw_r_copy)

    def test_nd_above_unsigned_guard_falls_back(self):
        # nd>2048 时正 int16 原始值可能超过 uint16 阈值（nd=4095 时 16*nd
        # 仍可表示，但正 raw 会被误判），必须回退旧比较路径。
        cfg = SgbmConfig(num_disparities=4112)
        shape = (8, 16)
        raw_l = _raw_block(shape, 121, 32)
        raw_r = _raw_block(shape, 122, 32)
        image = np.zeros(shape, np.uint8)
        res = _matcher_with_raw(cfg, raw_l, raw_r).compute(image, image)
        disp, valid, rd, rv = _reference_full(raw_l, raw_r, 0, 4112)
        ref = SimpleNamespace(disp=disp, valid=valid, right_disp=rd, right_valid=rv)
        _assert_results_exact(self, res, ref)

    def test_scale_roi_lr_int16_matches_float_fallback(self):
        image_shape = (120, 160)
        cases = [
            ("roi", dict(roi_xywh="0.2,0.15,0.6,0.7")),
            ("scale05", dict(scale=0.5)),
            ("scale05_roi", dict(scale=0.5, roi_xywh="0.2,0.15,0.6,0.7")),
        ]
        for name, kw in cases:
            with self.subTest(case=name):
                cfg = SgbmConfig(num_disparities=16, **kw)
                m = SGBMMatcher(cfg, compute_right=False)
                geo = m._geometry(*image_shape)
                work, _ = m._prepare(np.zeros(image_shape, np.uint8), np.zeros(image_shape, np.uint8), geo)
                shape = work.shape
                raw_l = _raw_block(shape, 131, 16)
                raw_r = _raw_block(shape, 132, 16)
                image = np.zeros(image_shape, np.uint8)
                ri = _matcher_with_raw(cfg, raw_l, raw_r).compute(image, image)
                rf = _matcher_with_raw(cfg, raw_l.astype(np.float32), raw_r.astype(np.float32)).compute(image, image)
                _assert_results_exact(self, ri, rf)
        for name, kw in [
            ("lr_scale05", dict(lr_scale=0.5)),
            ("lr_scale05_roi", dict(lr_scale=0.5, roi_xywh="0.2,0.15,0.6,0.7")),
        ]:
            with self.subTest(case=name):
                cfg = SgbmConfig(num_disparities=16, **kw)
                probe, _, work_shape = self._work_shape(cfg, image_shape)
                lr_w, lr_h = probe._lr_size(work_shape[1], work_shape[0])
                raw_l = _raw_block(work_shape, 133, 16)
                raw_r = _raw_block((lr_h, lr_w), 134, 16)
                image = np.zeros(image_shape, np.uint8)
                ri = _matcher_with_raw(cfg, raw_l, raw_r).compute(image, image)
                rf = _matcher_with_raw(cfg, raw_l.astype(np.float32), raw_r.astype(np.float32)).compute(image, image)
                _assert_results_exact(self, ri, rf)

    @staticmethod
    def _work_shape(cfg, image_shape=(120, 160)):
        probe = SGBMMatcher(cfg, compute_right=False)
        image = np.zeros(image_shape, np.uint8)
        geo = probe._geometry(*image.shape)
        work, _ = probe._prepare(image, image, geo)
        return probe, geo, work.shape


class FastPathSelectionAndOwnershipTest(unittest.TestCase):
    def test_default_md0_still_uses_prevalidated_restore(self):
        shape = (24, 32)
        image = np.zeros(shape, np.uint8)
        cfg = SgbmConfig(num_disparities=80)
        m = _matcher_with_raw(cfg, _raw_block(shape, 141, 80), _raw_block(shape, 142, 80))
        m._restore = Mock(wraps=m._restore)
        res = m.compute(image, image)
        self.assertEqual(len(m._restore.call_args_list), 2)
        self.assertTrue(all(c.kwargs.get("prevalidated") is True for c in m._restore.call_args_list))
        self.assertTrue(res.valid.dtype == np.bool_)
        self.assertTrue(res.disp.flags.c_contiguous)

    @unittest.skipUnless(hasattr(cv2, "ximgproc"), "opencv-contrib 不可用")
    def test_wls_filter_failure_falls_back_to_prezeroed_fast_path(self):
        shape = (24, 32)
        image = np.zeros(shape, np.uint8)
        cfg = SgbmConfig(num_disparities=16, postprocess="wls")
        raw_l = _raw_block(shape, 143, 16)
        raw_r = _raw_block(shape, 144, 16)
        m = _matcher_with_raw(cfg, raw_l, raw_r)
        m._restore = Mock(wraps=m._restore)
        with patch.object(cv2.ximgproc, "createDisparityWLSFilter") as factory:
            factory.return_value.filter.return_value = None
            res = m.compute(image, image)
        self.assertFalse(res.meta["used_wls"])
        self.assertEqual(len(m._restore.call_args_list), 2)
        self.assertTrue(all(c.kwargs.get("prevalidated") is True for c in m._restore.call_args_list))
        disp, valid, rd, rv = _reference_full(raw_l, raw_r, 0, 16)
        ref = SimpleNamespace(disp=disp, valid=valid, right_disp=rd, right_valid=rv)
        _assert_results_exact(self, res, ref)

    def test_outputs_do_not_alias_raw_or_previous_frame(self):
        cfg = SgbmConfig(num_disparities=80)
        shape = (24, 32)
        raw_l = _raw_block(shape, 151, 80)
        raw_r = _raw_block(shape, 152, 80)
        raw_l_copy, raw_r_copy = raw_l.copy(), raw_r.copy()
        image = np.zeros(shape, np.uint8)
        m = _matcher_with_raw(cfg, raw_l, raw_r)
        first = m.compute(image, image)
        saved = {a: getattr(first, a).copy() for a in ("disp", "valid", "right_disp", "right_valid")}
        np.testing.assert_array_equal(raw_l, raw_l_copy)
        np.testing.assert_array_equal(raw_r, raw_r_copy)
        for attr in ("disp", "valid", "right_disp", "right_valid"):
            out = getattr(first, attr)
            for src in (raw_l, raw_r, image):
                self.assertFalse(np.shares_memory(out, src))
        raw_l.fill(0)
        raw_r.fill(0)
        second = m.compute(image, image)
        for attr in ("disp", "valid", "right_disp", "right_valid"):
            _assert_bit_exact(self, getattr(first, attr), saved[attr])
            self.assertFalse(np.shares_memory(getattr(first, attr), getattr(second, attr)))
            self.assertFalse(getattr(second, attr).any())


if __name__ == "__main__":
    unittest.main()
