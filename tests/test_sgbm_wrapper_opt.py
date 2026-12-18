"""SGBM 包装层 int16 快路径与 _restore 预校验的聚焦测试。"""
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from pc.stereo.sgbm import SGBMMatcher
from shared.config import SgbmConfig


def _matcher_with_raw(cfg, raw_l, raw_r):
    m = SGBMMatcher(cfg, compute_right=False)
    m.matcher, m.right_matcher = Mock(), Mock()
    m.matcher.compute.return_value = raw_l
    m.right_matcher.compute.return_value = raw_r
    return m


def _assert_bit_exact(test, actual, expected):
    test.assertEqual(actual.shape, expected.shape)
    test.assertEqual(actual.dtype, expected.dtype)
    np.testing.assert_array_equal(actual.view(np.uint8), expected.view(np.uint8))


def _assert_results_exact(test, actual, expected):
    for attr in ("disp", "valid", "right_disp", "right_valid"):
        _assert_bit_exact(test, getattr(actual, attr), getattr(expected, attr))
    test.assertEqual(set(actual.meta), set(expected.meta))
    for key in actual.meta:
        test.assertEqual(actual.meta[key], expected.meta[key], key)


def _reference_left(raw):
    disp = np.divide(raw, 16.0, dtype=np.float32)
    valid = np.isfinite(disp) & (disp > 0.0)
    disp[~valid] = 0.0
    return disp, valid


def _reference_right(raw, num_disparities):
    rd = np.negative(raw, dtype=np.float32)
    rd /= 16.0
    rv = (raw < 0) & (rd > 0) & (rd < num_disparities)
    rd[~rv] = 0.0
    return rd, rv


def _raw_block(shape, seed, num_disparities):
    rng = np.random.default_rng(seed)
    raw = rng.integers(-16 * num_disparities, 16 * num_disparities + 1, size=shape, dtype=np.int32).astype(np.int16)
    edges = np.array(
        [-16 * num_disparities - 1, -16 * num_disparities, -16 * num_disparities + 1, -257, -16, -1, 0, 1, 16, 255, 256, 32767],
        dtype=np.int32,
    ).astype(np.int16)
    flat = raw.reshape(-1)
    flat[: len(edges)] = edges
    flat[-len(edges):] = edges[::-1]
    return raw


def _work_shape(cfg, image_shape=(120, 160)):
    probe = SGBMMatcher(cfg, compute_right=False)
    image = np.zeros(image_shape, np.uint8)
    geo = probe._geometry(*image.shape)
    work_l, _ = probe._prepare(image, image, geo)
    return probe, geo, work_l.shape


class Int16FastPathEquivalenceTest(unittest.TestCase):
    def test_all_int16_codes_match_float_fallback_and_reference(self):
        raw = np.arange(-32768, 32768, dtype=np.int32).astype(np.int16).reshape(256, 256)
        left = np.zeros(raw.shape, np.uint8)
        right = np.full(raw.shape, 7, np.uint8)
        cfg = SgbmConfig(num_disparities=16)
        res_i = _matcher_with_raw(cfg, raw, raw).compute(left, right)
        res_f = _matcher_with_raw(cfg, raw.astype(np.float32), raw.astype(np.float32)).compute(left, right)
        _assert_results_exact(self, res_i, res_f)
        disp, valid = _reference_left(raw)
        rd, rv = _reference_right(raw, cfg.num_disparities)
        _assert_bit_exact(self, res_i.disp, disp)
        _assert_bit_exact(self, res_i.valid, valid)
        _assert_bit_exact(self, res_i.right_disp, rd)
        _assert_bit_exact(self, res_i.right_valid, rv)

    def test_right_range_boundaries_for_num_disparities(self):
        raw = np.arange(-32768, 32768, dtype=np.int32).astype(np.int16).reshape(256, 256)
        image = np.zeros(raw.shape, np.uint8)
        for n in (16, 32, 48, 64, 80, 96, 128, 256):
            with self.subTest(num_disparities=n):
                res = _matcher_with_raw(SgbmConfig(num_disparities=n), raw, raw).compute(image, image)
                rd, rv = _reference_right(raw, n)
                _assert_bit_exact(self, res.right_disp, rd)
                _assert_bit_exact(self, res.right_valid, rv)

    def test_scale_roi_and_lr_scale_int16_match_float_fallback(self):
        image_shape = (120, 160)
        cases = [
            ("roi_scale1", dict(scale=1.0, roi_xywh="0.2,0.15,0.6,0.7")),
            ("scale05", dict(scale=0.5)),
            ("scale05_roi", dict(scale=0.5, roi_xywh="0.2,0.15,0.6,0.7")),
        ]
        for name, kw in cases:
            with self.subTest(case=name):
                cfg = SgbmConfig(num_disparities=16, **kw)
                probe, geo, shape = _work_shape(cfg, image_shape)
                raw_l = _raw_block(shape, 11, cfg.num_disparities)
                raw_r = _raw_block(shape, 12, cfg.num_disparities)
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
                probe, geo, shape = _work_shape(cfg, image_shape)
                lr_w, lr_h = probe._lr_size(shape[1], shape[0])
                raw_l = _raw_block(shape, 13, cfg.num_disparities)
                raw_r = _raw_block((lr_h, lr_w), 14, cfg.num_disparities)
                image = np.zeros(image_shape, np.uint8)
                ri = _matcher_with_raw(cfg, raw_l, raw_r).compute(image, image)
                rf = _matcher_with_raw(cfg, raw_l.astype(np.float32), raw_r.astype(np.float32)).compute(image, image)
                _assert_results_exact(self, ri, rf)

    def test_median_postprocess_int16_matches_float_fallback(self):
        cfg = SgbmConfig(num_disparities=16, postprocess="median")
        shape = (24, 32)
        raw_l = _raw_block(shape, 21, cfg.num_disparities)
        raw_r = _raw_block(shape, 22, cfg.num_disparities)
        image = np.zeros(shape, np.uint8)
        ri = _matcher_with_raw(cfg, raw_l, raw_r).compute(image, image)
        rf = _matcher_with_raw(cfg, raw_l.astype(np.float32), raw_r.astype(np.float32)).compute(image, image)
        _assert_results_exact(self, ri, rf)
        self.assertEqual(ri.meta["postprocess"], "median")

    @unittest.skipUnless(hasattr(cv2, "ximgproc"), "opencv-contrib 不可用")
    def test_wls_postprocess_int16_matches_float_fallback(self):
        cfg = SgbmConfig(num_disparities=16, postprocess="wls")
        shape = (24, 32)
        raw_l = _raw_block(shape, 31, cfg.num_disparities)
        raw_r = _raw_block(shape, 32, cfg.num_disparities)
        image = np.zeros(shape, np.uint8)
        filtered = np.abs(raw_l.astype(np.float32)) / 16.0
        with patch.object(cv2.ximgproc, "createDisparityWLSFilter") as factory:
            factory.return_value.filter.return_value = filtered
            ri = _matcher_with_raw(cfg, raw_l, raw_r).compute(image, image)
            rf = _matcher_with_raw(cfg, raw_l.astype(np.float32), raw_r.astype(np.float32)).compute(image, image)
        _assert_results_exact(self, ri, rf)
        self.assertTrue(ri.meta["used_wls"])


class FallbackAndOwnershipTest(unittest.TestCase):
    def test_non_int16_raw_keeps_nonfinite_handling(self):
        cfg = SgbmConfig(num_disparities=16)
        image = np.zeros((1, 8), np.uint8)
        raw_l = np.array([[np.nan, np.inf, -np.inf, -0.0, 0.0, 0.0625, 1.5, -2.0]], np.float32)
        raw_r = np.array([[np.nan, np.inf, -np.inf, -0.0, -0.0625, -1.5, -16.0, -256.0]], np.float32)
        res = _matcher_with_raw(cfg, raw_l, raw_r).compute(image, image)
        disp, valid = _reference_left(raw_l)
        rd, rv = _reference_right(raw_r, cfg.num_disparities)
        _assert_bit_exact(self, res.disp, disp)
        _assert_bit_exact(self, res.valid, valid)
        _assert_bit_exact(self, res.right_disp, rd)
        _assert_bit_exact(self, res.right_valid, rv)
        self.assertFalse(res.right_valid[:, :4].any())
        raw32_l = np.array([[-32768, -256, -16, -1, 0, 1, 16, 32767]], np.int32)
        raw32_r = np.array([[-32768, -256, -255, -16, -1, 0, 16, 32767]], np.int32)
        res32 = _matcher_with_raw(cfg, raw32_l, raw32_r).compute(image, image)
        disp32, valid32 = _reference_left(raw32_l)
        rd32, rv32 = _reference_right(raw32_r, cfg.num_disparities)
        _assert_bit_exact(self, res32.disp, disp32)
        _assert_bit_exact(self, res32.valid, valid32)
        _assert_bit_exact(self, res32.right_disp, rd32)
        _assert_bit_exact(self, res32.right_valid, rv32)

    def test_int16_fast_path_does_not_mutate_inputs_or_share_outputs(self):
        cfg = SgbmConfig(num_disparities=16)
        shape = (24, 32)
        raw_l = _raw_block(shape, 41, cfg.num_disparities)
        raw_r = _raw_block(shape, 42, cfg.num_disparities)
        raw_l_copy, raw_r_copy = raw_l.copy(), raw_r.copy()
        left = np.zeros(shape, np.uint8)
        right = np.full(shape, 5, np.uint8)
        m = _matcher_with_raw(cfg, raw_l, raw_r)
        first = m.compute(left, right)
        saved = {attr: getattr(first, attr).copy() for attr in ("disp", "valid", "right_disp", "right_valid")}
        np.testing.assert_array_equal(raw_l, raw_l_copy)
        np.testing.assert_array_equal(raw_r, raw_r_copy)
        for out in (first.disp, first.valid, first.right_disp, first.right_valid):
            for src in (raw_l, raw_r, left, right):
                self.assertFalse(np.shares_memory(out, src))
        for a in (first.disp, first.right_disp):
            self.assertFalse(np.shares_memory(a, first.valid))
        raw_l.fill(0)
        raw_r.fill(0)
        second = m.compute(left, right)
        for attr in ("disp", "valid", "right_disp", "right_valid"):
            _assert_bit_exact(self, getattr(first, attr), saved[attr])
            self.assertFalse(np.shares_memory(getattr(first, attr), getattr(second, attr)))
        for attr in ("disp", "valid", "right_disp", "right_valid"):
            self.assertFalse(getattr(second, attr).any())

    def test_prevalidated_restore_still_validates_when_resizing(self):
        m = SGBMMatcher(SgbmConfig(num_disparities=16, scale=0.5))
        image = np.zeros((40, 60), np.uint8)
        geo = m._geometry(*image.shape)
        work, _ = m._prepare(image, image, geo)
        rng = np.random.default_rng(51)
        small = np.asfortranarray(rng.normal(2.5, 3.0, work.shape), dtype=np.float32)
        small[0, :5] = [np.nan, np.inf, -np.inf, -0.0, 0.0]
        valid = np.asfortranarray(rng.random(work.shape) > 0.3)
        small.flags.writeable = valid.flags.writeable = False
        expected = m._restore(small, valid, geo)
        actual = m._restore(small, valid, geo, prevalidated=True)
        for out, ref, src in zip(actual, expected, (small, valid)):
            _assert_bit_exact(self, out, ref)
            self.assertFalse(np.shares_memory(out, src))

    @unittest.skipUnless(hasattr(cv2, "ximgproc"), "opencv-contrib 不可用")
    def test_fast_path_selected_only_without_resize_or_wls_or_median(self):
        shape = (24, 32)
        image = np.zeros(shape, np.uint8)
        # 默认：左右目均走 prevalidated。
        m = _matcher_with_raw(SgbmConfig(num_disparities=16), _raw_block(shape, 1, 16), _raw_block(shape, 2, 16))
        m._restore = Mock(wraps=m._restore)
        m.compute(image, image)
        self.assertEqual(len(m._restore.call_args_list), 2)
        self.assertTrue(all(c.kwargs.get("prevalidated") is True for c in m._restore.call_args_list))
        # scale<1 需要 resize，不能预清零/跳过校验。
        cfg = SgbmConfig(num_disparities=16, scale=0.5)
        probe, _, work_shape = _work_shape(cfg, shape)
        m2 = _matcher_with_raw(cfg, _raw_block(work_shape, 3, 16), _raw_block(work_shape, 4, 16))
        m2._restore = Mock(wraps=m2._restore)
        m2.compute(image, image)
        self.assertEqual(len(m2._restore.call_args_list), 2)
        self.assertTrue(all(c.kwargs.get("prevalidated", False) is False for c in m2._restore.call_args_list))
        # lr_scale<1：左目全图仍可快路径；右目 LR 需 resize。
        cfg3 = SgbmConfig(num_disparities=16, lr_scale=0.5)
        probe3, _, work_shape3 = _work_shape(cfg3, shape)
        lr_w, lr_h = probe3._lr_size(work_shape3[1], work_shape3[0])
        m3 = _matcher_with_raw(cfg3, _raw_block(work_shape3, 5, 16), _raw_block((lr_h, lr_w), 6, 16))
        m3._restore = Mock(wraps=m3._restore)
        m3.compute(image, image)
        self.assertEqual(len(m3._restore.call_args_list), 2)
        self.assertTrue(m3._restore.call_args_list[0].kwargs.get("prevalidated") is True)
        self.assertFalse(m3._restore.call_args_list[1].kwargs.get("prevalidated", False))
        # WLS：左目被改写，必须回退校验；右目仍独立可走快路径。
        cfg4 = SgbmConfig(num_disparities=16, postprocess="wls")
        m4 = _matcher_with_raw(cfg4, _raw_block(shape, 7, 16), _raw_block(shape, 8, 16))
        m4._restore = Mock(wraps=m4._restore)
        with patch.object(cv2.ximgproc, "createDisparityWLSFilter") as factory:
            factory.return_value.filter.return_value = np.ones(shape, np.float32)
            m4.compute(image, image)
        self.assertEqual(len(m4._restore.call_args_list), 2)
        self.assertFalse(m4._restore.call_args_list[0].kwargs.get("prevalidated", False))
        self.assertTrue(m4._restore.call_args_list[1].kwargs.get("prevalidated") is True)
        # median：左目回退校验；右目仍快路径。
        cfg5 = SgbmConfig(num_disparities=16, postprocess="median")
        m5 = _matcher_with_raw(cfg5, _raw_block(shape, 9, 16), _raw_block(shape, 10, 16))
        m5._restore = Mock(wraps=m5._restore)
        m5.compute(image, image)
        self.assertEqual(len(m5._restore.call_args_list), 2)
        self.assertFalse(m5._restore.call_args_list[0].kwargs.get("prevalidated", False))
        self.assertTrue(m5._restore.call_args_list[1].kwargs.get("prevalidated") is True)


if __name__ == "__main__":
    unittest.main()