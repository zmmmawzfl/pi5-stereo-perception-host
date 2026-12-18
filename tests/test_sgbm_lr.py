"""右目降采样 LR 一致性（sgbm.lr_scale）的聚焦测试。"""
import unittest
from dataclasses import replace
from unittest.mock import Mock, patch

import cv2
import numpy as np

from pc.fuse.router import FuseRouter
from pc.stereo.sgbm import SGBMMatcher
from shared.config import SgbmConfig, load_config


def _matcher_with_raw(cfg, raw_l, raw_r):
    """构造左/右 matcher 都被替换为固定 raw 输出的 SGBMMatcher。"""
    m = SGBMMatcher(cfg, compute_right=False)
    m.matcher, m.right_matcher = Mock(), Mock()
    m.matcher.compute.return_value = raw_l
    m.right_matcher.compute.return_value = raw_r
    return m


def _assert_bit_exact(test, actual, expected):
    test.assertEqual(actual.shape, expected.shape)
    test.assertEqual(actual.dtype, expected.dtype)
    np.testing.assert_array_equal(actual.view(np.uint8), expected.view(np.uint8))


class LrScaleConfigTest(unittest.TestCase):
    def test_default_is_one(self):
        self.assertEqual(SgbmConfig().lr_scale, 1.0)

    def test_invalid_lr_scale_rejected(self):
        for bad in (0.0, -0.5, 1.0001, 2.0, float("nan"), float("inf")):
            with self.subTest(lr_scale=bad):
                with self.assertRaises(ValueError):
                    SgbmConfig(lr_scale=bad)

    def test_lr_scale_below_one_requires_zero_min_disparity(self):
        with self.assertRaises(ValueError):
            SgbmConfig(lr_scale=0.5, min_disparity=1)
        # 默认/1.0 时不新增限制
        self.assertEqual(SgbmConfig(lr_scale=1.0, min_disparity=2).min_disparity, 2)
        with self.assertRaises(ValueError):
            load_config(None, {"sgbm.lr_scale": 0.5, "sgbm.min_disparity": 2})

    def test_config_loader_accepts_lr_scale(self):
        cfg = load_config(None, {"sgbm.lr_scale": 0.5, "sgbm.min_disparity": 0})
        self.assertEqual(cfg.sgbm.lr_scale, 0.5)
        with self.assertRaises(ValueError):
            load_config(None, {"sgbm.lr_scale": 0.0})

    def test_min_depth_auto_num_disparities_replace_keeps_lr_scale(self):
        # pipeline 会用 dataclasses.replace 覆盖 num_disparities；校验应继续通过
        cfg = load_config(None, {"sgbm.lr_scale": 0.5, "sgbm.min_depth_m": 0.5})
        updated = replace(cfg.sgbm, num_disparities=112)
        self.assertEqual(updated.lr_scale, 0.5)
        self.assertEqual(updated.min_disparity, 0)


class LrScaleDefaultEquivalenceTest(unittest.TestCase):
    def test_lr_scale_one_matches_default_bit_exactly(self):
        rng = np.random.default_rng(7)
        h, w = 48, 64
        raw_l = rng.integers(-64, 64, (h, w), dtype=np.int16) * 16
        raw_r = -rng.integers(0, 32, (h, w), dtype=np.int16) * 16
        raw_r[:, ::7] = 0
        raw_r[3, :] = -16 * 16  # rd == num_disparities，应判无效
        left = rng.integers(0, 256, (h, w), dtype=np.uint8)
        right = rng.integers(0, 256, (h, w), dtype=np.uint8)

        default = _matcher_with_raw(SgbmConfig(num_disparities=16), raw_l, raw_r).compute(
            left, right
        )
        one = _matcher_with_raw(
            SgbmConfig(num_disparities=16, lr_scale=1.0), raw_l, raw_r
        ).compute(left, right)
        for attr in ("disp", "valid", "right_disp", "right_valid"):
            _assert_bit_exact(self, getattr(one, attr), getattr(default, attr))
        for key in (
            "raw_scale",
            "used_wls",
            "scale",
            "roi",
            "work_size",
            "num_disparities",
            "postprocess",
        ):
            self.assertEqual(default.meta[key], one.meta[key])
        self.assertEqual(default.meta["lr_scale"], 1.0)
        self.assertEqual(one.meta["lr_scale"], 1.0)
        # lr_scale=1.0 不进入 LR 路径，不产生额外 LR 字段
        self.assertNotIn("lr_work_size", default.meta)
        self.assertNotIn("lr_work_size", one.meta)


class LrScaleMathTest(unittest.TestCase):
    def test_half_lr_scale_downscales_right_pair_and_restores_disparity_scale(self):
        h, w = 64, 64
        left = np.full((h, w), 10, np.uint8)
        right = np.full((h, w), 20, np.uint8)
        cfg = SgbmConfig(num_disparities=32, lr_scale=0.5)
        raw_l = np.full((h, w), 16 * 16, np.int16)  # 16 work px -> 16 原图 px
        raw_r = np.full((h // 2, w // 2), -8 * 16, np.int16)  # 8 LR px -> 16 原图 px
        m = _matcher_with_raw(cfg, raw_l, raw_r)
        res = m.compute(left, right)

        np.testing.assert_array_equal(m.matcher.compute.call_args.args[0], left)
        r_args = m.right_matcher.compute.call_args.args
        self.assertEqual(r_args[0].shape, (32, 32))
        self.assertEqual(r_args[1].shape, (32, 32))
        np.testing.assert_array_equal(
            r_args[0], cv2.resize(right, (32, 32), interpolation=cv2.INTER_AREA)
        )
        np.testing.assert_array_equal(
            r_args[1], cv2.resize(left, (32, 32), interpolation=cv2.INTER_AREA)
        )

        self.assertEqual(res.disp.shape, (h, w))
        self.assertEqual(res.right_disp.shape, res.disp.shape)
        self.assertEqual(res.right_disp.dtype, np.float32)
        self.assertEqual(res.right_valid.dtype, bool)
        self.assertEqual(res.right_valid.shape, res.disp.shape)
        np.testing.assert_allclose(res.disp, 16.0)
        np.testing.assert_allclose(res.right_disp, 16.0)
        self.assertTrue(bool(res.valid.all()))
        self.assertTrue(bool(res.right_valid.all()))
        self.assertEqual(res.meta["lr_scale"], 0.5)
        self.assertEqual(res.meta["work_size"], [64, 64])
        self.assertEqual(res.meta["lr_work_size"], [32, 32])
        self.assertEqual(res.meta["lr_effective_scale"], [0.5, 0.5])
        # 右目量程按实际缩放换算：32 个 work px 只需 16 个 LR px（16 的倍数）
        self.assertEqual(res.meta["lr_num_disparities"], 16)
        self.assertIn("lr_restore", res.meta)

    def test_scale_and_lr_scale_compose_with_restore_division(self):
        h, w = 64, 64
        zeros = np.zeros((h, w), np.uint8)
        cfg = SgbmConfig(num_disparities=16, scale=0.5, lr_scale=0.5)
        # work 32x32、LR 16x16；4 LR px -> 8 work px -> 原图 16 px
        raw_l = np.full((32, 32), 8 * 16, np.int16)
        raw_r = np.full((16, 16), -4 * 16, np.int16)
        m = _matcher_with_raw(cfg, raw_l, raw_r)
        res = m.compute(zeros, zeros)

        np.testing.assert_allclose(res.disp, 16.0)
        np.testing.assert_allclose(res.right_disp, 16.0)
        self.assertTrue(bool(res.valid.all()))
        self.assertTrue(bool(res.right_valid.all()))
        self.assertEqual(res.meta["work_size"], [32, 32])
        self.assertEqual(res.meta["lr_work_size"], [16, 16])
        self.assertEqual(res.meta["lr_effective_scale"], [0.5, 0.5])
        self.assertEqual(res.meta["lr_num_disparities"], 16)
        self.assertEqual(m.right_matcher.compute.call_args.args[0].shape, (16, 16))

    def test_roi_with_lr_scale_places_right_outputs_in_full_frame(self):
        h, w = 32, 64
        zeros = np.zeros((h, w), np.uint8)
        # ROI x=[16,48)、cw=32；work 32x32；LR 16x16
        cfg = SgbmConfig(num_disparities=32, lr_scale=0.5, roi_xywh="0.25,0,0.5,1")
        raw_l = np.full((32, 32), 12 * 16, np.int16)
        raw_r = np.full((16, 16), -6 * 16, np.int16)
        m = _matcher_with_raw(cfg, raw_l, raw_r)
        res = m.compute(zeros, zeros)

        exp_disp = np.zeros((h, w), np.float32)
        exp_valid = np.zeros((h, w), bool)
        exp_disp[:, 16:48] = 12.0
        exp_valid[:, 16:48] = True
        np.testing.assert_allclose(res.disp, exp_disp)
        np.testing.assert_allclose(res.right_disp, exp_disp)
        np.testing.assert_array_equal(res.valid, exp_valid)
        np.testing.assert_array_equal(res.right_valid, exp_valid)
        self.assertEqual(res.meta["lr_work_size"], [16, 16])

    def test_right_valid_range_is_in_work_pixels_after_scaling(self):
        h, w = 64, 64
        zeros = np.zeros((h, w), np.uint8)
        raw_l = np.full((h, w), 16, np.int16)  # 左目 1 px，合法
        cases = [
            (-6 * 16, True, 12.0),   # d_lr=6 -> work 12 < 16，合法
            (-10 * 16, False, 0.0),  # d_lr=10 < 16 但 work 20 >= 16，按 work 量程判无效
            (-16 * 16, False, 0.0),  # work 32 >= num_disparities -> 无效
            (0, False, 0.0),  # raw_r 非负 -> 无效
        ]
        for raw_val, expect_valid, expect_disp in cases:
            with self.subTest(raw_val=raw_val):
                raw_r = np.full((32, 32), raw_val, np.int16)
                m = _matcher_with_raw(
                    SgbmConfig(num_disparities=16, lr_scale=0.5), raw_l, raw_r
                )
                res = m.compute(zeros, zeros)
                self.assertEqual(bool(res.right_valid.all()), expect_valid)
                np.testing.assert_allclose(res.right_disp, expect_disp)

    def test_right_valid_uses_left_num_disparities_with_adapted_lr_range(self):
        h, w = 64, 64
        zeros = np.zeros((h, w), np.uint8)
        raw_l = np.full((h, w), 16, np.int16)
        # 左目 N=32、work 64、LR 32 -> 右目自适应量程 16 LR px（= 32 work px）
        cases = [
            (-15 * 16, True, 30.0),   # work 30 < 32，合法
            (-16 * 16, False, 0.0),   # work 32 == 32，无效
            (-20 * 16, False, 0.0),   # 即使 mock 超出右目 N_lr，work 40 >= 32 仍无效
        ]
        for raw_val, expect_valid, expect_disp in cases:
            with self.subTest(raw_val=raw_val):
                raw_r = np.full((32, 32), raw_val, np.int16)
                m = _matcher_with_raw(
                    SgbmConfig(num_disparities=32, lr_scale=0.5), raw_l, raw_r
                )
                res = m.compute(zeros, zeros)
                self.assertEqual(res.meta["lr_num_disparities"], 16)
                self.assertEqual(bool(res.right_valid.all()), expect_valid)
                np.testing.assert_allclose(res.right_disp, expect_disp)


class LrScaleSizeBoundaryTest(unittest.TestCase):
    def test_lr_size_clamps_to_16_and_never_upscales(self):
        m = SGBMMatcher(SgbmConfig(lr_scale=0.5), compute_right=False)
        self.assertEqual(m._lr_size(64, 48), (32, 24))
        self.assertEqual(m._lr_size(32, 32), (16, 16))
        self.assertEqual(m._lr_size(20, 20), (16, 16))
        self.assertEqual(m._lr_size(16, 16), (16, 16))
        self.assertEqual(m._lr_size(12, 12), (12, 12))
        self.assertEqual(m._lr_size(12, 30), (12, 16))

    def test_lr_right_num_disparities_rounding(self):
        # 覆盖左目 N 个 work px 所需的 LR 量程：16 倍数、最小 16、不超过 N
        self.assertEqual(SGBMMatcher._round_lr_num_disparities(48.0, 96), 48)
        self.assertEqual(SGBMMatcher._round_lr_num_disparities(49.0, 96), 64)
        self.assertEqual(SGBMMatcher._round_lr_num_disparities(1.0, 96), 16)
        self.assertEqual(SGBMMatcher._round_lr_num_disparities(200.0, 96), 96)

    def test_tiny_images_compute_without_crash(self):
        cases = [
            # h, w, lr_shape, 有效缩放(lr/work), 右目全图视差(1 LR px 换算后)
            (12, 12, (12, 12), 1.0, 1.0),
            (16, 16, (16, 16), 1.0, 1.0),
            (20, 20, (16, 16), 0.8, 1.25),
        ]
        for h, w, (lw, lh), eff, exp_disp in cases:
            with self.subTest(h=h, w=w):
                raw_l = np.full((h, w), 16, np.int16)  # 左目 1 px
                raw_r = np.full((lh, lw), -16, np.int16)  # LR 1 px
                m = _matcher_with_raw(
                    SgbmConfig(num_disparities=16, lr_scale=0.5), raw_l, raw_r
                )
                zeros = np.zeros((h, w), np.uint8)
                res = m.compute(zeros, zeros)
                self.assertEqual(res.disp.shape, (h, w))
                self.assertEqual(res.right_disp.shape, (h, w))
                self.assertEqual(res.right_disp.dtype, np.float32)
                self.assertEqual(res.right_valid.dtype, bool)
                self.assertEqual(res.meta["lr_work_size"], [lw, lh])
                self.assertEqual(res.meta["lr_num_disparities"], 16)
                self.assertAlmostEqual(res.meta["lr_effective_scale"][0], eff, places=6)
                self.assertAlmostEqual(res.meta["lr_effective_scale"][1], eff, places=6)
                np.testing.assert_allclose(res.right_disp, exp_disp)
                self.assertTrue(bool(res.right_valid.all()))


class LrScaleWlsTest(unittest.TestCase):
    @unittest.skipUnless(hasattr(cv2, "ximgproc"), "opencv-contrib 不可用")
    def test_wls_right_guide_upsampled_and_scaled_to_work(self):
        h, w = 32, 32
        zeros = np.zeros((h, w), np.uint8)
        cfg = SgbmConfig(num_disparities=32, lr_scale=0.5, postprocess="wls")
        raw_l = np.full((h, w), 12 * 16, np.int16)
        lr = (-np.arange(1, 17, dtype=np.int16) * 16)[None, :].repeat(16, axis=0)
        m = _matcher_with_raw(cfg, raw_l, lr)
        with patch.object(cv2.ximgproc, "createDisparityWLSFilter") as factory:
            factory.return_value.filter.return_value = np.full((h, w), 12 * 16, np.int16)
            res = m.compute(zeros, zeros)

        self.assertTrue(res.meta["used_wls"])
        self.assertEqual(res.meta["lr_scale"], 0.5)
        self.assertEqual(res.meta["lr_num_disparities"], 16)
        self.assertIn("lr_wls_right", res.meta)
        call = factory.return_value.filter.call_args
        np.testing.assert_array_equal(call.args[0], raw_l)
        np.testing.assert_array_equal(call.args[1], zeros)
        self.assertIsNone(call.args[2])
        guide = call.args[3]
        self.assertEqual(guide.shape, (h, w))
        self.assertEqual(guide.dtype, np.int16)
        expected_lr = np.repeat(np.repeat(lr, 2, axis=0), 2, axis=1)
        expected_guide = np.rint(expected_lr.astype(np.float32) * 2.0).astype(np.int16)
        np.testing.assert_array_equal(guide, expected_guide)
        np.testing.assert_allclose(res.disp, 12.0)
        self.assertEqual(res.right_disp.shape, (h, w))

    @unittest.skipUnless(hasattr(cv2, "ximgproc"), "opencv-contrib 不可用")
    def test_lr_scale_with_wls_postprocess_runs(self):
        left, right = _shifted_texture_pair()
        m = SGBMMatcher(SgbmConfig(num_disparities=32, lr_scale=0.5, postprocess="wls"))
        res = m.compute(left, right)
        self.assertTrue(res.meta.get("used_wls"))
        self.assertEqual(res.meta["lr_scale"], 0.5)
        self.assertIn("lr_wls_right", res.meta)
        self.assertEqual(res.disp.shape, left.shape[:2])
        self.assertEqual(res.right_disp.shape, left.shape[:2])
        self.assertEqual(res.right_disp.dtype, np.float32)
        self.assertEqual(res.right_valid.dtype, bool)

    @unittest.skipUnless(hasattr(cv2, "ximgproc"), "opencv-contrib 不可用")
    def test_lr_scale_with_median_postprocess_runs(self):
        left, right = _shifted_texture_pair()
        m = SGBMMatcher(
            SgbmConfig(num_disparities=32, lr_scale=0.5, postprocess="median", subpixel=False)
        )
        res = m.compute(left, right)
        self.assertEqual(res.meta["postprocess"], "median")
        self.assertEqual(res.meta["lr_scale"], 0.5)
        self.assertEqual(res.disp.shape, left.shape[:2])
        self.assertEqual(res.right_disp.shape, left.shape[:2])
        self.assertEqual(res.right_disp.dtype, np.float32)
        self.assertEqual(res.right_valid.dtype, bool)


def _shifted_texture_pair(width: int = 200, height: int = 120, shift: int = 24, seed: int = 3):
    """左图/右图来自同一纹理平移 shift 像素，真实视差恒为 shift。"""
    rng = np.random.default_rng(seed)
    tex = rng.integers(0, 256, (height, width + shift), dtype=np.uint8)
    tex = cv2.GaussianBlur(tex, (3, 3), 0)
    return tex[:, :width], tex[:, shift : shift + width]


@unittest.skipUnless(hasattr(cv2, "ximgproc"), "opencv-contrib 不可用")
class LrScaleIntegrationTest(unittest.TestCase):
    def test_half_lr_scale_feeds_lr_consistency(self):
        left, right = _shifted_texture_pair()
        m = SGBMMatcher(SgbmConfig(num_disparities=32, lr_scale=0.5, subpixel=False))
        res = m.compute(left, right)
        self.assertEqual(res.right_disp.shape, res.disp.shape)
        self.assertEqual(res.right_disp.dtype, np.float32)
        self.assertEqual(res.right_valid.dtype, bool)
        self.assertTrue(bool(np.all(res.right_disp[res.right_valid] > 0)))
        self.assertTrue(bool(np.all(res.right_disp[~res.right_valid] == 0)))
        self.assertEqual(res.meta["lr_work_size"], [100, 60])
        self.assertEqual(res.meta["lr_effective_scale"], [0.5, 0.5])
        self.assertEqual(res.meta["lr_num_disparities"], 16)

        ok, evaluated, available = FuseRouter(lr_max_diff=1.5).lr_consistent(
            res.disp, res.valid, res.right_disp, res.right_valid
        )
        self.assertTrue(available)
        self.assertEqual(ok.shape, res.disp.shape)
        self.assertEqual(ok.dtype, bool)
        self.assertGreater(int(ok.sum()), 500)
        self.assertAlmostEqual(float(np.median(res.disp[ok])), 24.0, delta=1.5)
        self.assertAlmostEqual(
            float(np.median(res.right_disp[res.right_valid])), 24.0, delta=1.5
        )

    def test_half_scale_and_half_lr_scale_still_consistent(self):
        left, right = _shifted_texture_pair()
        m = SGBMMatcher(
            SgbmConfig(num_disparities=32, scale=0.5, lr_scale=0.5, subpixel=False)
        )
        res = m.compute(left, right)
        self.assertEqual(res.right_disp.shape, res.disp.shape)
        self.assertEqual(res.right_disp.dtype, np.float32)
        self.assertEqual(res.right_valid.dtype, bool)
        self.assertEqual(res.meta["work_size"], [100, 60])
        self.assertEqual(res.meta["lr_work_size"], [50, 30])
        self.assertEqual(res.meta["lr_effective_scale"], [0.5, 0.5])
        self.assertEqual(res.meta["lr_num_disparities"], 16)

        ok, evaluated, available = FuseRouter(lr_max_diff=2.0).lr_consistent(
            res.disp, res.valid, res.right_disp, res.right_valid
        )
        self.assertTrue(available)
        self.assertGreater(int(ok.sum()), 300)
        self.assertAlmostEqual(float(np.median(res.disp[ok])), 24.0, delta=2.0)
        self.assertAlmostEqual(
            float(np.median(res.right_disp[res.right_valid])), 24.0, delta=2.0
        )

    def test_lr_right_num_disparities_tracks_actual_rounded_lr_size(self):
        # 335*0.5=167.5 -> round=168；32*168/335=16.05 -> 向上取 32，而非初始预估 16
        m = SGBMMatcher(SgbmConfig(num_disparities=32, lr_scale=0.5, subpixel=False))
        self.assertEqual(m._lr_right_num_disparities, 16)
        left, right = _shifted_texture_pair(width=335, height=120)
        res = m.compute(left, right)
        self.assertEqual(res.meta["lr_work_size"], [168, 60])
        self.assertEqual(res.meta["lr_num_disparities"], 32)
        self.assertEqual(m._lr_right_num_disparities, 32)
        self.assertEqual(m._lr_right_base.getNumDisparities(), 32)
        self.assertEqual(res.right_disp.shape, res.disp.shape)
        self.assertIsNotNone(m.right_matcher)


if __name__ == "__main__":
    unittest.main()
