"""用旧路径的运算顺序逐字节核对 SGBM 还原；只使用合成输入。"""
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from pc.stereo.sgbm import SGBMMatcher
from shared.config import SgbmConfig


def _reference_restore(small, small_valid, geo):
    """参考路径始终分配整图：resize 前清零无效像素、按实际 sx 还原、最后清无效值。"""
    size = (geo.cw, geo.ch)
    sx = geo.scale if geo.sx is None else geo.sx
    disp = small.astype(np.float32)
    if disp.shape[::-1] != size:
        src = disp.copy()
        src[~small_valid] = 0.0
        disp = cv2.resize(src, size, interpolation=cv2.INTER_LINEAR) / sx
        valid = cv2.resize(small_valid.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST).astype(bool)
    else:
        valid = small_valid.astype(bool)
    valid &= np.isfinite(disp) & (disp > 0.0)
    disp[~valid] = 0.0
    full = np.zeros((geo.full_h, geo.full_w), np.float32)
    mask = np.zeros(full.shape, bool)
    roi = np.s_[geo.y0:geo.y0 + geo.ch, geo.x0:geo.x0 + geo.cw]
    full[roi], mask[roi] = disp, valid
    return full, mask


class SgbmEquivalenceTest(unittest.TestCase):
    def assert_image_exact(self, actual, expected):
        self.assertEqual(actual.shape, expected.shape)
        self.assertEqual(actual.dtype, expected.dtype)
        self.assertTrue(actual.flags.c_contiguous)
        np.testing.assert_array_equal(actual.view(np.uint8), expected.view(np.uint8))

    def test_penalties_auto_follow_block_size(self):
        for block_size in (3, 5, 7):
            with self.subTest(block_size=block_size):
                m = SGBMMatcher(SgbmConfig(num_disparities=16, block_size=block_size))
                self.assertEqual(m.cfg.p1, 0)
                self.assertEqual(m.cfg.p2, 0)
                self.assertEqual(m.matcher.getP1(), 8 * block_size * block_size)
                self.assertEqual(m.matcher.getP2(), 32 * block_size * block_size)

    def test_restore_matches_reference_without_mutating_work_images(self):
        rng = np.random.default_rng(47)
        image = np.zeros((29, 59), np.uint8)
        crop = "0.2,0.15,0.6,0.7"
        # 末例虽设置了 scale，工作尺寸舍入后未变，旧路径此时不除 scale。
        for scale, roi in [(1.0, ""), (1.0, crop), (0.6, "0,0,1,1"), (0.6, crop), (0.999, "")]:
            with self.subTest(scale=scale, roi=roi):
                m = SGBMMatcher(SgbmConfig(num_disparities=16, scale=scale, roi_xywh=roi))
                geo = m._geometry(*image.shape)
                work, _ = m._prepare(image, image, geo)
                disp = np.asfortranarray(rng.normal(2.5, 3.0, work.shape), dtype=np.float32)
                disp[0, :5] = [np.nan, np.inf, -np.inf, -0.0, 0.0]
                valid = np.asfortranarray(rng.random(work.shape) > 0.3)
                disp.flags.writeable = valid.flags.writeable = False
                expected = _reference_restore(disp, valid, geo)
                actual = m._restore(disp, valid, geo)
                for out, ref, src in zip(actual, expected, (disp, valid)):
                    self.assert_image_exact(out, ref)
                    self.assertFalse(np.shares_memory(out, src))

    def test_fixed_point_both_eyes_all_codes_and_frame_ownership(self):
        # 覆盖 int16 极值、0、右目严格上界以及可表示的所有 1/16 px 视差。
        raw = np.arange(-32768, 32768, dtype=np.int32).astype(np.int16).reshape(256, 256)
        left = np.zeros(raw.shape, np.uint8)
        right = np.full(raw.shape, 7, np.uint8)
        m = SGBMMatcher(SgbmConfig(num_disparities=16))
        m.matcher, m.right_matcher = Mock(), Mock()
        m.matcher.compute.return_value = m.right_matcher.compute.return_value = raw
        disp = raw.astype(np.float32) / 16.0
        valid = np.isfinite(disp) & (disp > 0.0)
        rd = -raw.astype(np.float32) / 16.0
        rv = (raw < 0) & (rd > 0.0) & (rd < m.cfg.num_disparities)
        disp[~valid] = rd[~rv] = 0.0

        first = m.compute(left, right)
        # 模拟匹配器跨帧复用同一块原始输出缓冲。
        raw.fill(0)
        second = m.compute(left, right)
        for attr, ref in zip(("disp", "valid", "right_disp", "right_valid"), (disp, valid, rd, rv)):
            old, new = getattr(first, attr), getattr(second, attr)
            self.assert_image_exact(old, ref)
            self.assertFalse(new.any())
            self.assertFalse(np.shares_memory(old, new))
        for matcher, pair in [(m.matcher, (left, right)), (m.right_matcher, (right, left))]:
            self.assertEqual(matcher.compute.call_count, 2)
            for img, ref in zip(matcher.compute.call_args.args, pair):
                np.testing.assert_array_equal(img, ref)

    @unittest.skipUnless(hasattr(cv2, "ximgproc"), "opencv-contrib 不可用")
    def test_wls_pixel_and_fixed_point_units(self):
        image = np.zeros((2, 4), np.uint8)
        raw = np.full(image.shape, 4 * 16, np.int16)
        pixels = np.array([[np.nan, -1.0, -0.0, 0.0], [0.0625, 2.125, 4.25, 7.0]], np.float32)
        valid = pixels > 0.0
        expected = np.where(valid, pixels, 0.0)
        m = SGBMMatcher(SgbmConfig(num_disparities=16, postprocess="wls"))
        m.matcher, m.right_matcher = Mock(), Mock()
        m.matcher.compute.return_value = raw
        m.right_matcher.compute.return_value = -raw
        with patch.object(cv2.ximgproc, "createDisparityWLSFilter") as factory:
            # 输出契约：浮点输出按像素单位；整数输出（CV_16S 等）按 1/16 px。
            for label, make_filtered in (
                ("float_px", lambda: pixels.astype(np.float32)),
                ("int16_1_16", lambda: np.rint(np.nan_to_num(pixels, nan=0.0) * 16.0).astype(np.int16)),
            ):
                with self.subTest(output=label):
                    filtered = make_filtered()
                    filtered.flags.writeable = False
                    factory.return_value.filter.return_value = filtered
                    result = m.compute(image, image)
                    self.assertTrue(result.meta["used_wls"])
                    self.assert_image_exact(result.disp, expected)
                    self.assert_image_exact(result.valid, valid)


if __name__ == "__main__":
    unittest.main()
