"""审计修复回归测试（SGBM/学习型/校正/融合/检测/时域/亚像素边界）。"""
from __future__ import annotations

import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import cv2
import numpy as np

import pc.rectify.rectifier as rectifier_mod
from pc.detect.base import Detection
from pc.detect.color import ColorBlobDetector, NullDetector
from pc.detect.factory import build_detector
from pc.detect.yolo import DetectorUnavailable, YoloDetector
from pc.fuse.router import FuseRouter, FusedDisparity
from pc.rectify.rectifier import Rectifier, measure_epipolar_residual
from pc.stereo.base import DisparityResult
from pc.stereo.learned import (
    LearnedMatcherUnavailable,
    OnnxDisparityMatcher,
    _unpack_disparity_output,
    _validate_input_size,
    build_learned_matcher,
)
from pc.stereo.sgbm import SGBMMatcher, auto_num_disparities
from pc.stereo.subpixel import refine_disparity_subpixel
from pc.temporal.filter import TemporalDisparityFilter
from shared.config import DetectConfig, SgbmConfig
from tests.helpers import make_fake_calib


def _shifted_pair(seed: int = 123, h: int = 160, w: int = 240, d: int = 40):
    rng = np.random.default_rng(seed)
    left = rng.integers(0, 256, (h, w), dtype=np.uint8)
    right = np.zeros_like(left)
    if d >= 0:
        right[:, : w - d] = left[:, d:]
    else:
        right[:, -d:] = left[:, : w + d]
    return left, right


class SgbmFixTests(unittest.TestCase):
    def test_auto_num_disparities_bounds_and_finite(self):
        base = dict(min_depth_m=0.5, focal_px=530.0, baseline_m=0.083, max_disparities=256, scale=1.0)
        for key, bad in [
            ("max_disparities", 32),
            ("max_disparities", 100),
            ("max_disparities", 0),
            ("max_disparities", True),
            ("max_disparities", 64.5),
            ("min_depth_m", float("nan")),
            ("min_depth_m", float("inf")),
            ("min_depth_m", 0.0),
            ("focal_px", float("nan")),
            ("focal_px", 0.0),
            ("baseline_m", float("inf")),
            ("baseline_m", -0.1),
            ("scale", 0.0),
            ("scale", 1.5),
            ("scale", float("nan")),
        ]:
            args = dict(base)
            args[key] = bad
            with self.subTest(key=key, bad=bad), self.assertRaises((ValueError, TypeError)):
                auto_num_disparities(
                    args["min_depth_m"], args["focal_px"], args["baseline_m"],
                    args["max_disparities"], scale=args["scale"],
                )
        self.assertEqual(auto_num_disparities(0.5, 530.0, 0.083, 256), 96)
        self.assertEqual(auto_num_disparities(0.5, 530.0, 0.083, 256, scale=0.5), 48)

    def test_unknown_mode_rejected(self):
        cfg = SgbmConfig(num_disparities=16)
        cfg.mode = "bogus"
        with self.assertRaises(ValueError) as cm:
            SGBMMatcher(cfg)
        self.assertIn("mode", str(cm.exception))

    def test_roi_scale_uses_actual_effective_scale_and_meta(self):
        m = SGBMMatcher(SgbmConfig(num_disparities=64, scale=0.25, roi_xywh="0,0,0.09,0.09"))
        geo = m._geometry(240, 640)
        self.assertEqual((geo.cw, geo.ch), (58, 22))
        self.assertAlmostEqual(geo.sx, 16.0 / 58.0)
        self.assertAlmostEqual(geo.sy, 16.0 / 22.0)
        left = np.zeros((240, 640), np.uint8)
        work, _ = m._prepare(left, left.copy(), geo)
        self.assertEqual(work.shape, (16, 16))
        m.matcher, m.right_matcher = Mock(), Mock()
        m.matcher.compute.return_value = np.full((16, 16), 64, np.int16)   # 4 work px
        m.right_matcher.compute.return_value = np.full((16, 16), -64, np.int16)
        res = m.compute(left, left.copy())
        self.assertAlmostEqual(float(res.meta["effective_scale"][0]), 16.0 / 58.0)
        self.assertAlmostEqual(float(res.meta["effective_scale"][1]), 16.0 / 22.0)
        self.assertAlmostEqual(float(res.meta["full_disparity_range"][0]), 0.0)
        self.assertAlmostEqual(float(res.meta["full_disparity_range"][1]), 64.0 / (16.0 / 58.0))
        self.assertEqual(res.meta["min_disparity"], 0)
        roi = np.s_[geo.y0: geo.y0 + geo.ch, geo.x0: geo.x0 + geo.cw]
        vals = res.disp[roi][res.valid[roi]]
        self.assertGreater(vals.size, 0)
        # 实际缩放 58/16，4 work px 应还原为 14.5 px，而不是 16 px 或 4/0.25=16。
        np.testing.assert_allclose(vals, 4.0 / (16.0 / 58.0), rtol=1e-6)
        self.assertTrue(np.all(res.right_valid[roi]))

    def test_restore_zeroes_invalid_before_resize(self):
        m = SGBMMatcher(SgbmConfig(num_disparities=16, scale=0.5))
        geo = m._geometry(40, 40)
        self.assertEqual((geo.cw, geo.ch), (40, 40))
        small = np.ones((20, 20), np.float32)
        small[0, 0] = -1.0
        sv = np.ones((20, 20), bool)
        sv[0, 0] = False
        before = small.copy()
        out, valid = m._restore(small, sv, geo)
        src = small.copy()
        src[~sv] = 0.0
        exp = cv2.resize(src, (40, 40), interpolation=cv2.INTER_LINEAR) / geo.sx
        ev = cv2.resize(sv.astype(np.uint8), (40, 40), interpolation=cv2.INTER_NEAREST).astype(bool)
        ev &= np.isfinite(exp) & (exp > 0.0)
        exp[~ev] = 0.0
        np.testing.assert_array_equal(out, exp)
        np.testing.assert_array_equal(valid, ev)
        np.testing.assert_array_equal(small, before)
        self.assertEqual(float(out[0, 0]), 0.0)
        self.assertTrue(np.all(out >= 0.0))

    def test_min_disparity_effective_ranges_with_real_sgbm(self):
        left, _ = _shifted_pair()
        for md in (-16, 0, 16):
            with self.subTest(md=md):
                m = SGBMMatcher(SgbmConfig(min_disparity=md, num_disparities=64))
                res = m.compute(left, _shifted_pair(d=40)[1])
                self.assertGreater(float(res.valid.mean()), 0.5)
                self.assertGreater(float(res.right_valid.mean()), 0.5)
                dl = res.disp[res.valid]
                rd = res.right_disp[res.right_valid]
                self.assertAlmostEqual(float(np.median(dl)), 40.0, delta=0.25)
                self.assertAlmostEqual(float(np.median(rd)), 40.0, delta=0.25)
                # 正视差有效范围 [md, md+N)；md>0 时旧实现哨兵 md-1=15 曾被判有效。
                self.assertTrue(np.all(dl >= max(md, 0)))
                self.assertTrue(np.all(dl < md + 64))
                # md=-16 时旧实现把右目哨兵 48 判有效；md=16 时上界是 80 而非 64。
                self.assertTrue(np.all(rd >= max(md, 0)))
                self.assertTrue(np.all(rd < md + 64))
                self.assertLess(float(rd.max()), 41.0)
                self.assertEqual(res.meta["min_disparity"], md)
                self.assertAlmostEqual(
                    float(res.meta["full_disparity_range"][0]), float(md), places=6
                )
                self.assertAlmostEqual(
                    float(res.meta["full_disparity_range"][1]), float(md + 64), places=6
                )

    def test_right_raw_for_wls_clips_int16_overflow(self):
        m = SGBMMatcher(SgbmConfig(num_disparities=64))
        raw_r = np.array([[32767, -32768, 100, -100]], np.int16)
        up = m._right_raw_for_wls(raw_r, work_w=8, work_h=2, lr_w=4)
        self.assertEqual(up.dtype, np.int16)
        self.assertEqual(up.shape, (2, 8))
        self.assertEqual(int(up.max()), 32767)
        self.assertEqual(int(up.min()), -32768)
        self.assertEqual(int(up[0, -1]), -200)

    def test_min_disparity_guard_rejects_invalid_ranges(self):
        base = np.zeros((8, 8), np.uint8)
        cfg = SgbmConfig(min_disparity=0, num_disparities=64, scale=0.5)
        cfg.min_disparity = 4  # 绕过构造校验，模拟运行期被修改
        m = SGBMMatcher(cfg)
        with self.assertRaises(ValueError):
            m.compute(base, base)
        cfg2 = SgbmConfig(min_disparity=-16, num_disparities=64)
        cfg2.min_disparity = -64
        m2 = SGBMMatcher(cfg2)
        with self.assertRaises(ValueError):
            m2.compute(base, base)

    def test_min_disparity_out_of_positive_range_sentinels_excluded(self):
        left, _ = _shifted_pair()
        # md=16, 真实 d=12 落在搜索窗左侧：左目哨兵 15 不能当有效视差。
        res = SGBMMatcher(SgbmConfig(min_disparity=16, num_disparities=64)).compute(
            left, _shifted_pair(d=12)[1]
        )
        self.assertTrue(np.all(res.disp[res.valid] >= 16.0))
        # md=-16, 真实 d=-8 为非正视差（下游按无效处理）：不得把右目哨兵 48 当有效。
        res = SGBMMatcher(SgbmConfig(min_disparity=-16, num_disparities=64)).compute(
            left, _shifted_pair(d=-8)[1]
        )
        self.assertEqual(int(res.valid.sum()), 0)
        self.assertEqual(int(res.right_valid.sum()), 0)

    def test_right_valid_enforces_min_disparity_for_custom_right_matcher(self):
        # 自定义/合成 right_matcher 可能返回 (-16*md, 0) 的 raw_r；右目有效范围
        # 必须与左目及 WLS 一致为 [md, md+N)，不能把 rd<md 的像素判为有效。
        image = np.zeros((4, 4), np.uint8)
        md, nd = 16, 16
        cases_i16 = [
            (-16 * md, True),
            (-16 * md + 1, False),
            (-16 * md - 1, True),
            (-16 * (md + nd), False),
        ]
        for raw_r_value, expected in cases_i16:
            with self.subTest(kind='int16', raw_r=raw_r_value):
                m = SGBMMatcher(SgbmConfig(min_disparity=md, num_disparities=nd))
                m.matcher, m.right_matcher = Mock(), Mock()
                m.matcher.compute.return_value = np.full((4, 4), 16 * md, np.int16)
                m.right_matcher.compute.return_value = np.full((4, 4), raw_r_value, np.int16)
                res = m.compute(image, image)
                self.assertTrue(np.all(res.valid))
                self.assertEqual(bool(res.right_valid[0, 0]), expected)
        for raw_r_value, expected in [
            (-float(16 * md), True),
            (-float(16 * md) + 1.0, False),
            (-float(16 * md) - 1.0, True),
            (-float(16 * (md + nd)), False),
        ]:
            with self.subTest(kind='float32', raw_r=raw_r_value):
                m = SGBMMatcher(SgbmConfig(min_disparity=md, num_disparities=nd))
                m.matcher, m.right_matcher = Mock(), Mock()
                m.matcher.compute.return_value = np.full((4, 4), float(16 * md), np.float32)
                m.right_matcher.compute.return_value = np.full((4, 4), raw_r_value, np.float32)
                res = m.compute(image, image)
                self.assertTrue(np.all(res.valid))
                self.assertEqual(bool(res.right_valid[0, 0]), expected)

    @unittest.skipUnless(hasattr(cv2, "ximgproc"), "opencv-contrib 不可用")
    def test_wls_dtype_contract_small_disparity_and_saturation(self):
        image = np.zeros((2, 4), np.uint8)
        m = SGBMMatcher(SgbmConfig(num_disparities=16, postprocess="wls"))
        m.matcher, m.right_matcher = Mock(), Mock()
        with patch.object(cv2.ximgproc, "createDisparityWLSFilter") as factory:
            # 全图仅 1/16 px 视差：整数 WLS 输出 1 必须按 1/16 px 解释，而不是 1 px。
            m.matcher.compute.return_value = np.ones((2, 4), np.int16)
            m.right_matcher.compute.return_value = -np.ones((2, 4), np.int16)
            factory.return_value.filter.return_value = np.ones((2, 4), np.int16)
            res = m.compute(image, image)
            self.assertTrue(res.meta["used_wls"])
            self.assertEqual(res.meta["wls_units"], "1/16")
            self.assertTrue(np.all(res.valid))
            np.testing.assert_array_equal(res.disp, np.full((2, 4), 0.0625, np.float32))

            # 饱和/越界值（32767 -> 2047.9 px）必须被过滤，不能进入有效视差。
            m.matcher.compute.return_value = np.full((2, 4), 16, np.int16)
            m.right_matcher.compute.return_value = np.full((2, 4), -16, np.int16)
            filtered = np.array([[32767, 16, 0, -16], [64, 32767, 16, 15]], np.int16)
            factory.return_value.filter.return_value = filtered
            res = m.compute(image, image)
            expected = np.array([[0, 1, 0, 0], [4, 0, 1, 0.9375]], np.float32)
            expected_valid = expected > 0.0
            np.testing.assert_array_equal(res.disp, expected)
            np.testing.assert_array_equal(res.valid, expected_valid)

            # 浮点 WLS 输出按像素单位，且同样做有限性/量程过滤。
            filtered_px = np.array(
                [[2.5, 0.0625, -1.0, 20.0], [np.nan, 0.0, 16.0, 15.5]], np.float32
            )
            factory.return_value.filter.return_value = filtered_px
            res = m.compute(image, image)
            self.assertEqual(res.meta["wls_units"], "px")
            expected = np.array(
                [[2.5, 0.0625, 0.0, 0.0], [0.0, 0.0, 0.0, 15.5]], np.float32
            )
            np.testing.assert_array_equal(res.disp, expected)
            np.testing.assert_array_equal(res.valid, expected > 0.0)


class LearnedFixTests(unittest.TestCase):
    def _fake_ort(self, out, shapes):
        class Session:
            def __init__(self, path, providers=None):
                self.providers = list(providers or [])

            def get_inputs(self):
                return [NS(name="input")]

            def get_providers(self):
                return list(self.providers)

            def run(self, outputs, feeds):
                shapes.append(np.asarray(feeds["input"]).shape)
                return [out]

        return NS(get_available_providers=lambda: ["CPUExecutionProvider"], InferenceSession=Session)

    def test_unpack_and_input_size_validation(self):
        pred = np.arange(12, dtype=np.float32).reshape(3, 4)
        pred24 = np.arange(24, dtype=np.float32).reshape(2, 1, 3, 4)
        for shape in [(3, 4), (1, 3, 4), (1, 1, 3, 4), (2, 1, 3, 4)]:
            if shape == (2, 1, 3, 4):
                arr, expected = pred24, pred24[0, 0]
            else:
                arr, expected = pred.reshape(shape), pred
            np.testing.assert_array_equal(_unpack_disparity_output(arr), expected)
        for shape in [(3, 4, 1), (3, 3, 4), (4, 8, 1), (2, 3, 4, 8), (1, 1, 3, 4, 1)]:
            with self.subTest(shape=shape), self.assertRaises(LearnedMatcherUnavailable):
                _unpack_disparity_output(np.zeros(shape, np.float32))
        self.assertIsNone(_validate_input_size(None))
        self.assertEqual(_validate_input_size((6, 4)), (6, 4))
        for bad in [(0, 4), (6,), (6, 4, 1), (True, 4), ("6", 4), 640]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                _validate_input_size(bad)

    def test_output_scale_uses_output_width_not_input_width(self):
        with tempfile.TemporaryDirectory() as td:
            model = Path(td) / "m.onnx"
            model.write_bytes(b"x")
            shapes: list = []
            fake = self._fake_ort(np.ones((1, 1, 2, 3), np.float32), shapes)
            with patch.dict(sys.modules, {"onnxruntime": fake}):
                m = OnnxDisparityMatcher(str(model), input_size=(6, 4), max_disp=192.0, provider="cpu")
                left = np.zeros((4, 8, 3), np.uint8)
                res = m.compute(left, left.copy())
            self.assertEqual(shapes, [(2, 3, 4, 6)])
            self.assertEqual(res.meta["input_size"], [6, 4])
            self.assertEqual(res.meta["output_size"], [3, 2])
            # 输出宽 3 -> 原图宽 8：倍率 8/3；旧实现误用 in_w=6（8/6）。
            np.testing.assert_allclose(res.disp, np.float32(8.0 / 3.0), rtol=1e-6)
            self.assertTrue(res.valid.all())
            self.assertEqual(res.source, "learned")

            # concat 模式批形状 1x6xHxW。
            shapes.clear()
            fake2 = self._fake_ort(np.ones((1, 1, 2, 3), np.float32), shapes)
            with patch.dict(sys.modules, {"onnxruntime": fake2}):
                m2 = OnnxDisparityMatcher(
                    str(model), input_size=(6, 4), input_mode="concat", provider="cpu"
                )
                m2.compute(left, left.copy())
            self.assertEqual(shapes, [(1, 6, 4, 6)])

    def test_constructor_and_compute_input_validation(self):
        with tempfile.TemporaryDirectory() as td:
            model = Path(td) / "m.onnx"
            model.write_bytes(b"x")
            shapes: list = []
            fake = self._fake_ort(np.ones((1, 1, 2, 3), np.float32), shapes)
            for kwargs in [
                dict(max_disp=float("nan")),
                dict(max_disp=0.0),
                dict(input_mode="triple"),
                dict(mean=(0.0, 0.0, 0.0), std=(0.0, 1.0, 1.0)),
                dict(std=(1.0, float("nan"), 1.0)),
            ]:
                with self.subTest(kwargs=kwargs):
                    with patch.dict(sys.modules, {"onnxruntime": fake}), self.assertRaises(ValueError):
                        OnnxDisparityMatcher(str(model), provider="cpu", **kwargs)
            with patch.dict(sys.modules, {"onnxruntime": fake}):
                with self.assertRaises(LearnedMatcherUnavailable):
                    OnnxDisparityMatcher(str(Path(td) / "missing.onnx"), provider="cpu")
                m = OnnxDisparityMatcher(str(model), input_size=(6, 4), max_disp=192.0, provider="cpu")
                good = np.zeros((4, 8, 3), np.uint8)
                for left, right in [
                    (np.zeros((4, 8), np.uint8), np.zeros((4, 8), np.uint8)),
                    (np.zeros((4, 8, 1), np.uint8), np.zeros((4, 8, 1), np.uint8)),
                    (good.astype(np.float32), good.astype(np.float32)),
                    (good, np.zeros((5, 8, 3), np.uint8)),
                ]:
                    with self.subTest(left=left.shape, dtype=left.dtype), self.assertRaises(ValueError):
                        m.compute(left, right)
            # 缺 onnxruntime 明确报 LearnedMatcherUnavailable。
            with patch.dict(sys.modules, {"onnxruntime": None}):
                with self.assertRaises(LearnedMatcherUnavailable):
                    OnnxDisparityMatcher(str(model), provider="cpu")
            # build_learned_matcher 解析 WxH 并传递 max_disp=num_disparities。
            with patch.dict(sys.modules, {"onnxruntime": fake}):
                cfg = SgbmConfig(
                    learned_backend="onnx", learned_model=str(model),
                    learned_provider="cpu", learned_input_size="6x4", num_disparities=96,
                )
                built = build_learned_matcher(cfg)
                self.assertIsInstance(built, OnnxDisparityMatcher)
                self.assertEqual(built.input_size, (6, 4))
                self.assertEqual(built.max_disp, 96.0)
                cfg.learned_input_size = "bad"
                with self.assertRaises(ValueError):
                    build_learned_matcher(cfg)


class RectifierFixTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.calib = make_fake_calib(48, 32, fx=50.0, baseline=0.1)
        cls.rect = Rectifier(cls.calib)

    def test_rectifier_calib_validation(self):
        good = dict(image_size=(48, 32), focal_px=50.0, baseline_m=0.1, cx=23.5, cy=15.5)
        for key, bad in [
            ("image_size", (48,)),
            ("image_size", (0, 32)),
            ("image_size", (48, 32.0)),
            ("image_size", (True, 32)),
            ("focal_px", float("nan")),
            ("focal_px", 0.0),
            ("baseline_m", float("inf")),
            ("baseline_m", -0.1),
            ("cx", float("nan")),
            ("cy", float("inf")),
        ]:
            args = dict(good)
            args[key] = bad
            with self.subTest(key=key, bad=bad), self.assertRaises(ValueError):
                Rectifier(NS(**args))

    def test_rectify_image_validation(self):
        good = np.zeros((32, 48, 3), np.uint8)
        out = self.rect.rectify_left(good)
        self.assertEqual(out.shape, good.shape)
        self.assertEqual(out.dtype, np.uint8)
        for bad in [
            np.zeros((32, 48), np.uint8),
            np.zeros((32, 48, 1), np.uint8),
            np.zeros((32, 48, 4), np.uint8),
            np.zeros((32, 48, 3), np.float32),
            np.zeros((16, 16, 3), np.uint8),
        ]:
            with self.subTest(shape=bad.shape, dtype=bad.dtype), self.assertRaises(ValueError):
                self.rect.rectify_left(bad)
        with self.assertRaises(TypeError):
            self.rect.rectify_right("not-an-array")

    def test_reproject_disparity_nonfinite_and_shape(self):
        disp = np.zeros((32, 48), np.float32)
        disp[5, 7] = 1.0
        disp[6, 7] = np.inf
        disp[7, 7] = 0.0
        disp[8, 7] = -2.0
        disp[9, 7] = np.nan
        out = self.rect.reproject_disparity(disp)
        self.assertEqual(out.shape, (32, 48, 3))
        self.assertEqual(out.dtype, np.float32)
        # disp=1 -> Z=f*B=5；cx=23.5, cy=15.5, f=50
        np.testing.assert_allclose(out[5, 7], [
            (7 - 23.5) * 5.0 / 50.0, (5 - 15.5) * 5.0 / 50.0, 5.0
        ], rtol=1e-6)
        for r in (6, 7, 8, 9):
            self.assertTrue(np.all(np.isnan(out[r, 7])), msg=f"row {r}")
        # +inf 视差不得产生有限 Z=0 原点，必须为 nan。
        self.assertFalse(np.any(np.isfinite(out[6, 7])))
        with self.assertRaises(ValueError):
            self.rect.reproject_disparity(np.zeros((31, 48), np.float32))
        with self.assertRaises(ValueError):
            self.rect.reproject_disparity(np.zeros((32, 48, 1), np.float32))
        with self.assertRaises(TypeError):
            self.rect.reproject_disparity(np.zeros((32, 48), np.complex64))
        with self.assertRaises(TypeError):
            self.rect.reproject_disparity([[0.0] * 48] * 32)

    def test_epipolar_residual_validation_and_empty_schema(self):
        empty = {"n_matches": 0, "median_abs_dy_px": None, "p90_abs_dy_px": None, "median_dx_px": None}
        self.assertEqual(measure_epipolar_residual(np.zeros((32, 48), np.uint8), np.zeros((32, 48), np.uint8)), empty)
        for kwargs in [
            dict(max_features=0), dict(max_features=-1), dict(max_features=True), dict(max_features=1.5),
            dict(min_dx=-0.1), dict(min_dx=float("nan")), dict(min_dx=float("inf")), dict(min_dx=True),
        ]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                measure_epipolar_residual(np.zeros((32, 48), np.uint8), np.zeros((32, 48), np.uint8), **kwargs)
        for left, right in [
            (np.zeros((32, 48, 4), np.uint8), np.zeros((32, 48, 4), np.uint8)),
            (np.zeros((32, 48), np.float32), np.zeros((32, 48), np.float32)),
            (np.zeros((32, 48), np.uint8), np.zeros((31, 48), np.uint8)),
            (np.zeros((0, 48), np.uint8), np.zeros((0, 48), np.uint8)),
        ]:
            with self.subTest(shape=left.shape, dtype=left.dtype), self.assertRaises(ValueError):
                measure_epipolar_residual(left, right)
        with self.assertRaises(TypeError):
            measure_epipolar_residual("x", np.zeros((32, 48), np.uint8))

    def test_epipolar_residual_min_dx_is_strict_greater(self):
        empty = {"n_matches": 0, "median_abs_dy_px": None, "p90_abs_dy_px": None, "median_dx_px": None}
        left = np.zeros((32, 48), np.uint8)
        kps_l = [NS(pt=(10.0 + 5.0 * i, 20.0 + i)) for i in range(12)]
        kps_r = [NS(pt=(10.0 + 5.0 * i - (2.0 if i < 6 else 3.0), 20.0 + i + (0.5 if i % 2 else -0.5))) for i in range(12)]
        desc = np.ones((12, 32), np.uint8)
        orb = Mock()
        orb.detectAndCompute.side_effect = [(kps_l, desc), (kps_r, desc)] * 3
        bf = Mock()
        bf.match.return_value = [NS(queryIdx=i, trainIdx=i) for i in range(12)]
        with patch.object(rectifier_mod.cv2, "ORB_create", return_value=orb), \
                patch.object(rectifier_mod.cv2, "BFMatcher", return_value=bf):
            # dx==2.0 在 min_dx=2.0 时必须被舍弃（旧实现 dx<min_dx 会保留）。
            kept = measure_epipolar_residual(left, left, min_dx=2.0)
            self.assertEqual(kept["n_matches"], 6)
            self.assertAlmostEqual(kept["median_dx_px"], 3.0)
            self.assertAlmostEqual(kept["median_abs_dy_px"], 0.5)
            self.assertAlmostEqual(kept["p90_abs_dy_px"], 0.5)
            all_kept = measure_epipolar_residual(left, left, min_dx=1.5)
            self.assertEqual(all_kept["n_matches"], 12)
            self.assertAlmostEqual(all_kept["median_dx_px"], 2.5)
            dropped = measure_epipolar_residual(left, left, min_dx=4.0)
            self.assertEqual(dropped, empty)


class RouterAndBaseFixTests(unittest.TestCase):
    def test_disparity_result_valid_normalization_and_coverage(self):
        disp = np.ones((4, 5), np.float32)
        r = DisparityResult(disp=disp, valid=np.ones((4, 5), np.uint8))
        self.assertEqual(r.valid.dtype, np.bool_)
        self.assertTrue(r.valid.all())
        self.assertEqual(r.coverage, 1.0)
        # 0/2 等非 0/1 数值：bool 归一化后按非零计数，coverage 不超过 1。
        r2 = DisparityResult(disp=disp, valid=np.full((4, 5), 2, np.int16))
        self.assertEqual(r2.valid.dtype, np.bool_)
        self.assertEqual(r2.coverage, 1.0)
        self.assertEqual(DisparityResult(np.zeros((0, 5), np.float32), np.zeros((0, 5), bool)).coverage, 0.0)
        with self.assertRaises(TypeError):
            DisparityResult(disp=[[0.0] * 5] * 4, valid=np.ones((4, 5), bool))
        with self.assertRaises(ValueError):
            DisparityResult(disp=disp, valid=np.ones((4, 4), bool))
        with self.assertRaises(ValueError):
            DisparityResult(disp=disp, valid=np.ones((4, 5), bool), right_disp=disp)
        with self.assertRaises(ValueError):
            DisparityResult(
                disp=disp, valid=np.ones((4, 5), bool),
                right_disp=np.ones((4, 5), np.float32), right_valid=np.ones((4, 4), bool),
            )
        fd = FusedDisparity(
            disp=disp, valid=np.full((4, 5), 2, np.uint8), source=np.ones((4, 5), np.uint8)
        )
        self.assertEqual(fd.valid.dtype, np.bool_)
        self.assertEqual(fd.coverage, 1.0)
        self.assertEqual(fd.source_coverage(1), 1.0)
        empty_fd = FusedDisparity(
            np.zeros((0, 5), np.float32), np.zeros((0, 5), np.uint8), np.zeros((0, 5), np.uint8)
        )
        self.assertEqual(empty_fd.coverage, 0.0)
        self.assertEqual(empty_fd.source_coverage(1), 0.0)
        with self.assertRaises(ValueError):
            FusedDisparity(disp, np.ones((4, 4), bool), np.ones((4, 5), np.uint8))

    def test_router_threshold_validation_and_entry_types(self):
        for kwargs in [
            dict(lr_max_diff=float("nan")), dict(lr_max_diff=-1.0), dict(lr_max_diff=float("inf")),
            dict(texture_threshold=float("nan")), dict(texture_threshold=-0.1), dict(texture_threshold=float("inf")),
        ]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                FuseRouter(**kwargs)
        self.assertEqual(FuseRouter(lr_max_diff=0.0, texture_threshold=0.0).lr_max_diff, 0.0)
        router = FuseRouter()
        disp = np.ones((8, 8), np.float32)
        sgbm = DisparityResult(disp=disp, valid=np.ones((8, 8), bool))
        with self.assertRaises(TypeError):
            router.fuse(np.zeros((8, 8), np.float32), None, None)
        # 变异后的 valid 非 bool：入口应归一化成 bool，行为与 bool 一致。
        sgbm.valid = np.full((8, 8), 2, np.uint8)
        out = router.fuse(sgbm, None, None)
        self.assertEqual(out.valid.dtype, np.bool_)
        self.assertTrue(out.valid.all())
        self.assertEqual(out.coverage, 1.0)
        self.assertTrue(np.all(out.source == 1))
        # 形状不一致 / 非 ndarray 输入。
        bad_learned = DisparityResult(disp=np.ones((4, 8), np.float32), valid=np.ones((4, 8), bool))
        with self.assertRaises(ValueError):
            router.fuse(DisparityResult(disp=disp, valid=np.ones((8, 8), bool)), bad_learned, None)
        with self.assertRaises(TypeError):
            router.fuse(sgbm, None, "not-array")
        textured = FuseRouter(texture_threshold=1.0)
        with self.assertRaises(TypeError):
            textured.fuse(sgbm, None, None)
        with self.assertRaises(ValueError):
            textured.fuse(sgbm, None, np.zeros((4, 8, 3), np.uint8))

    def test_router_empty_frame_stats_are_zero(self):
        disp = np.zeros((0, 8), np.float32)
        valid = np.zeros((0, 8), bool)
        src = np.zeros((0, 8), np.uint8)
        sgbm = DisparityResult(disp=disp, valid=valid, source=src)
        out = FuseRouter().fuse(sgbm, None, None)
        self.assertEqual(out.disp.shape, (0, 8))
        self.assertEqual(out.valid.shape, (0, 8))
        self.assertEqual(out.source.shape, (0, 8))
        for key in ("lr_evaluated_px", "lr_rejected_px", "low_texture_rejected_px",
                    "sgbm_accepted_px", "learned_valid_px", "learned_used_px",
                    "learned_overlap_px"):
            self.assertEqual(out.stats[key], 0, msg=key)
        for key in ("sgbm_share", "learned_share", "coverage"):
            self.assertEqual(float(out.stats[key]), 0.0, msg=key)
        self.assertFalse(out.stats["learned_present"])
        self.assertNotIn("learned_stats", out.stats)


class DetectFixTests(unittest.TestCase):
    def test_detection_clipped_validation_and_extra_copy(self):
        d = Detection("person", (-5.0, -3.0, 100.0, 200.0), 0.9, {"track": 1, "nested": {"a": 1}})
        c = d.clipped(30, 20)
        self.assertEqual(c.bbox_xyxy, (0.0, 0.0, 29.0, 19.0))
        self.assertEqual(c.class_name, "person")
        self.assertIsNot(c.extra, d.extra)
        c.extra["track"] = 7
        self.assertEqual(d.extra["track"], 1)
        for w, h in [(0, 20), (30, 0), (-1, 20), (30, -1), (True, 20), (30, 1.5), ("30", 20)]:
            with self.subTest(w=w, h=h), self.assertRaises(ValueError):
                d.clipped(w, h)
        d.bbox_xyxy = (float("nan"), 0.0, 1.0, 1.0)
        with self.assertRaises(ValueError):
            d.clipped(30, 20)
        for kwargs in [dict(bbox_xyxy=(0.0, 0.0, float("nan"), 1.0)), dict(confidence=float("inf"))]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                Detection("x", kwargs.get("bbox_xyxy", (0.0, 0.0, 1.0, 1.0)), kwargs.get("confidence", 0.5))

    def test_color_entry_type_and_channels(self):
        det = ColorBlobDetector()
        with self.assertRaises(TypeError):
            det.detect("not-array")
        with self.assertRaises(ValueError):
            det.detect(np.zeros((20, 20, 2), np.uint8))

    def test_yolo_wrapper_clipping_names_and_validation(self):
        class _T:
            def __init__(self, arr):
                self.arr = np.asarray(arr)
            def cpu(self):
                return self
            def numpy(self):
                return self.arr

        boxes = NS(
            xyxy=_T([[-5, -3, 100, 200], [5, 6, 8, 9]]),
            conf=_T([0.9, 0.4]),
            cls=_T([0, 2]),
        )
        state = {"model": None}

        class FakeYOLO:
            names = {0: "person", 2: "car"}
            raise_on_init = False

            def __init__(self, path):
                if self.raise_on_init:
                    raise RuntimeError("corrupt weights")
                self.path = path
                self.predict_calls = []
                state["model"] = self
                self.names = type(self).names
                self.result_names = self.names
                self.boxes = boxes
                self.return_empty = False

            def predict(self, bgr, **kwargs):
                self.predict_calls.append((bgr.shape, kwargs))
                if self.return_empty:
                    return []
                return [NS(boxes=self.boxes, names=self.result_names)]

        with tempfile.TemporaryDirectory() as td:
            model = Path(td) / "m.pt"
            model.write_bytes(b"weights")
            fake_ultra = NS(YOLO=FakeYOLO)
            with patch.dict(sys.modules, {"ultralytics": fake_ultra}):
                det = build_detector(NS(
                    backend="  YOLO ", model_path=str(model), conf=0.4, imgsz=320,
                    classes="0, 2", device="cpu", every=1,
                ))
                self.assertIsInstance(det, YoloDetector)
                img = np.zeros((20, 30, 3), np.uint8)
                out = det.detect(img)
                self.assertEqual([(d.class_name, d.bbox_xyxy) for d in out], [
                    ("person", (0.0, 0.0, 29.0, 19.0)),
                    ("car", (5.0, 6.0, 8.0, 9.0)),
                ])
                self.assertIsInstance(out[0], Detection)
                shape, kwargs = det.model.predict_calls[-1]
                self.assertEqual(shape, (20, 30, 3))
                self.assertEqual(kwargs["classes"], [0, 2])
                self.assertEqual(kwargs["imgsz"], 320)
                self.assertEqual(kwargs["conf"], 0.4)
                self.assertEqual(kwargs["device"], "cpu")
                # 空图直接返回 []，不调用模型。
                det.model.predict_calls.clear()
                self.assertEqual(det.detect(np.zeros((0, 20, 3), np.uint8)), [])
                self.assertEqual(det.model.predict_calls, [])
                for bad in [
                    "x", np.zeros((20, 30), np.uint8), np.zeros((20, 30, 4), np.uint8),
                    np.zeros((20, 30, 3), np.float32),
                ]:
                    with self.subTest(shape=getattr(bad, "shape", None)), self.assertRaises((TypeError, ValueError)):
                        det.detect(bad)
                # 模型 names 缺失/结果 names 缺失 -> DetectorUnavailable。
                FakeYOLO.names = None
                det2 = YoloDetector(str(model), 0.4, 320, None, "cpu")
                with self.assertRaises(DetectorUnavailable):
                    det2.detect(img)
                FakeYOLO.names = {0: "person", 2: "car"}
                # 推理结果为空列表。
                det.model.return_empty = True
                self.assertEqual(det.detect(img), [])
                det.model.return_empty = False
                # 参数校验。
                for kwargs in [
                    dict(conf=1.5), dict(conf=-0.1), dict(conf=float("nan")),
                    dict(imgsz=0), dict(imgsz=True), dict(imgsz=320.5),
                    dict(classes=[-1]), dict(classes=["0"]), dict(classes=[True]),
                ]:
                    with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                        YoloDetector(str(model), kwargs.get("conf", 0.4), kwargs.get("imgsz", 320),
                                     kwargs.get("classes"), "cpu")
                with self.assertRaises(DetectorUnavailable):
                    YoloDetector("", 0.4, 320, None, "cpu")
                with self.assertRaises(DetectorUnavailable):
                    YoloDetector(str(Path(td) / "missing.pt"), 0.4, 320, None, "cpu")
                with self.assertRaises(DetectorUnavailable):
                    YoloDetector(td, 0.4, 320, None, "cpu")
                # 损坏权重：显式 yolo 抛 DetectorUnavailable；auto 回退 ColorBlobDetector 并打印原因。
                FakeYOLO.raise_on_init = True
                with self.assertRaises(DetectorUnavailable):
                    YoloDetector(str(model), 0.4, 320, None, "cpu")
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    fallback = build_detector(NS(
                        backend="auto", model_path=str(model), conf=0.4, imgsz=320,
                        classes=None, device="cpu", every=1,
                    ))
                self.assertIsInstance(fallback, ColorBlobDetector)
                self.assertIn("ColorBlobDetector", buf.getvalue())
                FakeYOLO.raise_on_init = False
                # classes 解析与 backend 校验。
                for classes in ("0, x", "-1", "0,-2"):
                    with self.subTest(classes=classes), self.assertRaises(ValueError):
                        build_detector(NS(
                            backend="yolo", model_path=str(model), conf=0.4, imgsz=320,
                            classes=classes, device="cpu", every=1,
                        ))
                with self.assertRaises(ValueError):
                    build_detector(NS(backend="bogus", model_path="", conf=0.4, imgsz=320,
                                      classes=None, device="cpu", every=1))
                self.assertIsInstance(build_detector(NS(
                    backend="none", model_path="", conf=0.4, imgsz=320,
                    classes=None, device="cpu", every=1,
                )), NullDetector)


class TemporalFixTests(unittest.TestCase):
    def test_0d_full_sequence_and_source(self):
        f = TemporalDisparityFilter(alpha=0.5, warmup_frames=2, max_gap=1, jump_reset_px=1.5, hold_frames=1)
        r0 = f.update(np.array(4.0, np.float32), np.array(True), np.array(1, np.uint8), pair_id=0)
        self.assertFalse(r0.warm)
        self.assertEqual(r0.frames, 1)
        self.assertEqual(r0.disp.shape, ())
        self.assertIsInstance(r0.disp, np.ndarray)
        self.assertEqual(r0.valid.shape, ())
        self.assertEqual(r0.valid.dtype, np.bool_)
        self.assertEqual(r0.source.shape, ())
        self.assertEqual(float(r0.disp), 4.0)
        self.assertEqual(int(r0.source), 1)
        # 帧 1：预热完成；视差 4 -> 8 跳变 >1.5，直接采用新值。
        r1 = f.update(np.array(8.0, np.float32), np.array(True), np.array(1, np.uint8), pair_id=1)
        self.assertTrue(r1.warm)
        self.assertEqual(r1.frames, 2)
        self.assertEqual(float(r1.disp), 8.0)
        self.assertEqual(r1.changed_px, 1)
        self.assertEqual(r1.smoothed_px, 0)
        self.assertEqual(r1.filled_px, 0)
        # 帧 2：当前无效 -> hold 上一帧；source 沿用上一帧。
        r2 = f.update(np.array(0.0, np.float32), np.array(False), np.array(0, np.uint8), pair_id=2)
        self.assertTrue(r2.valid)
        self.assertEqual(float(r2.disp), 8.0)
        self.assertEqual(int(r2.source), 1)
        self.assertEqual(r2.filled_px, 1)
        self.assertEqual(r2.changed_px, 0)
        # 帧 3：连续空洞超过 hold_frames=1 -> 失效归零。
        r3 = f.update(np.array(0.0, np.float32), np.array(False), np.array(0, np.uint8), pair_id=3)
        self.assertFalse(r3.valid)
        self.assertEqual(float(r3.disp), 0.0)
        self.assertEqual(int(r3.source), 0)
        self.assertEqual(r3.filled_px, 0)
        # 帧 4：恢复有效。
        r4 = f.update(np.array(20.0, np.float32), np.array(True), np.array(3, np.uint8), pair_id=4)
        self.assertTrue(r4.valid)
        self.assertEqual(float(r4.disp), 20.0)
        self.assertEqual(int(r4.source), 3)
        # reset 后 warmup 重新计时。
        f.reset()
        r5 = f.update(np.array(5.0, np.float32), np.array(True), None, pair_id=10)
        self.assertFalse(r5.warm)
        self.assertEqual(r5.frames, 1)
        self.assertEqual(float(r5.disp), 5.0)
        self.assertIsNone(r5.source)
        # source=None 下的 hold 也不崩。
        r6 = f.update(np.array(0.0, np.float32), np.array(False), None, pair_id=11)
        self.assertTrue(r6.valid)
        self.assertEqual(float(r6.disp), 5.0)
        self.assertIsNone(r6.source)

    def test_ndim_absdiff_fallback_matches_numpy(self):
        for shape in [(6,), (2, 2, 3), (2, 2, 2, 2)]:
            with self.subTest(shape=shape):
                f = TemporalDisparityFilter(alpha=0.25, warmup_frames=1, max_gap=1, jump_reset_px=10.0, hold_frames=1)
                d0 = np.full(shape, 2.0, np.float32)
                v0 = np.ones(shape, bool)
                s0 = np.full(shape, 1, np.uint8)
                r0 = f.update(d0, v0, s0, pair_id=0)
                self.assertTrue(r0.warm)
                np.testing.assert_array_equal(r0.disp, d0)
                np.testing.assert_array_equal(r0.source, s0)
                d1 = np.full(shape, 6.0, np.float32)
                v1 = np.ones(shape, bool)
                s1 = np.full(shape, 2, np.uint8)
                r1 = f.update(d1, v1, s1, pair_id=1)
                expected = (0.25 * d1 + 0.75 * d0).astype(np.float32)
                np.testing.assert_array_equal(r1.disp, expected)
                self.assertTrue(r1.valid.all())
                np.testing.assert_array_equal(r1.source, s1)
                self.assertEqual(r1.smoothed_px, int(d1.size))
                self.assertEqual(r1.changed_px, 0)
                # 全无效帧沿用上一帧。
                r2 = f.update(np.zeros(shape, np.float32), np.zeros(shape, bool), np.zeros(shape, np.uint8), pair_id=2)
                self.assertTrue(r2.valid.all())
                np.testing.assert_array_equal(r2.disp, r1.disp)
                np.testing.assert_array_equal(r2.source, s1)
                self.assertEqual(r2.filled_px, int(d1.size))
                self.assertEqual(r2.smoothed_px, 0)

    def test_shape_change_raises_without_mutating_state(self):
        f = TemporalDisparityFilter(alpha=0.5, warmup_frames=2, max_gap=1, hold_frames=1)
        f.update(np.ones((4, 4), np.float32), np.ones((4, 4), bool), pair_id=0)
        before = (f._frames, f._prev_disp.copy(), f._last_pair_id)
        with self.assertRaises(ValueError) as cm:
            f.update(np.ones((5, 5), np.float32), np.ones((5, 5), bool), pair_id=1)
        self.assertIn("形状变化", str(cm.exception))
        self.assertEqual(f._frames, before[0])
        np.testing.assert_array_equal(f._prev_disp, before[1])
        self.assertEqual(f._last_pair_id, before[2])
        # 同 shape 可继续；reset 后可用新 shape。
        r = f.update(np.full((4, 4), 2.0, np.float32), np.ones((4, 4), bool), pair_id=1)
        self.assertEqual(r.frames, 2)
        f.reset()
        r2 = f.update(np.ones((5, 5), np.float32), np.ones((5, 5), bool), pair_id=2)
        self.assertEqual(r2.frames, 1)
        self.assertEqual(r2.disp.shape, (5, 5))


class SubpixelValidFixTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7)
        self.left = rng.integers(0, 256, (24, 32), dtype=np.uint8)
        self.right = rng.integers(0, 256, (24, 32), dtype=np.uint8)
        self.disp = rng.uniform(0.0, 8.0, (24, 32)).astype(np.float32)

    def _bytes(self, out):
        self.assertEqual(out.dtype, np.float32)
        self.assertEqual(out.shape, self.disp.shape)
        return out.tobytes()

    def test_scalar_valid_matches_explicit_bool_mask(self):
        full_true = np.ones(self.disp.shape, bool)
        full_false = np.zeros(self.disp.shape, bool)
        ref_true = refine_disparity_subpixel(self.left, self.right, self.disp, full_true)
        ref_false = refine_disparity_subpixel(self.left, self.right, self.disp, full_false)
        self.assertTrue(np.all(ref_false == 0.0))
        for valid in [True, np.bool_(True), np.array(True), 1, 2]:
            with self.subTest(valid=valid):
                out = refine_disparity_subpixel(self.left, self.right, self.disp, valid)
                self.assertEqual(self._bytes(out), ref_true.tobytes())
        for valid in [False, np.bool_(False), np.array(False), 0]:
            with self.subTest(valid=valid):
                out = refine_disparity_subpixel(self.left, self.right, self.disp, valid)
                self.assertEqual(self._bytes(out), ref_false.tobytes())

    def test_broadcast_mask_matches_explicit_full_mask(self):
        row = (np.arange(self.disp.shape[1]) % 2 == 0)[None, :]
        col = (np.arange(self.disp.shape[0]) % 3 != 0)[:, None]
        for mask in (row, col):
            with self.subTest(shape=mask.shape):
                full = np.broadcast_to(mask, self.disp.shape)
                out = refine_disparity_subpixel(self.left, self.right, self.disp, mask)
                ref = refine_disparity_subpixel(self.left, self.right, self.disp, full)
                self.assertEqual(self._bytes(out), ref.tobytes())
        with self.assertRaises(ValueError):
            refine_disparity_subpixel(self.left, self.right, self.disp, np.ones((3, 4), bool))


if __name__ == "__main__":
    unittest.main()
