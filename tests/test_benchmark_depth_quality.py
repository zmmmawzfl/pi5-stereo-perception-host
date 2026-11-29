"""小型离线检查：真值可见性、定分母和 WLS 拒绝假回退。"""
import io
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from types import SimpleNamespace as NS
from unittest.mock import patch

import cv2
import numpy as np

from pc.calib.calibrate import rotate_image
from pc.rectify.rectifier import Rectifier
from shared.config import load_config
from tests.helpers import make_fake_calib
from tools import benchmark_depth_quality as lab


class TestDepthQuality(unittest.TestCase):
    def test_dropping_bad_pixels_or_filling_occlusion_cannot_buy_good_coverage(self):
        # x=0 出界，x=1 天空，x=3 遮挡；其余 4 个像素有双目真值。
        gt = NS(disp=np.array([[1, 0, 1, 1, 1, 1, 1]], np.float32),
                depth=np.array([[4, np.inf, 4, 4, 4, 4, 4]], np.float32),
                valid=np.array([[0, 0, 1, 0, 1, 1, 1]], bool),
                instances=np.array([[-1, -2, -1, -1, 0, 0, 0]], np.int16))
        regions, unsupported = lab._truth_regions(gt)
        visible = regions["visible"]
        for name, x in [("occluded", 3), ("outside_right", 0), ("no_surface_gt", 1)]:
            self.assertEqual(np.flatnonzero(unsupported[name]).tolist(), [x])
        # 四个可见误差恰为 0、1、3、4 px；阈值用 > 而非 >=。
        disp = np.array([[0, 0, 1, 1, 2, 4, 5]], np.float32)
        depth = 4 / np.maximum(disp, 1)
        baseline = lab.Prediction(disp, depth, visible.copy())
        candidate = lab.Prediction(disp, depth, np.array([[0, 0, 1, 1, 1, 0, 0]], bool))
        b, c = (lab._score(gt, p, visible) for p in [baseline, candidate])
        self.assertEqual((b["bad1_rate"], b["bad3_rate"]), (0.5, 0.25))
        self.assertLess(c["mae_px"], b["mae_px"])  # 看起来更好，只是扔了两点
        self.assertEqual((b["coverage"], c["coverage"], c["good1_of_gt"]), (1, 0.5, 0.5))
        self.assertEqual(c["good1_of_gt"], b["good1_of_gt"])
        self.assertTrue(np.any(candidate.valid & unsupported["occluded"]))  # 这次填洞不获奖
        comp = lab._compare(gt, visible, baseline, candidate)
        self.assertEqual((comp["common_px"], comp["gained_px"], comp["lost_px"]), (2, 0, 2))
        self.assertEqual(comp["baseline"], comp["candidate"])
        empty = lab._score(gt, candidate, np.zeros_like(visible))
        self.assertIsNone(empty["coverage"])
        self.assertIsNone(empty["mae_px"])

    def test_rotated_q90_input_preserves_repeatable_rectified_geometry(self):
        calib = make_fake_calib(160, 96, fx=88)
        calib.meta["rotation_deg"] = 90
        gt, raw = lab._render(calib, "occluders", 11, 90)
        _, again = lab._render(calib, "occluders", 11, 90)
        rectifier = Rectifier(lab._identity_remap(calib))
        for a, b in zip(raw, again):
            self.assertEqual(a.shape[:2], (160, 96))
            np.testing.assert_array_equal(a, b)
        rect = [rotate_image(x, 90) for x in raw]
        for a, b in zip(rectifier.rectify(*rect), rect):
            np.testing.assert_array_equal(a, b)  # 合成路径没有重复变换 GT 坐标
        scored, unsupported = lab._truth_regions(gt)
        visible = scored["visible"]
        # 真值用 float64 光线求交后单独舍入 d、Z 为 float32，反算允许一个 float32 ULP。
        np.testing.assert_allclose(gt.disp[visible], calib.focal_px * calib.baseline_m / gt.depth[visible],
                                   rtol=np.finfo(np.float32).eps, atol=0)
        self.assertTrue(all(np.any(m) for m in [*scored.values(), *unsupported.values()]))
        classes = np.stack([visible, *unsupported.values()])
        self.assertTrue((classes.sum(axis=0) == 1).all())
        np.testing.assert_array_equal(scored["ground"] | scored["objects"], visible)

    @unittest.skipUnless(hasattr(getattr(cv2, "ximgproc", None), "createRightMatcher"), "需要 opencv-contrib")
    def test_pc640_production_path_not_single_matcher(self):
        c = load_config(lab.PRESET)
        calib = make_fake_calib(160, 96, fx=88)
        c = replace(c, camera=replace(c.camera, width=160, height=96))
        configs = {n: replace(c, sgbm=replace(c.sgbm, **lab.VARIANTS[n])) for n in ["baseline", "median3"]}
        with redirect_stdout(io.StringIO()):
            eff, native, rows = lab._quality(configs, calib, ["desk"], 19)
        self.assertEqual(eff["num_disparities"], 64)  # 夹具 f/B 触发真实 auto-range，而非手写 80/96
        self.assertTrue(eff["subpixel"])
        self.assertEqual(native["median3"]["after_first_process"], native["baseline"]["cold"])
        b, m = (v["visible"] for v in rows["desk"]["variants"].values())
        comp = rows["desk"]["variants"]["median3"]["paired_visible_vs_baseline"]
        self.assertGreater(comp["common_px"], 0)
        self.assertEqual((b["valid_px"], m["valid_px"]),
                         (comp["common_px"] + comp["lost_px"], comp["common_px"] + comp["gained_px"]))

    def test_report_cannot_escape_into_a_different_runs_tree(self):
        other = lab.ROOT / "tests/runs/v4-quality-lab/not-written.json"
        with redirect_stderr(io.StringIO()), patch.object(lab, "_quality", side_effect=AssertionError):
            with self.assertRaises(SystemExit) as caught:
                lab.main(["--out", str(other)])
        self.assertEqual(caught.exception.code, 2)

    def test_reject_silent_fallback_and_separate_replay_timing(self):
        frame = NS(fused=NS(stats={"lr_available": False}), sgbm=NS(meta={"used_wls": False}))
        with self.assertRaisesRegex(ValueError, "双向"):
            lab._check_mode("baseline", frame)
        frame.fused.stats["lr_available"] = True
        with self.assertRaisesRegex(ValueError, "WLS 未实际执行"):
            lab._check_mode("wls", frame)
        pixels = np.zeros((4, 8, 3), np.uint8)
        replay = [(NS(pair_id=i), pixels, pixels) for i in [13, 7, 25]]
        cfg = NS(camera=NS(width=8, height=4))
        with patch.object(lab, "PairReplay", return_value=replay), patch.object(lab, "StereoPipeline") as pipe:
            pipe.return_value.process.return_value = frame
            timing = lab._replay_timing({"baseline": cfg, "median3": cfg}, None, "fixture", 2, 1, 2)
        self.assertEqual(pipe.return_value.process.call_count, 2 * (1 + 2 * 2))
        self.assertEqual(timing["pair_ids"], [13, 7])
        for stats in timing["variants"].values():
            self.assertEqual(stats["count"], 4)
            self.assertAlmostEqual(stats["mean_ms"] * stats["process_fps"], 1000)
            self.assertNotIn("mae_px", stats)


if __name__ == "__main__":
    unittest.main()
