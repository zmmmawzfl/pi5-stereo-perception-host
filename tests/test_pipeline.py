import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from pc.depth.pointcloud import colored_pointcloud, write_ply
from pc.pipeline import StereoPipeline
from pc.stereo.sgbm import auto_num_disparities
from pc.validate.metrics import coverage_report, object_error_rows
from shared.config import load_config
from tests.helpers import get_cached_calib, make_scene


class TestPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.calib = get_cached_calib()
        cls.cfg = load_config()
        cls.scene = make_scene()
        cls.pipeline = StereoPipeline(cls.cfg, cls.calib)
        cls.render = cls.scene.render(seed=8)
        cls.result = cls.pipeline.process(cls.render.left, cls.render.right)

    def test_objects_and_contract(self):
        res = self.result
        self.assertEqual(len(res.objects), 3)
        self.assertEqual(res.fused.stats["policy"], "sgbm_priority_no_average")
        self.assertIn("sgbm", res.timings_ms)
        self.assertIn("total", res.timings_ms)
        payload = res.object_json()
        self.assertEqual(len(payload["objects"]), 3)
        for obj in payload["objects"]:
            self.assertEqual(len(obj["center_3d"]), 3)
            self.assertIn(obj["depth_source"], ("sgbm", "learned", "mixed", "unknown"))

    def test_motion_is_off_by_default(self):
        self.assertIsNone(self.result.motion)
        self.assertNotIn("motion", self.result.object_json())
        self.assertNotIn("motion", self.result.timings_ms)

    def test_temporal_is_off_by_default(self):
        self.assertIsNone(self.result.temporal)
        self.assertNotIn("temporal", self.result.object_json())
        self.assertNotIn("temporal", self.result.timings_ms)
        self.assertNotIn("temporal", self.result.fused.stats)

    def test_motion_can_be_enabled_without_changing_depth(self):
        cfg = load_config(None, {"motion.enabled": True, "motion.warmup_frames": 2})
        p = StereoPipeline(cfg, self.calib)
        for i in range(3):
            res = p.process(self.render.left, self.render.right, pair_id=i)
        self.assertIsNotNone(res.motion)
        self.assertTrue(res.motion.warm)
        self.assertEqual(res.motion.boxes, [])
        self.assertIn("motion", res.timings_ms)
        payload = res.object_json()
        self.assertIsNotNone(payload["motion"])
        self.assertIn("changed_ratio", payload["motion"])

    def test_temporal_can_be_enabled_without_changing_static_depth(self):
        cfg = load_config(
            None,
            {"temporal.enabled": True, "temporal.warmup_frames": 2, "temporal.hold_frames": 0},
        )
        p = StereoPipeline(cfg, self.calib)
        for i in range(3):
            res = p.process(self.render.left, self.render.right, pair_id=i)
        self.assertIsNotNone(res.temporal)
        self.assertTrue(res.temporal.warm)
        self.assertEqual(res.temporal.frames, 3)
        self.assertIn("temporal", res.timings_ms)
        self.assertIn("temporal", res.fused.stats)
        self.assertIn("coverage_before_temporal", res.fused.stats)
        payload = res.object_json()
        self.assertIsNotNone(payload["temporal"])
        self.assertEqual(payload["temporal"]["frames"], 3)
        np.testing.assert_allclose(res.depth, self.result.depth)

    def test_fuse_texture_gate_is_opt_in(self):
        self.assertIsNone(self.pipeline.router.texture_threshold)
        cfg = load_config(None, {"sgbm.fuse_texture_gate": True, "sgbm.texture_threshold": 4.0})
        p = StereoPipeline(cfg, self.calib)
        self.assertEqual(p.router.texture_threshold, 4.0)

    def test_min_depth_expands_disparity_range(self):
        # 默认 96 只够测到 ~1 m；配了 min_depth_m 就按 f*B/Z 自动放宽
        self.assertEqual(self.pipeline.sgbm.cfg.num_disparities, self.cfg.sgbm.num_disparities)
        cfg = load_config(None, {"sgbm.min_depth_m": 0.3})
        p = StereoPipeline(cfg, self.calib)
        expected = auto_num_disparities(0.3, self.calib.focal_px, self.calib.baseline_m)
        self.assertEqual(p.sgbm.cfg.num_disparities, expected)
        self.assertGreater(expected, 96)
        self.assertEqual(p.sgbm.cfg.min_depth_m, 0.3)

    def test_min_depth_and_half_scale_fit_working_range(self):
        # 近距 + 半分辨率：范围要按工作分辨率缩，别把全分辨率的值塞进 0.5 倍图
        cfg = load_config(None, {"sgbm.min_depth_m": 0.5, "sgbm.scale": 0.5})
        p = StereoPipeline(cfg, self.calib)
        expected = auto_num_disparities(
            0.5, self.calib.focal_px, self.calib.baseline_m, scale=0.5
        )
        self.assertEqual(p.sgbm.cfg.num_disparities, expected)
        self.assertEqual(p.sgbm.cfg.num_disparities % 16, 0)

    def test_detect_can_reuse_boxes_between_frames(self):
        cfg = load_config(None, {"detect.every": 2})
        p = StereoPipeline(cfg, self.calib)
        first = p.process(self.render.left, self.render.right, pair_id=0)
        second = p.process(self.render.left, self.render.right, pair_id=1)
        third = p.process(self.render.left, self.render.right, pair_id=2)
        self.assertFalse(first.meta["detections_cached"])
        self.assertTrue(second.meta["detections_cached"])
        self.assertFalse(third.meta["detections_cached"])
        self.assertEqual(second.timings_ms["detect"], 0.0)
        self.assertEqual(len(second.objects), len(first.objects))

    def test_depth_accuracy(self):
        rows = object_error_rows(self.result.objects, self.render.objects)
        self.assertEqual(len(rows), 3)
        dz = [abs(r["dz_m"]) for r in rows]
        self.assertLess(float(np.median(dz)), 0.02)
        self.assertLess(float(np.max(dz)), 0.05)

    def test_coverage(self):
        cov = coverage_report(self.result.fused, self.render.valid)
        self.assertGreater(cov.coverage, 0.1)
        self.assertGreaterEqual(cov.sgbm_px, 1)
        self.assertEqual(cov.learned_px, 0)
        self.assertIsNotNone(cov.coverage_on_reference_valid)

    def test_pointcloud_and_ply(self):
        pts, colors = colored_pointcloud(self.render.left, self.result.fused, self.calib, stride=4)
        self.assertEqual(pts.shape[1], 3)
        self.assertEqual(colors.shape, pts.shape)
        self.assertGreater(len(pts), 100)
        with tempfile.TemporaryDirectory() as tmp:
            p = write_ply(Path(tmp) / "cloud.ply", pts, colors)
            data = p.read_bytes()
            self.assertTrue(data.startswith(b"ply"))
            self.assertIn(b"element vertex", data)

    def test_epipolar_check(self):
        epi = self.pipeline.epipolar_check(self.render.left, self.render.right)
        self.assertIn("n_matches", epi)
        if epi["n_matches"]:
            # ORB 关键点坐标是整数，垂直残差天然量化到 1 px；这里只做粗检
            self.assertLessEqual(epi["median_abs_dy_px"], 2.0)


if __name__ == "__main__":
    unittest.main()
