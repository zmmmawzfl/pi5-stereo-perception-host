"""远景点云发布是输出裁剪，不能改变匹配/检测/深度，也不能填造有效点。"""
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from pc.depth.pointcloud import colored_pointcloud, depth_from_fused
from pc.fuse.router import FusedDisparity
from shared.config import load_config
from tests.helpers import make_fake_calib


PRESETS = Path(__file__).resolve().parents[1] / "configs"


class FarProfileTest(unittest.TestCase):
    def test_preset_changes_only_cloud_clip(self):
        base = load_config(PRESETS / "pc640.yaml")
        far = load_config(PRESETS / "pc640_far.yaml")
        self.assertEqual(base.pointcloud.max_depth_m, 6.0)
        self.assertEqual(far, replace(base, pointcloud=replace(base.pointcloud, max_depth_m=10.0)))

    def test_clip_is_after_measurement_and_preserves_color_alignment(self):
        # 6, 8, 10, 12 米，另有一个 8 米数字位于无效像素；各点颜色均不同。
        calib = make_fake_calib(width=5, height=1, fx=120, baseline=1)
        disp = np.array([[20, 15, 12, 10, 15]], np.float32)
        valid = np.array([[1, 1, 1, 1, 0]], bool)
        fused = FusedDisparity(disp, valid, valid.astype(np.uint8))
        image = np.arange(15, dtype=np.uint8).reshape(1, 5, 3)
        depth = depth_from_fused(fused, calib)
        for preset, n in [("pc640.yaml", 1), ("pc640_far.yaml", 3)]:
            cfg = load_config(PRESETS / preset).pointcloud
            xyz, bgr = colored_pointcloud(image, fused, calib, stride=1, max_depth_m=cfg.max_depth_m)
            np.testing.assert_array_equal(xyz[:, 2], depth[0, :n])
            np.testing.assert_array_equal(bgr, image[0, :n])
        np.testing.assert_array_equal(depth_from_fused(fused, calib), [[6, 8, 10, 12, np.nan]])
