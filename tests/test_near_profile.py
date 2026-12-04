"""pc640 近场档只改自动视差范围，不改变其他默认。"""
import unittest
from dataclasses import replace
from pathlib import Path

from pc.stereo.sgbm import auto_num_disparities
from shared.config import load_config


PRESETS = Path(__file__).resolve().parents[1] / "configs"


class NearProfileTest(unittest.TestCase):
    def test_preset_changes_only_near_depth(self):
        base = load_config(PRESETS / "pc640.yaml")
        near = load_config(PRESETS / "pc640_near.yaml")
        self.assertEqual(base.sgbm.min_depth_m, 0.5)
        self.assertEqual(near.sgbm.min_depth_m, 0.35)
        self.assertEqual(near, replace(base, sgbm=replace(base.sgbm, min_depth_m=0.35)))

    def test_fpc_640_near_range_is_112(self):
        # fpc_down 640 的实测 f/B；0.35 m 需要约 108.1 px，向上取 16 的倍数 = 112
        self.assertEqual(auto_num_disparities(0.35, 473.03503804846366, 0.07999279174338049), 112)
        self.assertGreater(
            auto_num_disparities(0.35, 473.03503804846366, 0.07999279174338049),
            auto_num_disparities(0.5, 473.03503804846366, 0.07999279174338049),
        )


if __name__ == "__main__":
    unittest.main()
