"""配置校验修复回归测试（F5/F9/F10/F11/F12/F13）。"""
import tempfile
import unittest
from pathlib import Path

from shared.config import (
    CalibConfig,
    CameraConfig,
    MotionConfig,
    ObjectConfig,
    ProofConfig,
    SgbmConfig,
    SyncConfig,
    TemporalConfig,
    _construct,
    _deep_update,
    config_to_dict,
    load_config,
)

ROOT = Path(__file__).resolve().parent.parent


def _load_yaml(text: str):
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False, dir="/tmp") as f:
        f.write(text)
        path = Path(f.name)
    try:
        return load_config(path)
    finally:
        path.unlink(missing_ok=True)


class ObjectConfigValidationTests(unittest.TestCase):
    def test_defaults_and_valid_boundaries(self):
        cfg = ObjectConfig()
        self.assertEqual(cfg.min_ground_points, 800)
        self.assertEqual(cfg.ground_band, 0.45)
        self.assertFalse(hasattr(cfg, "snap_bottom"))
        self.assertEqual(ObjectConfig(min_ground_points=0).min_ground_points, 0)
        self.assertEqual(ObjectConfig(ransac_iters=0).ransac_iters, 0)
        self.assertEqual(ObjectConfig(ransac_iters=-3).ransac_iters, -3)
        self.assertEqual(ObjectConfig(ground_band=0.0).ground_band, 0.0)
        self.assertEqual(ObjectConfig(ground_band=1.0).ground_band, 1.0)
        self.assertEqual(ObjectConfig(min_valid_ratio=0.0).min_valid_ratio, 0.0)

    def test_invalid_values_rejected_with_field_name(self):
        cases = [
            ("bbox_shrink", -0.1),
            ("bbox_shrink", 1.0),
            ("bbox_shrink", float("nan")),
            ("bbox_shrink", float("inf")),
            ("min_valid_ratio", -0.01),
            ("min_valid_ratio", 1.01),
            ("min_valid_ratio", float("nan")),
            ("min_pixels", 0),
            ("min_pixels", -1),
            ("min_pixels", 1.5),
            ("min_pixels", True),
            ("max_depth_mad_m", -0.1),
            ("max_depth_mad_m", float("nan")),
            ("max_depth_iqr_m", -0.1),
            ("max_depth_iqr_m", float("inf")),
            ("ground_band", -0.01),
            ("ground_band", 1.01),
            ("ground_band", float("nan")),
            ("ground_band", float("inf")),
            ("ransac_iters", 1.5),
            ("ransac_iters", float("nan")),
            ("ransac_iters", "abc"),
            ("ransac_iters", True),
            ("ransac_thresh_m", 0.0),
            ("ransac_thresh_m", -0.02),
            ("ransac_thresh_m", float("nan")),
            ("min_ground_points", -1),
            ("min_ground_points", 1.5),
            ("min_ground_points", float("inf")),
            ("drop_unreliable", "maybe"),
        ]
        for field, value in cases:
            with self.subTest(field=field, value=value):
                with self.assertRaises(ValueError) as cm:
                    ObjectConfig(**{field: value})
                self.assertIn(field, str(cm.exception))
        for bad in (None, 123, ["object"]):
            with self.subTest(ground_classes=bad):
                with self.assertRaises(ValueError) as cm:
                    ObjectConfig(ground_classes=bad)
                self.assertIn("ground_classes", str(cm.exception))

    def test_snap_bottom_field_removed(self):
        with self.assertRaises(TypeError):
            ObjectConfig(snap_bottom=True)  # type: ignore[call-arg]
        text = (ROOT / "configs" / "default.yaml").read_text(encoding="utf-8")
        self.assertNotIn("snap_bottom", text)
        cfg = load_config(ROOT / "configs" / "default.yaml")
        self.assertNotIn("snap_bottom", config_to_dict(cfg)["objects"])


class YamlStructureTests(unittest.TestCase):
    def test_malformed_sections_raise_clear_value_error(self):
        cases = [
            "objects: null\n",
            "objects: []\n",
            'objects: ""\n',
            "objects: 5\n",
            "temporal: null\n",
            "camera: 5\n",
            "[]\n",
            "null\n",
            "~\n",
            "Null\n",
            '"scalar"\n',
        ]
        for text in cases:
            with self.subTest(text=text):
                with self.assertRaises(ValueError) as cm:
                    _load_yaml(text)
                msg = str(cm.exception)
                self.assertTrue("映射" in msg or "顶层" in msg, msg)

    def test_empty_yaml_keeps_defaults(self):
        cfg = _load_yaml("")
        self.assertEqual(cfg.camera.width, 640)
        self.assertEqual(cfg.objects.min_pixels, 200)

    def test_comment_only_yaml_keeps_defaults(self):
        cfg = _load_yaml("# only comment\n\n  # another\n")
        self.assertEqual(cfg.camera.width, 640)
        self.assertEqual(cfg.objects.min_pixels, 200)

    def test_construct_rejects_non_mapping(self):
        with self.assertRaises(ValueError) as cm:
            _construct(ObjectConfig, None)
        self.assertIn("ObjectConfig", str(cm.exception))

    def test_nested_overrides_work(self):
        cfg = load_config(
            None, {"objects.ground_band": 0.5, "temporal.enabled": "false"}
        )
        self.assertEqual(cfg.objects.ground_band, 0.5)
        self.assertFalse(cfg.temporal.enabled)

    def test_all_repo_configs_load(self):
        for path in sorted((ROOT / "configs").glob("*.yaml")):
            with self.subTest(path=path.name):
                load_config(path)


class DeepUpdateTests(unittest.TestCase):
    def test_scalar_and_nested_override_conflict_raises(self):
        for overrides in (
            {"camera": 5, "camera.width": 800},
            {"camera.width": 800, "camera": 5},
        ):
            with self.subTest(overrides=overrides):
                with self.assertRaises(ValueError) as cm:
                    load_config(None, overrides)
                self.assertIn("camera", str(cm.exception))

    def test_deep_update_scalar_prefix_clear_error(self):
        with self.assertRaises(ValueError) as cm:
            _deep_update({"camera": 5}, ["camera", "width"], 800)
        self.assertIn("camera", str(cm.exception))
        target = {}
        _deep_update(target, ["camera", "width"], 800)
        self.assertEqual(target, {"camera": {"width": 800}})

    def test_non_mapping_section_override(self):
        with self.assertRaises(ValueError) as cm:
            load_config(None, {"objects": 5})
        self.assertIn("objects", str(cm.exception))


class BoolParsingTests(unittest.TestCase):
    def test_quoted_bool_strings_are_parsed_explicitly(self):
        self.assertFalse(
            load_config(None, {"temporal.enabled": "false"}).temporal.enabled
        )
        self.assertFalse(load_config(None, {"motion.enabled": "false"}).motion.enabled)
        self.assertTrue(load_config(None, {"temporal.enabled": "true"}).temporal.enabled)
        self.assertFalse(load_config(None, {"sgbm.subpixel": "0"}).sgbm.subpixel)
        self.assertFalse(load_config(None, {"camera.isp_output": "off"}).camera.isp_output)
        self.assertFalse(load_config(None, {"calib.clahe": "no"}).calib.clahe)
        self.assertFalse(load_config(None, {"proof.enabled": "false"}).proof.enabled)
        self.assertFalse(load_config(None, {"sync.enabled": "false"}).sync.enabled)

    def test_direct_dataclass_bool_parsing(self):
        self.assertFalse(TemporalConfig(enabled="false").enabled)
        self.assertFalse(MotionConfig(enabled="off").enabled)
        self.assertFalse(CameraConfig(isp_output="0").isp_output)
        self.assertFalse(CalibConfig(clahe="no").clahe)
        self.assertFalse(ProofConfig(enabled="false").enabled)
        self.assertFalse(SyncConfig(enabled="false").enabled)
        self.assertFalse(SgbmConfig(fuse_texture_gate="false").fuse_texture_gate)
        self.assertFalse(SgbmConfig(subpixel="false").subpixel)

    def test_invalid_bool_string_rejected(self):
        with self.assertRaises(ValueError):
            load_config(None, {"temporal.enabled": "maybe"})
        with self.assertRaises(ValueError):
            TemporalConfig(enabled="maybe")

    def test_construct_parses_bool_hint(self):
        parsed = _construct(TemporalConfig, {"enabled": "false"})
        self.assertFalse(parsed.enabled)


class SgbmConfigValidationTests(unittest.TestCase):
    def test_numeric_normalization_and_string_scale(self):
        cfg = SgbmConfig(
            scale="1.0", min_disparity="1", num_disparities="16", block_size="5"
        )
        self.assertEqual(cfg.scale, 1.0)
        self.assertEqual(cfg.min_disparity, 1)
        self.assertEqual(cfg.num_disparities, 16)
        self.assertEqual(cfg.block_size, 5)
        # 字符串 scale="1.0" 不应再被误判为 scale<1
        with self.assertRaises(ValueError):
            SgbmConfig(scale="0.5", min_disparity=1)
        self.assertEqual(SgbmConfig(lr_scale="0.5", min_disparity=0).lr_scale, 0.5)
        with self.assertRaises(ValueError):
            SgbmConfig(lr_scale="0.5", min_disparity=1)

    def test_mode_enum(self):
        for mode in ("sgbm", "hh", "sgbm_3way", "SGBM_3WAY"):
            with self.subTest(mode=mode):
                self.assertIn(SgbmConfig(mode=mode).mode, ("sgbm", "hh", "sgbm_3way"))
        with self.assertRaises(ValueError) as cm:
            SgbmConfig(mode="bogus")
        self.assertIn("mode", str(cm.exception))

    def test_learned_enums_and_input_size(self):
        for backend in ("none", "onnx", "tensorrt", "trt", "ONNX", ""):
            with self.subTest(backend=backend):
                self.assertIn(
                    SgbmConfig(learned_backend=backend).learned_backend,
                    ("none", "onnx", "tensorrt", "trt"),
                )
        with self.assertRaises(ValueError):
            SgbmConfig(learned_backend="bogus")
        for mode in ("batch", "concat", "CONCAT"):
            with self.subTest(mode=mode):
                self.assertIn(
                    SgbmConfig(learned_input_mode=mode).learned_input_mode,
                    ("batch", "concat"),
                )
        with self.assertRaises(ValueError):
            SgbmConfig(learned_input_mode="triple")
        self.assertEqual(SgbmConfig(learned_input_size="").learned_input_size, "")
        self.assertEqual(SgbmConfig(learned_input_size="640x480").learned_input_size, "640x480")
        self.assertEqual(SgbmConfig(learned_input_size="640X480").learned_input_size, "640x480")
        for bad in ("640", "640x", "x480", "0x480", "640x-1", "640x480x3", "abcxdef"):
            with self.subTest(size=bad):
                with self.assertRaises(ValueError) as cm:
                    SgbmConfig(learned_input_size=bad)
                self.assertIn("learned_input_size", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
