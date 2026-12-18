"""pipeline 审计修复回归测试（F2/F3/F4/F14/F15/F16/F18）。"""
import unittest

import numpy as np

from pc.calib.calibrate import rotate_image
from pc.detect.base import Detection
from pc.pipeline import StereoPipeline, _coverage_before_temporal
from shared.config import load_config
from tests.helpers import make_fake_calib


class _StubDetector:
    name = "stub"

    def __init__(self, detections):
        self._detections = list(detections)
        self.calls = 0

    def detect(self, bgr):
        self.calls += 1
        return [
            Detection(d.class_name, d.bbox_xyxy, d.confidence, dict(d.extra))
            for d in self._detections
        ]


def _pair(h=48, w=64, seed=0):
    rng = np.random.default_rng(seed)
    left = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
    right = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
    return left, right


def _make_pipeline(calib=None, **extra):
    if calib is None:
        calib = make_fake_calib(64, 48)
    w, h = calib.image_size
    rot = calib.rotation_deg
    cam_w, cam_h = (h, w) if rot % 180 == 90 else (w, h)
    overrides = {
        "camera.width": cam_w,
        "camera.height": cam_h,
        "sgbm.subpixel": False,
        "sgbm.num_disparities": 16,
        "sgbm.min_depth_m": 0.0,
        "detect.backend": "none",
        "temporal.enabled": False,
        "motion.enabled": False,
    }
    overrides.update(extra)
    return StereoPipeline(load_config(None, overrides), calib)


class PipelineAuditFixTests(unittest.TestCase):
    def test_input_validation_rejects_bad_pairs_and_preserves_state(self):
        p = _make_pipeline()
        good_l, good_r = _pair(48, 64)
        cases = [
            ("non_ndarray", None, good_r, TypeError),
            ("left_list", good_l.tolist(), good_r, TypeError),
            ("shape_mismatch", good_l, good_r[:, :32], ValueError),
            ("float_dtype", good_l.astype(np.float32), good_r.astype(np.float32), ValueError),
            ("uint16_dtype", good_l.astype(np.uint16), good_r.astype(np.uint16), ValueError),
            ("two_channels", good_l[:, :, :2], good_r[:, :, :2], ValueError),
            ("four_dims", good_l[None], good_r[None], ValueError),
            ("wrong_size", good_l[:32], good_r[:32], ValueError),
        ]
        for name, left, right, exc in cases:
            with self.subTest(name=name):
                with self.assertRaises(exc):
                    p.process(left, right, pair_id=0)
                self.assertEqual(p._frame_id, 0)
                self.assertEqual(p._detect_tick, 0)
                self.assertIsNone(p._last_detections)
                self.assertIsNone(p._last_pair_id)
        with self.assertRaises(TypeError):
            p.epipolar_check(None, good_r)
        with self.assertRaises(ValueError):
            p.epipolar_check(good_l[:32], good_r[:32])
        with self.assertRaises(ValueError):
            p.epipolar_check(good_l.astype(np.float32), good_r.astype(np.float32))

    def test_rotation_applied_timed_and_epipolar_consistent(self):
        raw_l, raw_r = _pair(48, 64, seed=3)
        calib_rot = make_fake_calib(48, 64)
        calib_rot.meta["rotation_deg"] = 90
        calib_plain = make_fake_calib(48, 64)
        p_rot = _make_pipeline(calib_rot)
        p_plain = _make_pipeline(calib_plain)
        up_l, up_r = rotate_image(raw_l, 90), rotate_image(raw_r, 90)

        # 旋转后输入到 rectify 的图像应与未旋转管线的输入完全一致
        res_rot = p_rot.process(raw_l, raw_r, pair_id=0)
        res_plain = p_plain.process(up_l, up_r, pair_id=0)
        self.assertIn("rotate", res_rot.timings_ms)
        self.assertGreaterEqual(res_rot.timings_ms["rotate"], 0.0)
        expected_total = sum(
            v for k, v in res_rot.timings_ms.items() if k != "total"
        )
        self.assertAlmostEqual(res_rot.timings_ms["total"], expected_total, places=12)
        self.assertTrue(np.array_equal(res_rot.rectified_left, res_plain.rectified_left))
        self.assertTrue(np.array_equal(res_rot.rectified_right, res_plain.rectified_right))
        self.assertEqual(res_rot.fused.valid.shape, res_plain.fused.valid.shape)
        self.assertEqual(res_rot.objects, res_plain.objects)

        # F3: epipolar_check 也必须先旋转再校正
        epi_rot = p_rot.epipolar_check(raw_l, raw_r)
        epi_plain = p_plain.epipolar_check(up_l, up_r)
        self.assertEqual(epi_rot, epi_plain)
        self.assertIn("n_matches", epi_rot)
        # 旋转 90° 时原始输入应为 (cal_w, cal_h)，给转正后的形状必须报错
        with self.assertRaises(ValueError):
            p_rot.process(up_l, up_r, pair_id=0)

    def test_detection_cache_empty_results_and_pair_gap_reset(self):
        p = _make_pipeline(**{"detect.every": 2})
        stub = _StubDetector([])
        p.detector = stub
        left, right = _pair(48, 64, seed=4)
        r0 = p.process(left, right, pair_id=0)
        r1 = p.process(left, right, pair_id=1)
        r2 = p.process(left, right, pair_id=2)
        self.assertEqual(stub.calls, 2)
        self.assertFalse(r0.meta["detections_cached"])
        self.assertTrue(r1.meta["detections_cached"])
        self.assertFalse(r2.meta["detections_cached"])
        self.assertEqual(r1.timings_ms["detect"], 0.0)
        self.assertEqual(r0.detections, [])
        self.assertEqual(r1.detections, [])

        # 帧号跳变（10 != 2+1）必须使缓存失效并清零 tick
        r3 = p.process(left, right, pair_id=10)
        self.assertEqual(stub.calls, 3)
        self.assertFalse(r3.meta["detections_cached"])
        r4 = p.process(left, right, pair_id=11)
        self.assertEqual(stub.calls, 3)
        self.assertTrue(r4.meta["detections_cached"])
        self.assertEqual(r4.timings_ms["detect"], 0.0)

    def test_detection_cache_isolates_mutations(self):
        p = _make_pipeline(**{"detect.every": 3})
        stub = _StubDetector(
            [Detection("object", (1.0, 1.0, 5.0, 5.0), 0.9, {"tag": "a"})]
        )
        p.detector = stub
        left, right = _pair(48, 64, seed=5)
        r0 = p.process(left, right, pair_id=0)
        self.assertEqual(stub.calls, 1)
        # 修改第 0 帧返回值，不得污染缓存
        r0.detections[0].extra["tag"] = "first"
        r0.detections[0].class_name = "mutated"
        r0.detections.append(Detection("cup", (0.0, 0.0, 1.0, 1.0), 0.1))
        r1 = p.process(left, right, pair_id=1)
        r2 = p.process(left, right, pair_id=2)
        self.assertEqual(stub.calls, 1)
        self.assertTrue(r1.meta["detections_cached"])
        self.assertTrue(r2.meta["detections_cached"])
        self.assertIsNot(r1.detections, r2.detections)
        self.assertIsNot(r1.detections[0], r2.detections[0])
        self.assertEqual(len(r1.detections), 1)
        self.assertEqual(r1.detections[0].class_name, "object")
        self.assertEqual(r1.detections[0].extra["tag"], "a")
        r1.detections[0].extra["tag"] = "second"
        self.assertEqual(r2.detections[0].extra["tag"], "a")
        r3 = p.process(left, right, pair_id=3)
        self.assertEqual(stub.calls, 2)
        self.assertEqual(r3.detections[0].extra["tag"], "a")

    def test_object_json_returns_deep_copies(self):
        p = _make_pipeline()
        left, right = _pair(48, 64, seed=6)
        res = p.process(left, right, pair_id=0)
        res.fused.stats["nested"] = {"k": [1]}
        res.aggregate.diagnostics["ground_plane"] = {"p": 0.1, "q": 0.2, "r": 0.3}
        res.aggregate.diagnostics["skipped"] = [{"reason": "x"}]
        first = res.object_json()
        first["disparity"]["nested"]["k"].append(99)
        first["disparity"]["new"] = 1
        first["ground"]["p"] = 9.9
        first["skipped"].append({"reason": "mut"})
        second = res.object_json()
        self.assertEqual(second["disparity"]["nested"], {"k": [1]})
        self.assertNotIn("new", second["disparity"])
        self.assertEqual(second["ground"]["p"], 0.1)
        self.assertEqual(second["skipped"], [{"reason": "x"}])
        self.assertIsNot(first["disparity"], res.fused.stats)
        self.assertIsNot(second["disparity"], res.fused.stats)

    def test_coverage_before_temporal_avoids_eager_mean(self):
        # stats 已有 coverage 时根本不应触碰 valid；传 None 可证明没有提前算 np.mean
        self.assertEqual(_coverage_before_temporal({"coverage": 0.42}, None), 0.42)
        self.assertEqual(_coverage_before_temporal({"coverage": 0.0}, None), 0.0)
        valid = np.array([[True, False], [False, False]], dtype=bool)
        self.assertAlmostEqual(_coverage_before_temporal({}, valid), 0.25)
        self.assertAlmostEqual(_coverage_before_temporal({"coverage": None}, valid), 0.25)

        left, right = _pair(48, 64, seed=7)
        p_t = _make_pipeline(**{"temporal.enabled": True, "temporal.warmup_frames": 2})
        p_n = _make_pipeline()
        res_t = p_t.process(left, right, pair_id=0)
        res_n = p_n.process(left, right, pair_id=0)
        self.assertEqual(
            res_t.fused.stats["coverage_before_temporal"],
            res_n.fused.stats["coverage"],
        )
        self.assertIn("coverage", res_t.fused.stats)
        self.assertIn("temporal", res_t.fused.stats)

    def test_pipeline_documents_non_thread_safety(self):
        self.assertIn("非线程安全", StereoPipeline.__doc__ or "")


if __name__ == "__main__":
    unittest.main()
