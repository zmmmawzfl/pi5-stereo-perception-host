"""融合的像素、统计及公开掩码所有权：全部精确比较，不用容差。"""
import unittest
from itertools import product
from unittest.mock import patch

import numpy as np

from pc.fuse.router import SOURCE_INVALID, SOURCE_LEARNED, SOURCE_SGBM, FuseRouter
from pc.stereo.base import DisparityResult


class TestFuseEquivalence(unittest.TestCase):
    def test_lr_projection_rounding_and_diff_boundaries(self):
        # 每一行只点亮一个右像素，读错列不会碰巧通过。
        above_half = np.nextafter(np.float32(0.5), np.float32(1))
        cases = [  # 左 x、视差、预期右 x、右视差、是否通过
            (0, 0.5, 0, 0.5, True),           # -0.5 -> 0
            (0, above_half, -1, 0.5, False),   # 越界，clip 不得让它通过
            (1, 0.5, 0, 0.5, True),           # 0.5 -> 0
            (2, 0.5, 2, 0.5, True),           # 1.5 -> 2
            (4, above_half, 3, 0.5, True),    # 若用 float32 做减法，会误选 4
            (4, 1, 3, 2, True),               # 恰好等于 lr_max_diff
            (4, 1, 3, np.nextafter(np.float32(2), np.float32(3)), False),
            (5, -0.5, 6, 0, False),           # 5.5 -> 6，超出右边界
        ]
        h, w = len(cases), 6
        left = np.zeros((h, w), np.float32)
        right = np.zeros_like(left)
        lv = np.zeros(left.shape, bool)
        rv = np.zeros_like(lv)
        ok = np.zeros_like(lv)
        evaluated = np.zeros_like(lv)
        for y, (x, d, xr, dr, expected) in enumerate(cases):
            left[y, x], lv[y, x] = d, True
            # 即使越界处经 clip 能读到有效值，也不能算作已评估。
            col = min(w - 1, max(0, xr))
            right[y, col], rv[y, col] = dr, True
            ok[y, x], evaluated[y, x] = expected, 0 <= xr < w
        for order in ("C", "F"):
            with self.subTest(order=order):
                inputs = [np.array(a, order=order) for a in (left, lv, right, rv)]
                actual_ok, actual_eval, available = FuseRouter().lr_consistent(*inputs)
                self.assertIs(available, True)
                np.testing.assert_array_equal(actual_ok, ok, strict=True)
                np.testing.assert_array_equal(actual_eval, evaluated, strict=True)
                self.assertEqual(actual_ok.strides, ok.strides)
                self.assertEqual(actual_eval.strides, evaluated.strides)

    def test_missing_either_right_input_returns_independent_masks(self):
        disp = np.ones((2, 3), np.float32)
        mask = np.array([[True, False, True], [False, True, True]])
        for right, rv in ((None, None), (disp, None), (None, mask)):
            ok, evaluated, available = FuseRouter().lr_consistent(disp, mask, right, rv)
            self.assertIs(available, False)
            np.testing.assert_array_equal(ok, mask, strict=True)
            np.testing.assert_array_equal(evaluated, mask, strict=True)
            self.assertFalse(np.shares_memory(ok, evaluated))
            self.assertFalse(np.shares_memory(ok, mask))
            self.assertFalse(np.shares_memory(evaluated, mask))

    def test_all_fusion_branches_exact_pixels_and_stats(self):
        gray = np.array([[100, 100, 100, 100, 100, 0, 255, 255]], np.uint8)
        bgr = np.repeat(gray[:, :, None], 3, axis=2)
        bgr[gray == 100] = [0, 170, 0]  # 按 BGR 转灰度为 100，不可直接取一个通道。
        lv = np.array([[1, 1, 0, 1, 1, 1, 0, 1]], bool)
        sgbm = DisparityResult(np.array([[2, -0.0, 0, 1, 1, 1, 0, 1]], np.float32), lv)
        right = np.array([[0, 0, 1, 3, 1, 0, 1, 1]], np.float32)
        rv = np.array([[1, 1, 1, 1, 0, 1, 1, 1]], bool)
        learned = DisparityResult(
            np.array([[6.5, 2.5, -0.0, 0, 4.5, 0, 2.5, 7.5]], np.float32),
            np.array([[1, 1, 1, 0, 1, 0, 1, 1]], bool), "fixture", 12.75,
        )
        for with_right, gate, aux, image in product((True, False), (None, 40.0), (None, learned), (gray, bgr)):
            with self.subTest(right=with_right, gate=gate, learned=aux is not None, ndim=image.ndim):
                sgbm.right_disp, sgbm.right_valid = (right, rv) if with_right else (None, None)
                # x=0 越界，4 的右视差不一致，5 的右掩码无效。
                passed_lr = np.array([[0, 1, 0, 1, 0, 0, 0, 1]], bool) if with_right else lv
                take = passed_lr.copy()
                if gate is not None:
                    take[:, :3] = False  # x=0..2 全平；x=3 的标准差恰为 40。
                learned_valid = np.zeros_like(lv) if aux is None else aux.valid
                source = np.full(lv.shape, SOURCE_INVALID, np.uint8)
                source[learned_valid] = SOURCE_LEARNED
                source[take] = SOURCE_SGBM
                used = source == SOURCE_LEARNED
                valid = source != SOURCE_INVALID
                disp = np.where(take, sgbm.disp, np.where(used, learned.disp, np.float32(0)))
                stats = {
                    "texture_gate": gate,
                    "lr_available": with_right,
                    "lr_evaluated_px": 5 if with_right else 6,
                    "lr_rejected_px": 3 if with_right else 0,
                    "low_texture_rejected_px": int((passed_lr & ~take).sum()),
                    "sgbm_accepted_px": int(take.sum()),
                    "learned_present": aux is not None,
                    "learned_valid_px": int(learned_valid.sum()),
                    "learned_used_px": int(used.sum()),
                    "learned_overlap_px": int((take & learned_valid).sum()),
                    "sgbm_share": float(take.mean()),
                    "learned_share": float(used.mean()),
                    "coverage": float(valid.mean()),
                    "policy": "sgbm_priority_no_average",
                }
                if aux is not None:
                    stats.update(learned_source="fixture", learned_latency_ms=12.75)

                out = FuseRouter(lr_max_diff=0, texture_threshold=gate).fuse(sgbm, aux, image)
                self.assertEqual(out.disp.dtype, np.float32)
                np.testing.assert_array_equal(out.disp.view(np.uint32), disp.view(np.uint32), strict=True)
                np.testing.assert_array_equal(out.source, source, strict=True)
                np.testing.assert_array_equal(out.valid, valid, strict=True)
                self.assertEqual(list(out.stats.items()), list(stats.items()))
                self.assertEqual([type(v) for v in out.stats.values()], [type(v) for v in stats.values()])
                self.assertEqual(out.coverage, float(valid.mean()))
                for sid in (SOURCE_INVALID, SOURCE_SGBM, SOURCE_LEARNED):
                    self.assertEqual(out.source_coverage(sid), float((source == sid).mean()))

    def test_disabled_gate_skips_image_work_and_retained_frame_is_independent(self):
        sgbm = DisparityResult(np.ones((2, 3), np.float32), np.ones((2, 3), bool))
        image = np.zeros((2, 3, 3), np.uint8)
        router = FuseRouter()
        with patch.object(router, "texture_score", side_effect=AssertionError("texture gate is off")), \
             patch("pc.fuse.router.cv2.cvtColor", side_effect=AssertionError("texture gate is off")):
            first = router.fuse(sgbm, None, image)
            sgbm.disp[:] = 2
            sgbm.valid[:] = False
            second = router.fuse(sgbm, None, image)
        for name in ("disp", "valid", "source"):
            self.assertFalse(np.shares_memory(getattr(first, name), getattr(second, name)))
        np.testing.assert_array_equal(first.disp, np.ones((2, 3), np.float32), strict=True)
        self.assertTrue(first.valid.all())
        self.assertTrue((first.source == SOURCE_SGBM).all())
        self.assertEqual(first.stats["coverage"], 1.0)
        self.assertEqual(second.stats["coverage"], 0.0)


if __name__ == "__main__":
    unittest.main()
