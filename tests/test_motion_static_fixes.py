"""Focus tests for StaticMotionDetector audit fixes."""
from __future__ import annotations

import unittest

import cv2
import numpy as np

from pc.motion import StaticMotionDetector


def frame(x: int, size=(120, 160)) -> np.ndarray:
    h, w = size
    img = np.full((h, w), 100, np.uint8)
    if x >= 0:
        cv2.rectangle(img, (x, 40), (x + 30, 70), 200, -1)
    return img


class TestStaticMotionFixes(unittest.TestCase):
    def test_min_area_zero_returns_all_components(self):
        det = StaticMotionDetector(warmup_frames=1, min_area_px=0)
        det.update(frame(20), pair_id=0)
        res = det.update(frame(90), pair_id=1)
        self.assertTrue(res.warm)
        self.assertGreater(int(np.count_nonzero(res.mask)), 0)
        self.assertTrue(res.boxes)
        # 每个框都应覆盖 mask 上的连通域
        for x, y, w, h in res.boxes:
            self.assertGreater(int(np.count_nonzero(res.mask[y:y + h, x:x + w])), 0)

    def test_bgra_and_single_channel_3d(self):
        det = StaticMotionDetector(warmup_frames=1, min_area_px=8)
        bgr = cv2.cvtColor(frame(20), cv2.COLOR_GRAY2BGR)
        bgra = cv2.cvtColor(bgr, cv2.COLOR_BGR2BGRA)
        res = det.update(bgra, pair_id=0)
        self.assertTrue(res.warm)
        self.assertEqual(res.mask.shape, (120, 160))
        one = frame(20)[:, :, None]
        res2 = det.update(one, pair_id=1)
        self.assertEqual(res2.mask.shape, (120, 160))

    def test_two_channel_rejected(self):
        det = StaticMotionDetector(warmup_frames=1)
        with self.assertRaises(ValueError):
            det.update(np.zeros((20, 30, 2), np.uint8), pair_id=0)

    def test_shape_change_sets_reset_flag(self):
        det = StaticMotionDetector(warmup_frames=2, min_area_px=8)
        det.update(frame(20), pair_id=0)
        det.update(frame(20), pair_id=1)
        res = det.update(frame(20, size=(100, 130)), pair_id=2)
        self.assertTrue(res.reset)
        self.assertFalse(res.warm)
        self.assertEqual(res.boxes, [])
        self.assertEqual(res.mask.shape, (100, 130))


if __name__ == "__main__":
    unittest.main()