import unittest

import cv2
import numpy as np

from pc.motion import StaticMotionDetector


def make_frame(square_x: int, brightness: int = 0, size=(120, 160)) -> np.ndarray:
    h, w = size
    img = np.full((h, w), 100, dtype=np.uint8)
    if square_x >= 0:
        cv2.rectangle(img, (square_x, 40), (square_x + 30, 70), 200, -1)
    if brightness:
        img = cv2.add(img, np.full_like(img, brightness))
    return img


class TestStaticMotionDetector(unittest.TestCase):
    def test_warmup_suppresses_motion(self):
        det = StaticMotionDetector(warmup_frames=3, min_area_px=32)
        # 前三帧只学习背景，不输出运动
        for i in range(3):
            res = det.update(make_frame(20), pair_id=i)
            self.assertFalse(res.warm)
            self.assertEqual(res.boxes, [])
            self.assertEqual(res.changed_ratio, 0.0)
        # 第四帧才允许报运动
        res = det.update(make_frame(90), pair_id=3)
        self.assertTrue(res.warm)
        self.assertTrue(res.boxes)

    def test_detects_moved_square(self):
        det = StaticMotionDetector(warmup_frames=3, min_area_px=32, background_alpha=0.2)
        for i in range(3):
            det.update(make_frame(20), pair_id=i)
        res = det.update(make_frame(90), pair_id=3)
        self.assertTrue(res.warm)
        self.assertGreater(res.changed_ratio, 0.001)
        self.assertTrue(res.boxes)
        # 框应落在“旧位置”或“新位置”上；这里是画面内的变化区域
        self.assertTrue(any(x <= 90 + 30 and x + w >= 90 for x, y, w, h in res.boxes))
        self.assertEqual(res.mask.dtype, np.uint8)
        self.assertEqual(res.mask.shape, (120, 160))

    def test_global_brightness_shift_is_not_motion(self):
        det = StaticMotionDetector(warmup_frames=3, min_area_px=32, diff_threshold=25)
        for i in range(3):
            det.update(make_frame(20), pair_id=i)
        res = det.update(make_frame(20, brightness=8), pair_id=3)
        self.assertLess(res.changed_ratio, 0.01)
        self.assertEqual(res.boxes, [])

    def test_pair_id_gap_resets_background(self):
        det = StaticMotionDetector(warmup_frames=2, min_area_px=32)
        det.update(make_frame(20), pair_id=0)
        det.update(make_frame(20), pair_id=1)
        res = det.update(make_frame(90), pair_id=10)
        self.assertTrue(res.reset)
        self.assertFalse(res.warm)
        self.assertEqual(res.boxes, [])

    def test_accepts_color_and_odd_dtype(self):
        det = StaticMotionDetector(warmup_frames=1, min_area_px=8)
        color = cv2.cvtColor(make_frame(20).astype(np.float32), cv2.COLOR_GRAY2BGR)
        res = det.update(color, pair_id=0)
        self.assertTrue(res.warm)
        self.assertEqual(res.mask.shape, (120, 160))

    def test_summary_is_json_friendly(self):
        det = StaticMotionDetector(warmup_frames=1, min_area_px=8)
        det.update(make_frame(-1), pair_id=0)
        res = det.update(make_frame(50), pair_id=1)
        payload = res.to_dict()
        self.assertIn("changed_ratio", payload)
        self.assertIn("boxes", payload)
        self.assertTrue(all(isinstance(v, int) for box in payload["boxes"] for v in box))


if __name__ == "__main__":
    unittest.main()
