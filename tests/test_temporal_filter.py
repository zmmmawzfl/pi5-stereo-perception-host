import unittest

import numpy as np

from pc.temporal import TemporalDisparityFilter


def frame(value: float, shape=(6, 8), valid: bool = True):
    disp = np.full(shape, value, dtype=np.float32)
    mask = np.full(shape, valid, dtype=bool)
    return disp, mask


class TestTemporalDisparityFilter(unittest.TestCase):
    def test_warmup_passes_through_without_averaging(self):
        flt = TemporalDisparityFilter(alpha=0.5, warmup_frames=3, jump_reset_px=100.0, hold_frames=0)
        for i, value in enumerate((10.0, 20.0)):
            res = flt.update(*frame(value), pair_id=i)
            self.assertFalse(res.warm)
            self.assertEqual(res.frames, i + 1)
            np.testing.assert_allclose(res.disp, value)
        res = flt.update(*frame(30.0), pair_id=2)
        self.assertTrue(res.warm)
        np.testing.assert_allclose(res.disp, 25.0)
        self.assertEqual(res.smoothed_px, 48)

    def test_iir_converges_toward_current_value(self):
        flt = TemporalDisparityFilter(alpha=0.5, warmup_frames=1, jump_reset_px=100.0, hold_frames=0)
        flt.update(*frame(10.0), pair_id=0)
        res = flt.update(*frame(20.0), pair_id=1)
        np.testing.assert_allclose(res.disp, 15.0)
        res = flt.update(*frame(20.0), pair_id=2)
        np.testing.assert_allclose(res.disp, 17.5)

    def test_jump_snaps_to_current_without_trailing(self):
        flt = TemporalDisparityFilter(alpha=0.5, warmup_frames=1, jump_reset_px=1.5, hold_frames=0)
        flt.update(*frame(10.0), pair_id=0)
        res = flt.update(*frame(20.0), pair_id=1)
        np.testing.assert_allclose(res.disp, 20.0)
        self.assertEqual(res.smoothed_px, 0)
        self.assertEqual(res.changed_px, 48)

    def test_hold_fills_missing_pixels_for_limited_frames(self):
        flt = TemporalDisparityFilter(alpha=0.5, warmup_frames=1, jump_reset_px=100.0, hold_frames=1)
        source = np.full((6, 8), 2, dtype=np.uint8)
        first = flt.update(*frame(10.0), source=source, pair_id=0)
        np.testing.assert_allclose(first.disp, 10.0)
        res = flt.update(*frame(0.0, valid=False), source=np.zeros((6, 8), dtype=np.uint8), pair_id=1)
        np.testing.assert_allclose(res.disp, 10.0)
        self.assertTrue(res.valid.all())
        self.assertEqual(res.filled_px, 48)
        np.testing.assert_array_equal(res.source, source)
        # 只补一帧，第二帧无效就如实返回无效
        res = flt.update(*frame(0.0, valid=False), source=np.zeros((6, 8), dtype=np.uint8), pair_id=2)
        self.assertFalse(res.valid.any())
        self.assertEqual(res.filled_px, 0)

    def test_zero_and_nan_are_not_averaged(self):
        flt = TemporalDisparityFilter(alpha=0.5, warmup_frames=1, jump_reset_px=100.0, hold_frames=0)
        flt.update(*frame(10.0), pair_id=0)
        bad = np.full((6, 8), np.nan, dtype=np.float32)
        res = flt.update(bad, np.ones((6, 8), dtype=bool), pair_id=1)
        self.assertFalse(res.valid.any())
        np.testing.assert_allclose(res.disp, 0.0)

    def test_pair_gap_resets_warmup(self):
        flt = TemporalDisparityFilter(alpha=0.5, warmup_frames=2, max_gap=1, jump_reset_px=100.0, hold_frames=0)
        flt.update(*frame(10.0), pair_id=0)
        res = flt.update(*frame(20.0), pair_id=1)
        self.assertTrue(res.warm)
        np.testing.assert_allclose(res.disp, 15.0)
        res = flt.update(*frame(30.0), pair_id=5)
        self.assertTrue(res.reset)
        self.assertFalse(res.warm)
        self.assertEqual(res.frames, 1)
        np.testing.assert_allclose(res.disp, 30.0)
        res = flt.update(*frame(40.0), pair_id=6)
        self.assertTrue(res.warm)
        np.testing.assert_allclose(res.disp, 35.0)

    def test_alpha_one_is_passthrough(self):
        flt = TemporalDisparityFilter(alpha=1.0, warmup_frames=1, jump_reset_px=100.0, hold_frames=0)
        flt.update(*frame(10.0), pair_id=0)
        res = flt.update(*frame(20.0), pair_id=1)
        np.testing.assert_allclose(res.disp, 20.0)

    def test_rejects_bad_shapes_and_params(self):
        flt = TemporalDisparityFilter()
        with self.assertRaises(ValueError):
            flt.update(np.zeros((2, 2), np.float32), np.zeros((3, 3), bool))
        with self.assertRaises(ValueError):
            TemporalDisparityFilter(alpha=0.0)
        with self.assertRaises(ValueError):
            TemporalDisparityFilter(hold_frames=-1)

    def test_to_dict_is_json_friendly(self):
        flt = TemporalDisparityFilter(warmup_frames=1)
        flt.update(*frame(10.0), pair_id=0)
        res = flt.update(*frame(10.0), pair_id=1)
        data = res.to_dict()
        self.assertTrue(data["warm"])
        self.assertIsInstance(data["frames"], int)
        self.assertIsInstance(data["filled_px"], int)
        self.assertIsInstance(data["smoothed_px"], int)
        self.assertIsInstance(data["changed_px"], int)


if __name__ == "__main__":
    unittest.main()
