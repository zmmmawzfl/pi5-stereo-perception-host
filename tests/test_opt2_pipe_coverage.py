"""Regression tests for the fast boolean coverage helper."""
import unittest

import numpy as np

from pc.pipeline import _mean_bool


class MeanBoolTest(unittest.TestCase):
    def test_matches_np_mean_for_bool_shapes(self):
        rng = np.random.default_rng(7)
        for shape in [(0,), (1,), (3, 5), (480, 640), (7, 0, 2)]:
            arr = rng.random(shape) > 0.37
            if arr.size == 0:
                self.assertTrue(np.isnan(_mean_bool(arr)))
                self.assertTrue(np.isnan(_mean_bool(~arr)))
                continue
            self.assertEqual(_mean_bool(arr), float(np.mean(arr)))
            self.assertEqual(_mean_bool(~arr), float(np.mean(~arr)))

    def test_preserves_empty_and_non_bool_semantics(self):
        empty = np.zeros((0,), dtype=bool)
        self.assertTrue(np.isnan(_mean_bool(empty)))
        self.assertTrue(np.isnan(_mean_bool(np.asarray([], dtype=np.float32))))
        vals = np.asarray([0.0, 0.5, 1.0, np.nan], dtype=np.float32)
        self.assertTrue(np.isnan(_mean_bool(vals)))
        ints = np.asarray([0, 1, 2, 1], dtype=np.int32)
        self.assertEqual(_mean_bool(ints), float(np.mean(ints)))

    def test_production_valid_masks(self):
        rng = np.random.default_rng(11)
        for _ in range(30):
            valid = rng.random((480, 640)) > rng.uniform(0.05, 0.95)
            self.assertEqual(_mean_bool(valid), float(np.mean(valid)))


if __name__ == '__main__':
    unittest.main()
