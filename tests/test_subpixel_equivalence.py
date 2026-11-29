"""Compare all output bits with the original three independent float-map remaps."""
import unittest

import cv2
import numpy as np

from pc.stereo.subpixel import _shift_right, refine_disparity_subpixel


# Freeze the old path (149d7df), including the lifetimes of its full-frame
# temporaries, so it is also a fair A/B timing reference.
def _reference_shift(right_gray, disp, delta):
    h, w = right_gray.shape
    xs = np.arange(w, dtype=np.float32)[None, :]
    ys = np.arange(h, dtype=np.float32)[:, None]
    mapx = np.broadcast_to(xs - disp - delta, (h, w)).astype(np.float32)
    mapy = np.broadcast_to(ys, (h, w)).astype(np.float32)
    return cv2.remap(right_gray, mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def reference_refine(left_gray, right_gray, disp, valid, window=5, max_offset=0.5):
    if left_gray.ndim == 3:
        left_gray = cv2.cvtColor(left_gray, cv2.COLOR_BGR2GRAY)
    if right_gray.ndim == 3:
        right_gray = cv2.cvtColor(right_gray, cv2.COLOR_BGR2GRAY)
    left_f = left_gray.astype(np.float32)
    d = np.where(valid, disp, 0.0).astype(np.float32)
    costs = []
    for delta in (-1.0, 0.0, 1.0):
        warped = _reference_shift(right_gray.astype(np.float32), d, delta)
        sad = np.abs(left_f - warped)
        costs.append(cv2.boxFilter(sad, -1, (window, window), normalize=True))
    c_m, c_0, c_p = costs
    denom = c_m - 2.0 * c_0 + c_p
    with np.errstate(divide="ignore", invalid="ignore"):
        offset = 0.5 * (c_m - c_p) / denom
    offset = np.clip(np.nan_to_num(offset, nan=0.0, posinf=0.0, neginf=0.0),
                     -max_offset, max_offset)
    offset[denom <= 1e-6] = 0.0
    out = d + offset
    out[~valid] = 0.0
    return out.astype(np.float32)


class TestSubpixelEquivalence(unittest.TestCase):
    def check(self, left, right, disp, valid, **kwargs):
        inputs = (left, right, disp, valid)
        before = [a.tobytes() for a in inputs]
        with np.errstate(invalid="ignore", over="ignore"):
            expected = reference_refine(*inputs, **kwargs)
            actual = refine_disparity_subpixel(*inputs, **kwargs)
        self.assertEqual(actual.shape, expected.shape)
        self.assertEqual(actual.dtype, np.float32)
        np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))
        for a, original in zip(inputs, before):
            self.assertEqual(a.tobytes(), original)
            self.assertFalse(np.shares_memory(actual, a))
        return actual

    def test_independent_gray_bgr_and_strided_readonly_inputs(self):
        rng = np.random.default_rng(704)
        left, right = [rng.integers(0, 256, (35, 91, 3), np.uint8)[::-2, ::-3]
                       for _ in range(2)]
        disp = rng.uniform(-7, 31, (35, 91)).astype('f4')[::-2, ::-3]
        valid = (rng.random((35, 91)) > .32)[::-2, ::-3]
        gray_l, gray_r = left[..., 0], right[..., 2]
        for a in (disp, valid, left, right, gray_l, gray_r):
            a.setflags(write=False)
        for i, l in enumerate((gray_l, left)):
            for j, r in enumerate((gray_r, right)):
                with self.subTest(left_color=i, right_color=j):
                    self.check(l, r, disp, valid)
        # A returned image must remain owned by this invocation after the next call.
        first = self.check(left, right, disp, valid)
        saved = first.tobytes()
        second = self.check(right, left, disp, valid)
        self.assertFalse(np.shares_memory(first, second))
        self.assertEqual(first.tobytes(), saved)

    def test_float_map_ties_replicated_edges_and_output_clipping(self):
        # Near half of OpenCV's 1/32 interpolation step; recomputing the other
        # two maps by adding/subtracting 1 to an already shifted map can change ties.
        rng = np.random.default_rng(801)
        h, w = 19, 79
        left, right = [rng.integers(0, 250, (h, w), np.uint16) for _ in range(2)]
        ties = np.array([-1 - 1/64, -1/64, 1/64, 31/64, 1 + 1/64, w - 1 + 1/64], 'f4')
        coords = np.r_[np.nextafter(ties, np.float32(-np.inf)), ties,
                       np.nextafter(ties, np.float32(np.inf)), -50000, w + 3, .25]
        coord_grid = rng.choice(coords, (h, w))
        disp = np.arange(w, dtype='f4')[None, :] - coord_grid
        disp[:, 0] = -np.resize(coords, h)  # no cancellation from column index here
        disp = np.asfortranarray(disp)
        valid = np.ones((h, w), bool)
        for window, bound in ((1, .5), (2, .03), (5, 0.), (7, np.float64(.1150000037)),
                              (4, -.125), (3, float('nan'))):
            with self.subTest(window=window, bound=bound):
                self.check(left, right, disp, valid, window=window, max_offset=bound)

    def test_invalid_nan_payloads_and_nonfinite_image_values(self):
        rng = np.random.default_rng(971)
        h, w = 21, 39
        left, right = [rng.normal(80, 22, (h, w)).astype('f4') for _ in range(2)]
        # Deliberately include signed NaN payloads, subnormals, signed zero,
        # infinities and out-of-range coordinates in both valid/invalid regions.
        bits = np.array([0x7fc01234, 0xffc05678, 0x7f800321, 0x7f800000, 0xff800000,
                         0x80000000, 0x00000001, 0x80000001, 0x7f7fffff], 'u4')
        disp = rng.uniform(-12, 48, (h, w)).astype('f4')
        disp[:2, :len(bits)] = bits.view('f4')
        valid = rng.random((h, w)) > .2
        valid[:2] = [[True], [False]]
        left[3, 5], right[7, 0], right[0, 6] = np.nan, np.inf, -np.inf
        self.check(left, right, disp, valid)
        self.check(right, left, disp, np.zeros_like(valid))

    def test_single_shift_compatibility_and_broadcast_images(self):
        rng = np.random.default_rng(581)
        h, w = 23, 37
        right = rng.integers(0, 240, (h, w), np.uint8)[::-1, ::-1]
        # The old single-shift helper accepted a row of float64 disparity;
        # keep the final cast after the subtraction (not before it).
        disp = rng.uniform(-4, 12, (1, w))
        for delta in (-1.0, 0.0, 1.0, 0.1250000009):
            expected = _reference_shift(right, disp, delta)
            np.testing.assert_array_equal(_shift_right(right, disp, delta), expected)
        left = right[::-1].copy()
        self.check(left, right[:1], disp, np.array(True))
        self.check(left[:1], right, disp, np.array(True))

    def test_flat_nonconvex_and_singleton_dimensions(self):
        rng = np.random.default_rng(441)
        for h, w in ((1, 1), (1, 15), (14, 1), (33, 44)):
            left = np.zeros((h, w), np.float64)
            right = np.full_like(left, 13)
            valid = rng.random((h, w)) > .18
            for d in (rng.uniform(-2, 20, (h, w)).astype('f2'),
                      rng.integers(-5, 30, (h, w), 'i2')):
                with self.subTest(shape=d.shape, dtype=d.dtype):
                    self.check(left, right, d, valid, window=7)
            right[:, ::2] += .000001
            self.check(left, right, d, valid, window=1)


if __name__ == '__main__':
    unittest.main()
