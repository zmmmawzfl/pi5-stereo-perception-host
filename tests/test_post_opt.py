"""Bit-exact A/B tests for the subpixel and temporal post-processing optimizations.

The reference copies below are the pre-optimization snapshots of
pc/stereo/subpixel.py and pc/temporal/filter.py.  Every comparison is on raw
bytes (including NaN payloads and signed zeros) plus the returned state/counters.
"""
import unittest
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from pc.stereo.subpixel import _shift_right, refine_disparity_subpixel
from pc.temporal import TemporalDisparityFilter


# --------------------------------------------------------------------------- #
# Frozen pre-optimization snapshots
# --------------------------------------------------------------------------- #
def _ref_right_shifts(right_gray, disp, deltas):
    h, w = right_gray.shape
    xs = np.arange(w, dtype=np.float32)[None, :]
    ys = np.arange(h, dtype=np.float32)[:, None]
    base_x = np.broadcast_to(xs - disp, (h, w))
    mapy = np.broadcast_to(ys, (h, w)).copy(order="C")
    shifted_x = np.empty_like(mapy)
    for delta in deltas:
        mapx = base_x if delta == 0 and base_x.dtype == np.float32 else np.subtract(
            base_x, delta, out=shifted_x)
        yield cv2.remap(right_gray, mapx, mapy, cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REPLICATE)


def _ref_shift_right(right_gray, disp, delta):
    return next(_ref_right_shifts(right_gray, disp, (delta,)))


def ref_refine_disparity_subpixel(left_gray, right_gray, disp, valid,
                                  window=5, max_offset=0.5):
    if left_gray.ndim == 3:
        left_gray = cv2.cvtColor(left_gray, cv2.COLOR_BGR2GRAY)
    if right_gray.ndim == 3:
        right_gray = cv2.cvtColor(right_gray, cv2.COLOR_BGR2GRAY)
    left_f = left_gray.astype(np.float32, copy=False)
    right_f = np.ascontiguousarray(right_gray, dtype=np.float32)
    d = np.where(valid, disp, 0.0).astype(np.float32, copy=False)
    costs = []
    for warped in _ref_right_shifts(right_f, d, (-1.0, 0.0, 1.0)):
        sad = np.subtract(left_f, warped, out=warped if left_f.shape == warped.shape else None)
        np.abs(sad, out=sad)
        costs.append(cv2.boxFilter(sad, -1, (window, window), normalize=True))
    offset, denom, c_p = costs
    denom *= 2.0
    np.subtract(offset, denom, out=denom)
    denom += c_p
    with np.errstate(divide="ignore", invalid="ignore"):
        offset -= c_p
        offset *= 0.5
        offset /= denom
    offset[~np.isfinite(offset)] = 0.0
    offset = np.clip(offset, -max_offset, max_offset)
    offset[denom <= 1e-6] = 0.0
    out = d + offset
    out[~valid] = 0.0
    return out.astype(np.float32, copy=False)


@dataclass
class _RefTemporalResult:
    disp: np.ndarray
    valid: np.ndarray
    source: Optional[np.ndarray]
    warm: bool
    reset: bool
    frames: int
    filled_px: int = 0
    smoothed_px: int = 0
    changed_px: int = 0

    def to_dict(self) -> dict:
        return {
            "warm": bool(self.warm),
            "reset": bool(self.reset),
            "frames": int(self.frames),
            "filled_px": int(self.filled_px),
            "smoothed_px": int(self.smoothed_px),
            "changed_px": int(self.changed_px),
        }


class _RefTemporalDisparityFilter:
    """Pre-optimization update() including its internal state layout."""

    def __init__(self, alpha=0.5, warmup_frames=3, max_gap=1,
                 jump_reset_px=1.5, hold_frames=1):
        self.alpha = float(alpha)
        self.warmup_frames = int(warmup_frames)
        self.max_gap = int(max_gap)
        self.jump_reset_px = float(jump_reset_px)
        self.hold_frames = int(hold_frames)
        if not (0.0 < self.alpha <= 1.0):
            raise ValueError("alpha 必须在 (0,1] 内")
        if self.warmup_frames < 1:
            raise ValueError("warmup_frames 必须 >=1")
        if self.max_gap < 1:
            raise ValueError("max_gap 必须 >=1")
        if self.jump_reset_px < 0:
            raise ValueError("jump_reset_px 不能为负")
        if self.hold_frames < 0:
            raise ValueError("hold_frames 不能为负")
        self._prev_disp = None
        self._prev_valid = None
        self._prev_source = None
        self._hold = None
        self._frames = 0
        self._last_pair_id = None

    def reset(self):
        self._clear_history()

    def _clear_history(self):
        self._prev_disp = None
        self._prev_valid = None
        self._prev_source = None
        self._hold = None
        self._frames = 0
        self._last_pair_id = None

    def update(self, disp, valid, source=None, pair_id=None):
        disp = np.asarray(disp, dtype=np.float32)
        valid = np.asarray(valid, dtype=bool)
        if disp.shape != valid.shape:
            raise ValueError("disp 与 valid 形状必须一致")
        if source is not None:
            source = np.asarray(source, dtype=np.uint8)
            if source.shape != disp.shape:
                raise ValueError("source 与 disp 形状必须一致")
        reset = False
        if self._prev_disp is not None and pair_id is not None and self._last_pair_id is not None:
            gap = int(pair_id) - int(self._last_pair_id)
            if gap < 0 or gap > self.max_gap:
                self._clear_history()
                reset = True
        if pair_id is not None:
            self._last_pair_id = int(pair_id)
        cur_valid = valid & (disp > 0) & np.isfinite(disp)
        cur_disp = np.where(cur_valid, disp, 0.0).astype(np.float32)
        self._frames += 1
        warm = self._frames >= self.warmup_frames
        if self._prev_disp is None:
            self._hold = np.zeros(disp.shape, dtype=np.int32)
            out_disp = cur_disp.copy()
            out_valid = cur_valid.copy()
            out_source = None if source is None else source.copy()
            filled = smoothed = changed = 0
        elif not warm:
            self._hold[cur_valid] = 0
            self._hold[~cur_valid] = 0
            out_disp = cur_disp.copy()
            out_valid = cur_valid.copy()
            out_source = None if source is None else source.copy()
            filled = smoothed = changed = 0
        else:
            prev_disp = self._prev_disp
            prev_valid = self._prev_valid
            prev_source = self._prev_source
            both = cur_valid & prev_valid & (prev_disp > 0)
            delta = np.abs(cur_disp - prev_disp)
            jump = both & (delta > self.jump_reset_px)
            smooth = both & ~jump
            out_disp = cur_disp.copy()
            out_valid = cur_valid.copy()
            out_source = None if source is None else source.copy()
            if smooth.any():
                out_disp[smooth] = (
                    self.alpha * cur_disp[smooth]
                    + (1.0 - self.alpha) * prev_disp[smooth]
                ).astype(np.float32)
            can_hold = (
                (~cur_valid) & prev_valid & (prev_disp > 0)
                & (self._hold < self.hold_frames)
            )
            if can_hold.any():
                out_disp[can_hold] = prev_disp[can_hold]
                out_valid[can_hold] = True
                if out_source is not None and prev_source is not None:
                    out_source[can_hold] = prev_source[can_hold]
                self._hold[can_hold] += 1
            self._hold[cur_valid] = 0
            exhausted = (~cur_valid) & (~can_hold)
            self._hold[exhausted] = 0
            filled = int(np.count_nonzero(can_hold))
            smoothed = int(np.count_nonzero(smooth))
            changed = int(np.count_nonzero(jump))
        self._prev_disp = out_disp.copy()
        self._prev_valid = out_valid.copy()
        self._prev_source = None if out_source is None else out_source.copy()
        return _RefTemporalResult(
            disp=out_disp, valid=out_valid, source=out_source,
            warm=warm, reset=reset, frames=self._frames,
            filled_px=filled, smoothed_px=smoothed, changed_px=changed,
        )


def _assert_same_array(case, actual, expected):
    case.assertEqual(actual.shape, expected.shape)
    case.assertEqual(actual.dtype, expected.dtype)
    case.assertEqual(actual.tobytes(), expected.tobytes())


def _special_f32():
    bits = np.array([0x7fc01234, 0xffc05678, 0x7f800321, 0x7f800000, 0xff800000,
                     0x80000000, 0x00000001, 0x80000001, 0x7f7fffff, 0x00000000,
                     0x3f800000, 0xbf800000], "u4")
    return bits.view("f4")


# --------------------------------------------------------------------------- #
# Subpixel
# --------------------------------------------------------------------------- #
class TestSubpixelPostOpt(unittest.TestCase):
    def check(self, left, right, disp, valid, **kwargs):
        snap = [a.tobytes() if isinstance(a, np.ndarray) else a
                for a in (left, right, disp, valid)]
        with np.errstate(all="ignore"):
            expected = ref_refine_disparity_subpixel(left, right, disp, valid, **kwargs)
            actual = refine_disparity_subpixel(left, right, disp, valid, **kwargs)
        _assert_same_array(self, actual, expected)
        for a, before in zip((left, right, disp, valid), snap):
            if isinstance(a, np.ndarray):
                self.assertEqual(a.tobytes(), before)
                self.assertFalse(np.shares_memory(actual, a))
        return actual

    def test_random_inputs_and_both_clip_paths(self):
        rng = np.random.default_rng(2026)
        max_offsets = (0.5, 1.0, 0.03, 1e-9, float("inf"),  # optimized path
                       0.0, -0.125, float("nan"), -float("inf"),  # reference order
                       np.float64(0.1150000037), np.float32(0.5))
        for i in range(16):
            h, w = int(rng.integers(1, 34)), int(rng.integers(1, 61))
            img_dtypes = ("u1", "u2", "f4", "f8", "i2")
            ld, rd = rng.choice(img_dtypes), rng.choice(img_dtypes)
            if ld in ("u1", "u2", "i2"):
                left = rng.integers(0, 200, (h, w)).astype(ld)
            else:
                left = rng.normal(50, 40, (h, w)).astype(ld)
            if rd in ("u1", "u2", "i2"):
                right = rng.integers(0, 200, (h, w)).astype(rd)
            else:
                right = rng.normal(50, 40, (h, w)).astype(rd)
            dd = rng.choice(["f4", "f2", "f8", "i2"])
            disp = (rng.uniform(-8, 45, (h, w)) if dd in ("f4", "f2", "f8")
                    else rng.integers(-8, 45, (h, w))).astype(dd)
            valid = rng.random((h, w)) < rng.choice([0.0, 0.1, 0.5, 0.9, 1.0])
            window = int(rng.choice([1, 2, 3, 4, 5, 7, 8]))
            max_offset = max_offsets[i % len(max_offsets)]
            with self.subTest(i=i, window=window, max_offset=max_offset):
                self.check(left, right, disp, valid, window=window,
                           max_offset=max_offset)

    def test_special_values_nan_payloads_and_image_modes(self):
        rng = np.random.default_rng(771)
        h, w = 19, 41
        left = rng.normal(80, 22, (h, w)).astype("f4")
        right = rng.normal(80, 22, (h, w)).astype("f4")
        bits = _special_f32()
        for arr in (left, right):
            arr.ravel()[:len(bits)] = bits
            arr[0, :len(bits)] = bits
        disp = rng.uniform(-12, 48, (h, w)).astype("f4")
        disp.ravel()[:len(bits)] = bits
        disp[1, :len(bits)] = bits
        valid = rng.random((h, w)) > 0.2
        valid[0] = True
        valid[1, ::2] = False
        for max_offset in (0.5, 0.0, -0.125, float("nan"), float("inf"), -float("inf")):
            self.check(left, right, disp, valid, max_offset=max_offset)
            self.check(left, right, disp, np.ones((h, w), bool), window=1,
                       max_offset=max_offset)
        # Scalar / all-false masks and BGR + strided read-only inputs.
        for mask in (np.array(True), np.array(False)):
            self.check(left, right, disp, mask)
        left_bgr = rng.integers(0, 256, (h * 2, w * 2, 3), np.uint8)[::2, ::2]
        right_bgr = rng.integers(0, 256, (h * 2, w * 2, 3), np.uint8)[::2, ::2]
        disp_str = rng.uniform(-5, 30, (h, w)).astype("f4")[::1, ::-1]
        valid_str = (rng.random((h, w)) > 0.3)[::-1, ::1]
        for arr in (left_bgr, right_bgr, disp_str, valid_str):
            arr.setflags(write=False)
        self.check(left_bgr, right_bgr, disp_str, valid_str)
        self.check(left_bgr[..., 0], right_bgr[..., 2], disp_str, valid_str)

    def test_float_map_ties_and_singleton_broadcast_shapes(self):
        rng = np.random.default_rng(881)
        h, w = 13, 37
        ties = np.array([-1 - 1/64, -1/64, 1/64, 31/64, 1 + 1/64, w - 1 + 1/64], "f4")
        coords = np.r_[np.nextafter(ties, np.float32(-np.inf)), ties,
                       np.nextafter(ties, np.float32(np.inf)), -50000, w + 3, .25]
        grid = rng.choice(coords, (h, w))
        disp = np.asfortranarray(np.arange(w, dtype="f4")[None, :] - grid)
        left = rng.integers(0, 250, (h, w), np.uint16)
        right = rng.integers(0, 250, (h, w), np.uint16)
        valid = np.ones((h, w), bool)
        for window, bound in ((1, 0.5), (2, 0.03), (5, 0.0), (7, np.float64(0.1150000037)),
                              (4, -0.125), (3, float("nan"))):
            self.check(left, right, disp, valid, window=window, max_offset=bound)
        for hh, ww in ((1, 1), (1, 15), (14, 1), (33, 44)):
            l = np.zeros((hh, ww), np.float64)
            r = np.full_like(l, 13)
            rr = rng.random((hh, ww)) > 0.18
            for d in (rng.uniform(-2, 20, (hh, ww)).astype("f2"),
                      rng.integers(-5, 30, (hh, ww), "i2")):
                self.check(l, r, d, rr, window=7)
        # Broadcast inputs from the original test suite.
        drow = rng.uniform(-4, 12, (1, w))
        self.check(left, right[:1], drow, np.array(True))
        self.check(left[:1], right, drow, np.array(True))

    def test_shift_right_and_returned_array_independence(self):
        rng = np.random.default_rng(581)
        h, w = 23, 37
        right = rng.integers(0, 240, (h, w), np.uint8)[::-1, ::-1]
        disp = rng.uniform(-4, 12, (1, w))
        for delta in (-1.0, 0.0, 1.0, 0.1250000009, -0.0):
            with np.errstate(all="ignore"):
                expected = _ref_shift_right(right, disp, delta)
                actual = _shift_right(right, disp, delta)
            _assert_same_array(self, actual, expected)
            self.assertFalse(np.shares_memory(actual, right))
            self.assertFalse(np.shares_memory(actual, disp))
        left = right[::-1].copy()
        valid = (rng.random((h, w)) > 0.25)
        disp2 = rng.uniform(-3, 25, (h, w)).astype("f4")
        first = self.check(left, right, disp2, valid)
        saved = first.tobytes()
        second = self.check(right, left, disp2, valid)
        self.assertFalse(np.shares_memory(first, second))
        self.assertEqual(first.tobytes(), saved)

    def test_large_frame_and_cache_reuse(self):
        rng = np.random.default_rng(9)
        h, w = 120, 160
        left = rng.integers(0, 256, (h // 4, w // 4), np.uint8)
        left = cv2.resize(left, (w, h))
        right = rng.integers(0, 256, (h // 4, w // 4), np.uint8)
        right = cv2.resize(right, (w, h))
        base = cv2.resize(rng.uniform(2, 40, (h // 8, w // 8)).astype("f4"),
                          (w, h), interpolation=cv2.INTER_LINEAR)
        disp = (base + rng.uniform(-0.5, 0.5, (h, w))).astype("f4")
        valid = rng.random((h, w)) < 0.7
        disp[~valid] = 0.0
        for _ in range(3):
            out = self.check(left, right, disp, valid)
            self.assertEqual(out.dtype, np.float32)

    def test_all_valid_readonly_and_concurrent_calls(self):
        import threading
        rng = np.random.default_rng(610)
        h, w = 37, 53
        left = rng.integers(0, 256, (h, w), np.uint8)
        right = rng.integers(0, 256, (h, w), np.uint8)
        disp = rng.uniform(1, 32, (h, w)).astype('f4')
        valid = np.ones((h, w), bool)
        for arr in (left, right, disp, valid):
            arr.setflags(write=False)
        with np.errstate(all='ignore'):
            expected = ref_refine_disparity_subpixel(left, right, disp, valid)
            actual = refine_disparity_subpixel(left, right, disp, valid)
        _assert_same_array(self, actual, expected)
        self.assertFalse(np.shares_memory(actual, disp))
        # Concurrent callers in the pipeline share the row-map cache; read-only maps
        # must stay deterministic and each call must own its result.
        results = {}
        barrier = threading.Barrier(4)
        def worker(k):
            barrier.wait()
            for _ in range(5):
                results[k] = refine_disparity_subpixel(left, right, disp, valid)
        threads = [threading.Thread(target=worker, args=(k,)) for k in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        for k in range(4):
            _assert_same_array(self, results[k], expected)
            self.assertFalse(np.shares_memory(results[k], disp))


# --------------------------------------------------------------------------- #
# Temporal
# --------------------------------------------------------------------------- #
class TestTemporalPostOpt(unittest.TestCase):
    def run_pair(self, params, frames, pair_ids=None, mutate=False, reset_at=()):
        ref = _RefTemporalDisparityFilter(**params)
        new = TemporalDisparityFilter(**params)
        prev_res = None
        for i, (disp, valid, source) in enumerate(frames):
            if i in reset_at:
                ref.reset()
                new.reset()
            pair_id = None if pair_ids is None else pair_ids[i]
            snap = (disp.tobytes(), valid.tobytes(),
                    None if source is None else source.tobytes())
            r_ref = ref.update(disp.copy(), valid.copy(),
                               None if source is None else source.copy(),
                               pair_id=pair_id)
            r_new = new.update(disp, valid, source, pair_id=pair_id)
            self.assertEqual((disp.tobytes(), valid.tobytes(),
                              None if source is None else source.tobytes()), snap)
            for field in ("warm", "reset", "frames", "filled_px",
                          "smoothed_px", "changed_px"):
                self.assertEqual(getattr(r_new, field), getattr(r_ref, field),
                                 msg=f"frame {i} field {field}")
            self.assertEqual(r_new.to_dict(), r_ref.to_dict())
            _assert_same_array(self, r_new.disp, r_ref.disp)
            _assert_same_array(self, r_new.valid, r_ref.valid)
            if r_ref.source is None or r_new.source is None:
                self.assertIs(r_new.source, r_ref.source)
            else:
                _assert_same_array(self, r_new.source, r_ref.source)
            # Returned arrays must not share writable memory with internal history.
            self.assertFalse(np.shares_memory(r_new.disp, new._prev_disp))
            self.assertFalse(np.shares_memory(r_new.valid, new._prev_valid))
            if r_new.source is not None:
                self.assertFalse(np.shares_memory(r_new.source, new._prev_source))
            self.assertFalse(np.shares_memory(r_new.disp, disp))
            self.assertFalse(np.shares_memory(r_new.valid, valid))
            if source is not None:
                self.assertFalse(np.shares_memory(r_new.source, source))
            if prev_res is not None:
                self.assertFalse(np.shares_memory(r_new.disp, prev_res.disp))
                self.assertFalse(np.shares_memory(r_new.valid, prev_res.valid))
                if r_new.source is not None and prev_res.source is not None:
                    self.assertFalse(np.shares_memory(r_new.source, prev_res.source))
            # Internal state must match the reference bit-for-bit.
            _assert_same_array(self, new._prev_disp, ref._prev_disp)
            _assert_same_array(self, new._prev_valid, ref._prev_valid)
            if ref._prev_source is None or new._prev_source is None:
                self.assertIs(new._prev_source, ref._prev_source)
            else:
                _assert_same_array(self, new._prev_source, ref._prev_source)
            _assert_same_array(self, new._hold, ref._hold)
            self.assertEqual(new._frames, ref._frames)
            self.assertEqual(new._last_pair_id, ref._last_pair_id)
            prev_res = r_new
            if mutate:
                # Mutating a returned array must not leak into the next frame.
                r_new.disp[:] = 999.0
                r_new.valid[:] = False
                if r_new.source is not None:
                    r_new.source[:] = 7
        return new, ref

    @staticmethod
    def _stream(rng, shape, n, hold_frames):
        frames = []
        base = rng.uniform(2, 45, shape).astype("f4")
        for i in range(n):
            disp = base + rng.normal(0, 0.2, shape).astype("f4")
            if i % 4 == 1:
                bits = _special_f32()
                k = min(disp.size, bits.size)
                disp.ravel()[:k] = bits[:k]
            if shape[0] >= 4 and shape[1] >= 4 and i % 3 == 2:
                with np.errstate(invalid="ignore"):
                    disp[:shape[0] // 3, :shape[1] // 3] += np.float32(rng.uniform(2, 20))
            valid = rng.random(shape) > rng.choice([0.0, 0.05, 0.3, 0.7, 1.0])
            if shape[0] >= 4 and shape[1] >= 4 and i % 5 == 3:
                valid[:shape[0] // 2, :shape[1] // 2] = False
            disp = np.where(valid, disp,
                            np.where(rng.random(shape) < 0.5, 0.0, np.nan)).astype("f4")
            source = None if i % 3 == 1 else rng.integers(0, 5, shape, dtype=np.uint8)
            frames.append((disp, valid, source))
        return frames

    def test_steady_jump_hold_source_and_mutation_safety(self):
        rng = np.random.default_rng(301)
        params = dict(alpha=0.5, warmup_frames=3, max_gap=1,
                      jump_reset_px=1.5, hold_frames=1)
        for shape in ((6, 8), (35, 91), (1, 1), (3, 5)):
            for mutate in (False, True):
                with self.subTest(shape=shape, mutate=mutate):
                    frames = self._stream(rng, shape, 9, 1)
                    self.run_pair(params, frames, list(range(9)), mutate=mutate)

    def test_warmup_gap_reset_and_pair_id_patterns(self):
        rng = np.random.default_rng(302)
        params = dict(alpha=0.5, warmup_frames=3, max_gap=2,
                      jump_reset_px=1.5, hold_frames=1)
        frames = self._stream(rng, (12, 20), 10, 1)
        for pair_ids in (
            None,
            list(range(10)),
            [0, 1, 5, 6, 4, 5, 5, 9, 10, 11],  # gap, negative, duplicate
            [10, 11, 12, 15, 14, 15, 16, 17, 20, 21],
        ):
            with self.subTest(pair_ids=pair_ids):
                self.run_pair(params, frames, pair_ids)
        self.run_pair(params, frames, list(range(10)), reset_at=(0, 3, 7))
        # Single-frame and warmup pass-through with no pair_id.
        for warmup in (1, 2, 5):
            self.run_pair(dict(alpha=0.4, warmup_frames=warmup, max_gap=1,
                               jump_reset_px=1.0, hold_frames=1),
                          self._stream(rng, (7, 9), 6, 1))

    def test_alpha_hold_and_jump_parameter_edges(self):
        rng = np.random.default_rng(303)
        for alpha in (1e-7, 0.3, 0.5, 0.9999999, 1.0):
            for hold_frames in (0, 1, 2, 3):
                params = dict(alpha=alpha, warmup_frames=2, max_gap=1,
                              jump_reset_px=1.5, hold_frames=hold_frames)
                frames = self._stream(rng, (10, 14), 8, hold_frames)
                with self.subTest(alpha=alpha, hold=hold_frames):
                    self.run_pair(params, frames, list(range(8)))
        for jump in (0.0, 1.5, 100.0, float("inf"), float("nan")):
            params = dict(alpha=0.5, warmup_frames=1, max_gap=1,
                          jump_reset_px=jump, hold_frames=1)
            frames = self._stream(rng, (9, 11), 7, 1)
            with self.subTest(jump=jump):
                self.run_pair(params, frames)

    def test_special_disp_extremes_and_source_toggling(self):
        rng = np.random.default_rng(304)
        h, w = 11, 19
        bits = _special_f32()
        frames = []
        for i in range(8):
            disp = rng.uniform(-2, 40, (h, w)).astype("f4")
            if i in (0, 3, 6):
                disp.ravel()[:bits.size] = bits
            # Include signed zero, subnormals, FLT_MAX, NaN payloads in valid pixels.
            valid = np.ones((h, w), bool) if i % 2 == 0 else rng.random((h, w)) > 0.4
            if i == 2:
                valid[:] = False
            source = None if i in (1, 4, 5) else rng.integers(0, 4, (h, w), dtype=np.uint8)
            frames.append((disp, valid, source))
        params = dict(alpha=0.37, warmup_frames=2, max_gap=2,
                      jump_reset_px=1.5, hold_frames=2)
        self.run_pair(params, frames, list(range(8)), mutate=True)

    def test_dense_and_sparse_smooth_paths_and_larger_frame(self):
        rng = np.random.default_rng(305)
        params = dict(alpha=0.5, warmup_frames=2, max_gap=1,
                      jump_reset_px=1.5, hold_frames=1)
        # Explicitly exercise dense smooth (>= 1/4 of pixels), sparse smooth and
        # all-held / all-invalid frames on a larger frame.
        h, w = 120, 160
        base = cv2.resize(rng.uniform(3, 40, (h // 16, w // 16)).astype("f4"),
                          (w, h), interpolation=cv2.INTER_LINEAR)
        frames = []
        for i in range(7):
            disp = base + rng.normal(0, 0.1, (h, w)).astype("f4")
            valid = np.ones((h, w), bool)
            if i == 2:
                valid[:] = False
            elif i == 3:
                valid[: h // 2, : w // 2] = False
            elif i == 5:
                valid = rng.random((h, w)) > 0.85
                disp[~valid] = 0.0
            source = rng.integers(0, 3, (h, w), dtype=np.uint8) if i != 4 else None
            frames.append((disp, valid, source))
        self.run_pair(params, frames, list(range(7)))
        # hold_frames=0 must leave internal hold all-zero like the reference.
        self.run_pair(dict(params, hold_frames=0), frames, list(range(7)))

    def test_validation_and_shape_change_behaviour(self):
        for cls in (_RefTemporalDisparityFilter, TemporalDisparityFilter):
            with self.assertRaises(ValueError):
                cls().update(np.zeros((2, 2), np.float32), np.zeros((3, 3), bool))
            with self.assertRaises(ValueError):
                cls().update(np.zeros((2, 2), np.float32), np.ones((2, 2), bool),
                             source=np.zeros((3, 3), np.uint8))
            with self.assertRaises(ValueError):
                cls(alpha=0.0)
            with self.assertRaises(ValueError):
                cls(hold_frames=-1)
        outcomes = []
        for cls in (_RefTemporalDisparityFilter, TemporalDisparityFilter):
            flt = cls(alpha=0.5, warmup_frames=2, hold_frames=1)
            try:
                flt.update(np.ones((4, 5), "f4"), np.ones((4, 5), bool), pair_id=0)
                flt.update(np.ones((4, 5), "f4"), np.ones((4, 5), bool), pair_id=1)
                flt.update(np.ones((2, 5), "f4"), np.ones((2, 5), bool), pair_id=2)
                outcomes.append(None)
            except Exception as exc:  # shape change is unsupported
                outcomes.append(type(exc))
        # 旧参考实现按路径抛 IndexError/ValueError；新实现统一为清晰 ValueError。
        self.assertEqual(outcomes[1], ValueError)
        self.assertIn(outcomes[0], (IndexError, ValueError))


if __name__ == "__main__":
    unittest.main()
