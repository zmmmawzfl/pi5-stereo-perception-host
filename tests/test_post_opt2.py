"""Focused bit-exact A/B tests for the second-round post-processing optimizations."""
import unittest

import cv2
import numpy as np

from pc.stereo.subpixel import (
    _row_mapy3,
    _shift_right,
    _three_right_shifts,
    refine_disparity_subpixel,
)
from pc.temporal import TemporalDisparityFilter
from tests.test_post_opt import (
    _RefTemporalDisparityFilter,
    _ref_right_shifts,
    _special_f32,
    ref_refine_disparity_subpixel,
)


def _same_array(case, actual, expected, msg=""):
    case.assertEqual(actual.shape, expected.shape, msg=msg)
    case.assertEqual(actual.dtype, expected.dtype, msg=msg)
    case.assertEqual(actual.tobytes(), expected.tobytes(), msg=msg)


class TestSubpixelRound2(unittest.TestCase):
    def check(self, left, right, disp, valid, **kwargs):
        snap = [a.tobytes() if isinstance(a, np.ndarray) else a
                for a in (left, right, disp, valid)]
        # The frozen reference predates the round-2 baseline's same-shape
        # np.where(valid, ...) branch, so it only accepts bool masks directly.
        # For truthy numeric masks with the same shape as disp, boolean casting is
        # exactly the old truthiness semantics (0/False -> False, NaN/inf -> True).
        ref_valid = valid
        if (isinstance(valid, np.ndarray) and valid.dtype.kind != "b"
                and valid.shape == np.shape(disp)):
            ref_valid = valid.astype(bool)
        elif not isinstance(valid, np.ndarray) or valid.dtype.kind == "b":
            # New semantics: Python/0-d scalar masks follow bool truthiness (all-true /
            # all-false) and broadcastable masks broadcast to the natural output
            # shape. The frozen reference's out[~valid] row trick only handles these
            # when given a 0-d bool array or an already-broadcast bool mask.
            norm = np.asarray(valid, dtype=bool)
            if norm.ndim == 0:
                ref_valid = norm
            else:
                out_shape = np.broadcast_shapes(
                    np.shape(disp), np.shape(left)[:2], np.shape(right)[:2])
                ref_valid = np.broadcast_to(norm, out_shape)
        with np.errstate(all="ignore"):
            expected = ref_refine_disparity_subpixel(left, right, disp, ref_valid,
                                                     **kwargs)
            actual = refine_disparity_subpixel(left, right, disp, valid,
                                               **kwargs)
        _same_array(self, actual, expected)
        for arr, before in zip((left, right, disp, valid), snap):
            if isinstance(arr, np.ndarray):
                self.assertEqual(arr.tobytes(), before)
                self.assertFalse(np.shares_memory(actual, arr))
        return actual

    def test_three_right_shifts_matches_independent_remaps(self):
        rng = np.random.default_rng(2201)
        h, w = 37, 53
        right = rng.integers(0, 256, (h, w), np.uint8)
        right_f = np.ascontiguousarray(right, dtype=np.float32)
        bits = _special_f32()
        for i in range(4):
            if i == 0:
                disp = rng.uniform(-8, 40, (h, w)).astype("f4")
            elif i == 1:
                disp = rng.uniform(-8, 40, (h, w)).astype("f4")
                disp.ravel()[:bits.size] = bits
                disp[0, :bits.size] = bits
            elif i == 2:
                disp = np.zeros((h, w), "f4")
                disp[: h // 2] = np.float32(0.25)
            else:
                disp = rng.integers(-4, 32, (h, w)).astype("f4")
            with np.errstate(all="ignore"):
                got = _three_right_shifts(right_f, disp)
                want = [next(_ref_right_shifts(right_f, disp, (delta,)))
                        for delta in (-1.0, 0.0, 1.0)]
            self.assertEqual(len(got), 3)
            for k, (g, e) in enumerate(zip(got, want)):
                _same_array(self, g, e, msg=f"case {i} delta {k}")
                self.assertFalse(np.shares_memory(g, disp))
                self.assertFalse(np.shares_memory(g, right_f))
            # The single remap output is one buffer sliced by rows; slices must not
            # overlap each other.
            self.assertFalse(np.shares_memory(got[0], got[1]))
            self.assertFalse(np.shares_memory(got[1], got[2]))
        # Cached row grid is read-only and exactly the tiled y grid.
        mapy = _row_mapy3(h, w)
        self.assertFalse(mapy.flags.writeable)
        self.assertEqual(mapy.shape, (3 * h, w))
        expect = np.broadcast_to(
            np.arange(h, dtype=np.float32)[:, None], (h, w)).astype("f4")
        _same_array(self, mapy[:h], expect)
        _same_array(self, mapy[h:2 * h], expect)
        _same_array(self, mapy[2 * h:], expect)
        self.assertIs(_row_mapy3(h, w), mapy)
        # Shape mismatch between disp and right image falls back to three remaps.
        left = rng.integers(0, 256, (h, w), np.uint8)
        drow = rng.uniform(-2, 20, (1, w)).astype("f4")
        self.check(left, right, drow, np.array(True))
        # Row-shaped bool masks now broadcast to the output shape instead of raising
        # the old IndexError; compare against the reference given a broadcast mask.
        row_mask = np.ones((1, w), bool)
        self.check(left, right, drow, row_mask)
        self.check(left[:1], right, drow, row_mask)

    def test_finite_int_fast_path_and_special_float_fallback(self):
        rng = np.random.default_rng(2202)
        h, w = 29, 47
        bits = _special_f32()
        disp_base = rng.uniform(-2, 45, (h, w)).astype("f4")
        disp_base.ravel()[:bits.size] = bits
        disp_base[1, :bits.size] = bits
        valid = rng.random((h, w)) > 0.25
        valid[0] = True
        valid[1, ::2] = False
        for ld, rd in (("u1", "u1"), ("u2", "u2"), ("i1", "i2"), ("u2", "i1"),
                       ("b", "b")):
            if ld == "b":
                left = rng.random((h, w)) > 0.5
                right = rng.random((h, w)) > 0.5
            else:
                info = np.iinfo(ld)
                left = rng.integers(max(0, info.min), min(200, info.max + 1),
                                    (h, w)).astype(ld)
                rinfo = np.iinfo(rd)
                right = rng.integers(max(0, rinfo.min), min(200, rinfo.max + 1),
                                     (h, w)).astype(rd)
            for window in (1, 3, 5):
                with self.subTest(ld=ld, rd=rd, window=window):
                    self.check(left, right, disp_base, valid, window=window)
        # NaN payloads / infinities in float images must keep the NumPy path.
        left_f = rng.normal(80, 25, (h, w)).astype("f4")
        right_f = rng.normal(80, 25, (h, w)).astype("f4")
        for arr in (left_f, right_f):
            arr.ravel()[:bits.size] = bits
            arr[0, :bits.size] = bits
        for valid_mask in (valid, np.ones((h, w), bool)):
            self.check(left_f, right_f, disp_base, valid_mask)
            self.check(left_f, right_f, disp_base, valid_mask,
                       max_offset=float("inf"))
        # Mixed int/float image keeps the special-value path as well.
        self.check(rng.integers(0, 256, (h, w), np.uint8), right_f, disp_base,
                   valid)
        self.check(left_f, rng.integers(0, 256, (h, w), np.uint8), disp_base,
                   valid)

    def test_valid_dtypes_scalars_and_empty_shapes(self):
        rng = np.random.default_rng(2203)
        h, w = 17, 23
        left = rng.integers(0, 256, (h, w), np.uint8)
        right = rng.integers(0, 256, (h, w), np.uint8)
        disp = rng.uniform(0, 12, (h, w)).astype("f4")
        base_mask = rng.random((h, w)) > 0.35
        base_mask[0, 0] = False
        for dt in (np.bool_, np.uint8, np.int8, np.int16, np.int32, np.int64,
                   np.float32, np.float64):
            valid = base_mask.astype(dt)
            if dt not in (np.bool_,):
                valid = valid * (2 if dt != np.float32 and dt != np.float64 else 0.5)
            with self.subTest(valid_dtype=dt):
                self.check(left, right, disp, valid)
            all_valid = (np.ones((h, w), bool) * (2 if dt != np.float32 and
                                                 dt != np.float64 else 0.5)).astype(dt)
            with self.subTest(valid_dtype=dt, all_valid=True):
                self.check(left, right, disp, all_valid)
        # NaN / inf in a float mask are truthy in both the reference and new path.
        for special in (np.nan, np.inf):
            valid = base_mask.astype(np.float32)
            valid[0, 1] = special
            self.check(left, right, disp, valid)
        # Scalar masks: Python True/False now behave as all-true/all-false instead of
        # the old ~True == -2 row-index corruption; 0-d arrays match that semantics.
        for mask in (np.array(True), np.array(False), True, False, 2, 0):
            self.check(left, right, disp, mask)
        self.check(left, right, disp[0], base_mask)
        # Empty shapes: cv2.absdiff would return None, so the fallback must stay.
        for shape in ((0, 5), (5, 0), (0, 0), (1, 0), (0, 1)):
            shape_h, shape_w = shape
            l0 = np.zeros(shape, np.uint8)
            r0 = np.zeros(shape, np.uint8)
            d0 = np.zeros(shape, "f4")
            v0 = np.zeros(shape, bool)
            outcomes = []
            for fn in (ref_refine_disparity_subpixel, refine_disparity_subpixel):
                try:
                    with np.errstate(all="ignore"):
                        out = fn(l0, r0, d0, v0)
                    outcomes.append(("ok", out.shape, out.dtype, out.tobytes()))
                except Exception as exc:
                    outcomes.append((type(exc).__name__, str(exc)))
            self.assertEqual(outcomes[0], outcomes[1], msg=f"shape={shape}")
        # 0-d inputs fail identically before any remap.
        outcomes = []
        for fn in (ref_refine_disparity_subpixel, refine_disparity_subpixel):
            try:
                fn(np.array(10, np.uint8), np.array(20, np.uint8),
                   np.array(3.0, "f4"), np.array(True))
                outcomes.append(None)
            except Exception as exc:
                outcomes.append((type(exc).__name__, str(exc)))
        self.assertEqual(outcomes[0], outcomes[1])

    def test_post_zeroing_and_max_offset_edges(self):
        rng = np.random.default_rng(2204)
        h, w = 21, 33
        # Constant images force denom == 0, i.e. non-finite offset before masking.
        for value in (0, 7, 255):
            left = np.full((h, w), value, np.uint8)
            right = np.full((h, w), value, np.uint8)
            disp = rng.uniform(0, 20, (h, w)).astype("f4")
            valid = rng.random((h, w)) > 0.3
            for bound in (0.5, 1e-9, float("inf"), 0.0, -0.125,
                          float("nan"), np.float64(0.1150000037),
                          np.float32(0.5), True, 2):
                self.check(left, right, disp, valid, max_offset=bound)
                self.check(left, right, disp, np.ones((h, w), bool),
                           max_offset=bound)
        # Valid but disp has NaN/inf: costs stay finite while d is non-finite.
        left = rng.integers(0, 256, (h, w), np.uint8)
        right = rng.integers(0, 256, (h, w), np.uint8)
        disp = rng.uniform(0, 10, (h, w)).astype("f4")
        disp[0, :4] = np.array([np.nan, np.inf, -np.inf, -0.0], "f4")
        valid = rng.random((h, w)) > 0.2
        valid[0, :4] = True
        for bound in (0.5, 1.0, 0.03, 1e-9, float("inf")):
            out = self.check(left, right, disp, valid, max_offset=bound)
            self.assertEqual(out.dtype, np.float32)
        # All-valid read-only f32 disp reuses the input view internally but the
        # returned array must still be independent and writeable.
        disp_ro = rng.uniform(1, 32, (h, w)).astype("f4")
        disp_ro.setflags(write=False)
        valid_ro = np.ones((h, w), bool)
        valid_ro.setflags(write=False)
        out = self.check(left, right, disp_ro, valid_ro)
        self.assertTrue(out.flags.writeable)
        out[0, 0] = -123.0
        self.assertEqual(disp_ro[0, 0], ref_refine_disparity_subpixel(
            left, right, disp_ro, valid_ro)[0, 0])

    def test_concurrent_refine_mixed_shapes(self):
        import threading
        rng = np.random.default_rng(2205)
        cases = []
        for shape, window, offset in (((37, 53), 5, 0.5), ((120, 160), 3, 0.5),
                                      ((23, 31), 1, 0.125), ((37, 53), 7, 1.0)):
            h, w = shape
            left = rng.integers(0, 256, shape, np.uint8)
            right = rng.integers(0, 256, shape, np.uint8)
            disp = rng.uniform(0, 30, shape).astype("f4")
            valid = rng.random(shape) > 0.3
            with np.errstate(all="ignore"):
                expected = ref_refine_disparity_subpixel(
                    left, right, disp, valid, window=window, max_offset=offset)
            cases.append((left, right, disp, valid, window, offset, expected))
        results = [None] * (len(cases) * 2)
        barrier = threading.Barrier(len(results))
        def worker(k):
            left, right, disp, valid, window, offset, expected = cases[k % len(cases)]
            barrier.wait()
            out = refine_disparity_subpixel(left, right, disp, valid,
                                            window=window, max_offset=offset)
            results[k] = out
        threads = [threading.Thread(target=worker, args=(k,))
                   for k in range(len(results))]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        for k, out in enumerate(results):
            expected = cases[k % len(cases)][-1]
            _same_array(self, out, expected, msg=f"thread {k}")


class TestTemporalRound2(unittest.TestCase):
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
            _same_array(self, r_new.disp, r_ref.disp, msg=f"frame {i} disp")
            _same_array(self, r_new.valid, r_ref.valid, msg=f"frame {i} valid")
            if r_ref.source is None or r_new.source is None:
                self.assertIs(r_new.source, r_ref.source)
            else:
                _same_array(self, r_new.source, r_ref.source,
                            msg=f"frame {i} source")
            # Returned arrays never share memory with internal history, scratch
            # buffers, inputs, or earlier results.
            self.assertFalse(np.shares_memory(r_new.disp, new._prev_disp))
            self.assertFalse(np.shares_memory(r_new.valid, new._prev_valid))
            if r_new.source is not None:
                self.assertFalse(np.shares_memory(r_new.source, new._prev_source))
            self.assertFalse(np.shares_memory(r_new.disp, disp))
            self.assertFalse(np.shares_memory(r_new.valid, valid))
            if source is not None:
                self.assertFalse(np.shares_memory(r_new.source, source))
            for name, buf in new._scratch.items():
                self.assertFalse(np.shares_memory(r_new.disp, buf), msg=name)
                self.assertFalse(np.shares_memory(r_new.valid, buf), msg=name)
                if r_new.source is not None:
                    self.assertFalse(np.shares_memory(r_new.source, buf), msg=name)
            if prev_res is not None:
                self.assertFalse(np.shares_memory(r_new.disp, prev_res.disp))
                self.assertFalse(np.shares_memory(r_new.valid, prev_res.valid))
                if r_new.source is not None and prev_res.source is not None:
                    self.assertFalse(np.shares_memory(r_new.source, prev_res.source))
            _same_array(self, new._prev_disp, ref._prev_disp, msg=f"frame {i} state")
            _same_array(self, new._prev_valid, ref._prev_valid, msg=f"frame {i} state")
            if ref._prev_source is None or new._prev_source is None:
                self.assertIs(new._prev_source, ref._prev_source)
            else:
                _same_array(self, new._prev_source, ref._prev_source,
                            msg=f"frame {i} state")
            _same_array(self, new._hold, ref._hold, msg=f"frame {i} hold")
            self.assertEqual(new._frames, ref._frames)
            self.assertEqual(new._last_pair_id, ref._last_pair_id)
            # Invariant relied on to replace prev_valid & (prev_disp > 0).
            self.assertTrue(np.all(~(new._prev_disp > 0) | new._prev_valid),
                            msg=f"frame {i} invariant")
            prev_res = r_new
            if mutate:
                r_new.disp[...] = 999.0
                r_new.valid[...] = False
                if r_new.source is not None:
                    r_new.source[...] = 7
        return new, ref

    def test_runtime_attribute_switches_match_reference(self):
        # Runtime changes to hold_frames (e.g. 2->1 or 1->2->1) and to
        # warmup_frames (which can make warm fall back to False) must not leave
        # the hold_frames==1 bool fast-path cache out of sync with _hold.
        rng = np.random.default_rng(2310)
        h, w = 15, 21
        frames = []
        for i in range(30):
            disp = rng.normal(4.0, 1.5, (h, w)).astype('f4')
            disp[rng.random((h, w)) < 0.08] = np.nan
            valid = rng.random((h, w)) < 0.65
            source = None if i % 4 == 0 else rng.integers(0, 3, (h, w), np.uint8)
            frames.append((disp, valid, source))
        schedules = [
            {'hold': [2, 2, 2, 1, 1, 1, 1, 1, 1, 1] * 3,
             'warm': [1] * 30},
            {'hold': [1, 1, 1, 2, 2, 2, 1, 1, 1, 1] * 3,
             'warm': [1] * 30},
            {'hold': [2, 2, 1, 2, 1, 0, 1, 0, 2, 1] * 3,
             'warm': [1] * 30},
            {'hold': [1, 2, 1, 2, 1, 2, 1, 2, 1, 2] * 3,
             'warm': [2, 2, 2, 1, 1, 3, 3, 3, 1, 1] * 3},
            {'hold': [1, 1, 1, 1, 1, 1, 1, 1, 1, 1] * 3,
             'warm': [1, 1, 3, 3, 3, 3, 1, 1, 1, 4] * 3},
        ]
        for sched in schedules:
            ref = _RefTemporalDisparityFilter(alpha=0.4, warmup_frames=1,
                                              max_gap=2, jump_reset_px=1.5,
                                              hold_frames=sched['hold'][0])
            new = TemporalDisparityFilter(alpha=0.4, warmup_frames=1,
                                          max_gap=2, jump_reset_px=1.5,
                                          hold_frames=sched['hold'][0])
            for i, (disp, valid, source) in enumerate(frames):
                hold = sched['hold'][i]
                warmup = sched['warm'][i]
                ref.hold_frames = hold
                new.hold_frames = hold
                ref.warmup_frames = warmup
                new.warmup_frames = warmup
                r_ref = ref.update(disp.copy(), valid.copy(),
                                   None if source is None else source.copy(),
                                   pair_id=i)
                r_new = new.update(disp, valid, source, pair_id=i)
                msg = f'hold={hold} warmup={warmup} frame={i}'
                for field in ('warm', 'reset', 'frames', 'filled_px',
                              'smoothed_px', 'changed_px'):
                    self.assertEqual(getattr(r_new, field),
                                     getattr(r_ref, field),
                                     msg=f'{msg} {field}')
                _same_array(self, r_new.disp, r_ref.disp, msg=msg)
                _same_array(self, r_new.valid, r_ref.valid, msg=msg)
                if r_ref.source is None or r_new.source is None:
                    self.assertIs(r_new.source, r_ref.source, msg=msg)
                else:
                    _same_array(self, r_new.source, r_ref.source, msg=msg)
                _same_array(self, new._hold, ref._hold, msg=msg)
                _same_array(self, new._prev_disp, ref._prev_disp, msg=msg)
            self.run_pair(dict(alpha=0.4, warmup_frames=1, max_gap=2,
                               jump_reset_px=1.5, hold_frames=1),
                          frames, list(range(30)))

    def test_nan_jump_branch_and_jump_edges(self):
        rng = np.random.default_rng(2301)
        h, w = 13, 19
        base = rng.uniform(3, 30, (h, w)).astype("f4")
        frames = []
        for i in range(9):
            disp = base + rng.normal(0, 0.15, (h, w)).astype("f4")
            if i in (2, 5):
                disp[:, w // 2:] += 8.0
            valid = rng.random((h, w)) > 0.15
            frames.append((disp, valid, None))
        # NaN jump threshold: old code produced jump=False for all pixels, so
        # smooth == both and changed_px == 0.
        for jump in (float("nan"), -0.0, 0.0, 1.5, float("inf")):
            with self.subTest(jump=jump):
                params = dict(alpha=0.5, warmup_frames=2, max_gap=1,
                              jump_reset_px=jump, hold_frames=1)
                self.run_pair(params, frames, list(range(9)))
        # Explicitly assert NaN-jump counts.
        flt = TemporalDisparityFilter(alpha=0.5, warmup_frames=1,
                                      jump_reset_px=float("nan"), hold_frames=1)
        for i, (disp, valid, _) in enumerate(frames):
            prev_disp = None if flt._prev_disp is None else flt._prev_disp.copy()
            res = flt.update(disp.copy(), valid.copy(), pair_id=i)
            if i >= 1:
                self.assertEqual(res.changed_px, 0)
                cur_valid = valid & (disp > 0) & np.isfinite(disp)
                self.assertEqual(res.smoothed_px, int(np.count_nonzero(
                    cur_valid & (prev_disp > 0))))
        # Jump threshold changed between frames (NaN -> finite -> NaN -> negative).
        ref = _RefTemporalDisparityFilter(alpha=0.5, warmup_frames=1,
                                          jump_reset_px=float("nan"), hold_frames=1)
        new = TemporalDisparityFilter(alpha=0.5, warmup_frames=1,
                                      jump_reset_px=float("nan"), hold_frames=1)
        for i, (disp, valid, _) in enumerate(frames):
            for obj in (ref, new):
                if i == 2:
                    obj.jump_reset_px = 1.5
                elif i == 4:
                    obj.jump_reset_px = float("nan")
                elif i == 6:
                    obj.jump_reset_px = -0.5
            r_ref = ref.update(disp.copy(), valid.copy(), pair_id=i)
            r_new = new.update(disp.copy(), valid.copy(), pair_id=i)
            self.assertEqual(r_new.to_dict(), r_ref.to_dict(), msg=f"frame {i}")
            _same_array(self, r_new.disp, r_ref.disp)
            _same_array(self, r_new.valid, r_ref.valid)
            _same_array(self, new._hold, ref._hold)
            _same_array(self, new._prev_disp, ref._prev_disp)

    def test_subnormal_invariant_and_huge_values(self):
        rng = np.random.default_rng(2302)
        h, w = 9, 13
        tiny = np.nextafter(np.float32(0.0), np.float32(1.0))
        big = np.finfo(np.float32).max
        frames = []
        patterns = [
            np.full((h, w), tiny, "f4"),
            np.full((h, w), tiny, "f4"),
            np.full((h, w), tiny, "f4"),
            np.full((h, w), 2.0, "f4"),
            np.full((h, w), big, "f4"),
            np.full((h, w), big, "f4"),
            np.full((h, w), 0.0, "f4"),
            np.full((h, w), big, "f4"),
            np.full((h, w), tiny, "f4"),
        ]
        for i, disp in enumerate(patterns):
            valid = np.ones((h, w), bool)
            if i in (2, 5):
                valid[:, : w // 2] = False
            if i == 6:
                valid[:] = False
            if i == 8:
                disp = disp.copy()
                disp[0, 0] = np.nan
                disp[0, 1] = np.inf
                disp[0, 2] = -np.inf
                disp[0, 3] = -0.0
            src = None if i in (1, 4) else rng.integers(0, 5, (h, w), np.uint8)
            frames.append((disp, valid, src))
        for alpha in (0.5, 1e-7, 1.0):
            for jump in (1.5, float("nan"), float("inf")):
                params = dict(alpha=alpha, warmup_frames=1, max_gap=1,
                              jump_reset_px=jump, hold_frames=2)
                with self.subTest(alpha=alpha, jump=jump):
                    self.run_pair(params, frames, list(range(len(frames))),
                                  mutate=True)
        # Force the legal prev_valid=True / prev_disp==0 state via subnormal
        # blend underflow, then exercise hold and jump logic from that state.
        flt = TemporalDisparityFilter(alpha=0.5, warmup_frames=1,
                                      jump_reset_px=1.5, hold_frames=2)
        sub = np.full((4, 4), tiny, "f4")
        res = flt.update(sub.copy(), np.ones((4, 4), bool), pair_id=0)
        res = flt.update(sub.copy(), np.ones((4, 4), bool), pair_id=1)
        if np.any(flt._prev_valid & (flt._prev_disp == 0)):
            self.run_pair(dict(alpha=0.5, warmup_frames=1, jump_reset_px=1.5,
                               hold_frames=2),
                          [(sub, np.ones((4, 4), bool), None),
                           (sub, np.ones((4, 4), bool), None),
                           (sub, np.zeros((4, 4), bool), None),
                           (np.full((4, 4), 2.0, "f4"),
                            np.ones((4, 4), bool), None),
                           (sub, np.zeros((4, 4), bool), None)],
                          list(range(5)), mutate=True)

    def test_hold_copyto_sparse_dense_and_source_toggling(self):
        rng = np.random.default_rng(2303)
        h, w = 23, 31
        base = rng.uniform(3, 40, (h, w)).astype("f4")
        frames = []
        for i in range(10):
            disp = (base + rng.normal(0, 0.1, (h, w))).astype("f4")
            valid = np.ones((h, w), bool)
            if i == 1:
                valid.ravel()[: h * w // 10] = False  # sparse holes
            elif i == 2:
                valid.ravel()[: h * w * 4 // 5] = False  # dense holes
            elif i == 4:
                valid[:] = False  # all-exhausted hold
            elif i == 6:
                valid.ravel()[: h * w // 3] = False
            elif i == 8:
                valid.ravel()[: h * w // 2] = False
            if i in (3, 7):
                disp = disp + np.float32(5.0)  # jumps on valid pixels
            source = None if i in (3, 5) else rng.integers(0, 6, (h, w), np.uint8)
            frames.append((disp, valid, source))
        for hold_frames in (0, 1, 2, 3):
            for mutate in (False, True):
                params = dict(alpha=0.35, warmup_frames=2, max_gap=2,
                              jump_reset_px=1.5, hold_frames=hold_frames)
                with self.subTest(hold=hold_frames, mutate=mutate):
                    new, _ = self.run_pair(params, frames, list(range(10)),
                                           mutate=mutate)
        # Verify both sparse and dense hold-write paths actually ran.
        new, _ = self.run_pair(dict(alpha=0.35, warmup_frames=2, max_gap=2,
                                    jump_reset_px=1.5, hold_frames=2),
                               frames[:9], list(range(9)))
        self.assertGreater(new._hold.max(), 0)

    def test_empty_zero_d_and_shape_changes(self):
        for shape in ((0, 5), (5, 0), (0, 0)):
            n = int(np.prod(shape))
            src = np.zeros(shape, np.uint8)
            frames = [(np.zeros(shape, "f4"), np.ones(shape, bool), src),
                      (np.zeros(shape, "f4"), np.zeros(shape, bool), None),
                      (np.zeros(shape, "f4"), np.ones(shape, bool), src)]
            with self.subTest(shape=shape):
                self.run_pair(dict(alpha=0.5, warmup_frames=1, hold_frames=1),
                              frames, list(range(3)))
        # 0-d input: cv2's delta path is skipped (shape ()/empty arrays), and the
        # reference cannot fill holds on 0-d arrays (it raises TypeError), so keep
        # hold_frames=0 for the 0-d comparison; hold-capable 0-d is covered below
        # as a deliberate robustness difference.
        frames0 = [(np.array(x, "f4"), np.array(True), np.array(i, np.uint8))
                   for i, x in enumerate((3.0, 3.5, 5.0, np.nan, 0.0, 2.0))]
        self.run_pair(dict(alpha=0.5, warmup_frames=2, hold_frames=0),
                      frames0, list(range(6)), mutate=True)
        # Unlike the old implementation, the unified 0-d buffers can fill a hold
        # instead of raising TypeError; keep that explicit but separate from the
        # bit-exact reference comparison used for every ndim >= 1 input.
        flt0 = TemporalDisparityFilter(alpha=0.5, warmup_frames=2, hold_frames=1)
        for i, x in enumerate((3.0, 3.5, 5.0, np.nan, 0.0, 2.0)):
            res0 = flt0.update(np.array(x, "f4"), np.array(True), pair_id=i)
        self.assertEqual(res0.filled_px, 0)
        self.assertEqual(flt0._hold.shape, ())
        # Shape changes are rejected with an explicit ValueError (never IndexError
        # or silent broadcast), leave state untouched, and remain possible after an
        # explicit reset() or a pair_id gap that clears history.
        for shapes in (((4, 5), (2, 5), (4, 5)), ((3, 4), (2, 3)),
                       ((2, 2), (4, 2), (4, 2))):
            with self.subTest(shapes=shapes):
                h0, w0 = shapes[0]
                h1, w1 = shapes[1]
                d0 = np.full((h0, w0), 2.0, "f4")
                v0 = np.ones((h0, w0), bool)
                d1 = np.full((h1, w1), 3.0, "f4")
                v1 = np.ones((h1, w1), bool)
                flt = TemporalDisparityFilter(alpha=0.5, warmup_frames=2, hold_frames=1)
                flt.update(d0, v0, pair_id=0)
                prev_before = flt._prev_disp.copy()
                hold_before = flt._hold.copy()
                frames_before = flt._frames
                with self.assertRaisesRegex(ValueError, "形状变化"):
                    flt.update(d1, v1, pair_id=1)
                self.assertEqual(flt._frames, frames_before)
                self.assertEqual(flt._last_pair_id, 0)
                self.assertTrue(np.array_equal(flt._prev_disp, prev_before))
                self.assertTrue(np.array_equal(flt._hold, hold_before))
                # reset() clears history so a different resolution is accepted.
                flt.reset()
                res = flt.update(d1, v1, pair_id=2)
                self.assertFalse(res.warm)
                self.assertEqual(res.frames, 1)
                self.assertEqual(flt._hold.shape, (h1, w1))
                # A pair_id gap also resets history and permits a new shape.
                flt2 = TemporalDisparityFilter(alpha=0.5, warmup_frames=2, hold_frames=1,
                                               max_gap=1)
                flt2.update(d0, v0, pair_id=10)
                res2 = flt2.update(d1, v1, pair_id=20)
                self.assertTrue(res2.reset)
                self.assertEqual(res2.frames, 1)
                self.assertEqual(flt2._hold.shape, (h1, w1))


if __name__ == "__main__":
    unittest.main()
