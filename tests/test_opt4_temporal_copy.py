"""Round-4 opt4: temporal cur_disp copy=False bit-exactness / isolation tests.

TemporalDisparityFilter.update now avoids a redundant float32 copy after
np.where (copy=False; np.where already allocates a fresh array).  The frozen
pre-opt reference filter from tests.test_post_opt is used for bytewise
comparison of every output frame and all internal history arrays.
"""
from __future__ import annotations

import unittest

import numpy as np

from pc.temporal import TemporalDisparityFilter
from tests.test_post_opt import (
    _RefTemporalDisparityFilter,
    _assert_same_array,
)


PARAMS = dict(alpha=0.35, warmup_frames=3, max_gap=3, jump_reset_px=1.5, hold_frames=1)


def _stream(shape=(48, 64), n=12, seed=0):
    rng = np.random.default_rng(seed)
    base = rng.uniform(2.0, 45.0, shape).astype(np.float32)
    frames = []
    for i in range(n):
        disp = base + rng.normal(0.0, 0.25, shape).astype(np.float32)
        valid = rng.random(shape) < 0.82
        if i % 5 == 2:
            disp = disp + 6.0  # 触发 jump reset
        if i % 4 == 3:
            valid = np.zeros(shape, dtype=bool)  # 触发 hold
        disp = np.where(valid, disp, 0.0)
        # 注入 NaN / -0 / 非有限值 / 非正视差。
        disp = disp.copy()
        if i % 3 == 0:
            disp.flat[0] = np.nan
            disp.flat[1] = -0.0
            disp.flat[2] = np.inf
            valid.flat[0] = valid.flat[1] = valid.flat[2] = True
        source = rng.integers(0, 3, size=shape, dtype=np.uint8)
        frames.append((disp, valid, source))
    return frames


class TemporalCopyOptTest(unittest.TestCase):
    def run_pair(self, params, frames, pair_ids=None, reset_at=()):
        ref = _RefTemporalDisparityFilter(**params)
        new = TemporalDisparityFilter(**params)
        prev = None
        for i, (disp, valid, source) in enumerate(frames):
            if i in reset_at:
                ref.reset()
                new.reset()
            pid = None if pair_ids is None else pair_ids[i]
            snap_src = None if source is None else source.tobytes()
            snap = (disp.tobytes(), valid.tobytes(), snap_src)
            r_ref = ref.update(disp.copy(), valid.copy(),
                               None if source is None else source.copy(), pair_id=pid)
            r_new = new.update(disp, valid, source, pair_id=pid)
            self.assertEqual((disp.tobytes(), valid.tobytes(),
                              None if source is None else source.tobytes()), snap)
            _assert_same_array(self, r_new.disp, r_ref.disp)
            _assert_same_array(self, r_new.valid, r_ref.valid)
            if r_ref.source is None or r_new.source is None:
                self.assertIs(r_new.source, r_ref.source)
            else:
                _assert_same_array(self, r_new.source, r_ref.source)
            self.assertEqual(r_new.to_dict(), r_ref.to_dict())
            # 返回值与历史状态都不共享内存，内部 prev 状态逐字节一致。
            self.assertFalse(np.shares_memory(r_new.disp, disp))
            self.assertFalse(np.shares_memory(r_new.disp, new._prev_disp))
            self.assertFalse(np.shares_memory(r_new.valid, new._prev_valid))
            if r_new.source is not None:
                self.assertFalse(np.shares_memory(r_new.source, new._prev_source))
            if prev is not None:
                self.assertFalse(np.shares_memory(r_new.disp, prev.disp))
                self.assertFalse(np.shares_memory(r_new.valid, prev.valid))
            _assert_same_array(self, new._prev_disp, ref._prev_disp)
            _assert_same_array(self, new._prev_valid, ref._prev_valid)
            if ref._prev_source is None or new._prev_source is None:
                self.assertIs(new._prev_source, ref._prev_source, f"frame {i} prev_source")
            else:
                _assert_same_array(self, new._prev_source, ref._prev_source)
            _assert_same_array(self, new._hold, ref._hold)
            self.assertEqual(new._frames, ref._frames)
            self.assertEqual(new._last_pair_id, ref._last_pair_id)
            prev = r_new

    def test_sequence_matches_reference(self):
        self.run_pair(PARAMS, _stream(seed=0), pair_ids=list(range(12)))
        self.run_pair(PARAMS, _stream(shape=(17, 23), n=10, seed=1),
                      pair_ids=[0, 1, 2, 5, 6, 7, 8, 9, 12, 13])
        self.run_pair(PARAMS, _stream(seed=2), pair_ids=list(range(12)), reset_at=(6,))
        # hold_frames=0 与 warmup_frames=1 边界。
        self.run_pair(dict(PARAMS, hold_frames=0, warmup_frames=1),
                      _stream(seed=3), pair_ids=list(range(12)))

    def test_float64_input_and_source_none(self):
        frames = [(d.astype(np.float64), v, None) for d, v, _ in _stream(n=8, seed=4)]
        self.run_pair(PARAMS, frames, pair_ids=[0, 1, 2, 10, 11, 12, 13, 14])

    def test_f32_result_is_fresh_and_not_input_view(self):
        res = TemporalDisparityFilter(**PARAMS)
        disp = np.full((8, 9), 5.0, dtype=np.float32)
        valid = np.ones((8, 9), dtype=bool)
        r = res.update(disp, valid)
        self.assertFalse(np.shares_memory(r.disp, disp))
        r.disp[:] = 123.0
        r2 = res.update(disp, valid)
        # 修改上一帧返回值不得影响内部历史或下一帧计算。
        self.assertFalse(np.shares_memory(r2.disp, r.disp))
        self.assertTrue(np.all(r2.disp == np.float32(5.0)))
        _assert_same_array(self, res._prev_disp, r2.disp)


if __name__ == "__main__":
    unittest.main()
