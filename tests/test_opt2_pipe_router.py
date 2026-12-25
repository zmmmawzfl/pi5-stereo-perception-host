"""Bit-exact regression tests for the round-5 FuseRouter lr_fast micro-optimizations."""
from __future__ import annotations

import unittest
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from pc.fuse.router import FuseRouter
from tests.test_fuse_opt import (
    _edge_lr_inputs,
    _fuse_inputs,
    _learned_fixture,
    _reference_fuse,
    _reference_lr,
)


def _same_bytes(case, actual, expected, msg=""):
    case.assertEqual(actual.shape, expected.shape, msg=msg)
    case.assertEqual(actual.dtype, expected.dtype, msg=msg)
    case.assertEqual(actual.strides, expected.strides, msg=msg)
    case.assertEqual(actual.tobytes(), expected.tobytes(), msg=msg)


class TestRouterLrFast(unittest.TestCase):
    def test_lr_consistent_bit_exact_across_dtypes_shapes_thresholds(self):
        shapes = [(1, 1), (1, 7), (2, 3), (7, 11), (31, 47), (123, 45)]
        dtypes = [
            (np.float32, np.float32),
            (np.float32, np.float64),
            (np.float64, np.float32),
            (np.float64, np.float64),
        ]
        thresholds = (0.0, -0.0, 0.5, 1.0, 1.5, 2.0, 0.1, 3.0)
        for si, shape in enumerate(shapes):
            for ld_dtype, rd_dtype in dtypes:
                left, lv, right, rv = _edge_lr_inputs(
                    *shape, seed=si, ld_dtype=ld_dtype, rd_dtype=rd_dtype
                )
                for order in ("C", "F"):
                    args = [np.array(a, order=order) for a in (left, lv, right, rv)]
                    for threshold in thresholds:
                        router = FuseRouter(lr_max_diff=threshold)
                        got = router.lr_consistent(*args)
                        exp = _reference_lr(*args, threshold)
                        label = f"{shape} {order} {ld_dtype.__name__}/{rd_dtype.__name__} thr={threshold}"
                        self.assertEqual(got[2], exp[2], label)
                        for gi, ei, name in zip(got[:2], exp[:2], ("ok", "evaluated")):
                            _same_bytes(self, gi, ei, f"{label} {name}")
                        for out in got[:2]:
                            for src in args:
                                self.assertFalse(np.shares_memory(out, src), label)
                        self.assertFalse(np.shares_memory(got[0], got[1]), label)

    def test_lr_consistent_huge_disp_and_nan_payloads(self):
        # 越界/溢出到 int32 回绕、NaN payload、inf 都需要与旧密集实现逐位一致。
        h, w = 9, 13
        rng = np.random.default_rng(31)
        left = rng.uniform(-w - 5.0, w + 5.0, (h, w)).astype(np.float32)
        flat = left.reshape(-1)
        flat[:12] = [1e20, -1e20, 3e9, -3e9, 0.5, -0.5, 1.5, -1.5, 0.0, -0.0, np.nan, np.inf]
        flat[12] = np.array([0x7FC00123], dtype=np.uint32).view(np.float32)[0]
        right = rng.uniform(0.0, 20.0, (h, w)).astype(np.float32)
        right.reshape(-1)[:4] = [0.0, 0.5, 1.5, np.nan]
        lv = rng.random((h, w)) < 0.8
        rv = rng.random((h, w)) < 0.7
        for order in ("C", "F"):
            args = [np.array(a, order=order) for a in (left, lv, right, rv)]
            for threshold in (0.0, 0.1, 1.0, 1.5, np.nextafter(1.5, 2.0)):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    got = FuseRouter(lr_max_diff=threshold).lr_consistent(*args)
                    exp = _reference_lr(*args, threshold)
                self.assertEqual(got[2], exp[2])
                _same_bytes(self, got[0], exp[0], f"ok {order} thr={threshold}")
                _same_bytes(self, got[1], exp[1], f"eval {order} thr={threshold}")

    def test_empty_and_degenerate_shapes_match_reference(self):
        for shape in [(0, 5), (5, 0), (0, 0), (1, 0), (0, 1)]:
            h, w = shape
            rng = np.random.default_rng(7)
            left = rng.normal(0.0, 2.0, shape).astype(np.float32)
            right = rng.normal(0.0, 2.0, shape).astype(np.float32)
            lv = rng.random(shape) < 0.5
            rv = rng.random(shape) < 0.5
            for threshold in (0.0, 1.0):
                got = FuseRouter(lr_max_diff=threshold).lr_consistent(left, lv, right, rv)
                exp = _reference_lr(left, lv, right, rv, threshold)
                self.assertEqual(got[2], exp[2], f"{shape} thr={threshold}")
                _same_bytes(self, got[0], exp[0], f"{shape} ok")
                _same_bytes(self, got[1], exp[1], f"{shape} eval")

    def test_lr_outputs_independent_across_calls(self):
        left, lv, right, rv = _edge_lr_inputs(37, 53, seed=4)
        router = FuseRouter(lr_max_diff=1.0)
        ok1, ev1, av1 = router.lr_consistent(left, lv, right, rv)
        snap = (ok1.tobytes(), ev1.tobytes())
        left2, lv2, right2, rv2 = _edge_lr_inputs(37, 53, seed=5)
        ok2, ev2, av2 = router.lr_consistent(left2, lv2, right2, rv2)
        exp2 = _reference_lr(left2, lv2, right2, rv2, 1.0)
        _same_bytes(self, ok2, exp2[0])
        _same_bytes(self, ev2, exp2[1])
        self.assertEqual((ok1.tobytes(), ev1.tobytes()), snap)
        self.assertFalse(np.shares_memory(ok1, ev1))
        self.assertFalse(np.shares_memory(ok2, ev2))

    def test_thread_local_lr_buffers_are_isolated(self):
        inputs = []
        for i, shape in enumerate([(120, 160), (37, 53), (60, 80)]):
            left, lv, right, rv = _edge_lr_inputs(*shape, seed=40 + i)
            exp = _reference_lr(left, lv, right, rv, 1.0)
            inputs.append((left, lv, right, rv, exp))

        def work(idx):
            left, lv, right, rv, exp = inputs[idx % len(inputs)]
            router = FuseRouter(lr_max_diff=1.0)
            results = []
            for _ in range(4):
                ok, ev, av = router.lr_consistent(left, lv, right, rv)
                results.append((ok.tobytes(), ev.tobytes(), av))
            return results, (exp[0].tobytes(), exp[1].tobytes(), exp[2])

        with ThreadPoolExecutor(max_workers=4) as pool:
            out = list(pool.map(work, range(8)))
        for results, exp in out:
            for got in results:
                self.assertEqual(got, exp)


class TestRouterFuseBitExact(unittest.TestCase):
    def _check_fuse(self, shape, seed, with_learned, gate, with_right=True,
                    disp_dtype=np.float32):
        gray, bgr, sgbm = _fuse_inputs(shape, seed=seed, disp_dtype=disp_dtype,
                                       with_right=with_right)
        learned = _learned_fixture(shape, seed=seed + 1) if with_learned else None
        expected = _reference_fuse(sgbm, learned, bgr if gate is not None else gray,
                                   1.0, gate)
        actual = FuseRouter(lr_max_diff=1.0, texture_threshold=gate).fuse(
            sgbm, learned, bgr if gate is not None else gray
        )
        label = f"{shape} seed={seed} learned={with_learned} gate={gate} right={with_right}"
        self.assertEqual(actual.stats, expected.stats, label)
        self.assertEqual(actual.disp.dtype, np.float32, label)
        _same_bytes(self, actual.disp, expected.disp, label + " disp")
        _same_bytes(self, actual.valid, expected.valid, label + " valid")
        _same_bytes(self, actual.source, expected.source, label + " source")

    def test_fuse_common_and_learned_paths(self):
        for shape in [(120, 160), (37, 53), (1, 1), (2, 3)]:
            for seed in (0, 3):
                for with_learned in (False, True):
                    for gate in (None, 10.0):
                        self._check_fuse(shape, seed, with_learned, gate)

    def test_fuse_missing_right_and_float64(self):
        for with_right in (True, False):
            for disp_dtype in (np.float32, np.float64):
                self._check_fuse((37, 53), 5, with_learned=True, gate=None,
                                 with_right=with_right, disp_dtype=disp_dtype)


if __name__ == "__main__":
    unittest.main()
