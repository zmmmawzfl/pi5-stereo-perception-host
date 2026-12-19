"""tools.skew_offline 的单元测试（不需要相机/录制）。"""
from __future__ import annotations

import io
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from pathlib import Path

import numpy as np

from shared.recording import PairRecorder
from tests.helpers import make_fake_calib
from tools.skew_offline import (
    aggregate_rows,
    depth_error_metrics,
    main,
    parse_floats,
    skew_shift_map,
    theory_rel_error,
    warp_right_for_skew,
)


class TheoryTest(unittest.TestCase):
    def test_closed_form(self) -> None:
        self.assertAlmostEqual(theory_rel_error(1.0, 0.03, 0.08), 0.03 / 0.11, places=12)
        self.assertAlmostEqual(theory_rel_error(0.0, 0.03, 0.08), 0.0, places=12)

    def test_baseline_validation(self) -> None:
        with self.assertRaises(ValueError):
            theory_rel_error(1.0, 0.03, 0.0)


class ShiftMapTest(unittest.TestCase):
    def test_zero_speed_gives_zero(self) -> None:
        depth = np.full((48, 64), 2.0, np.float32)
        s = skew_shift_map(depth, 500.0, 0.0, 0.03)
        self.assertEqual(s.shape, depth.shape)
        self.assertLess(float(np.max(np.abs(s))), 1e-6)

    def test_constant_depth(self) -> None:
        depth = np.full((48, 64), 1.0, np.float32)
        s = skew_shift_map(depth, 500.0, 0.5, 0.02)  # 500*0.5*0.02/1 = 5 px
        self.assertAlmostEqual(float(np.median(s)), 5.0, places=4)

    def test_invalid_pixels_filled_with_median(self) -> None:
        depth = np.full((32, 32), 2.0, np.float32)
        depth[0:8] = 0.0
        depth[8:16] = np.nan
        s = skew_shift_map(depth, 500.0, 0.5, 0.02)  # 有效区 = 2.5 px
        self.assertTrue(bool(np.isfinite(s).all()))
        self.assertAlmostEqual(float(np.median(s[0:16])), 2.5, places=4)
        self.assertAlmostEqual(float(np.median(s[16:])), 2.5, places=4)

    def test_clip(self) -> None:
        depth = np.full((20, 100), 0.01, np.float32)
        s = skew_shift_map(depth, 500.0, 1.0, 0.05, max_frac=0.1)  # 2500 px -> 夹到 10
        self.assertAlmostEqual(float(np.max(np.abs(s))), 10.0, places=5)

    def test_all_invalid_raises(self) -> None:
        depth = np.zeros((16, 16), np.float32)
        with self.assertRaises(ValueError):
            skew_shift_map(depth, 500.0, 1.0, 0.03)

    def test_global_mode_constant(self) -> None:
        depth = np.full((32, 32), 2.0, np.float32)
        depth[0, 0] = 4.0
        s = skew_shift_map(depth, 500.0, 0.5, 0.02, mode="global")
        self.assertTrue(bool(np.allclose(s, s[0, 0])))
        self.assertAlmostEqual(float(s[0, 0]), 500.0 * 0.5 * 0.02 / 2.0, places=4)


def _calib_rot(deg: int):
    return replace(make_fake_calib(64, 48), meta={"rotation_deg": int(deg)})


class WarpTest(unittest.TestCase):
    def setUp(self) -> None:
        self.rng = np.random.default_rng(7)
        self.img = self.rng.integers(0, 256, (48, 64, 3), np.uint8)

    def test_zero_shift_is_identity(self) -> None:
        calib = _calib_rot(0)
        s = np.zeros((48, 64), np.float32)
        out = warp_right_for_skew(self.img, s, calib)
        np.testing.assert_array_equal(out, self.img)

    def test_shift_moves_content_left(self) -> None:
        calib = _calib_rot(0)
        s = np.full((48, 64), 3.0, np.float32)
        out = warp_right_for_skew(self.img, s, calib)
        # out[:, x] = img[:, x+3]（右边 3 列是边界复制）
        np.testing.assert_array_equal(out[:, :61], self.img[:, 3:])

    def test_rotated_roundtrip(self) -> None:
        calib = _calib_rot(90)
        s = np.full((64, 48), 3.0, np.float32)  # 旋转后 H=64, W=48
        out = warp_right_for_skew(self.img, s, calib)
        rr = np.rot90(self.img, k=-1)  # 与 cv2.ROTATE_90_CLOCKWISE 等价
        shifted = np.empty_like(rr)
        shifted[:, :45] = rr[:, 3:]
        shifted[:, 45:] = rr[:, 47:48]
        np.testing.assert_array_equal(np.rot90(out, k=-1), shifted)

    def test_shape_mismatch_raises(self) -> None:
        calib = _calib_rot(0)
        with self.assertRaises(ValueError):
            warp_right_for_skew(self.img, np.zeros((10, 10), np.float32), calib)


class MetricsTest(unittest.TestCase):
    def test_perfect(self) -> None:
        ref = np.full((20, 20), 2.0, np.float32)
        m = depth_error_metrics(ref, ref.copy())
        self.assertEqual(m["px"], 400)
        self.assertAlmostEqual(m["abs_p50"], 0.0, places=6)
        self.assertAlmostEqual(m["coverage"], 1.0, places=6)
        self.assertAlmostEqual(m["gt5"], 0.0, places=6)

    def test_positive_bias(self) -> None:
        ref = np.full((20, 20), 2.0, np.float32)
        m = depth_error_metrics(ref, ref * 1.2)
        self.assertAlmostEqual(m["abs_p50"], 0.2, places=5)
        self.assertAlmostEqual(m["gt5"], 1.0, places=6)
        self.assertAlmostEqual(m["gt10"], 1.0, places=6)

    def test_range_and_invalid(self) -> None:
        ref = np.full((10, 10), 2.0, np.float32)
        ref[0, :] = 0.1   # 近于 zmin
        ref[1, :] = 10.0  # 远于 zmax
        ref[2, :] = np.nan
        test = ref.copy()
        test[3, :] = np.nan
        m = depth_error_metrics(ref, test, zmin=0.4, zmax=3.0)
        # 参考有效：行 3..9 = 70 像素；两图都有效：行 4..9 = 60 像素
        self.assertEqual(m["base_px"], 70)
        self.assertEqual(m["px"], 60)
        self.assertAlmostEqual(m["coverage"], 60 / 70, places=6)

    def test_no_reference_raises(self) -> None:
        with self.assertRaises(ValueError):
            depth_error_metrics(np.zeros((4, 4), np.float32), np.ones((4, 4), np.float32))


class AggregateTest(unittest.TestCase):
    def test_median_and_weighted(self) -> None:
        base = dict(speed_mps=1.0, dt_ms=30.0, baseline_m=0.08, base_px=100)
        rows = [
            dict(base, px=100, coverage=0.8, abs_p50=0.10, abs_p95=0.20, abs_mean=0.11, rel_p50=0.10, gt5=0.5, gt10=0.2),
            dict(base, px=300, coverage=0.9, abs_p50=0.20, abs_p95=0.40, abs_mean=0.21, rel_p50=0.20, gt5=0.7, gt10=0.3),
        ]
        out = aggregate_rows(rows, [1.0], [30.0])
        self.assertEqual(len(out), 1)
        r = out[0]
        self.assertAlmostEqual(r["abs_p50"], 0.15, places=6)  # 逐对中位数
        self.assertAlmostEqual(r["coverage"], (0.8 * 100 + 0.9 * 100) / 200, places=6)
        self.assertAlmostEqual(r["gt5"], (0.5 * 100 + 0.7 * 300) / 400, places=6)
        self.assertAlmostEqual(r["theory"], 0.03 / 0.11, places=6)


class SkewOfflineCliTest(unittest.TestCase):
    def _base(self, td: str):
        root = Path(td)
        return ["--replay-root", str(root / "rec"), "--calib", str(root / "calib.npz"),
                "--config", str(root / "cfg.json"), "--out", str(root / "out"),
                "--pairs", "1", "--speeds", "0.1", "--skews-ms", "10",
                "--zmin", "0.5", "--zmax", "3.0", "--no-progress"]

    def _write_inputs(self, root: Path):
        calib = make_fake_calib(96, 32, fx=80)
        calib.save(root / "calib.npz")
        cfg = {"camera": {"width": 96, "height": 32}, "detect": {"backend": "none"},
               "sgbm": {"num_disparities": 16, "subpixel": False, "mode": "sgbm"}}
        (root / "cfg.json").write_text(__import__("json").dumps(cfg), encoding="utf-8")
        rng = np.random.default_rng(9)
        with PairRecorder(root / "rec") as rec:
            for i in range(2):
                left = rng.integers(0, 256, (32, 96, 3), dtype=np.uint8)
                rec.add(left, np.roll(left, -4, axis=1), 100 + i, 101 + i)

    def test_parse_floats(self):
        self.assertEqual(parse_floats("0.1, 0.2"), [0.1, 0.2])
        self.assertEqual(parse_floats("0.1，0.2"), [0.1, 0.2])
        self.assertEqual(parse_floats("  "), [])
        for bad in ("abc", "0.1,nan", "0.1,inf"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_floats(bad)

    def test_invalid_arguments_exit_2(self):
        with tempfile.TemporaryDirectory() as td:
            base = self._base(td)
            cases = [
                base + ["--pairs", "0"], base + ["--out", ""],
                base + ["--zmin", "0"], base + ["--zmin", "3.0"],
                base + ["--zmin", "2.0", "--zmax", "2.0"],
                base + ["--zmin", "nan"], base + ["--max-shift-frac", "0"],
                base + ["--max-shift-frac", "1.5"], base + ["--max-shift-frac", "nan"],
                base + ["--speeds", ""], base + ["--speeds", "0.1,abc"],
                base + ["--speeds", "nan"], base + ["--speeds", "-1"],
                base + ["--skews-ms", ""], base + ["--skews-ms", "-1"],
            ]
            for argv in cases:
                with self.subTest(argv=argv), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as cm:
                    main(argv)
                self.assertEqual(cm.exception.code, 2)

    def test_missing_inputs_and_empty_replay_return_2(self):
        with tempfile.TemporaryDirectory() as td, redirect_stderr(io.StringIO()) as err:
            root = Path(td)
            self.assertEqual(main(self._base(td)), 2)
            self.assertIn("[skew-offline] 错误", err.getvalue())
            self._write_inputs(root)
            missing = self._base(td)
            missing[1] = str(root / "missing_rec")
            self.assertEqual(main(missing), 2)
            self.assertIn("[skew-offline] 错误", err.getvalue())
            empty = root / "empty"
            with PairRecorder(empty):
                pass
            argv = self._base(td)
            argv[1] = str(empty)
            self.assertEqual(main(argv), 2)
            self.assertIn("没有帧对", err.getvalue())
            bad_cfg = root / "bad.yaml"
            bad_cfg.write_text("camera: [oops\n", encoding="utf-8")
            argv = self._base(td)
            argv[5] = str(bad_cfg)
            self.assertEqual(main(argv), 2)
            self.assertIn("[skew-offline] 错误", err.getvalue())

    def test_write_failure_returns_2(self):
        with tempfile.TemporaryDirectory() as td, redirect_stderr(io.StringIO()) as err, redirect_stdout(io.StringIO()):
            root = Path(td)
            self._write_inputs(root)
            blocker = root / "blocker"
            blocker.write_text("x", encoding="utf-8")
            argv = ["--replay-root", str(root / "rec"), "--calib", str(root / "calib.npz"),
                    "--config", str(root / "cfg.json"), "--out", str(blocker / "out"),
                    "--pairs", "1", "--speeds", "0.1", "--skews-ms", "10",
                    "--zmin", "0.5", "--zmax", "3.0", "--no-progress"]
            self.assertEqual(main(argv), 2)
            self.assertIn("写出失败", err.getvalue())

    def test_valid_run_writes_outputs(self):
        with tempfile.TemporaryDirectory() as td, redirect_stdout(io.StringIO()):
            root = Path(td)
            self._write_inputs(root)
            out = root / "out"
            argv = self._base(td)
            self.assertEqual(main(argv), 0)
            for name in ("summary.csv", "per_pair.csv", "summary.md", "p50_vs_speed.svg", "meta.json"):
                self.assertTrue((out / name).is_file(), name)
            meta = __import__("json").loads((out / "meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["pairs_used"], 1)
            self.assertEqual(meta["speeds_mps"], [0.1])


if __name__ == "__main__":
    unittest.main()
