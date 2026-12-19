"""tools.motion_jitter：ROI/统计纯逻辑、基线校验与退出码。"""
import io
import json
import math
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import numpy as np

from shared.recording import PairRecorder
from tests.helpers import make_fake_calib, make_scene
from tools.motion_jitter import _parse_roi, _series_stats, main


class JitterLogicTest(unittest.TestCase):
    def test_parse_roi(self):
        self.assertIsNone(_parse_roi(None, (480, 640)))
        self.assertIsNone(_parse_roi("", (480, 640)))
        self.assertEqual(_parse_roi("10,20,100,200", (480, 640)), (10, 20, 100, 200))
        self.assertEqual(_parse_roi("-5,-5,9999,9999", (480, 640)), (0, 0, 639, 479))
        for bad in ("1,2,3", "a,b,c,d", "100,10,50,20", "0,0,-1,-1", "0,0,0,10"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                _parse_roi(bad, (480, 640))

    def test_series_stats_empty_and_nan(self):
        self.assertEqual(_series_stats([], [], []), {"n": 0})
        self.assertEqual(_series_stats([math.nan, math.nan], [], []), {"n": 0})

    def test_series_stats_values(self):
        depths = [1.0, 1.0, 3.0]
        disps = [10.0, 10.0, 20.0]
        skews = [0.0, 1.0, 2.0]
        got = _series_stats(depths, disps, skews)
        self.assertEqual(got["n"], 3)
        self.assertAlmostEqual(got["depth_median_m"], 1.0)
        self.assertAlmostEqual(got["depth_mean_m"], 5.0 / 3.0)
        self.assertAlmostEqual(got["depth_std_mm"], float(np.std(depths, ddof=1) * 1000))
        self.assertAlmostEqual(got["depth_mad_mm"], 0.0)
        self.assertEqual(
            got["depth_p5_p95_mm"],
            [float(np.percentile(depths, 5) * 1000), float(np.percentile(depths, 95) * 1000)],
        )
        self.assertAlmostEqual(got["frame_to_frame_median_abs_mm"], float(np.median([0.0, 2000.0])))
        self.assertAlmostEqual(got["relative_jitter_pct"], float(np.std(depths, ddof=1) / np.mean(depths) * 100))
        self.assertAlmostEqual(got["disparity_std_px"], float(np.std(disps, ddof=1)))
        self.assertEqual(got["skew_ms"]["n"], 3)
        self.assertAlmostEqual(got["skew_ms"]["median"], 1.0)

    def test_series_stats_single_sample(self):
        got = _series_stats([2.0], [10.0], [5.0])
        self.assertEqual(got["n"], 1)
        self.assertEqual(got["depth_std_mm"], 0.0)
        self.assertEqual(got["frame_to_frame_median_abs_mm"], 0.0)
        self.assertEqual(got["relative_jitter_pct"], 0.0)
        self.assertEqual(got["disparity_std_px"], 0.0)

    def test_series_stats_filters_non_finite_depths(self):
        got = _series_stats([1.0, math.nan, 3.0], [10.0, 50.0, 20.0], [0.0, 1.0, 2.0])
        self.assertEqual(got["n"], 2)
        self.assertAlmostEqual(got["depth_median_m"], 2.0)


class JitterCliTest(unittest.TestCase):
    def _write_inputs(self, root: Path):
        calib = make_fake_calib(640, 480)
        calib.save(root / "calib.npz")
        scene = make_scene(640, 480)
        with PairRecorder(root / "rec") as rec:
            for i in range(2):
                render = scene.render(seed=20 + i)
                rec.add(render.left, render.right, 1_000_000_000 + i * 1000, 1_000_000_500 + i * 1000)

    def _base(self, root: Path):
        return ["--replay-root", str(root / "rec"), "--calib", str(root / "calib.npz"),
                "--out", str(root / "jitter.json")]

    def test_invalid_arguments_exit_2(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base = self._base(root)
            cases = [
                [],
                base + ["--max-frames", "0"],
                base + ["--out", ""],
                base + ["--roi", "1,2,3"],
                base + ["--roi", "a,b,c,d"],
            ]
            for argv in cases:
                with self.subTest(argv=argv), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as cm:
                    main(argv)
                self.assertEqual(cm.exception.code, 2)

    def test_missing_inputs_and_bad_yaml_return_2(self):
        with tempfile.TemporaryDirectory() as td, redirect_stderr(io.StringIO()) as err, redirect_stdout(io.StringIO()):
            root = Path(td)
            self.assertEqual(main(self._base(root)), 2)
            self.assertIn("[jitter] 失败", err.getvalue())
            self._write_inputs(root)
            bad = root / "bad.yaml"
            bad.write_text("camera: [oops\n", encoding="utf-8")
            argv = self._base(root) + ["--config", str(bad)]
            self.assertEqual(main(argv), 2)
            self.assertIn("[jitter] 失败", err.getvalue())

    def test_empty_replay_writes_zero_stats_and_returns_2(self):
        with tempfile.TemporaryDirectory() as td, redirect_stdout(io.StringIO()):
            root = Path(td)
            calib = make_fake_calib(640, 480)
            calib.save(root / "calib.npz")
            with PairRecorder(root / "rec"):
                pass
            self.assertEqual(main(self._base(root)), 2)
            payload = json.loads((root / "jitter.json").read_text(encoding="utf-8"))
            self.assertEqual(payload["stats"], {"n": 0})
            self.assertEqual(payload["per_frame"], [])
            self.assertIsNone(payload["roi_xyxy"])

    def test_bad_baseline_json_returns_2(self):
        with tempfile.TemporaryDirectory() as td, redirect_stderr(io.StringIO()) as err, redirect_stdout(io.StringIO()):
            root = Path(td)
            calib = make_fake_calib(640, 480)
            calib.save(root / "calib.npz")
            with PairRecorder(root / "rec"):
                pass
            cases = [
                ("list.json", "[]"),
                ("null_stats.json", json.dumps({"stats": None})),
                ("list_stats.json", json.dumps({"stats": []})),
                ("neg.json", json.dumps({"stats": {"depth_std_mm": -1.0}})),
                ("str.json", json.dumps({"stats": {"depth_std_mm": "abc"}})),
                ("nan.json", '{"stats": {"depth_std_mm": NaN}}'),
            ]
            for name, text in cases:
                p = root / name
                p.write_text(text, encoding="utf-8")
                with self.subTest(name=name):
                    self.assertEqual(main(self._base(root) + ["--baseline-json", str(p)]), 2)
                    self.assertIn("读取 --baseline-json 失败", err.getvalue())
            self.assertEqual(main(self._base(root) + ["--baseline-json", str(root / "missing.json")]), 2)

    def test_valid_baseline_is_summarized(self):
        with tempfile.TemporaryDirectory() as td, redirect_stdout(io.StringIO()):
            root = Path(td)
            calib = make_fake_calib(640, 480)
            calib.save(root / "calib.npz")
            with PairRecorder(root / "rec"):
                pass
            base = root / "base.json"
            base.write_text(json.dumps({"stats": {"depth_std_mm": 2.5}}), encoding="utf-8")
            self.assertEqual(main(self._base(root) + ["--baseline-json", str(base)]), 2)
            payload = json.loads((root / "jitter.json").read_text(encoding="utf-8"))
            self.assertEqual(payload["baseline"], {
                "path": str(base),
                "static_depth_std_mm": 2.5,
                "motion_depth_std_mm": 0.0,
                "delta_std_mm": -2.5,
                "ratio": 0.0,
            })

    def test_valid_run_returns_0_and_writes_stats(self):
        with tempfile.TemporaryDirectory() as td, redirect_stdout(io.StringIO()):
            root = Path(td)
            self._write_inputs(root)
            argv = self._base(root) + ["--max-frames", "2"]
            self.assertEqual(main(argv), 0)
            payload = json.loads((root / "jitter.json").read_text(encoding="utf-8"))
            stats = payload["stats"]
            self.assertGreaterEqual(stats["n"], 1)
            self.assertEqual(len(payload["per_frame"]), stats["n"])
            self.assertEqual(len(payload["roi_xyxy"]), 4)
            self.assertGreater(stats["depth_median_m"], 0.0)
            self.assertGreaterEqual(stats["depth_std_mm"], 0.0)

    def test_runtime_roi_rejection_returns_2(self):
        with tempfile.TemporaryDirectory() as td, redirect_stderr(io.StringIO()) as err, redirect_stdout(io.StringIO()):
            root = Path(td)
            self._write_inputs(root)
            argv = self._base(root) + ["--roi", "700,700,800,800"]
            self.assertEqual(main(argv), 2)
            self.assertIn("[jitter] 失败", err.getvalue())


if __name__ == "__main__":
    unittest.main()
