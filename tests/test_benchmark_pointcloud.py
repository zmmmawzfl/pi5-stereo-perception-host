"""点云路径基准：小回放冒烟、参数校验与逐帧样本输出。"""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import numpy as np

from shared.recording import PairRecorder
from tests.helpers import make_fake_calib
from tools.benchmark_pointcloud import main


class TestBenchmarkPointcloud(unittest.TestCase):
    def _make_case(self, root: Path):
        w, h = 96, 32
        calib = make_fake_calib(w, h, fx=80)
        calib.meta["rotation_deg"] = 90
        calib.save(root / "calib.npz")
        cfg = {"camera": {"width": h, "height": w}, "detect": {"backend": "none"},
               "sgbm": {"num_disparities": 16, "subpixel": False, "mode": "sgbm"}}
        (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
        rng = np.random.default_rng(11)
        left = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
        right = np.roll(left, -4, axis=1)
        with PairRecorder(root) as rec:
            rec.add(np.rot90(left), np.rot90(right), 100, 101, 0)
            rec.add(np.rot90(left), np.rot90(right), 102, 103, 1)

    def test_smoke_report_and_samples(self):
        with tempfile.TemporaryDirectory() as td, redirect_stdout(io.StringIO()) as out:
            root = Path(td)
            self._make_case(root)
            out_path = root / "cloud.json"
            args = ["--replay-root", td, "--config", str(root / "config.json"),
                    "--calib", str(root / "calib.npz"), "--max-pairs", "2", "--warmup", "0",
                    "--repeats", "1", "--opencv-threads", "1", "--samples", "--out", str(out_path)]
            self.assertEqual(main(args), 0)
            report = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(report["run"]["mode"], "pointcloud")
            self.assertEqual(report["run"]["pairs"], 2)
            self.assertEqual(len(report["timing"]["wall_samples_ms"]), 2)
            self.assertEqual(set(report["timing"]["stage_samples_ms"]), {"cloud", "exclude", "bbox"})
            self.assertAlmostEqual(report["timing"]["stages_ms"]["cloud"]["p50"],
                                   float(np.median(report["timing"]["stage_samples_ms"]["cloud"])))
            frames = report["check"]["frames"]
            self.assertEqual(len(frames), 2)
            for frame in frames:
                self.assertIn("cloud", frame["output"])
                self.assertIn("exclude", frame["output"])
                self.assertIn("bbox", frame["output"])
                self.assertIn("boxes", frame["output"])
            self.assertIn("pointcloud:", out.getvalue())

    def test_invalid_args_exit_2(self):
        with tempfile.TemporaryDirectory() as td, redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as cm:
            main(["--replay-root", td, "--config", td, "--calib", td, "--max-pairs", "0", "--out", str(Path(td) / "o.json")])
        self.assertEqual(cm.exception.code, 2)
        with tempfile.TemporaryDirectory() as td, redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as cm:
            main(["--replay-root", td, "--config", td, "--calib", td, "--out", str(Path(td) / "o.json")])
        self.assertEqual(cm.exception.code, 2)
        with tempfile.TemporaryDirectory() as td, redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as cm:
            main(["--replay-root", td, "--config", td, "--calib", td, "--opencv-threads", "0", "--out", str(Path(td) / "o.json")])
        self.assertEqual(cm.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
