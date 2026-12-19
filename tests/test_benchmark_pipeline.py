"""微型离线回放：预热不影响逐帧签名，连一个 NaN 的位变化也不能漏过。"""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np

from pc.pipeline import StereoPipeline
from shared.recording import PairRecorder
from tests.helpers import make_fake_calib
from tools.benchmark_pipeline import main


class TestBenchmarkPipeline(unittest.TestCase):
    def test_replay_detects_one_changed_nan_bit(self):
        with tempfile.TemporaryDirectory() as td, redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()) as err:
            root = Path(td)
            w, h = 96, 32
            calib = make_fake_calib(w, h, fx=80)
            calib.meta["rotation_deg"] = 90
            calib.save(root / "calib.npz")
            cfg = {"camera": {"width": h, "height": w}, "detect": {"backend": "none"},
                   "sgbm": {"num_disparities": 16, "subpixel": False, "mode": "sgbm"}}
            (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
            rng = np.random.default_rng(12)
            with PairRecorder(root) as rec:
                for pair_id in (9, 3, 7):  # 不排序，且 max-pairs=2 时不处理最后一对
                    left = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
                    right = np.roll(left, -4, axis=1)
                    rec.add(np.rot90(left), np.rot90(right), 100, 101, pair_id)
            args = ["--replay-root", td, "--config", str(root / "config.json"),
                    "--calib", str(root / "calib.npz"), "--max-pairs", "2"]
            base, out = root / "base.json", root / "test.json"
            self.assertEqual(main(args + ["--warmup", "1", "--repeats", "2", "--out", str(base)]), 0)
            report = json.loads(base.read_text(encoding="utf-8"))
            frames = report["check"]["frames"]
            self.assertEqual([f["input"]["record"]["pair_id"] for f in frames], [9, 3])
            self.assertEqual([f["result"]["frame_id"] for f in frames], [0, 1])
            self.assertEqual(frames[0]["result"]["rectified_left"]["shape"], [h, w, 3])
            self.assertEqual(report["timing"]["wall_ms"]["count"], 4)
            self.assertAlmostEqual(report["timing"]["fps"] * report["timing"]["total_wall_ms"], 4000)
            compare = args + ["--warmup", "0", "--repeats", "1", "--out", str(out), "--reference", str(base)]
            self.assertEqual(main(compare), 0)

            process = StereoPipeline.process

            def changed(pipe, left, right):
                result = process(pipe, left, right)
                if result.frame_id == 1:
                    i = np.flatnonzero(np.isnan(result.depth))[0]
                    result.depth.view(np.uint32).flat[i] ^= np.uint32(1)
                return result

            with patch.object(StereoPipeline, "process", changed):
                self.assertEqual(main(compare), 1)
            self.assertIn("check.frames[1].result.depth.sha256", err.getvalue())
            self.assertFalse(json.loads(out.read_text(encoding="utf-8"))["comparison"]["match"])

    def test_opencv_threads_option_is_recorded_and_preserves_check(self):
        with tempfile.TemporaryDirectory() as td, redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            root = Path(td)
            w, h = 96, 32
            calib = make_fake_calib(w, h, fx=80)
            calib.meta["rotation_deg"] = 90
            calib.save(root / "calib.npz")
            cfg = {"camera": {"width": h, "height": w}, "detect": {"backend": "none"},
                   "sgbm": {"num_disparities": 16, "subpixel": False, "mode": "sgbm"}}
            (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
            rng = np.random.default_rng(3)
            with PairRecorder(root) as rec:
                left = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
                rec.add(np.rot90(left), np.rot90(np.roll(left, -4, axis=1)), 100, 101, 0)
            args = ["--replay-root", td, "--config", str(root / "config.json"),
                    "--calib", str(root / "calib.npz"), "--max-pairs", "1",
                    "--warmup", "0", "--repeats", "1"]
            base, one = root / "base.json", root / "one.json"
            self.assertEqual(main(args + ["--out", str(base)]), 0)
            self.assertEqual(main(args + ["--opencv-threads", "1", "--out", str(one),
                                          "--reference", str(base)]), 0)
            report = json.loads(one.read_text(encoding="utf-8"))
            self.assertEqual(report["environment"]["opencv_threads"], 1)
            self.assertEqual(report["run"]["opencv_threads"], 1)
            self.assertTrue(report["comparison"]["match"])
            with self.assertRaises(SystemExit):
                main(args + ["--opencv-threads", "0", "--out", str(root / "bad.json")])


class BenchmarkPipelineValidationTest(unittest.TestCase):
    def _base(self, root: Path):
        return ["--replay-root", str(root / "rec"), "--calib", str(root / "calib.npz"),
                "--config", str(root / "cfg.json"), "--out", str(root / "out.json")]

    def test_invalid_arguments_exit_2(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base = self._base(root)
            cases = [
                [],
                base + ["--max-pairs", "0"],
                base + ["--warmup", "-1"],
                base + ["--repeats", "0"],
                base + ["--opencv-threads", "0"],
            ]
            for argv in cases:
                with self.subTest(argv=argv), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as cm:
                    main(argv)
                self.assertEqual(cm.exception.code, 2)
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as cm:
                main(["--replay-root", str(root / "rec"), "--calib", str(root / "calib.npz"),
                      "--config", str(root / "cfg.json"), "--out", str(root / "cfg.json")])
            self.assertEqual(cm.exception.code, 2)
            for out in ("", "."):
                with self.subTest(out=out):
                    with redirect_stderr(io.StringIO()) as err, \
                            self.assertRaises(SystemExit) as cm:
                        main(base + ["--out", out])
                    self.assertEqual(cm.exception.code, 2)
                    self.assertIn("--out 不能为空", err.getvalue())

    def test_reference_errors_exit_2(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base = self._base(root)
            bad_json = root / "bad.json"
            bad_json.write_text("not json", encoding="utf-8")
            no_check = root / "no_check.json"
            no_check.write_text("{}", encoding="utf-8")
            for ref in (root / "missing.json", bad_json, no_check):
                with self.subTest(ref=ref), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as cm:
                    main(base + ["--reference", str(ref)])
                self.assertEqual(cm.exception.code, 2)

    def test_load_errors_exit_2(self):
        with tempfile.TemporaryDirectory() as td, redirect_stderr(io.StringIO()) as err:
            root = Path(td)
            with self.assertRaises(SystemExit) as cm:
                main(self._base(root))
            self.assertEqual(cm.exception.code, 2)
            self.assertIn("加载输入失败", err.getvalue())
            bad_cfg = root / "bad.yaml"
            bad_cfg.write_text("camera: [oops\n", encoding="utf-8")
            argv = self._base(root)
            argv[5] = str(bad_cfg)
            with redirect_stderr(io.StringIO()) as err2, self.assertRaises(SystemExit) as cm:
                main(argv)
            self.assertEqual(cm.exception.code, 2)
            self.assertIn("加载输入失败", err2.getvalue())

    def test_empty_replay_exits_2(self):
        with tempfile.TemporaryDirectory() as td, redirect_stderr(io.StringIO()) as err:
            root = Path(td)
            calib = make_fake_calib(96, 32, fx=80)
            calib.save(root / "calib.npz")
            (root / "cfg.json").write_text("{}", encoding="utf-8")
            with PairRecorder(root / "rec"):
                pass
            with self.assertRaises(SystemExit) as cm:
                main(self._base(root))
            self.assertEqual(cm.exception.code, 2)
            self.assertIn("回放没有帧对", err.getvalue())


if __name__ == "__main__":
    unittest.main()
