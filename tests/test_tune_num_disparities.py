"""numDisparities 离线扫描工具的纯逻辑测试。"""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import numpy as np

from shared.recording import PairRecorder
from tests.helpers import make_fake_calib
from tools.tune_num_disparities import main, parse_candidates, recommend


class TuneNumDisparitiesTest(unittest.TestCase):
    def test_parse_deduplicates_and_sorts(self):
        self.assertEqual(parse_candidates("112, 80, 96, 80"), [80, 96, 112])

    def test_parse_rejects_non_multiple_of_16(self):
        with self.assertRaises(ValueError):
            parse_candidates("80,90")

    def test_recommend_prefers_coverage_then_speed(self):
        results = [
            {"num_disparities": 80, "coverage_mean": 0.30, "wall_ms": {"p50": 45.0}},
            {"num_disparities": 96, "coverage_mean": 0.40, "wall_ms": {"p50": 47.0}},
            {"num_disparities": 112, "coverage_mean": 0.40, "wall_ms": {"p50": 51.0}},
        ]
        self.assertEqual(recommend(results)["num_disparities"], 96)

    def test_recommend_respects_latency_budget(self):
        results = [
            {"num_disparities": 80, "coverage_mean": 0.30, "wall_ms": {"p50": 45.0}},
            {"num_disparities": 96, "coverage_mean": 0.40, "wall_ms": {"p50": 47.0}},
        ]
        self.assertEqual(recommend(results, max_ms=46.0)["num_disparities"], 80)
        self.assertIsNone(recommend(results, max_ms=40.0))


class TuneCliTest(unittest.TestCase):
    def _base(self, td: str):
        root = Path(td)
        return ["--replay-root", str(root / "rec"), "--calib", str(root / "calib.npz"),
                "--config", str(root / "cfg.json"), "--out", str(root / "out.json")]

    def test_invalid_arguments_exit_2(self):
        with tempfile.TemporaryDirectory() as td:
            base = self._base(td)
            cases = [
                base + ["--max-pairs", "0"], base + ["--warmup", "-1"],
                base + ["--repeats", "0"], base + ["--max-ms", "0"],
                base + ["--max-ms", "nan"], base + ["--candidates", "80,90"],
            ]
            for argv in cases:
                with self.subTest(argv=argv):
                    with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as cm:
                        main(argv)
                    self.assertEqual(cm.exception.code, 2)
            for argv, needle in ((["--out", ""], "--out 不能为空"),
                                 (["--out", "."], "--out 不能为空"),
                                 (["--candidates", ""], "candidates 不能为空")):
                with self.subTest(argv=argv):
                    with redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit) as cm:
                        main(base + argv)
                    self.assertEqual(cm.exception.code, 2)
                    self.assertIn(needle, err.getvalue())
            cfg = Path(td) / "cfg.json"
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as cm:
                main(["--replay-root", str(Path(td) / "rec"), "--calib", str(Path(td) / "calib.npz"),
                      "--config", str(cfg), "--out", str(cfg)])
            self.assertEqual(cm.exception.code, 2)

    def test_missing_inputs_and_empty_replay_exit_2(self):
        with tempfile.TemporaryDirectory() as td, redirect_stderr(io.StringIO()) as err:
            root = Path(td)
            with self.assertRaises(SystemExit) as cm:
                main(self._base(td))
            self.assertEqual(cm.exception.code, 2)
            self.assertIn("加载输入失败", err.getvalue())
            calib = make_fake_calib(96, 32, fx=80)
            calib.save(root / "calib.npz")
            (root / "cfg.json").write_text("{}", encoding="utf-8")
            with PairRecorder(root / "rec"):
                pass
            with redirect_stderr(io.StringIO()) as err2, self.assertRaises(SystemExit) as cm:
                main(self._base(td))
            self.assertEqual(cm.exception.code, 2)
            self.assertIn("回放没有帧对", err2.getvalue())

    def test_malformed_yaml_config_exits_2(self):
        with tempfile.TemporaryDirectory() as td, redirect_stderr(io.StringIO()) as err:
            root = Path(td)
            calib = make_fake_calib(96, 32, fx=80)
            calib.save(root / "calib.npz")
            (root / "cfg.yaml").write_text("camera: [oops\n", encoding="utf-8")
            with PairRecorder(root / "rec") as rec:
                rec.add(np.zeros((32, 96, 3), np.uint8), np.zeros((32, 96, 3), np.uint8), 0, 0)
            argv = ["--replay-root", str(root / "rec"), "--calib", str(root / "calib.npz"),
                    "--config", str(root / "cfg.yaml"), "--out", str(root / "out.json")]
            with self.assertRaises(SystemExit) as cm:
                main(argv)
            self.assertEqual(cm.exception.code, 2)
            self.assertIn("加载输入失败", err.getvalue())

    def test_valid_run_writes_report(self):
        with tempfile.TemporaryDirectory() as td, redirect_stdout(io.StringIO()):
            root = Path(td)
            w, h = 96, 32
            calib = make_fake_calib(w, h, fx=80)
            calib.meta["rotation_deg"] = 90
            calib.save(root / "calib.npz")
            cfg = {"camera": {"width": h, "height": w}, "detect": {"backend": "none"},
                   "sgbm": {"num_disparities": 16, "subpixel": False, "mode": "sgbm"}}
            (root / "cfg.json").write_text(json.dumps(cfg), encoding="utf-8")
            rng = np.random.default_rng(5)
            with PairRecorder(root / "rec") as rec:
                for i in range(2):
                    left = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
                    rec.add(np.rot90(left), np.rot90(np.roll(left, -4, axis=1)), 100 + i, 101 + i)
            argv = ["--replay-root", str(root / "rec"), "--calib", str(root / "calib.npz"),
                    "--config", str(root / "cfg.json"), "--out", str(root / "out.json"),
                    "--candidates", "16", "--max-pairs", "2", "--warmup", "0", "--repeats", "1"]
            self.assertEqual(main(argv), 0)
            report = json.loads((root / "out.json").read_text(encoding="utf-8"))
            self.assertEqual(report["candidates"], [16])
            self.assertEqual(len(report["results"]), 1)
            self.assertEqual(report["results"][0]["num_disparities"], 16)
            self.assertEqual(report["results"][0]["frames"], 2)
            self.assertIsNotNone(report["recommendation"])


if __name__ == "__main__":
    unittest.main()
