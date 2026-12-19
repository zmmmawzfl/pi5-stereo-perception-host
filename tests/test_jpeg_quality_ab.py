"""tools.jpeg_quality_ab：编码/评测纯逻辑与 CLI 退出码。"""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from shared.config import load_config
from shared.recording import PairRecorder
from tests.helpers import make_fake_calib, make_scene
from tools.jpeg_quality_ab import _encode_pair, evaluate, main


class JpegEvaluateTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scene = make_scene(640, 480)
        cls.render = cls.scene.render(seed=3)
        cls.calib = make_fake_calib(640, 480)
        cls.cfg = load_config(None)

    def test_encode_pair_roundtrip_and_smaller(self):
        l, r, nbytes = _encode_pair(self.render.left, self.render.right, 80)
        self.assertEqual(l.shape, (480, 640, 3))
        self.assertEqual(r.shape, (480, 640, 3))
        raw = self.render.left.nbytes + self.render.right.nbytes
        self.assertGreater(nbytes, 0)
        self.assertLess(nbytes, raw)

    def test_evaluate_returns_expected_row(self):
        pairs = [SimpleNamespace(pair_id=5), self.render.left, self.render.right]
        row = evaluate(self.cfg, self.calib, [tuple(pairs)], 85, 1)
        self.assertEqual(row["quality"], 85)
        self.assertEqual(row["pairs"], 1)
        self.assertEqual(
            set(row),
            {"quality", "pairs", "coverage_mean", "depth_median_m", "depth_jitter_mm",
             "encode_ms_median", "pair_kb_median"},
        )
        self.assertIsNotNone(row["coverage_mean"])
        self.assertGreaterEqual(row["coverage_mean"], 0.0)
        self.assertGreater(row["pair_kb_median"], 0.0)
        self.assertGreater(row["encode_ms_median"], 0.0)

    def test_evaluate_rejects_empty_pairs(self):
        with self.assertRaises(ValueError):
            evaluate(self.cfg, self.calib, [], 85, 5)


class JpegCliTest(unittest.TestCase):
    def _base(self, root: Path):
        return ["--replay-root", str(root / "rec"), "--config", str(root / "cfg.json"),
                "--calib", str(root / "calib.npz"), "--out", str(root / "out.json")]

    def test_invalid_arguments_exit_2(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base = self._base(root)
            cases = [
                [],
                base + ["--max-pairs", "0"],
                base + ["--qualities", "0"],
                base + ["--qualities", "80", "101"],
                base + ["--out", ""],
            ]
            for argv in cases:
                with self.subTest(argv=argv), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as cm:
                    main(argv)
                self.assertEqual(cm.exception.code, 2)

    def test_missing_root_returns_2(self):
        with tempfile.TemporaryDirectory() as td, redirect_stderr(io.StringIO()) as err:
            root = Path(td)
            self.assertEqual(main(self._base(root)), 2)
            self.assertIn("回放目录不存在", err.getvalue())

    def test_empty_replay_returns_2(self):
        with tempfile.TemporaryDirectory() as td, redirect_stderr(io.StringIO()) as err:
            root = Path(td)
            calib = make_fake_calib(64, 48, fx=60)
            calib.save(root / "calib.npz")
            (root / "cfg.json").write_text("{}", encoding="utf-8")
            with PairRecorder(root / "rec"):
                pass
            self.assertEqual(main(self._base(root)), 2)
            self.assertIn("没有帧对", err.getvalue())

    def test_malformed_yaml_and_missing_calib_return_2(self):
        with tempfile.TemporaryDirectory() as td, redirect_stderr(io.StringIO()) as err:
            root = Path(td)
            (root / "rec").mkdir()
            (root / "bad.yaml").write_text("camera: [oops\n", encoding="utf-8")
            argv = self._base(root)
            argv[3] = str(root / "bad.yaml")
            self.assertEqual(main(argv), 2)
            self.assertIn("[jpeg-ab] 失败", err.getvalue())
            (root / "cfg.json").write_text("{}", encoding="utf-8")
            self.assertEqual(main(self._base(root)), 2)
            self.assertIn("[jpeg-ab] 失败", err.getvalue())

    def test_valid_run_writes_json(self):
        with tempfile.TemporaryDirectory() as td, redirect_stdout(io.StringIO()) as out:
            root = Path(td)
            scene = make_scene(640, 480)
            render = scene.render(seed=11)
            with PairRecorder(root / "rec") as rec:
                rec.add(render.left, render.right, 100, 101)
            calib = make_fake_calib(640, 480)
            calib.save(root / "calib.npz")
            (root / "cfg.json").write_text("{}", encoding="utf-8")
            argv = self._base(root) + ["--qualities", "80", "--max-pairs", "1"]
            self.assertEqual(main(argv), 0)
            report = json.loads((root / "out.json").read_text(encoding="utf-8"))
            self.assertEqual(len(report["rows"]), 1)
            row = report["rows"][0]
            self.assertEqual(row["quality"], 80)
            self.assertEqual(row["pairs"], 1)
            self.assertGreater(row["coverage_mean"], 0.0)
            self.assertIn("quality", out.getvalue())


if __name__ == "__main__":
    unittest.main()
