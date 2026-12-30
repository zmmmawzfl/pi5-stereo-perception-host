"""A/B 基准工具：配对统计、输出/速度判定与端到端小回放。"""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from shared.recording import PairRecorder
from tests.helpers import make_fake_calib
from tools import ab_benchmark as ab


def _report(frames, p50s, fpss, stages, samples=None, pairs=None, config=None):
    samples = list(samples or [])
    pairs = pairs if pairs is not None else len(frames)
    n = len(samples) if samples else len(frames)
    p50 = float(sum(p50s) / len(p50s)) if p50s else 0.0
    stage_map = {}
    for name, vals in stages.items():
        stage_map[name] = {"count": len(vals), "p50": float(vals[0]), "p95": float(vals[-1]), "mean": float(sum(vals) / len(vals))}
    return {
        "timing": {
            "wall_ms": {"count": n, "p50": p50, "p95": max(p50s) if p50s else 0.0, "mean": p50},
            "fps": float(fpss[0]) if fpss else 0.0,
            "stages_ms": stage_map,
            "wall_samples_ms": samples if samples else None,
        },
        "check": {
            "schema": 1, "calib_sha256": "cal",
            "config": config if config is not None else {"camera": {"width": 640}},
            "frames": frames,
        },
        "run": {"pairs": pairs, "repeats": len(samples) // pairs if samples and pairs else 1, "samples": True},
        "environment": {"platform": "test"},
    }


class TestABAux(unittest.TestCase):
    def test_wilcoxon_basic(self):
        self.assertEqual(ab._wilcoxon_p([0.0, 0.0]), 1.0)
        p = ab._wilcoxon_p([-1.0, -2.0, -3.0, -4.0, -5.0, -6.0])
        self.assertGreater(p, 0.0)
        self.assertLess(p, 0.05)
        self.assertAlmostEqual(ab._wilcoxon_p([1.0, -1.0]), 1.0, places=6)

    def test_parse_replay_specs(self):
        base = Path("/tmp/replays")
        out = ab.parse_replay_specs(["wall=/data/wall", "/data/plain"], ["/data/root1"], base)
        self.assertEqual([(n, str(p)) for n, p in out], [("wall", "/data/wall"), ("plain", "/data/plain"), ("root1", "/data/root1")])
        with self.assertRaises(ValueError):
            ab.parse_replay_specs(["a=/x", "a=/y"], [], base)
        with self.assertRaises(ValueError):
            ab.parse_replay_specs(["=/x"], [], base)
        with self.assertRaises(ValueError):
            ab.parse_replay_specs(["/x"], ["/x"], base)

    def test_analyze_pass_and_paired(self):
        a = [_report([{"v": 1}], [10.0], [100.0], {"sgbm": [6.0]}, samples=[10.0, 12.0], pairs=2),
             _report([{"v": 1}], [10.0], [100.0], {"sgbm": [6.0]}, samples=[10.0, 12.0], pairs=2)]
        b = [_report([{"v": 1}], [9.0], [110.0], {"sgbm": [5.5]}, samples=[8.0, 11.0], pairs=2),
             _report([{"v": 1}], [9.0], [110.0], {"sgbm": [5.5]}, samples=[8.0, 11.0], pairs=2)]
        res = ab.analyze_dataset("d", "/r", a, b)
        self.assertTrue(res["verdict"]["pass"])
        self.assertTrue(res["output"]["match"])
        self.assertTrue(res["verdict"]["speed_ok"])
        self.assertAlmostEqual(res["baseline"]["median_p50"], 10.0)
        self.assertAlmostEqual(res["candidate"]["median_p50"], 9.0)
        self.assertAlmostEqual(res["delta"]["p50_ms"], -1.0)
        self.assertEqual(res["paired"]["n"], 2)
        self.assertEqual(res["paired"]["improved"], 2)
        self.assertEqual(res["paired"]["worsened"], 0)
        self.assertAlmostEqual(res["paired"]["median_delta_ms"], -1.5)

    def test_analyze_flags_output_mismatch_and_regression(self):
        a = [_report([{"v": 1}], [10.0], [100.0], {"sgbm": [6.0]}, samples=[10.0, 10.0], pairs=2)]
        changed = [_report([{"v": 2}], [9.0], [110.0], {"sgbm": [5.0]}, samples=[9.0, 9.0], pairs=2)]
        res = ab.analyze_dataset("d", "/r", a, changed)
        self.assertFalse(res["output"]["match"])
        self.assertIn("frames[0].v", res["output"]["first_difference"])
        self.assertFalse(res["verdict"]["pass"])
        slower = [_report([{"v": 1}], [12.0], [80.0], {"sgbm": [7.0]}, samples=[12.0, 12.0], pairs=2)]
        res2 = ab.analyze_dataset("d", "/r", a, slower)
        self.assertTrue(res2["output"]["match"])
        self.assertFalse(res2["verdict"]["speed_ok"])
        self.assertFalse(res2["verdict"]["pass"])
        self.assertIn("延迟/吞吐倒退", "；".join(res2["verdict"]["reasons"]))
        # 容差内允许轻微波动；输出不一致仍不通过
        res3 = ab.analyze_dataset("d", "/r", a, [_report([{"v": 1}], [10.05], [99.0], {"sgbm": [6.0]}, samples=[10.05, 10.05], pairs=2)], tolerance_pct=1.0)
        self.assertTrue(res3["verdict"]["speed_ok"])
        self.assertTrue(res3["verdict"]["pass"])

    def test_config_and_calib_mismatch_fail(self):
        a = [_report([{"v": 1}], [10.0], [100.0], {"sgbm": [6.0]}, samples=[10.0, 10.0], pairs=2)]
        b = [_report([{"v": 1}], [9.0], [110.0], {"sgbm": [5.0]}, samples=[9.0, 9.0], pairs=2, config={"camera": {"width": 320}})]
        res = ab.analyze_dataset("d", "/r", a, b)
        self.assertFalse(res["inputs"]["config_equal"])
        self.assertFalse(res["verdict"]["pass"])
        b2 = [_report([{"v": 1}], [9.0], [110.0], {"sgbm": [5.0]}, samples=[9.0, 9.0], pairs=2)]
        b2[0]["check"]["calib_sha256"] = "other"
        res2 = ab.analyze_dataset("d", "/r", a, b2)
        self.assertFalse(res2["inputs"]["calib_equal"])
        self.assertFalse(res2["verdict"]["pass"])


class TestABEndToEnd(unittest.TestCase):
    def test_identical_trees_pass_and_write_samples(self):
        repo = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as td, redirect_stdout(io.StringIO()) as out_buf, redirect_stderr(io.StringIO()):
            root = Path(td)
            w, h = 96, 32
            calib = make_fake_calib(w, h, fx=80)
            calib.meta["rotation_deg"] = 90
            calib.save(root / "calib.npz")
            cfg = {"camera": {"width": h, "height": w}, "detect": {"backend": "none"},
                   "sgbm": {"num_disparities": 16, "subpixel": False, "mode": "sgbm"}}
            (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
            import numpy as np
            rng = np.random.default_rng(7)
            left = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
            right = np.roll(left, -4, axis=1)
            with PairRecorder(root) as rec:
                rec.add(np.rot90(left), np.rot90(right), 100, 101, 0)
                rec.add(np.rot90(left), np.rot90(right), 102, 103, 1)
            out = root / "ab.json"
            code = ab.main([
                "--repo", str(repo), "--baseline-dir", str(repo), "--candidate-dir", str(repo),
                "--replay-root", td, "--config", str(root / "config.json"), "--calib", str(root / "calib.npz"),
                "--max-pairs", "2", "--warmup", "0", "--repeats", "1", "--rounds", "1",
                "--opencv-threads", "1", "--out", str(out),
            ])
            self.assertEqual(code, 0)
            report = json.loads(out.read_text(encoding="utf-8"))
            self.assertTrue(report["summary"]["pass"])
            ds = report["datasets"][root.name]
            self.assertTrue(ds["output"]["match"])
            self.assertTrue(ds["inputs"]["ok"])
            self.assertEqual(ds["paired"]["n"], 2)
            self.assertEqual(ds["paired"]["improved"] + ds["paired"]["worsened"] + ds["paired"]["unchanged"], 2)
            runs = sorted((root / "ab_runs").glob("*.json"))
            self.assertEqual(len(runs), 2)
            raw = json.loads(runs[0].read_text(encoding="utf-8"))
            self.assertTrue(raw["run"]["samples"])
            self.assertEqual(len(raw["timing"]["wall_samples_ms"]), 2)
            self.assertEqual(set(raw["timing"]["stage_samples_ms"]), set(raw["timing"]["stages_ms"]))
            self.assertIn("逐帧配对", out_buf.getvalue())
            self.assertIn("输出: 逐位一致", out_buf.getvalue())
            # 覆盖保护：默认拒绝覆盖已有输出
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as cm:
                ab.main(["--repo", str(repo), "--baseline-dir", str(repo), "--candidate-dir", str(repo),
                         "--replay-root", td, "--config", str(root / "config.json"), "--calib", str(root / "calib.npz"),
                         "--max-pairs", "1", "--warmup", "0", "--repeats", "1", "--rounds", "1", "--out", str(out)])
            self.assertEqual(cm.exception.code, 2)

    def test_validation_errors(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as cm:
            ab.main(["--config", "missing.yaml", "--calib", "missing.npz", "--out", "/tmp/x.json"])
        self.assertEqual(cm.exception.code, 2)
        with tempfile.TemporaryDirectory() as td, redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as cm:
            ab.main(["--repo", td, "--baseline-dir", td, "--candidate-dir", td,
                     "--replay-root", td, "--config", td, "--calib", td, "--out", str(Path(td) / "o.json")])
        self.assertEqual(cm.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
