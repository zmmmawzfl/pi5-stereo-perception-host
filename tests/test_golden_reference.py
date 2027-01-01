"""Golden SGBM reference: numeric arrays align with hashes and benchmark can consume it."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import numpy as np

from shared.recording import PairRecorder
from tests.helpers import make_fake_calib
from tools.benchmark_pipeline import main as benchmark_main
from tools.golden_reference import main as golden_main


class TestGoldenReference(unittest.TestCase):
    def test_build_links_arrays_and_is_benchmark_reference(self):
        with tempfile.TemporaryDirectory() as td, redirect_stdout(io.StringIO()), \
                redirect_stderr(io.StringIO()):
            root = Path(td)
            w, h = 96, 32
            calib = make_fake_calib(w, h, fx=80)
            calib.meta["rotation_deg"] = 90
            calib.save(root / "calib.npz")
            cfg = {"camera": {"width": h, "height": w}, "detect": {"backend": "none"},
                   "sgbm": {"num_disparities": 16, "subpixel": False, "mode": "sgbm"}}
            (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
            rng = np.random.default_rng(12)
            with PairRecorder(root / "rec") as rec:
                for pair_id in (3, 5):
                    left = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
                    right = np.roll(left, -4, axis=1)
                    rec.add(np.rot90(left), np.rot90(right), 100, 101, pair_id)
            manifest = root / "golden.json"
            arrays = root / "golden.npz"
            argv = ["--replay-root", str(root / "rec"), "--config", str(root / "config.json"),
                    "--calib", str(root / "calib.npz"), "--max-pairs", "1", "--opencv-threads", "1",
                    "--out", str(manifest), "--arrays-out", str(arrays)]
            self.assertEqual(golden_main(argv), 0)
            m = json.loads(manifest.read_text(encoding="utf-8"))
            self.assertEqual(m["kind"], "gcd_sgbm_golden")
            self.assertTrue(m["host_commit"])
            self.assertIn("General configuration for OpenCV", m["opencv"]["build_info"])
            self.assertEqual(m["sgbm"]["effective_num_disparities"], 16)
            self.assertEqual(len(m["check"]["frames"]), 1)
            z = np.load(arrays)
            self.assertEqual(z["sgbm_disp"].dtype, np.float32)
            self.assertEqual(z["sgbm_disp"].shape, (1, h, w))
            self.assertEqual(z["sgbm_valid"].dtype, np.bool_)
            self.assertIn("near_mid_mask", z.files)
            self.assertTrue(np.all(z["near_mid_mask"] <= z["fused_valid"]))
            fr = m["check"]["frames"][0]
            self.assertEqual(fr["result"]["sgbm"]["disp"]["shape"], [h, w])
            self.assertEqual(m["arrays"]["fields"]["sgbm_disp"]["shape"], [1, h, w])
            # The manifest is a drop-in --reference for the deterministic check.
            report = root / "verify.json"
            self.assertEqual(benchmark_main(argv[:-4] + ["--warmup", "0", "--repeats", "1",
                                                   "--out", str(report), "--reference", str(manifest)]), 0)
            self.assertTrue(json.loads(report.read_text(encoding="utf-8"))["comparison"]["match"])


if __name__ == "__main__":
    unittest.main()
