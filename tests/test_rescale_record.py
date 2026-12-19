import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import cv2
import numpy as np

from tools.rescale_record import main, rescale_capture, rescale_record


class TestRescaleCapture(unittest.TestCase):
    def test_scales_geometry_and_sizes(self):
        meta = {
            "image_size": [1640, 1232],
            "rotation_deg": 90,
            "quads": [[[100.0, 200.0], [900.0, 220.0], [880.0, 1000.0], [120.0, 980.0]]],
            "corners": [[[100.0, 200.0], [200.0, 210.0]]],
            "size_px": {"min": 300.0, "max": 600.0},
        }
        out = rescale_capture(meta, 640 / 1640, 480 / 1232, 640, 480)
        self.assertEqual(out["image_size"], [640, 480])
        self.assertEqual(out["image_size_eval"], [640, 480])  # 旋转 90° 后宽高本来就已经对调
        self.assertAlmostEqual(out["quads"][0][0][0], 100.0 * 640 / 1640, places=3)
        self.assertAlmostEqual(out["corners"][0][1][1], 210.0 * 480 / 1232, places=3)
        self.assertAlmostEqual(out["size_px"]["max"], 600.0 * 640 / 1640, places=1)
        self.assertEqual(out["rescaled_from"]["image_size"], [1640, 1232])
        self.assertEqual(meta["image_size"], [1640, 1232])  # 不改原对象

    def test_record_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "in"; root.mkdir()
            img = np.random.default_rng(0).integers(0, 255, (1232, 1640, 3), np.uint8)
            cv2.imwrite(str(root / "000000_left.png"), img)
            cv2.imwrite(str(root / "000000_right.png"), img)
            (root / "capture.json").write_text(json.dumps({
                "image_size": [1640, 1232], "rotation_deg": 90,
                "quads": [[[0, 0], [1639, 0], [1639, 1231], [0, 1231]]],
            }), encoding="utf-8")
            (root / "pairs.jsonl").write_text("{}\n", encoding="utf-8")
            info = rescale_record(root, Path(td) / "out", 640, 480)
            self.assertEqual(info["frames"], 2)
            got = cv2.imread(str(Path(td) / "out" / "000000_left.png"))
            self.assertEqual(got.shape, (480, 640, 3))
            meta = json.loads((Path(td) / "out" / "capture.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["image_size"], [640, 480])
            self.assertTrue((Path(td) / "out" / "pairs.jsonl").exists())


class RescaleCliTest(unittest.TestCase):
    def test_invalid_args_exit_2(self):
        cases = [
            ["--root", "x", "--out", "y", "--width", "0"],
            ["--root", "x", "--out", "y", "--height", "-1"],
            ["--root", "x", "--out", ""],
        ]
        for argv in cases:
            with self.subTest(argv=argv):
                with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as cm:
                    main(argv)
                self.assertEqual(cm.exception.code, 2)

    def test_missing_or_bad_root_returns_2(self):
        with tempfile.TemporaryDirectory() as td, redirect_stderr(io.StringIO()), redirect_stdout(io.StringIO()):
            root = Path(td) / "nope"
            self.assertEqual(main(["--root", str(root), "--out", str(Path(td) / "out")]), 2)
            as_file = Path(td) / "file"
            as_file.write_text("x", encoding="utf-8")
            self.assertEqual(main(["--root", str(as_file), "--out", str(Path(td) / "out")]), 2)
            empty = Path(td) / "empty"
            empty.mkdir()
            self.assertEqual(main(["--root", str(empty), "--out", str(Path(td) / "out")]), 2)

    def test_out_same_as_root_returns_2(self):
        with tempfile.TemporaryDirectory() as td, redirect_stderr(io.StringIO()), redirect_stdout(io.StringIO()):
            root = Path(td) / "in"
            root.mkdir()
            self.assertEqual(main(["--root", str(root), "--out", str(root)]), 2)

    def test_valid_cli_shrinks_and_writes_capture(self):
        with tempfile.TemporaryDirectory() as td, redirect_stdout(io.StringIO()) as out:
            root = Path(td) / "in"
            root.mkdir()
            img = np.random.default_rng(1).integers(0, 255, (48, 64, 3), np.uint8)
            cv2.imwrite(str(root / "000000_left.png"), img)
            cv2.imwrite(str(root / "000000_right.png"), img)
            (root / "capture.json").write_text(json.dumps({
                "image_size": [64, 48], "rotation_deg": 0,
                "quads": [[[0, 0], [63, 0], [63, 47], [0, 47]]],
            }), encoding="utf-8")
            dest = Path(td) / "out"
            code = main(["--root", str(root), "--out", str(dest), "--width", "32", "--height", "24"])
            self.assertEqual(code, 0)
            self.assertIn("[rescale] 2 帧", out.getvalue())
            got = cv2.imread(str(dest / "000000_left.png"))
            self.assertEqual(got.shape, (24, 32, 3))
            meta = json.loads((dest / "capture.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["image_size"], [32, 24])


if __name__ == "__main__":
    unittest.main()
