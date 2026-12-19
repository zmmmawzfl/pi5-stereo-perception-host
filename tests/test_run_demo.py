"""tools.run_demo 的参数校验、错误退出码与最小成功路径。"""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from tests.helpers import make_fake_calib
from tools.run_demo import main


class RunDemoValidationTest(unittest.TestCase):
    def test_invalid_arguments_exit_2(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cases = [
                ["--frames", "0"],
                ["--frames", "1", "--compression", "--compression-frames", "0",
                 "--out", str(root / "o")],
                ["--out", ""],
                ["--out", "   "],
                ["--out", str(root / "o"), "--calib", ""],
                ["--frames", "1", "--out", str(root / "o"),
                 "--calib", str(root / "missing.npz")],
            ]
            for argv in cases:
                with self.subTest(argv=argv), redirect_stderr(io.StringIO()), redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as cm:
                    main(argv)
                self.assertEqual(cm.exception.code, 2)

    def test_bad_config_path_returns_2_without_traceback(self):
        with tempfile.TemporaryDirectory() as td, redirect_stderr(io.StringIO()) as err, redirect_stdout(io.StringIO()):
            root = Path(td)
            out = root / "demo"
            code = main(["--out", str(out), "--frames", "1",
                         "--config", str(root / "missing.yaml"), "--no-report"])
            self.assertEqual(code, 2)
            self.assertIn("[demo] 读取配置失败", err.getvalue())
            self.assertNotIn("Traceback", err.getvalue())
            self.assertFalse(out.exists())

    def test_malformed_yaml_returns_2_without_traceback(self):
        with tempfile.TemporaryDirectory() as td, redirect_stderr(io.StringIO()) as err, redirect_stdout(io.StringIO()):
            root = Path(td)
            bad = root / "bad.yaml"
            bad.write_text("camera: [oops\n", encoding="utf-8")
            code = main(["--out", str(root / "demo"), "--frames", "1",
                         "--config", str(bad), "--no-report"])
            self.assertEqual(code, 2)
            self.assertIn("[demo] 读取配置失败", err.getvalue())
            self.assertNotIn("Traceback", err.getvalue())

    def test_invalid_camera_fps_exits_2(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for name, text in (("zero.json", '{"camera": {"fps": 0}}'),
                               ("nan.json", '{"camera": {"fps": NaN}}')):
                cfg = root / name
                cfg.write_text(text, encoding="utf-8")
                with self.subTest(name=name), redirect_stderr(io.StringIO()), redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as cm:
                    main(["--out", str(root / "demo"), "--frames", "1",
                          "--config", str(cfg), "--no-report"])
                self.assertEqual(cm.exception.code, 2)

    def test_out_path_is_file_returns_2(self):
        with tempfile.TemporaryDirectory() as td, redirect_stderr(io.StringIO()) as err, redirect_stdout(io.StringIO()):
            root = Path(td)
            blocker = root / "blocker"
            blocker.write_text("x", encoding="utf-8")
            code = main(["--out", str(blocker), "--frames", "1",
                         "--calib", str(root / "missing.npz"), "--generate-calib", "--no-report"])
            self.assertEqual(code, 2)
            self.assertIn("[demo] 无法创建输出目录", err.getvalue())
            self.assertNotIn("Traceback", err.getvalue())

    def test_calib_directory_returns_2_without_traceback(self):
        with tempfile.TemporaryDirectory() as td, redirect_stderr(io.StringIO()) as err, redirect_stdout(io.StringIO()):
            root = Path(td)
            calib_dir = root / "calib_dir"
            calib_dir.mkdir()
            code = main(["--out", str(root / "demo"), "--frames", "1",
                         "--calib", str(calib_dir), "--no-report"])
            self.assertEqual(code, 2)
            self.assertIn("[demo] 标定失败", err.getvalue())
            self.assertNotIn("Traceback", err.getvalue())


class RunDemoSuccessTest(unittest.TestCase):
    def test_valid_run_writes_artifacts(self):
        with tempfile.TemporaryDirectory() as td, redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()) as err:
            root = Path(td)
            calib = make_fake_calib(640, 480)
            calib.save(root / "calib.npz")
            demo = root / "demo"
            code = main(["--out", str(demo), "--frames", "1",
                         "--calib", str(root / "calib.npz"), "--no-report"])
            self.assertEqual(code, 0)
            self.assertNotIn("Traceback", err.getvalue())
            for name in ("overlay.png", "depth.png", "disparity.png", "disparity_source.png",
                         "cloud.ply", "objects.json", "objects_all.json", "summary.json"):
                self.assertTrue((demo / name).is_file(), name)
            self.assertFalse((demo / "report.md").exists())
            summary = json.loads((demo / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["frames"], 1)
            self.assertGreater(summary["pointcloud"]["points_raw"], 0)
            self.assertGreaterEqual(summary["pointcloud"]["points"], 0)
            self.assertIsInstance(json.loads((demo / "objects_all.json").read_text(encoding="utf-8")), list)
            self.assertIn("[demo] 处理 1 帧", out.getvalue())

    def test_valid_run_generates_calibration(self):
        with tempfile.TemporaryDirectory() as td, redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()) as err:
            root = Path(td)
            demo = root / "demo"
            calib_path = demo / "calib" / "stereo_calib.npz"
            code = main(["--out", str(demo), "--frames", "1",
                         "--calib", str(calib_path), "--generate-calib", "--no-report"])
            self.assertEqual(code, 0)
            self.assertNotIn("Traceback", err.getvalue())
            self.assertTrue(calib_path.is_file())
            summary = json.loads((demo / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["frames"], 1)
            self.assertGreater(summary["pointcloud"]["points_raw"], 0)
            self.assertIn("[demo] 处理 1 帧", out.getvalue())


if __name__ == "__main__":
    unittest.main()
