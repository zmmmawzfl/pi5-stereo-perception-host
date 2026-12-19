"""tools.motion_speed 的单元与集成测试。

不依赖真实相机：运动段的"管线"用假对象喂固定视差，左图是真实平移的纹理，
因此跟踪、速度反算、误差统计、分箱与边界都走真实代码路径。
"""
from __future__ import annotations

import argparse
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from tests.helpers import make_fake_calib
from shared.recording import PairRecorder
from tools.motion_speed import (
    binned_curve,
    clamp_box,
    crossing_speed,
    detect_points,
    find_texture_box,
    fit_through_origin,
    main,
    parse_pattern,
    region_depth,
    robust_slope,
    run_moving,
    speed_from_shift,
    track_points,
)


def _texture(h: int = 480, w: int = 640, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = rng.integers(0, 256, size=(h, w), dtype=np.uint8)
    return cv2.GaussianBlur(img, (3, 3), 0)


class MathTest(unittest.TestCase):
    def test_speed_from_shift(self) -> None:
        # 4 px @ f=500, Z=1 m, dt=1/15 s -> 0.12 m/s
        self.assertAlmostEqual(speed_from_shift(4.0, 1.0, 500.0, 1 / 15), 0.12, places=6)
        self.assertAlmostEqual(speed_from_shift(-4.0, 1.0, 500.0, 1 / 15), -0.12, places=6)
        self.assertTrue(np.isnan(speed_from_shift(4.0, 1.0, 500.0, 0.0)))

    def test_fit_recovers_unit_slope(self) -> None:
        x = [0.01 * i for i in range(1, 8)]
        fit = fit_through_origin(x, [1.0 * v for v in x])
        self.assertIsNotNone(fit)
        self.assertAlmostEqual(fit["slope"], 1.0, places=9)
        self.assertAlmostEqual(fit["r2"], 1.0, places=9)

    def test_fit_keeps_sign(self) -> None:
        x = [0.01 * i for i in range(1, 8)]
        fit = fit_through_origin(x, [-1.0 * v for v in x])
        self.assertAlmostEqual(fit["slope"], -1.0, places=9)

    def test_robust_slope(self) -> None:
        x = [0.01 * i for i in range(1, 8)]
        self.assertAlmostEqual(robust_slope(x, [0.9 * v for v in x]), 0.9, places=9)
        self.assertIsNone(robust_slope([0.0, 0.0], [0.1, 0.2]))

    def test_bins_and_crossing(self) -> None:
        # |e| = 0.5 v -> 5% at v=0.1, 10% at v=0.2
        samples = [
            {"speed_mps": v, "error": 0.5 * v, "pred_error": 0.5 * v}
            for v in np.linspace(0.005, 0.35, 400)
        ]
        bins = binned_curve(samples, 0.02)
        self.assertGreater(len(bins), 5)
        c5 = crossing_speed(bins, 0.05)
        c10 = crossing_speed(bins, 0.10)
        self.assertEqual(c5["method"], "bin_interp")
        self.assertEqual(c10["method"], "bin_interp")
        self.assertAlmostEqual(c5["v_mps"], 0.10, delta=0.01)
        self.assertAlmostEqual(c10["v_mps"], 0.20, delta=0.01)

    def test_crossing_never_reached(self) -> None:
        samples = [{"speed_mps": v, "error": 0.01, "pred_error": 0.01} for v in np.linspace(0.01, 0.1, 100)]
        out = crossing_speed(binned_curve(samples, 0.02), 0.05)
        self.assertIsNone(out["v_mps"])
        self.assertEqual(out["method"], "not_reached")

    def test_region_depth(self) -> None:
        disp = np.full((480, 640), 50.0, np.float32)
        valid = np.ones_like(disp, dtype=bool)
        out = region_depth(disp, valid, (100, 100, 300, 300), 500.0, 0.08)
        self.assertIsNotNone(out)
        self.assertAlmostEqual(out["disp_px"], 50.0, places=6)
        self.assertAlmostEqual(out["depth_m"], 0.8, places=6)
        self.assertAlmostEqual(out["coverage"], 1.0, places=6)

    def test_region_depth_rejects_background(self) -> None:
        disp = np.full((100, 100), 50.0, np.float32)
        disp[60:70, 60:70] = 10.0  # 远处背景
        valid = np.ones_like(disp, dtype=bool)
        out = region_depth(disp, valid, (40, 40, 80, 80), 500.0, 0.08)
        self.assertAlmostEqual(out["disp_px"], 50.0, places=6)

    def test_parse_and_clamp(self) -> None:
        self.assertEqual(parse_pattern("9x6"), (9, 6))
        self.assertEqual(parse_pattern("6,9"), (6, 9))
        with self.assertRaises(ValueError):
            parse_pattern("9")
        self.assertEqual(clamp_box((-10, -10, 1000, 1000), (480, 640)), (0, 0, 639, 479))


class TrackingTest(unittest.TestCase):
    def test_pure_translation(self) -> None:
        base = _texture(480, 800)
        f0 = base[:, :640].copy()
        f1 = base[:, 6:646].copy()
        pts = detect_points(f0, (100, 100, 400, 400))
        self.assertGreater(len(pts), 50)
        kept, dx, dy, nk, ni = track_points(f0, f1, pts)
        self.assertGreaterEqual(nk, 0.8 * ni)
        self.assertAlmostEqual(dx, -6.0, delta=0.2)
        self.assertAlmostEqual(dy, 0.0, delta=0.2)
        self.assertEqual(len(kept), nk)

    def test_texture_box(self) -> None:
        rng = np.random.default_rng(3)
        img = np.full((480, 640), 90, np.uint8)
        board = cv2.GaussianBlur(rng.integers(0, 256, (150, 200), dtype=np.uint8), (3, 3), 0)
        img[120:270, 240:440] = board
        box = find_texture_box(img)
        self.assertIsNotNone(box)
        x1, y1, x2, y2 = box
        # 检出区域应覆盖板的大部分，且不过度外扩
        self.assertLessEqual(abs(x1 - 240), 20)
        self.assertLessEqual(abs(y1 - 120), 20)
        self.assertGreaterEqual((x2 - x1), 180)
        self.assertLessEqual((x2 - x1), 240)


class MovingIntegrationTest(unittest.TestCase):
    """用假管线跑通 run_moving：固定视差 + 真实平移的左图。"""

    Z0 = 1.0
    F = 500.0
    B = 0.08
    D0 = 40.0
    V = 0.2
    DT = 1 / 15
    SKEW_S = 0.025

    def _make_recording(self, root: Path, frames: int = 12, box=(120, 100, 280, 300),
                        v=None) -> np.ndarray:
        (root / "frames").mkdir(parents=True)
        v = self.V if v is None else v
        dx = v * self.DT * self.F / self.Z0
        grays = []
        with open(root / "pairs.jsonl", "w", encoding="utf-8") as fp:
            for i in range(frames):
                base = _texture(480, 640, seed=7)
                M = np.array([[1, 0, -i * dx], [0, 1, 0]], np.float32)
                gray = cv2.warpAffine(base, M, (640, 480), flags=cv2.INTER_LINEAR,
                                      borderMode=cv2.BORDER_REFLECT)
                left = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
                right = left.copy()
                lname = f"frames/{i:06d}_left.png"
                rname = f"frames/{i:06d}_right.png"
                cv2.imwrite(str(root / lname), left)
                cv2.imwrite(str(root / rname), right)
                fp.write(json.dumps({
                    "pair_id": i, "seq": i,
                    "ts_left_ns": i * int(self.DT * 1e9),
                    "ts_right_ns": i * int(self.DT * 1e9) + int(self.SKEW_S * 1e9),
                    "left": lname, "right": rname,
                }) + "\n")
                grays.append(gray)
        return np.asarray(grays)

    def _run_case(self, tmp: str, root: Path, grays: np.ndarray, d: float,
                  bin_width: float = 0.02):
        disp = np.full((480, 640), d, np.float32)
        valid = np.ones_like(disp, dtype=bool)

        class FakePipeline:
            def __init__(self) -> None:
                self.i = 0

            def process(self, left, right):
                idx = self.i
                self.i += 1
                return SimpleNamespace(
                    fused=SimpleNamespace(disp=disp.copy(), valid=valid.copy()),
                    rectified_left=grays[idx],
                    depth=np.zeros_like(disp),
                )

        calib = make_fake_calib(640, 480, fx=self.F, baseline=self.B)
        baseline = {
            "z0_m": self.Z0, "d0_px": self.D0,
            "box_xyxy": [120, 100, 280, 300],
            "calib_info": {"focal_px": self.F, "baseline_m": self.B},
        }
        args = argparse.Namespace(
            replay_root=str(root),
            static_json=str(Path(tmp) / "static.json"),
            calib="unused.npz", config=None, out=str(Path(tmp) / "moving.json"),
            box=None, pattern="9x6", max_frames=20, min_points=8,
            bin_width=bin_width, thresholds="0.05,0.10",
        )
        return run_moving(args, FakePipeline(), calib, (9, 6), baseline)

    def test_moving_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "take"
            grays = self._make_recording(root)
            # 让视差包含运动时差：d = d0 * (1 + v*skew/B) -> Z 偏小，e ≈ -v*skew/B
            d = self.D0 * (1.0 + self.V * self.SKEW_S / self.B)
            payload = self._run_case(tmp, root, grays, d)
            used = [r for r in payload["per_frame"] if r.get("error") is not None and not r.get("init")]
            self.assertGreaterEqual(payload["frames_used"], 9)
            self.assertGreater(abs(payload["abs_error"]["median"]), 0.04)
            self.assertIsNotNone(payload["fit_robust_slope"])
            self.assertLess(abs(abs(payload["fit_robust_slope"]) - 1.0), 0.12)
            # 每帧反算速度应接近 0.2 m/s
            speeds = [abs(r["speed_mps"]) for r in used if r.get("speed_mps") is not None]
            self.assertGreater(len(speeds), 5)
            self.assertAlmostEqual(float(np.median(speeds)), self.V, delta=0.03)

    def test_near_static_refuses_fit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "take"
            grays = self._make_recording(root, v=0.0)
            payload = self._run_case(tmp, root, grays, self.D0)
            self.assertGreaterEqual(payload["frames_used"], 9)
            self.assertIsNone(payload["fit"])
            self.assertIsNone(payload["fit_robust_slope"])
            self.assertIsNone(payload["predicted_boundary"]["v_mps"]["0.05"])
            self.assertTrue(any("速度范围过小" in w for w in payload["warnings"]))


class MotionSpeedCliTest(unittest.TestCase):
    def _write_inputs(self, root: Path):
        calib = make_fake_calib(96, 32, fx=80)
        calib.save(root / "calib.npz")
        cfg = {"camera": {"width": 96, "height": 32}, "detect": {"backend": "none"},
               "sgbm": {"num_disparities": 16, "subpixel": False, "mode": "sgbm"}}
        (root / "cfg.json").write_text(json.dumps(cfg), encoding="utf-8")

    def test_invalid_arguments_exit_2(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            static = ["--static-root", str(root / "s"), "--calib", str(root / "c.npz"),
                      "--out", str(root / "o.json")]
            replay = ["--replay-root", str(root / "r"), "--calib", str(root / "c.npz"),
                      "--out", str(root / "o.json")]
            cases = [
                [],
                static + ["--replay-root", str(root / "r")],
                replay,
                static + ["--out", ""],
                static + ["--static-frames", "0"],
                static + ["--max-frames", "0"],
                static + ["--min-points", "1"],
                static + ["--bin-width", "0"],
                static + ["--bin-width", "nan"],
                static + ["--thresholds", ""],
                static + ["--thresholds", "0.05,abc"],
                static + ["--thresholds", "-0.1"],
                static + ["--thresholds", "nan"],
                static + ["--pattern", "9"],
                static + ["--box", "1,2,3"],
            ]
            for argv in cases:
                with self.subTest(argv=argv), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as cm:
                    main(argv)
                self.assertEqual(cm.exception.code, 2)

    def test_missing_calib_and_malformed_config_return_2(self):
        with tempfile.TemporaryDirectory() as td, redirect_stderr(io.StringIO()) as err, redirect_stdout(io.StringIO()):
            root = Path(td)
            argv = ["--static-root", str(root / "s"), "--calib", str(root / "missing.npz"),
                    "--out", str(root / "o.json")]
            self.assertEqual(main(argv), 2)
            self.assertIn("[motion] 失败", err.getvalue())
            self._write_inputs(root)
            bad_cfg = root / "bad.yaml"
            bad_cfg.write_text("camera: [oops\n", encoding="utf-8")
            with PairRecorder(root / "empty"):
                pass
            argv = ["--static-root", str(root / "empty"), "--calib", str(root / "calib.npz"),
                    "--config", str(bad_cfg), "--out", str(root / "o.json"), "--static-frames", "1"]
            self.assertEqual(main(argv), 2)
            self.assertIn("[motion] 失败", err.getvalue())

    def test_empty_static_replay_returns_2(self):
        with tempfile.TemporaryDirectory() as td, redirect_stderr(io.StringIO()) as err, redirect_stdout(io.StringIO()):
            root = Path(td)
            self._write_inputs(root)
            with PairRecorder(root / "empty"):
                pass
            argv = ["--static-root", str(root / "empty"), "--calib", str(root / "calib.npz"),
                    "--config", str(root / "cfg.json"), "--out", str(root / "o.json"),
                    "--static-frames", "1"]
            self.assertEqual(main(argv), 2)
            self.assertIn("没有有效深度帧", err.getvalue())


if __name__ == "__main__":
    unittest.main()
