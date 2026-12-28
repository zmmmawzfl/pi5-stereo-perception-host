"""tests for tools.eval_semantic_slam (pure python/numpy, no ROS)."""
from __future__ import annotations

import io
import json
import math
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from tools import eval_semantic_slam as ev


class SyntheticScenarioTest(unittest.TestCase):
    def test_velocity_profile_and_trajectory(self):
        self.assertEqual(ev.velocity_profile(0.0), (0.0, 0.0))
        self.assertEqual(ev.velocity_profile(9.5), (0.22, 0.0))
        self.assertEqual(ev.velocity_profile(12.0), (0.14, 0.35))
        self.assertEqual(ev.velocity_profile(30.0), (0.0, 0.0))
        gt = ev._gt_trajectory(200)
        self.assertEqual(len(gt), 201)
        # 0-4s 静止
        for i in range(0, 81):
            self.assertEqual((gt[i][1], gt[i][2], gt[i][3]), (0.0, 0.0, 0.0))
        # 之后确实移动
        self.assertGreater(gt[-1][1], 1.0)
        for row in gt:
            self.assertTrue(all(math.isfinite(v) for v in row))

    def test_scenario_deterministic(self):
        a = ev.simulate_scenario(seed=3, steps=160)
        b = ev.simulate_scenario(seed=3, steps=160)
        self.assertEqual(a["landmarks"], b["landmarks"])
        self.assertEqual([(o.x, o.y, o.yaw) for o in a["odom"]], [(o.x, o.y, o.yaw) for o in b["odom"]])
        self.assertEqual(a["imu"], b["imu"])
        self.assertEqual(a["observations"], b["observations"])
        c = ev.simulate_scenario(seed=4, steps=160)
        self.assertNotEqual(a["observations"], c["observations"])
        self.assertNotEqual(a["imu"], c["imu"])

    def test_scenario_observation_schema_and_dynamic(self):
        sc = ev.simulate_scenario(seed=0, steps=400)
        self.assertGreaterEqual(len(sc["landmarks"]), 5)
        obs = sc["observations"]
        self.assertTrue(obs)
        classes = set()
        unreliable = 0
        for step, objs in obs.items():
            self.assertEqual(step % ev.OBSERVE_EVERY, 0)
            for obj in objs:
                classes.add(obj["class"])
                self.assertEqual(len(obj["center_3d"]), 3)
                self.assertTrue(all(math.isfinite(v) for v in obj["center_3d"]))
                self.assertGreater(obj["depth_m"], 0.0)
                self.assertIn("reliable", obj)
                self.assertIn("depth_mad_m", obj)
                if not obj["reliable"]:
                    unreliable += 1
        self.assertIn("person", classes)
        self.assertTrue(classes - {"person"})
        self.assertGreater(unreliable, 0)
        sc_static = ev.simulate_scenario(seed=0, steps=400, dynamic=False)
        self.assertNotIn("person", {o["class"] for objs in sc_static["observations"].values() for o in objs})

    def test_landmark_placement_clear_of_dynamic_lane(self):
        sc = ev.simulate_scenario(seed=0, steps=300)
        for lm in sc["landmarks"]:
            self.assertFalse(abs(lm["x"] - 2.6) < 0.9 and abs(lm["y"]) < 1.9, lm)


class SyntheticEvalTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = ev.run_synthetic(seed=0, steps=500)

    def test_result_structure_and_metrics(self):
        r = self.result
        self.assertEqual(r["mode"], "synthetic")
        self.assertTrue(r["has_ground_truth"])
        for row in (r["odom_only"], r["slam_odom"]["pose"], r["slam_imu"]["pose"]):
            for key in ("ate_rmse_m", "ate_max_m", "final_pos_err_m", "heading_rmse_deg"):
                self.assertTrue(math.isfinite(row[key]))
        for key in ("slam_odom", "slam_imu"):
            tm = r[key]["observe_ms"]
            self.assertGreater(tm["count"], 20)
            self.assertGreater(tm["p50"], 0.0)
            self.assertLess(tm["p50"], 50.0)
            self.assertIn("snapshot_keys", r[key])
            self.assertIn("landmarks", r[key]["snapshot_keys"])

    def test_slam_improves_over_raw_odom(self):
        r = self.result
        odom_ate = r["odom_only"]["ate_rmse_m"]
        self.assertGreater(odom_ate, 0.05)  # 合成 odom 确实有漂移
        self.assertLess(r["slam_odom"]["pose"]["ate_rmse_m"], odom_ate * 0.8)
        self.assertLess(r["slam_imu"]["pose"]["ate_rmse_m"], odom_ate * 0.8)
        self.assertGreater(r["improvement"]["ate_rmse_pct_slam_imu"], 10.0)

    def test_landmarks_and_dynamic_person(self):
        r = self.result
        for key in ("slam_odom", "slam_imu"):
            lm = r[key]["landmarks"]
            self.assertGreaterEqual(lm["matched_gt"], 6)
            self.assertLess(lm["landmark_rmse_m"], 0.45)
            self.assertGreaterEqual(lm["dynamic"], 1, f"{key} 未标出动态行人: {lm}")
            self.assertIn("person", lm["dynamic_names"])
            self.assertEqual(lm["dynamic_names"], ["person"])

    def test_imu_does_not_hurt_and_should_help_heading(self):
        r = self.result
        h_odom = r["slam_odom"]["pose"]["heading_rmse_deg"]
        h_imu = r["slam_imu"]["pose"]["heading_rmse_deg"]
        self.assertLessEqual(h_imu, h_odom * 1.05 + 0.5)
        self.assertGreater(r["slam_imu"]["stats"].get("imu_samples", 0), 100)

    def test_deterministic_run(self):
        again = ev.run_synthetic(seed=0, steps=120)
        first = ev.run_synthetic(seed=0, steps=120)
        self.assertEqual(again["odom_only"], first["odom_only"])
        self.assertEqual(again["slam_imu"]["pose"], first["slam_imu"]["pose"])
        self.assertEqual(again["slam_imu"]["stats"]["matched"], first["slam_imu"]["stats"]["matched"])


class ReplayTest(unittest.TestCase):
    def test_load_objects_jsonl_missing_raises(self):
        with self.assertRaises(FileNotFoundError):
            ev.load_objects_jsonl("/nonexistent/objects.jsonl")

    def test_replay_temp_jsonl(self):
        lines = [
            json.dumps({"objects": [{"class": "chair", "center_3d": [0.1, 0.1, 2.0],
                                     "confidence": 0.9, "reliable": True, "depth_m": 2.0,
                                     "depth_mad_m": 0.03}]}),
            "not json",
            json.dumps({"no_objects": []}),
            json.dumps({"objects": [{"class": "box", "center_3d": [0.2, 0.1, 2.2],
                                     "confidence": 0.8, "reliable": True, "depth_m": 2.2,
                                     "depth_mad_m": 0.05}]}),
        ]
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "objects.jsonl"
            p.write_text("\n".join(lines) + "\n", encoding="utf-8")
            frames = ev.load_objects_jsonl(p)
            self.assertEqual(len(frames), 2)
            r = ev.run_replay(p, max_lines=2, rate_hz=5.0)
            self.assertEqual(r["mode"], "replay")
            self.assertFalse(r["has_ground_truth"])
            self.assertEqual(r["frames"], 2)
            self.assertEqual(r["observations"], 2)
            self.assertEqual(r["landmarks"]["total"], 2)
            self.assertEqual(r["observe_ms"]["count"], 2)
            self.assertNotIn("ate_rmse_m", r)

    def test_replay_recorded_file_if_present(self):
        candidates = [
            Path("runs/skew_motion_20261213/n20/objects.jsonl"),
            Path("../runs/skew_motion_20261213/n20/objects.jsonl"),
        ]
        src = next((p for p in candidates if p.is_file()), None)
        if src is None:
            self.skipTest("录制 objects.jsonl 不在当前工作目录")
        r = ev.run_replay(src, max_lines=40)
        self.assertEqual(r["frames"], 40)
        self.assertGreater(r["observations"], 0)
        self.assertGreater(r["observe_ms"]["count"], 0)
        self.assertLess(r["observe_ms"]["p50"], 50.0)
        json.dumps(r, allow_nan=False)

    def test_replay_empty_raises(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "empty.jsonl"
            p.write_text("bad\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                ev.run_replay(p)


class CliAndReportTest(unittest.TestCase):
    def test_format_report_synthetic(self):
        r = ev.run_synthetic(seed=0, steps=60)
        text = ev.format_report(r)
        self.assertIn("语义 SLAM 合成场景评估", text)
        self.assertIn("raw odom", text)
        self.assertIn("SLAM+IMU", text)
        self.assertIn("路标 RMSE", text)

    def test_cli_json_and_out(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "r.json"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = ev.main(["--mode", "synthetic", "--steps", "60", "--json", "--out", str(out)])
            self.assertEqual(rc, 0)
            data = json.loads(buf.getvalue())
            self.assertEqual(data["mode"], "synthetic")
            saved = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(saved["mode"], "synthetic")
            self.assertIn("slam_imu", saved)

    def test_cli_report_text(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = ev.main(["--mode", "synthetic", "--steps", "40"])
        self.assertEqual(rc, 0)
        self.assertIn("== 语义 SLAM 合成场景评估 ==", buf.getvalue())

    def test_cli_bad_args(self):
        err = io.StringIO()
        with redirect_stderr(err):
            self.assertEqual(ev.main(["--mode", "replay"]), 2)
        self.assertIn("参数错误", err.getvalue())
        err2 = io.StringIO()
        with redirect_stderr(err2):
            self.assertEqual(ev.main(["--steps", "5"]), 2)
        self.assertIn("参数错误", err2.getvalue())


if __name__ == "__main__":
    unittest.main()
