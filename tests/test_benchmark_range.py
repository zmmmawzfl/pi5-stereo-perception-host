"""离线检查：远距评估把算子深度能力与点云裁剪分开计，且拒绝半套现场标签。"""
import io
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from tools import benchmark_range as lab


class TestBenchmarkRange(unittest.TestCase):
    def test_theory_scales_with_square_of_range(self):
        near, far = lab.theory(2.0, 38.72), lab.theory(4.0, 38.72)
        self.assertAlmostEqual(far["linear_m_at_1_16_px"] / near["linear_m_at_1_16_px"], 4.0)
        self.assertAlmostEqual(near["ideal_disparity_px"], 2 * far["ideal_disparity_px"])
        # 1/Z 曲线，+0.25 px 的实际 ΔZ 小于一阶近似；d<=0.25 px 时 -0.25 px 不可达。
        self.assertLess(near["exact_delta_z_m_at_d_plus_0_25_px"], near["linear_m_at_0_25_px"])
        self.assertIsNone(lab.theory(200.0, 38.72)["exact_delta_z_m_at_d_minus_0_25_px"])

    def _run(self, out, extra):
        argv = ["--calib", str(lab.ROOT / "data/calib/stereo_calib_640.npz"), "--out", str(out), *extra]
        with redirect_stdout(io.StringIO()):
            return lab.main(argv)

    def test_cloud_cap_does_not_masquerade_as_more_depth(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "report"
            report = self._run(out, [
                "--baseline", str(lab.ROOT / "configs/pc640.yaml"),
                "--candidate", str(lab.ROOT / "configs/pc640_far.yaml"),
                "--depths", "6.0", "10.0", "--seeds", "14159", "--cv-threads", "1"])
            self.assertEqual(report["source"], "synthetic")
            self.assertIn("before any point-cloud cap", report["protocol"]["metric"])
            caps = {k: v["config"]["pointcloud"]["max_depth_m"] for k, v in report["configs"].items()}
            self.assertEqual(caps, {"baseline": 6.0, "candidate": 10.0})
            # 只放宽点云裁剪：逐像素深度与掩码表必须逐项相同，否则就是在改变结果。
            pooled = [r for r in report["groups"] if r["condition"] == "pooled"]
            self.assertTrue(pooled)
            for row in pooled:
                for key in ("coverage", "median_abs_m", "p95_abs_m", "median_bias_m"):
                    self.assertEqual(row["baseline_" + key], row["candidate_" + key], (row["anchor_m"], row["region"], key))
            clouds = {(r["anchor_m"], r["region"], r["variant"]): r for r in report["clouds"]}
            for anchor in (6.0, 10.0):
                b = clouds[(anchor, "all_left_truth", "baseline")]
                c = clouds[(anchor, "all_left_truth", "candidate")]
                self.assertEqual(b["stride_truth_px"], c["stride_truth_px"])  # 同一批真值像素
                self.assertGreaterEqual(c["retained_prevoxel_px"], b["retained_prevoxel_px"])  # 差异只能来自裁剪
                self.assertGreaterEqual(c["actual_voxels_projecting_to_label"], b["actual_voxels_projecting_to_label"])
            self.assertGreater(clouds[(10.0, "all_left_truth", "candidate")]["actual_voxels_projecting_to_label"],
                               clouds[(10.0, "all_left_truth", "baseline")]["actual_voxels_projecting_to_label"])
            for name in ("groups.csv", "per_frame.csv", "cloud.csv", "report.json", "summary.md"):
                self.assertTrue((out / name).is_file(), name)

    def test_rejects_unusable_protocol_and_keeps_a_previous_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "r"
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as caught:
                self._run(out, ["--depths", "6.0", "6.0", "--seeds", "1"])
            self.assertEqual(caught.exception.code, 2)
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as caught:
                self._run(out, ["--labels", str(Path(tmp) / "labels.json")])
            self.assertEqual(caught.exception.code, 2)
            self.assertFalse(out.exists())  # 参数不合格时绝不留半成品报告
            out.mkdir()
            (out / "report.json").write_text("{}", encoding="utf-8")
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as caught:
                self._run(out, ["--depths", "6.0", "--seeds", "1"])
            self.assertEqual(caught.exception.code, 2)
            self.assertEqual((out / "report.json").read_text(encoding="utf-8"), "{}")


if __name__ == "__main__":
    unittest.main()
