import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from pc.depth.filters import (
    filter_points,
    radius_outlier_mask,
    statistical_outlier_mask,
)
from pc.depth.pointcloud import exclude_points_in_boxes, read_ply, write_ply


class PointCloudFilterTest(unittest.TestCase):
    def test_ror_removes_isolated_keeps_cluster(self):
        pts = np.array(
            [[0.0, 0.0, 0.0], [0.01, 0.0, 0.0], [0.02, 0.0, 0.0], [1.0, 1.0, 1.0]],
            np.float32,
        )
        keep = radius_outlier_mask(pts, radius_m=0.05, min_neighbors=2)
        np.testing.assert_array_equal(keep, [True, True, True, False])

    def test_ror_handles_negative_cell_boundary(self):
        pts = np.array([[-0.001, 0.0, 0.0], [0.001, 0.0, 0.0]], np.float32)
        keep = radius_outlier_mask(pts, radius_m=0.1, min_neighbors=1)
        np.testing.assert_array_equal(keep, [True, True])

    def test_ror_min_neighbors_zero_keeps_all(self):
        pts = np.array([[0.0, 0.0, 0.0], [10.0, 10.0, 10.0]], np.float32)
        keep = radius_outlier_mask(pts, radius_m=0.05, min_neighbors=0)
        np.testing.assert_array_equal(keep, [True, True])

    def test_sor_removes_far_outlier(self):
        pts = np.array(
            [[0.0, 0.0, 0.0], [0.01, 0.0, 0.0], [0.02, 0.0, 0.0],
             [0.03, 0.0, 0.0], [1.0, 1.0, 1.0]],
            np.float32,
        )
        keep = statistical_outlier_mask(pts, k=2, std_ratio=1.0, max_points=100)
        np.testing.assert_array_equal(keep, [True, True, True, True, False])

    def test_sor_rejects_too_many_points(self):
        pts = np.zeros((5, 3), np.float32)
        with self.assertRaises(ValueError):
            statistical_outlier_mask(pts, k=2, max_points=4)

    def test_filter_points_keeps_aligned_colors(self):
        pts = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]], np.float32)
        cols = np.array([[10, 20, 30], [40, 50, 60]], np.uint8)
        out_pts, out_cols = filter_points(pts, cols, np.array([True, False]))
        np.testing.assert_array_equal(out_pts, [[0.0, 0.0, 0.0]])
        np.testing.assert_array_equal(out_cols, [[10, 20, 30]])

    def test_exclude_points_in_boxes_projects_and_keeps_colors_aligned(self):
        calib = SimpleNamespace(focal_px=100.0, cx=50.0, cy=40.0)
        pts = np.array([
            [0.0, 0.0, 1.0],     # u=50, v=40 -> inside
            [0.2, 0.0, 1.0],     # u=70 -> outside
            [-0.2, 0.0, 1.0],    # u=30 -> outside
            [0.0, 0.0, -1.0],    # behind camera -> keep
        ], np.float32)
        cols = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12]], np.uint8)
        out_pts, out_cols = exclude_points_in_boxes(pts, cols, calib, [(45, 35, 55, 45)])
        np.testing.assert_array_equal(out_pts, [pts[1], pts[2], pts[3]])
        np.testing.assert_array_equal(out_cols, [cols[1], cols[2], cols[3]])

    def test_exclude_points_in_boxes_margin_and_empty(self):
        calib = SimpleNamespace(focal_px=100.0, cx=50.0, cy=40.0)
        pts = np.array([[0.2, 0.0, 1.0]], np.float32)
        cols = np.array([[4, 5, 6]], np.uint8)
        inside, _ = exclude_points_in_boxes(pts, cols, calib, [(45, 35, 55, 45)], margin_px=25)
        self.assertEqual(len(inside), 0)
        same_pts, same_cols = exclude_points_in_boxes(pts, cols, calib, [])
        np.testing.assert_array_equal(same_pts, pts)
        np.testing.assert_array_equal(same_cols, cols)

    def test_ply_roundtrip_is_bgr(self):
        pts = np.array([[1.0, 2.0, 3.0], [-4.0, 5.0, -6.0]], np.float32)
        cols = np.array([[10, 20, 30], [40, 50, 60]], np.uint8)  # BGR
        with tempfile.TemporaryDirectory() as tmp:
            p = write_ply(Path(tmp) / "cloud.ply", pts, cols)
            got_pts, got_cols = read_ply(p)
        np.testing.assert_allclose(got_pts, pts)
        np.testing.assert_array_equal(got_cols, cols)

    def test_ab_tool_writes_variants_and_report(self):
        from tools.pointcloud_filter_ab import main

        pts = np.array(
            [[0.0, 0.0, 0.0], [0.01, 0.0, 0.0], [0.02, 0.0, 0.0],
             [0.03, 0.0, 0.0], [1.0, 1.0, 1.0]],
            np.float32,
        )
        cols = np.tile(np.array([[10, 20, 30]], np.uint8), (len(pts), 1))
        with tempfile.TemporaryDirectory() as tmp:
            src = write_ply(Path(tmp) / "in.ply", pts, cols)
            out = Path(tmp) / "out"
            code = main([
                "--input", str(src), "--out-dir", str(out),
                "--radius", "0.05", "--min-neighbors", "2",
                "--k", "2", "--std-ratio", "1.0", "--max-points", "100",
            ])
            self.assertEqual(code, 0)
            for name in ("baseline", "ror", "sor", "ror_sor"):
                self.assertTrue((out / f"{name}.ply").exists())
            report = json.loads((out / "report.json").read_text(encoding="utf-8"))
            self.assertEqual(report["working_points"], 5)
            self.assertEqual(report["variants"]["baseline"]["points"], 5)
            self.assertLess(report["variants"]["ror"]["points"], 5)

    def test_cli_rejects_invalid_params(self):
        from tools.pointcloud_filter_ab import main

        cases = [
            ["--radius", "0"], ["--radius", "-0.1"], ["--radius", "nan"],
            ["--voxel", "-1"], ["--voxel", "inf"],
            ["--std-ratio", "-1"], ["--min-neighbors", "-1"],
            ["--k", "0"], ["--max-points", "0"], ["--chunk-size", "0"],
            ["--out-dir", ""], ["--out-dir", "   "],
        ]
        for extra in cases:
            with self.subTest(extra=extra):
                with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as cm:
                    main(["--input", "dummy.ply"] + extra)
                self.assertEqual(cm.exception.code, 2)

    def test_cli_missing_or_bad_input_returns_2(self):
        from tools.pointcloud_filter_ab import main

        with tempfile.TemporaryDirectory() as td, redirect_stderr(io.StringIO()) as err, redirect_stdout(io.StringIO()):
            root = Path(td)
            self.assertEqual(main(["--input", str(root / "missing.ply"), "--out-dir", str(root / "o")]), 2)
            self.assertIn("输入文件不存在", err.getvalue())
            bad = root / "bad.ply"
            bad.write_text("not a ply", encoding="utf-8")
            self.assertEqual(main(["--input", str(bad), "--out-dir", str(root / "o")]), 2)
            self.assertIn("失败", err.getvalue())


if __name__ == "__main__":
    unittest.main()
