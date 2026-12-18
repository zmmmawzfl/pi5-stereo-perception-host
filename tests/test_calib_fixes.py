"""Focus tests for calibration fixes: SB-only detection, per_view persistence, CLI validation."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

from pc.calib import cli
from pc.calib.calibrate import CalibrationError, calibrate_stereo, detect_corners
from shared.synthetic import generate_calibration_views


class TestDetectCornersNoMixedFallback(unittest.TestCase):
    def test_sb_failure_does_not_fall_back_to_classic(self):
        gray = np.zeros((120, 160), np.uint8)
        fake = np.zeros((54, 1, 2), np.float32)
        with mock.patch("pc.calib.calibrate.cv2.findChessboardCornersSB", return_value=(False, None)) as sb, \
             mock.patch("pc.calib.calibrate.cv2.findChessboardCorners", return_value=(True, fake)) as classic:
            self.assertIsNone(detect_corners(gray, (9, 6), use_sb=True))
            sb.assert_called_once()
            classic.assert_not_called()

    def test_sb_wrong_count_is_rejected(self):
        gray = np.zeros((120, 160), np.uint8)
        fake = np.zeros((10, 1, 2), np.float32)
        with mock.patch("pc.calib.calibrate.cv2.findChessboardCornersSB", return_value=(True, fake)):
            self.assertIsNone(detect_corners(gray, (9, 6), use_sb=True))

    def test_classic_path_still_used_when_requested(self):
        gray = np.zeros((120, 160), np.uint8)
        fake = np.zeros((54, 1, 2), np.float32)
        with mock.patch("pc.calib.calibrate.cv2.findChessboardCornersSB") as sb, \
             mock.patch("pc.calib.calibrate.cv2.findChessboardCorners", return_value=(True, fake)) as classic:
            out = detect_corners(gray, (9, 6), use_sb=False, subpix=False)
            self.assertEqual(out.shape, (54, 1, 2))
            classic.assert_called_once()
            sb.assert_not_called()


class TestCalibrateFixes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.views = generate_calibration_views(n_views=10, seed=3, image_size=(640, 480))
        cls.calib = calibrate_stereo(
            cls.views["left"], cls.views["right"], pattern=(9, 6), square_m=0.03,
            min_views=8, use_sb=False,
        )

    def test_per_view_saved_and_loaded(self):
        self.assertTrue(self.calib.per_view)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "calib.npz"
            self.calib.save(path)
            loaded = type(self.calib).load(path)
        self.assertEqual(loaded.per_view, self.calib.per_view)
        self.assertEqual(loaded.meta.get("per_view"), self.calib.per_view)
        self.assertEqual(loaded.meta.get("corner_detector"), "classic")
        self.assertTrue(all(v["detector"] == "classic" for v in loaded.per_view))

    def test_partial_detection_skips_and_records(self):
        right = [im.copy() for im in self.views["right"]]
        right[2] = np.zeros_like(right[2])
        c = calibrate_stereo(
            self.views["left"], right, pattern=(9, 6), square_m=0.03,
            min_views=8, use_sb=False,
        )
        self.assertIn(2, c.meta["skipped"])
        self.assertNotIn(2, [v["view"] for v in c.per_view])
        self.assertGreaterEqual(c.meta["views_used"], 8)
        self.assertTrue(all(v["detector"] == "classic" for v in c.per_view))
        self.assertEqual(c.meta["corner_detector"], "classic")

    def test_input_validation(self):
        empty = []
        with self.assertRaises(CalibrationError):
            calibrate_stereo(empty, empty, min_views=0)
        with self.assertRaises(CalibrationError):
            calibrate_stereo(empty, empty, min_views=8)
        with self.assertRaises(CalibrationError):
            calibrate_stereo([], [], pattern=(1, 6), min_views=1)
        with self.assertRaises(CalibrationError):
            calibrate_stereo([], [], square_m=0.0, min_views=1)
        img = np.zeros((40, 60, 3), np.uint8)
        with self.assertRaises(CalibrationError):
            calibrate_stereo([img], [img], rotate_deg=45, min_views=1)
        with self.assertRaises(CalibrationError):
            calibrate_stereo([img], [np.zeros((40, 61, 3), np.uint8)], min_views=1)


class TestCalibCli(unittest.TestCase):
    def _make_pair(self, d: Path, left_name="a.png", right_name="a.png"):
        ldir, rdir = d / "left", d / "right"
        ldir.mkdir(); rdir.mkdir()
        img = np.full((40, 60, 3), 127, np.uint8)
        cv2.imwrite(str(ldir / left_name), img)
        cv2.imwrite(str(rdir / right_name), img)
        return ldir, rdir

    def test_pattern_parse(self):
        self.assertEqual(cli._parse_pattern("9x6"), (9, 6))
        for bad in ("bad", "1x6", "9x6x1", "9x"):
            with self.assertRaises(ValueError):
                cli._parse_pattern(bad)

    def test_rotation_from_non_dict_json_is_safe(self):
        with tempfile.TemporaryDirectory() as d:
            Path(d, "capture.json").write_text("[1, 2]", encoding="utf-8")
            self.assertEqual(cli._rotation_from_root(d), 0)

    def test_bad_pattern_returns_2(self):
        with tempfile.TemporaryDirectory() as d:
            ldir, rdir = self._make_pair(Path(d))
            out = Path(d) / "calib.npz"
            rc = cli.main(["calibrate", "--left", str(ldir), "--right", str(rdir),
                           "--pattern", "bad", "--out", str(out)])
            self.assertEqual(rc, 2)
            self.assertFalse(out.exists())

    def test_mismatched_names_returns_2(self):
        with tempfile.TemporaryDirectory() as d:
            ldir, rdir = self._make_pair(Path(d), left_name="a.png", right_name="b.png")
            out = Path(d) / "calib.npz"
            rc = cli.main(["calibrate", "--left", str(ldir), "--right", str(rdir),
                           "--out", str(out)])
            self.assertEqual(rc, 2)
            self.assertFalse(out.exists())

    def test_missing_dir_returns_2(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "calib.npz"
            rc = cli.main(["calibrate", "--left", str(Path(d) / "nope"),
                           "--right", str(Path(d) / "nope2"), "--out", str(out)])
            self.assertEqual(rc, 2)

    def test_classic_flag_accepted_and_bad_square_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            ldir, rdir = self._make_pair(Path(d))
            out = Path(d) / "calib.npz"
            rc = cli.main(["calibrate", "--left", str(ldir), "--right", str(rdir),
                           "--classic", "--square-mm", "-1", "--out", str(out)])
            self.assertEqual(rc, 2)


if __name__ == "__main__":
    unittest.main()