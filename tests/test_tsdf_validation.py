"""Focus tests for offline TSDF input validation."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from pc.tsdf.fuse_offline import TSDFUnavailable, fuse_sequence, load_poses


def calib():
    return SimpleNamespace(
        image_size=(640, 480),
        P1=np.array([[500.0, 0.0, 320.0, 0.0], [0.0, 500.0, 240.0, 0.0], [0.0, 0.0, 1.0, 0.0]]),
    )


def eye(n=1):
    return np.repeat(np.eye(4, dtype=float)[None], n, axis=0)


class TestFuseOfflineValidation(unittest.TestCase):
    def test_bad_counts_and_empty(self):
        with self.assertRaises(ValueError):
            fuse_sequence(["c"], [], eye(1), calib(), "out.ply")
        with self.assertRaises(ValueError):
            fuse_sequence([], [], eye(0), calib(), "out.ply")

    def test_bad_parameters(self):
        for kw in ({"voxel_m": 0.0}, {"voxel_m": -1.0}, {"voxel_m": float("nan")},
                   {"sdf_trunc_m": 0.0}, {"depth_scale": 0.0}, {"depth_trunc_m": -1.0}):
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                fuse_sequence(["c"], ["d"], eye(1), calib(), "out.ply", **kw)

    def test_bad_poses(self):
        with self.assertRaises(ValueError):
            fuse_sequence(["c"], ["d"], np.zeros((2, 4, 4)), calib(), "out.ply")
        bad = eye(1); bad[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            fuse_sequence(["c"], ["d"], bad, calib(), "out.ply")
        singular = np.zeros((1, 4, 4)); singular[0, 3, 3] = 1.0
        with self.assertRaises(ValueError):
            fuse_sequence(["c"], ["d"], singular, calib(), "out.ply")

    def test_bad_calib(self):
        with self.assertRaises(ValueError):
            fuse_sequence(["c"], ["d"], eye(1), SimpleNamespace(image_size=(0, 480), P1=np.eye(3, 4)), "out.ply")
        with self.assertRaises(ValueError):
            fuse_sequence(["c"], ["d"], eye(1), SimpleNamespace(image_size=(640, 480)), "out.ply")

    def test_validation_happens_before_open3d(self):
        with mock.patch("pc.tsdf.fuse_offline._require_open3d", side_effect=TSDFUnavailable("no")):
            with self.assertRaises(ValueError):
                fuse_sequence(["c"], ["d"], eye(1), calib(), "out.ply", voxel_m=0.0)
            with self.assertRaises(TSDFUnavailable):
                fuse_sequence(["c"], ["d"], eye(1), calib(), "out.ply")

    def test_frame_shape_mismatch_rejected_with_fake_o3d(self):
        class Img:
            def __init__(self, w, h): self.width, self.height = w, h
        class Mesh:
            vertices = []
            triangles = []
            def compute_vertex_normals(self): pass
        class Vol:
            def __init__(self, **kw): pass
            def integrate(self, *a): pass
            def extract_triangle_mesh(self): return Mesh()
        fake = SimpleNamespace(
            camera=SimpleNamespace(PinholeCameraIntrinsic=lambda *a, **k: object()),
            pipelines=SimpleNamespace(integration=SimpleNamespace(
                ScalableTSDFVolume=Vol, TSDFVolumeColorType=SimpleNamespace(RGB8=0))),
            geometry=SimpleNamespace(RGBDImage=SimpleNamespace(create_from_color_and_depth=lambda *a, **k: object())),
            io=SimpleNamespace(read_image=lambda p: Img(640, 480) if "c" in p else Img(320, 240), write_triangle_mesh=lambda *a: None),
        )
        with mock.patch("pc.tsdf.fuse_offline._require_open3d", return_value=fake):
            with self.assertRaises(ValueError):
                fuse_sequence(["c.png"], ["d.png"], eye(1), calib(), "out.ply")

    def test_load_poses_validation(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d, "poses.npy")
            np.save(p, eye(2))
            self.assertEqual(load_poses(str(p)).shape, (2, 4, 4))
            np.save(p, np.full((1, 4, 4), np.nan))
            with self.assertRaises(ValueError):
                load_poses(str(p))
            np.save(p, np.zeros((2, 3, 4)))
            with self.assertRaises(ValueError):
                load_poses(str(p))
            q = Path(d, "poses.json")
            q.write_text(json.dumps(eye(1).tolist()), encoding="utf-8")
            self.assertEqual(load_poses(str(q)).shape, (1, 4, 4))
            with self.assertRaises(ValueError):
                load_poses(str(Path(d, "poses.txt")))


if __name__ == "__main__":
    unittest.main()
