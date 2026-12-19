import unittest

import cv2
import numpy as np

from pc.calib.calibrate import detect_corners
from shared.synthetic import (
    board_geometry_m,
    default_scene,
    distort_points,
    generate_calibration_views,
    render_checkerboard,
)


class TestScene(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scene = default_scene()
        cls.render = cls.scene.render(seed=2)

    def test_shapes_and_dtypes(self):
        r = self.render
        self.assertEqual(r.left.shape, (480, 640, 3))
        self.assertEqual(r.right.shape, (480, 640, 3))
        self.assertEqual(r.left.dtype, np.uint8)
        self.assertEqual(r.depth.shape, (480, 640))
        self.assertTrue(np.isfinite(r.depth[r.valid]).all())

    def test_disparity_matches_geometry(self):
        r = self.render
        expected = 530.0 * 0.083 / r.depth
        diff = np.abs(r.disp - expected)[r.valid]
        self.assertLess(float(np.median(diff)), 1e-3)

    def test_depth_to_disparity_sign(self):
        r = self.render
        # 近处视差必须大于远处（正视差约定）
        near = r.disp[r.instances == 0]
        far = r.disp[r.instances == 2]
        self.assertGreater(float(np.median(near)), float(np.median(far)))

    def test_occlusion_marked_invalid(self):
        r = self.render
        # 物体边界左侧（被前景遮挡）应存在无效像素
        self.assertGreater(int((~r.valid).sum()), 0)
        self.assertLess(float(r.valid.mean()), 0.9)

    def test_object_ground_truth(self):
        r = self.render
        self.assertEqual(len(r.objects), 3)
        for obj in r.objects:
            center = obj["gt_surface_center_m"]
            self.assertAlmostEqual(center[2], obj["gt_front_depth_m"], places=5)
            x1, y1, x2, y2 = obj["bbox_xyxy"]
            self.assertGreater(x2, x1)
            self.assertGreater(y2, y1)

    def test_camera_height_ground_plane(self):
        r = self.render
        # 地面像素反投影后 Y 应≈相机高度（真值自洽性）
        ys, xs = np.mgrid[0:480, 0:640]
        Z = r.depth
        Y = (ys - 239.5) * Z / 530.0
        sel = (r.instances == -1) & r.valid
        self.assertLess(float(np.median(np.abs(Y[sel] - 0.25))), 1e-3)


class TestCheckerboard(unittest.TestCase):
    def test_rendered_board_detectable_and_corners_align(self):
        v = generate_calibration_views(2, seed=21, D_left=np.zeros(5), D_right=np.zeros(5))
        img = v["left"][0]
        corners = detect_corners(img, (9, 6))
        self.assertIsNotNone(corners)
        self.assertEqual(corners.shape, (54, 1, 2))
        gt = v["gt_left_corners"][0].reshape(-1, 2)
        got = corners.reshape(-1, 2)
        # SB 的角点顺序可能与经典行优先相差 180° 旋转（等价于棋盘转 180°）
        err_fwd = np.median(np.linalg.norm(got - gt, axis=1))
        err_rev = np.median(np.linalg.norm(got - gt[::-1], axis=1))
        self.assertLess(float(min(err_fwd, err_rev)), 0.6)

    def test_distortion_changes_pixels(self):
        from shared.synthetic import distort_image

        v = generate_calibration_views(1, seed=7, D_left=np.zeros(5), D_right=np.zeros(5))
        img = v["left"][0]
        K = v["K_left"]
        D = np.array([-0.12, 0.02, 0.0, 0.0, 0.0])
        out = distort_image(img, K, D)
        self.assertEqual(out.shape, img.shape)
        self.assertGreater(float(np.mean(np.abs(out.astype(float) - img.astype(float)))), 0.5)

    def test_distort_points_zero_distortion_is_identity(self):
        K = np.array([[530.0, 0, 319.5], [0, 530.0, 239.5], [0, 0, 1.0]])
        pts = np.array([[100.0, 120.0], [320.0, 240.0], [600.0, 400.0]])
        out = distort_points(pts, K, np.zeros(5))
        self.assertEqual(out.dtype, np.float32)
        np.testing.assert_allclose(out, pts.astype(np.float32), atol=1e-6)
        np.testing.assert_allclose(distort_points(pts.reshape(-1, 1, 2), K, np.zeros(5)), out, atol=1e-6)

    def test_distort_points_matches_opencv_projection(self):
        K = np.array([[530.0, 0, 319.5], [0, 530.0, 239.5], [0, 0, 1.0]])
        D = np.array([-0.12, 0.02, 0.001, -0.002, 0.0])
        pts = np.array([[100.0, 120.0], [320.0, 240.0], [600.0, 400.0], [50.0, 430.0]])
        got = distort_points(pts, K, D)
        hom = np.column_stack([pts, np.ones(len(pts))]) @ np.linalg.inv(K).T
        obj = np.column_stack([hom[:, :2] / hom[:, 2:3], np.ones(len(pts))])
        want, _ = cv2.projectPoints(obj, np.zeros(3), np.zeros(3), K, D)
        np.testing.assert_allclose(got, want.reshape(-1, 2), atol=1e-3)
        self.assertGreater(float(np.max(np.linalg.norm(got - pts, axis=1))), 1.0)

    def test_render_checkerboard_distorted_gt_matches_projection(self):
        K = np.array([[530.0, 0, 319.5], [0, 530.0, 239.5], [0, 0, 1.0]])
        D = np.array([-0.12, 0.02, 0.0, 0.0, 0.0])
        R = np.eye(3)
        t = np.array([0.0, 0.0, 0.60])
        img, info = render_checkerboard(K, D, R, t, 9, 6, 0.03, (640, 480))
        self.assertEqual(img.shape, (480, 640, 3))
        corners_3d = info["corners_3d"].astype(np.float64)
        self.assertEqual(corners_3d.shape, (54, 3))
        _, _, center = board_geometry_m(9, 6, 0.03, 0.5)
        rvec, _ = cv2.Rodrigues(R)
        tvec = t - R @ center
        want, _ = cv2.projectPoints(corners_3d, rvec, tvec, K, D)
        want = want.reshape(-1, 2)
        np.testing.assert_allclose(info["corners_2d"], want, atol=1e-3)
        delta = np.linalg.norm(info["corners_2d"] - info["corners_2d_undistorted"], axis=1)
        self.assertGreater(float(delta.max()), 0.5)
        # D=0 时两套角点必须完全一致，且等于无畸变投影
        _, info0 = render_checkerboard(K, np.zeros(5), R, t, 9, 6, 0.03, (640, 480))
        np.testing.assert_allclose(info0["corners_2d"], info0["corners_2d_undistorted"], atol=1e-5)
        np.testing.assert_allclose(info0["corners_2d"], want, atol=1.0)

    def test_generate_calibration_views_with_distortion_aligns_gt(self):
        D_left = np.array([-0.12, 0.02, 0.0, 0.0, 0.0])
        D_right = np.array([-0.10, 0.015, 0.0, 0.0, 0.0])
        v = generate_calibration_views(3, seed=7, D_left=D_left, D_right=D_right)
        np.testing.assert_allclose(v["D_left"], D_left)
        np.testing.assert_allclose(v["D_right"], D_right)
        self.assertEqual(len(v["left"]), 3)
        self.assertEqual(len(v["gt_left_corners"]), 3)
        self.assertEqual(v["gt_left_corners"][0].shape, (54, 2))
        for i in range(3):
            for side, key, D in (("left", "gt_left_corners", D_left), ("right", "gt_right_corners", D_right)):
                corners = detect_corners(v[side][i], (9, 6))
                self.assertIsNotNone(corners, f"view {i} {side} not detectable")
                gt = v[key][i].reshape(-1, 2)
                got = corners.reshape(-1, 2)
                err_fwd = float(np.median(np.linalg.norm(got - gt, axis=1)))
                err_rev = float(np.median(np.linalg.norm(got - gt[::-1], axis=1)))
                self.assertLess(min(err_fwd, err_rev), 1.0, f"view {i} {side}")
        # 畸变后的 GT 必须与无畸变投影不同，避免把 D=0 的真值误当 D≠0 真值
        plain = generate_calibration_views(1, seed=7, D_left=np.zeros(5), D_right=np.zeros(5))
        self.assertGreater(
            float(np.max(np.linalg.norm(v["gt_left_corners"][0] - plain["gt_left_corners"][0], axis=1))),
            0.5,
        )


if __name__ == "__main__":
    unittest.main()
