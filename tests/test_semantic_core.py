"""语义 SLAM 核心包单元测试：类型/几何/IMU 积分/语义栅格。"""
import base64
import dataclasses
import json
import math
import unittest

import numpy as np

from pc.semantic import (
    AXIS_INDEX,
    ImuYawIntegrator,
    Landmark,
    ObjectObservation,
    Pose2D,
    SemanticGrid,
    SlamConfig,
    SlamStats,
    build_semantic_grid,
    camera_rotation,
    compose_pose,
    finite_float,
    grid_dimensions,
    gyro_axis_value,
    inverse_pose,
    optical_to_base,
    predict_measurement,
    relative_pose,
    update_bias_ema,
    wrap_angle,
)


def _lm(id_, cls, x, y, status="static", obs=2):
    return Landmark(id=id_, class_name=cls, x=x, y=y, status=status, observations=obs)


class PoseAndGeometryTests(unittest.TestCase):
    def test_pose2d_frozen_rounding_and_nonfinite_sanitize(self):
        p = Pose2D(1.23456789, -2.0, math.pi)
        self.assertEqual(p.to_dict(), {"x": 1.234568, "y": -2.0, "yaw": 3.141593})
        with self.assertRaises(dataclasses.FrozenInstanceError):
            p.x = 3.0  # type: ignore[misc]
        bad = Pose2D(float("nan"), float("inf"), -float("inf"))
        self.assertEqual(bad.to_dict(), {"x": 0.0, "y": 0.0, "yaw": 0.0})
        json.dumps(p.to_dict(), allow_nan=False)

    def test_wrap_angle(self):
        self.assertAlmostEqual(wrap_angle(0.0), 0.0)
        self.assertAlmostEqual(wrap_angle(math.pi), -math.pi)
        self.assertAlmostEqual(wrap_angle(-math.pi), -math.pi)
        self.assertAlmostEqual(wrap_angle(3.0 * math.pi / 2.0), -math.pi / 2.0)
        self.assertAlmostEqual(wrap_angle(2.0 * math.pi + 0.25), 0.25)
        self.assertAlmostEqual(wrap_angle(-2.0 * math.pi - 0.25), -0.25)

    def test_compose_inverse_relative(self):
        a = Pose2D(1.0, 2.0, 0.5)
        b = Pose2D(-0.4, 0.7, -0.2)
        c = compose_pose(a, b)
        back = relative_pose(a, c)
        self.assertAlmostEqual(back.x, b.x, places=9)
        self.assertAlmostEqual(back.y, b.y, places=9)
        self.assertAlmostEqual(back.yaw, b.yaw, places=9)
        ident = compose_pose(a, inverse_pose(a))
        self.assertAlmostEqual(ident.x, 0.0, places=9)
        self.assertAlmostEqual(ident.y, 0.0, places=9)
        self.assertAlmostEqual(ident.yaw, 0.0, places=9)
        r = relative_pose(a, compose_pose(a, b))
        self.assertAlmostEqual(r.yaw, b.yaw, places=9)

    def test_camera_rotation_and_optical_to_base(self):
        np.testing.assert_allclose(camera_rotation(), np.eye(3), atol=1e-12)
        rot = camera_rotation(yaw=math.pi / 2.0)
        np.testing.assert_allclose(rot @ np.array([1.0, 0.0, 0.0]), [0.0, 1.0, 0.0], atol=1e-9)
        # 光学系 (X 右, Y 下, Z 前) -> base：默认外参下 (2.0, -0.2, -0.1)
        base = optical_to_base((0.2, 0.1, 2.0), SlamConfig())
        np.testing.assert_allclose(base, (2.0, -0.2, -0.1), atol=1e-9)
        # camera_y=0.5：base y = -x_opt + 0.5
        cfg_y = SlamConfig(camera_y=0.5)
        base_y = optical_to_base((0.2, 0.1, 2.0), cfg_y)
        np.testing.assert_allclose(base_y, (2.0, 0.3, -0.1), atol=1e-9)
        # camera_yaw=pi/2：base 前方指向光学系 -X 方向
        cfg_r = SlamConfig(camera_yaw=math.pi / 2.0)
        base_r = optical_to_base((0.2, 0.1, 2.0), cfg_r)
        np.testing.assert_allclose(base_r, (0.2, 2.0, -0.1), atol=1e-9)

    def test_predict_measurement_roundtrip(self):
        pose = Pose2D(1.0, 2.0, 0.3)
        b = (2.0, 0.5)
        c, s = math.cos(0.3), math.sin(0.3)
        lx = pose.x + c * b[0] - s * b[1]
        ly = pose.y + s * b[0] + c * b[1]
        pred = predict_measurement(pose, (lx, ly))
        self.assertAlmostEqual(pred[0], b[0], places=9)
        self.assertAlmostEqual(pred[1], b[1], places=9)

    def test_finite_float_rejects_nonfinite(self):
        self.assertEqual(finite_float(1.5, "v"), 1.5)
        with self.assertRaises(ValueError):
            finite_float("1.5", "v")
        for bad in (float("nan"), float("inf"), -float("inf")):
            with self.assertRaises(ValueError):
                finite_float(bad, "v")


class ConfigAndObservationTests(unittest.TestCase):
    def test_slam_config_defaults(self):
        cfg = SlamConfig()
        self.assertEqual(cfg.odom_xy_std, 0.01)
        self.assertEqual(cfg.odom_yaw_std, 0.005)
        self.assertEqual(cfg.odom_dist_std_rel, 0.02)
        self.assertEqual(cfg.odom_yaw_std_rel, 0.02)
        self.assertTrue(cfg.use_imu)
        self.assertEqual(cfg.imu_axis, "z")
        self.assertEqual(cfg.imu_sign, 1.0)
        self.assertEqual(cfg.imu_yaw_weight, 0.7)
        self.assertEqual(cfg.imu_yaw_std, 0.002)
        self.assertTrue(cfg.imu_bias_auto)
        self.assertEqual(cfg.imu_static_rate, 0.02)
        self.assertEqual(cfg.imu_bias_tau_s, 5.0)
        self.assertTrue(cfg.only_reliable)
        self.assertEqual(cfg.min_confidence, 0.2)
        self.assertEqual(cfg.max_range_m, 6.0)
        self.assertEqual(cfg.depth_std_m, 0.04)
        self.assertEqual(cfg.lateral_rel_std, 0.05)
        self.assertEqual(cfg.min_sigma_m, 0.02)
        self.assertTrue(cfg.class_match)
        self.assertEqual(cfg.gate_chi2, 9.21)
        self.assertEqual(cfg.max_assoc_dist_m, 0.8)
        self.assertEqual(cfg.dynamic_residual_m, 0.25)
        self.assertEqual(cfg.dynamic_confirm, 2)
        self.assertEqual(cfg.min_observations_static, 2)
        self.assertEqual(cfg.landmark_radius_m, 0.15)
        self.assertEqual(cfg.grid_resolution_m, 0.05)
        self.assertEqual(cfg.grid_size_m, 12.0)
        self.assertEqual(cfg.grid_origin_x, -6.0)
        self.assertEqual(cfg.grid_origin_y, -6.0)
        self.assertEqual(cfg.max_landmarks, 256)
        for k, v in cfg.to_dict().items():
            if isinstance(v, float):
                self.assertTrue(math.isfinite(v), k)
        json.dumps(cfg.to_dict(), allow_nan=False)

    def test_slam_config_validation(self):
        with self.assertRaises(ValueError):
            SlamConfig(imu_axis="w")
        with self.assertRaises(ValueError):
            SlamConfig(imu_sign=0.0)
        with self.assertRaises(ValueError):
            SlamConfig(grid_resolution_m=0.0)
        with self.assertRaises(ValueError):
            SlamConfig(grid_size_m=-1.0)
        with self.assertRaises(ValueError):
            SlamConfig(dynamic_confirm=0)
        with self.assertRaises(ValueError):
            SlamConfig(max_landmarks=-1)

    def test_object_observation_from_json_aliases_and_defaults(self):
        full = ObjectObservation.from_json({
            "class": "person", "center_3d": [0.2, 0.1, 2.0], "confidence": 0.9,
            "reliable": True, "depth_m": 2.0, "depth_mad_m": 0.05, "bbox": [0, 0, 10, 20],
        })
        self.assertEqual(full.class_name, "person")
        self.assertEqual(full.center_3d, (0.2, 0.1, 2.0))
        self.assertEqual(full.confidence, 0.9)
        self.assertTrue(full.reliable)
        self.assertEqual(full.depth_m, 2.0)
        self.assertEqual(full.depth_mad_m, 0.05)
        self.assertEqual(full.bbox_xyxy, (0.0, 0.0, 10.0, 20.0))
        minimal = ObjectObservation.from_json({"class_name": "chair", "center_3d": (1, 2, 3)})
        self.assertEqual(minimal.class_name, "chair")
        self.assertEqual(minimal.confidence, 0.0)
        self.assertTrue(minimal.reliable)
        self.assertEqual(minimal.depth_m, 0.0)
        self.assertIsNone(minimal.bbox_xyxy)
        alias = ObjectObservation.from_json({"class_name": "box", "center_3d": [1, 2, 3],
                                             "bbox_xyxy": [1, 2, 3, 4]})
        self.assertEqual(alias.bbox_xyxy, (1.0, 2.0, 3.0, 4.0))
        self.assertEqual(alias.to_dict()["class_name"], "box")
        for bad in ({}, {"class": " ", "center_3d": [0, 0, 1]},
                    {"class": "x", "center_3d": [0, 0]},
                    {"class": "x", "center_3d": [0, float("nan"), 1]},
                    {"class": "x", "center_3d": [0, 0, 1], "reliable": "yes"}):
            with self.assertRaises(ValueError):
                ObjectObservation.from_json(bad)

    def test_landmark_and_stats_to_dict(self):
        lm = _lm(3, "person", 1.0, -2.0)
        d = lm.to_dict()
        self.assertEqual(d["id"], 3)
        self.assertEqual(d["class"], "person")
        self.assertEqual(d["class_name"], "person")
        self.assertEqual(d["status"], "static")
        self.assertEqual(d["observations"], 2)
        self.assertEqual(d["x"], 1.0)
        stats = SlamStats(odom_updates=5, imu_samples=7, observations=9, matched=4,
                          created=2, dynamic=1, rejected=3, imu_bias_z=0.004,
                          imu_bias=(0.0, 0.0, 0.004))
        sd = stats.to_dict()
        self.assertEqual(sd["imu_bias_z"], 0.004)
        self.assertEqual(sd["imu_bias"], [0.0, 0.0, 0.004])
        json.dumps(sd, allow_nan=False)


class ImuTests(unittest.TestCase):
    def test_gyro_axis_value_and_validation(self):
        self.assertEqual(AXIS_INDEX, {"x": 0, "y": 1, "z": 2})
        self.assertEqual(gyro_axis_value((1.0, 2.0, 3.0), "z", 1.0), 3.0)
        self.assertEqual(gyro_axis_value((1.0, 2.0, 3.0), "x", 2.0), 2.0)
        self.assertEqual(gyro_axis_value((1.0, 2.0, 3.0), "y", -1.0), -2.0)
        with self.assertRaises(ValueError):
            gyro_axis_value((1.0, 2.0), "z", 1.0)
        with self.assertRaises(ValueError):
            gyro_axis_value((1.0, 2.0, float("nan")), "z", 1.0)
        with self.assertRaises(ValueError):
            gyro_axis_value((1.0, 2.0, 3.0), "w", 1.0)

    def test_update_bias_ema_only_when_static(self):
        # |rate| >= static_rate -> 不变
        self.assertEqual(update_bias_ema(0.01, 0.5, 0.1, 5.0, 0.02), 0.01)
        self.assertEqual(update_bias_ema(0.01, 0.02, 0.1, 5.0, 0.02), 0.01)
        # dt <= 0 -> 不变
        self.assertEqual(update_bias_ema(0.01, 0.001, 0.0, 5.0, 0.02), 0.01)
        # 静止：bias += (1-exp(-dt/tau))*(rate-bias)
        alpha = 1.0 - math.exp(-0.1 / 5.0)
        expect = 0.0 + alpha * (0.004 - 0.0)
        self.assertAlmostEqual(update_bias_ema(0.0, 0.004, 0.1, 5.0, 0.02), expect, places=12)
        # tau <= 0 -> 直接取 rate
        self.assertEqual(update_bias_ema(0.01, 0.004, 0.1, 0.0, 0.02), 0.004)

    def test_integrator_constant_rate_and_consume(self):
        integ = ImuYawIntegrator(axis="z", sign=1.0, bias_auto=False, bias_init=0.02)
        self.assertEqual(integ.consume_yaw(), (0.0, False, 0.0))
        info = integ.update((0.0, 0.0, 0.1), 1.0)
        self.assertIsNone(info["dt_s"])
        self.assertFalse(info["bias_updated"])
        for k in range(1, 6):
            integ.update((0.0, 0.0, 0.1), 1.0 + 0.1 * k)
        self.assertEqual(integ.sample_count, 6)
        dyaw, valid, dt = integ.consume_yaw()
        self.assertTrue(valid)
        self.assertAlmostEqual(dt, 0.5, places=9)
        self.assertAlmostEqual(dyaw, (0.1 - 0.02) * 0.5, places=9)
        self.assertEqual(integ.consume_yaw(), (0.0, False, 0.0))
        self.assertAlmostEqual(integ.bias_axis, 0.02)
        np.testing.assert_allclose(integ.bias_vector, (0.0, 0.0, 0.02))

    def test_integrator_axis_sign_bias_vector(self):
        integ = ImuYawIntegrator(axis="y", sign=-1.0, bias_auto=False, bias_init=0.01)
        integ.update((0.0, 0.3, 0.0), 0.0)
        integ.update((0.0, 0.3, 0.0), 0.2)
        dyaw, valid, dt = integ.consume_yaw()
        self.assertTrue(valid)
        self.assertAlmostEqual(dt, 0.2, places=9)
        # rate = 0.3 * -1 = -0.3；减偏置 0.01 后 * 0.2
        self.assertAlmostEqual(dyaw, (-0.3 - 0.01) * 0.2, places=9)
        np.testing.assert_allclose(integ.bias_vector, (0.0, -0.01, 0.0))

    def test_integrator_static_bias_ema_and_dynamic_no_update(self):
        integ = ImuYawIntegrator(axis="z", sign=1.0, bias_auto=True, static_rate=0.02,
                                 bias_tau_s=5.0, bias_init=0.0)
        integ.update((0.0, 0.0, 0.01), 0.0)
        for k in range(1, 150):
            info = integ.update((0.0, 0.0, 0.01), 0.1 * k)
        self.assertTrue(info["bias_updated"])
        self.assertGreater(integ.bias_axis, 0.008)
        self.assertLess(integ.bias_axis, 0.01 + 1e-12)
        bias_before = integ.bias_axis
        # 运动（|rate| >= static_rate）不再更新偏置
        for k in range(150, 160):
            info = integ.update((0.0, 0.0, 0.8), 0.1 * k)
        self.assertFalse(info["bias_updated"])
        self.assertEqual(integ.bias_axis, bias_before)

    def test_integrator_max_dt_and_nonmonotonic_stamps(self):
        integ = ImuYawIntegrator(axis="z", sign=1.0, bias_auto=False, max_dt_s=0.5)
        integ.update((0.0, 0.0, 1.0), 0.0)
        info = integ.update((0.0, 0.0, 1.0), 2.0)
        self.assertAlmostEqual(info["dt_s"], 0.5, places=9)
        # 重复/倒退时间戳不计积分
        info_dup = integ.update((0.0, 0.0, 1.0), 2.0)
        self.assertEqual(info_dup["dt_s"], 0.0)
        info_back = integ.update((0.0, 0.0, 1.0), 1.0)
        self.assertEqual(info_back["dt_s"], 0.0)
        dyaw, valid, dt = integ.consume_yaw()
        self.assertTrue(valid)
        self.assertAlmostEqual(dt, 0.5, places=9)
        self.assertAlmostEqual(dyaw, 0.5, places=9)
        # 重置清空状态
        integ.reset()
        self.assertEqual(integ.sample_count, 0)
        self.assertEqual(integ.pending_dt, 0.0)
        self.assertEqual(integ.bias_axis, 0.0)
        with self.assertRaises(ValueError):
            ImuYawIntegrator(axis="q")
        with self.assertRaises(ValueError):
            ImuYawIntegrator(sign=0.0)


class GridTests(unittest.TestCase):
    def test_grid_dimensions_and_default_shape(self):
        cfg = SlamConfig()
        self.assertEqual(grid_dimensions(cfg), (240, 240))
        grid = build_semantic_grid([], cfg)
        self.assertEqual(grid.width, 240)
        self.assertEqual(grid.height, 240)
        self.assertEqual(grid.data.shape, (240, 240))
        self.assertEqual(grid.data.dtype, np.int16)
        self.assertEqual(int(grid.data.min()), -1)
        self.assertEqual(int(grid.data.max()), -1)
        occ = grid.occupancy()
        self.assertEqual(occ.dtype, np.int8)
        self.assertEqual(occ.shape, (240, 240))
        self.assertTrue(np.all(occ == -1))
        self.assertEqual(grid.class_names, ())

    def test_grid_rasterization_disc_and_class_ids(self):
        cfg = SlamConfig(grid_resolution_m=0.1, grid_size_m=2.0,
                         grid_origin_x=-1.0, grid_origin_y=-1.0, landmark_radius_m=0.15)
        self.assertEqual(grid_dimensions(cfg), (20, 20))
        lms = [
            _lm(0, "chair", 0.05, 0.05),
            _lm(1, "person", -0.45, 0.45),
        ]
        grid = build_semantic_grid(lms, cfg)
        self.assertEqual(grid.class_names, ("chair", "person"))
        self.assertEqual(grid.class_id("chair"), 1)
        self.assertEqual(grid.class_id("person"), 2)
        self.assertEqual(grid.class_id("unknown"), -1)
        # (0.05,0.05) 位于 col=10,row=10 单元中心；半径 0.15m=1.5 cell -> 3x3 圆盘
        self.assertTrue(np.all(grid.data[9:12, 9:12] == 1))
        self.assertEqual(int(grid.data[8, 10]), -1)
        self.assertEqual(int(grid.data[10, 8]), -1)
        # (-0.45, 0.45): col=5, row=14 -> 3x3 圆盘 rows 13..15, cols 4..6
        self.assertTrue(np.all(grid.data[13:16, 4:7] == 2))
        self.assertEqual(int(np.count_nonzero(grid.data == 1)), 9)
        self.assertEqual(int(np.count_nonzero(grid.data == 2)), 9)
        occ = grid.occupancy()
        self.assertEqual(int(occ[10, 10]), 100)
        self.assertEqual(int(occ[9, 9]), 100)
        # 语义栅格背景为未知 -1；occupancy 映射为 -1/0/100
        self.assertEqual(int(occ[0, 0]), -1)
        self.assertEqual(int(occ[18, 18]), -1)
        self.assertEqual(int(np.count_nonzero(occ == 100)), 18)
        self.assertEqual(int(np.count_nonzero(occ == 0)), 0)
        self.assertEqual(int(np.count_nonzero(occ == -1)), 400 - 18)

    def test_grid_class_order_stability_and_dynamic_exclusion(self):
        cfg = SlamConfig(grid_resolution_m=0.1, grid_size_m=2.0,
                         grid_origin_x=-1.0, grid_origin_y=-1.0, landmark_radius_m=0.15)
        lms = [
            _lm(0, "person", 0.05, 0.05, status="dynamic"),
            _lm(1, "bottle", -0.45, -0.45, status="tentative"),
            _lm(2, "chair", 0.45, -0.45),
        ]
        grid = build_semantic_grid(lms, cfg, class_order=["person", "chair"])
        # person 被排除但仍在 class_order 中占位；bottle 追加末尾
        self.assertEqual(grid.class_names, ("person", "chair", "bottle"))
        self.assertEqual(grid.class_id("person"), 1)
        self.assertEqual(grid.class_id("chair"), 2)
        self.assertEqual(grid.class_id("bottle"), 3)
        # dynamic 路标不写入栅格：person 位置周围仍为背景
        self.assertTrue(np.all(grid.data[9:12, 9:12] == -1))
        # tentative 路标仍计入栅格：(-0.45,-0.45) -> col=5,row=5； (0.45,-0.45) -> col=14,row=5
        self.assertTrue(np.all(grid.data[4:7, 4:7] == 3))
        self.assertTrue(np.all(grid.data[4:7, 13:16] == 2))
        self.assertEqual(int(np.count_nonzero(grid.occupancy() == 100)), 18)

    def test_grid_radius_smaller_than_cell_marks_nearest_cell(self):
        cfg = SlamConfig(grid_resolution_m=0.1, grid_size_m=2.0,
                         grid_origin_x=-1.0, grid_origin_y=-1.0, landmark_radius_m=0.01)
        grid = build_semantic_grid([_lm(0, "box", 0.12, -0.38)], cfg)
        # 无单元中心落在 0.01m 圆盘内 -> 至少标记最近单元 (col=11, row=6)
        self.assertEqual(int(grid.data[6, 11]), 1)
        self.assertEqual(int(np.count_nonzero(grid.data == 1)), 1)

    def test_grid_out_of_bounds_and_to_dict(self):
        cfg = SlamConfig(grid_resolution_m=0.1, grid_size_m=2.0,
                         grid_origin_x=-1.0, grid_origin_y=-1.0, landmark_radius_m=0.15)
        grid = build_semantic_grid([_lm(0, "chair", 0.05, 0.05),
                                    _lm(1, "box", 50.0, 50.0)], cfg)
        d0 = grid.to_dict(include_data=False)
        self.assertEqual(d0["resolution"], 0.1)
        self.assertEqual(d0["width"], 20)
        self.assertEqual(d0["height"], 20)
        self.assertEqual(d0["origin_x"], -1.0)
        self.assertEqual(d0["origin_y"], -1.0)
        self.assertEqual(d0["class_names"], ["chair", "box"])
        self.assertEqual(d0["data_shape"], [20, 20])
        self.assertEqual(d0["data_dtype"], "int16")
        self.assertEqual(d0["data_encoding"], "base64-int16-le")
        self.assertNotIn("data_b64", d0)
        d1 = grid.to_dict(include_data=True)
        raw = base64.b64decode(d1["data_b64"])
        arr = np.frombuffer(raw, dtype="<i2").reshape(20, 20)
        np.testing.assert_array_equal(arr, grid.data)
        json.dumps(d1, allow_nan=False)
        self.assertIsInstance(grid, SemanticGrid)

    def test_build_grid_empty_and_custom_origin(self):
        cfg = SlamConfig(grid_resolution_m=0.2, grid_size_m=2.0, grid_origin_x=-1.0,
                         grid_origin_y=-1.0, landmark_radius_m=0.25)
        grid = build_semantic_grid([_lm(0, "person", -0.9, -0.9)], cfg)
        # 圆心 (-0.9,-0.9) 在 col=0.5,row=0.5 -> 到 (0,0) 单元中心距离 0.1*sqrt2=0.141<0.25
        self.assertEqual(int(grid.data[0, 0]), 1)
        self.assertEqual(grid.class_names, ("person",))


if __name__ == "__main__":
    unittest.main()
