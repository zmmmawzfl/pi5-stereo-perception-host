"""语义 SLAM 评估工具测试：合成场景、ATE/航向指标、路标 RMSE、evaluate/summarize。"""
import json
import math
import unittest
from dataclasses import replace

from pc.semantic import (
    EvalResult,
    Landmark,
    Pose2D,
    SlamConfig,
    build_scene,
    compose_pose,
    compute_ate,
    compute_heading_rmse,
    compute_trajectory_metrics,
    evaluate_scene,
    landmark_rmse,
    run_scene,
    summarize_result,
)


class SceneTests(unittest.TestCase):
    def test_build_scene_structure_and_determinism(self):
        scene = build_scene(seed=7)
        self.assertEqual(len(scene.timestamps_s), 315)
        self.assertEqual(len(scene.true_poses), 315)
        self.assertEqual(len(scene.odom_poses), 315)
        self.assertEqual(len(scene.observations), 315)
        self.assertEqual(len(scene.landmarks), 12)
        self.assertEqual(len(scene.imu), 315)
        self.assertEqual(scene.metadata["seed"], 7)
        self.assertEqual(scene.metadata["n_steps"], 314)
        self.assertEqual(scene.metadata["n_landmarks"], 12)
        for pose in scene.true_poses + scene.odom_poses:
            self.assertTrue(all(math.isfinite(v) for v in (pose.x, pose.y, pose.yaw)))
        # 起点位于 (1.5, 0, pi/2)（半径 1.5 的圆逆时针巡游）
        first = scene.true_poses[0]
        self.assertAlmostEqual(first.x, 1.5, places=9)
        self.assertAlmostEqual(first.y, 0.0, places=9)
        self.assertAlmostEqual(first.yaw, math.pi / 2.0, places=9)
        self.assertEqual(scene.odom_poses[0].to_dict(), first.to_dict())
        # 真值路标位于半径 3.0 的圆环上，类别按 classes 循环
        classes = ("person", "chair", "bottle", "box")
        for i, lm in enumerate(scene.landmarks):
            r = math.hypot(lm["x"], lm["y"])
            self.assertAlmostEqual(r, 3.0, places=9)
            self.assertEqual(lm["class_name"], classes[i % len(classes)])
            self.assertEqual(lm["id"], i + 1)
        # 观测：总计 1260 条，全部为可靠、合范围、位于前方的光学系观测
        total = sum(len(f) for f in scene.observations)
        self.assertEqual(total, 1260)
        for frame in scene.observations:
            for o in frame:
                self.assertIn(o.class_name, classes)
                self.assertTrue(o.reliable)
                self.assertAlmostEqual(o.confidence, 0.9)
                x_o, y_o, z_o = o.center_3d
                self.assertGreater(z_o, 0.1)
                self.assertTrue(all(math.isfinite(v) for v in (x_o, y_o, z_o)))
                self.assertLessEqual(math.sqrt(x_o * x_o + y_o * y_o + z_o * z_o), 6.0)
        for s in scene.imu:
            self.assertEqual(len(s.gyro), 3)
            self.assertAlmostEqual(s.gyro[0], 0.0)
            self.assertAlmostEqual(s.gyro[1], 0.0)
            self.assertGreater(s.gyro[2], 0.0)
        # 确定性：同 seed 完全一致；不同 seed 的 odom 不同
        scene2 = build_scene(seed=7)
        self.assertEqual(scene.timestamps_s, scene2.timestamps_s)
        self.assertEqual([p.to_dict() for p in scene.true_poses],
                         [p.to_dict() for p in scene2.true_poses])
        self.assertEqual([p.to_dict() for p in scene.odom_poses],
                         [p.to_dict() for p in scene2.odom_poses])
        self.assertEqual(scene.landmarks, scene2.landmarks)
        scene3 = build_scene(seed=8)
        self.assertNotEqual([p.to_dict() for p in scene.odom_poses],
                            [p.to_dict() for p in scene3.odom_poses])
        self.assertNotEqual(scene.observations, scene3.observations)

    def test_build_scene_validation_and_custom_kwargs(self):
        with self.assertRaises(ValueError):
            build_scene(dt=0.0)
        with self.assertRaises(ValueError):
            build_scene(radius=-1.0)
        with self.assertRaises(ValueError):
            build_scene(speed=0.0)
        with self.assertRaises(ValueError):
            build_scene(n_landmarks=0)
        with self.assertRaises(ValueError):
            build_scene(classes=())
        small = build_scene(seed=1, n_landmarks=4, laps=1.0, max_range_m=4.0)
        self.assertEqual(len(small.landmarks), 4)
        self.assertLess(len(small.timestamps_s), 200)
        # max_range_m 生效：所有观测距离 <= 4.0
        for frame in small.observations:
            for o in frame:
                x_o, y_o, z_o = o.center_3d
                self.assertLessEqual(math.sqrt(x_o * x_o + y_o * y_o + z_o * z_o), 4.0)
        # initial_pose 生效
        custom = build_scene(seed=1, n_landmarks=3, laps=0.5,
                             initial_pose=Pose2D(2.0, 1.0, 0.0))
        self.assertAlmostEqual(custom.true_poses[0].x, 2.0, places=9)
        self.assertAlmostEqual(custom.true_poses[0].y, 1.0, places=9)
        self.assertAlmostEqual(custom.odom_poses[0].x, 2.0, places=9)


class MetricTests(unittest.TestCase):
    def test_trajectory_metrics_and_ate(self):
        gt = [Pose2D(0.1 * k, 0.0, 0.01 * k) for k in range(11)]
        est = [Pose2D(0.1 * k + 0.03, 0.04, 0.01 * k + 0.01) for k in range(11)]
        m = compute_trajectory_metrics(est, gt)
        self.assertEqual(set(m.keys()),
                         {"ate_rmse_m", "ate_mean_m", "ate_max_m", "final_position_error_m",
                          "final_heading_error_rad", "heading_rmse_rad"})
        self.assertAlmostEqual(m["ate_rmse_m"], 0.05, places=9)
        self.assertAlmostEqual(m["ate_mean_m"], 0.05, places=9)
        self.assertAlmostEqual(m["ate_max_m"], 0.05, places=9)
        self.assertAlmostEqual(m["final_position_error_m"], 0.05, places=9)
        self.assertAlmostEqual(m["final_heading_error_rad"], 0.01, places=9)
        self.assertAlmostEqual(m["heading_rmse_rad"], 0.01, places=9)
        self.assertAlmostEqual(compute_ate(est, gt), 0.05, places=9)
        self.assertAlmostEqual(compute_heading_rmse(est, gt), 0.01, places=9)
        # wrap：est yaw 与 gt 相差 2*pi 视为零误差；pi 与 -pi 等价
        est_wrap = [Pose2D(g.x, g.y, g.yaw + 2.0 * math.pi) for g in gt]
        self.assertAlmostEqual(compute_heading_rmse(est_wrap, gt), 0.0, places=9)
        gt_pi = [Pose2D(0.0, 0.0, -math.pi)]
        est_pi = [Pose2D(0.0, 0.0, math.pi)]
        self.assertAlmostEqual(compute_heading_rmse(est_pi, gt_pi), 0.0, places=9)
        # 校验
        with self.assertRaises(ValueError):
            compute_trajectory_metrics(est[:3], gt)
        with self.assertRaises(ValueError):
            compute_trajectory_metrics([], [])

    def test_align_se2_removes_rigid_offset(self):
        gt = [Pose2D(0.2 * k, 0.05 * k * k, 0.05 * k) for k in range(12)]
        offset = Pose2D(-1.0, 2.0, 0.3)
        est = [compose_pose(offset, g) for g in gt]
        raw = compute_ate(est, gt)
        self.assertGreater(raw, 1.0)
        aligned = compute_ate(est, gt, align=True)
        self.assertLess(aligned, 1e-9)
        metrics = compute_trajectory_metrics(est, gt, align=True)
        self.assertLess(metrics["ate_rmse_m"], 1e-9)
        self.assertLess(metrics["ate_max_m"], 1e-9)
        # 对齐模式不改变航向指标（仅位置 SE(2) 对齐；航向偏差 0.3 rad 保留）
        self.assertAlmostEqual(compute_heading_rmse(est, gt), 0.3, places=9)

    def test_landmark_rmse_matching_and_counts(self):
        truth = [
            {"id": 1, "class_name": "person", "x": 1.0, "y": 0.0},
            {"id": 2, "class_name": "chair", "x": 2.0, "y": 0.0},
            {"id": 3, "class_name": "box", "x": 3.0, "y": 0.0},
        ]
        est = [
            Landmark(id=10, class_name="person", x=1.01, y=0.0, status="static"),
            Landmark(id=11, class_name="chair", x=1.99, y=0.01, status="static"),
            Landmark(id=12, class_name="box", x=3.5, y=0.0, status="tentative"),
        ]
        out = landmark_rmse(est, truth, max_dist_m=1.0)
        self.assertEqual(out["matched"], 3)
        self.assertEqual(out["estimated"], 3)
        self.assertEqual(out["truth"], 3)
        self.assertEqual(out["false_positives"], 0)
        self.assertEqual(out["missed"], 0)
        dists = [0.01, math.hypot(0.01, 0.01), 0.5]
        rmse = math.sqrt(sum(d * d for d in dists) / 3.0)
        self.assertAlmostEqual(out["rmse_m"], rmse, places=9)
        self.assertAlmostEqual(out["mean_m"], sum(dists) / 3.0, places=9)
        self.assertAlmostEqual(out["max_m"], 0.5, places=9)
        self.assertEqual(len(out["pairs"]), 3)
        self.assertEqual(out["pairs"][0]["landmark_id"], 10)
        self.assertEqual(out["pairs"][0]["truth_id"], 1)
        self.assertEqual(out["pairs"][0]["class_name"], "person")
        self.assertAlmostEqual(out["pairs"][0]["dist_m"], 0.01, places=6)
        self.assertEqual({p["truth_id"] for p in out["pairs"]}, {1, 2, 3})
        # 动态路标不参与匹配与 estimated 计数
        est_dyn = est + [Landmark(id=13, class_name="person", x=1.0, y=0.0,)
                         ]
        est_dyn[-1].status = "dynamic"
        out_dyn = landmark_rmse(est_dyn, truth, max_dist_m=1.0)
        self.assertEqual(out_dyn["matched"], 3)
        self.assertEqual(out_dyn["estimated"], 3)
        self.assertEqual(out_dyn["false_positives"], 0)
        # 多出的静态路标 -> false_positives；缺失真值 -> missed
        est_fp = est + [Landmark(id=14, class_name="bottle", x=2.0, y=2.0, status="static")]
        truth_more = truth + [{"id": 4, "class_name": "box", "x": 5.0, "y": 5.0}]
        out2 = landmark_rmse(est_fp, truth_more, max_dist_m=1.0)
        self.assertEqual(out2["matched"], 3)
        self.assertEqual(out2["estimated"], 4)
        self.assertEqual(out2["truth"], 4)
        self.assertEqual(out2["false_positives"], 1)
        self.assertEqual(out2["missed"], 1)
        # snapshot 字典输入与 Landmark 输入结果一致
        out_snap = landmark_rmse([lm.to_dict() for lm in est], truth, max_dist_m=1.0)
        self.assertAlmostEqual(out_snap["rmse_m"], out["rmse_m"], places=12)
        self.assertEqual(out_snap["matched"], 3)

    def test_landmark_rmse_class_match_distance_and_empty(self):
        truth = [{"id": 1, "class_name": "chair", "x": 2.0, "y": 0.0}]
        est = [Landmark(id=1, class_name="person", x=2.0, y=0.0, status="static")]
        same = landmark_rmse(est, truth, class_match=True)
        self.assertEqual((same["matched"], same["false_positives"], same["missed"]), (0, 1, 1))
        self.assertEqual(same["rmse_m"], 0.0)
        any_cls = landmark_rmse(est, truth, class_match=False)
        self.assertEqual((any_cls["matched"], any_cls["false_positives"], any_cls["missed"]),
                         (1, 0, 0))
        self.assertAlmostEqual(any_cls["rmse_m"], 0.0, places=9)
        # 距离阈值：1.0m 默认 <= 1.0 可匹配，0.5m 不可
        far = [{"id": 1, "class_name": "chair", "x": 1.0, "y": 0.0}]
        est_far = [Landmark(id=1, class_name="chair", x=2.0, y=0.0, status="static")]
        self.assertEqual(landmark_rmse(est_far, far, max_dist_m=1.0)["matched"], 1)
        self.assertEqual(landmark_rmse(est_far, far, max_dist_m=0.5)["matched"], 0)
        # 一对一贪心：两个估计争一个真值，只能匹配一个
        truth1 = [{"id": 1, "class_name": "box", "x": 0.0, "y": 0.0}]
        est2 = [Landmark(id=1, class_name="box", x=0.1, y=0.0, status="static"),
                Landmark(id=2, class_name="box", x=0.2, y=0.0, status="static")]
        o = landmark_rmse(est2, truth1)
        self.assertEqual(o["matched"], 1)
        self.assertEqual(o["false_positives"], 1)
        self.assertAlmostEqual(o["rmse_m"], 0.1, places=9)
        # 空输入 / 空估计
        empty = landmark_rmse([], [])
        self.assertEqual((empty["matched"], empty["rmse_m"], empty["estimated"],
                          empty["truth"]), (0, 0.0, 0, 0))
        only_est = landmark_rmse(est, [])
        self.assertEqual((only_est["matched"], only_est["false_positives"],
                          only_est["missed"]), (0, 1, 0))


class EvaluateSceneTests(unittest.TestCase):
    def test_default_scene_numbers_odom_vs_slam_vs_imu(self):
        res_odom = evaluate_scene(seed=7, use_imu=False)
        self.assertIsInstance(res_odom, EvalResult)
        self.assertEqual(res_odom.observations, 1260)
        self.assertEqual(len(res_odom.poses), 315)
        self.assertEqual(len(res_odom.landmarks), 12)
        self.assertEqual(res_odom.stats.created, 12)
        self.assertEqual(res_odom.stats.dynamic, 0)
        self.assertEqual(res_odom.stats.rejected, 0)
        # raw odom（含 5% 距离比例误差 + 偏航偏置）ATE 约 0.63m
        self.assertGreater(res_odom.ate_odom, 0.5)
        self.assertLess(res_odom.ate_odom, 0.8)
        # SLAM 显著降低 ATE；路标全部匹配且 RMSE 很小
        self.assertLess(res_odom.ate_slam, 0.1)
        self.assertLess(res_odom.ate_slam, 0.2 * res_odom.ate_odom)
        self.assertLess(res_odom.heading_rmse_slam, 0.06)
        self.assertEqual(res_odom.landmark["matched"], 12)
        self.assertEqual(res_odom.landmark["missed"], 0)
        self.assertEqual(res_odom.landmark["false_positives"], 0)
        self.assertLess(res_odom.landmark["rmse_m"], 0.05)
        # SLAM + IMU 同样收敛（默认 odom 偏航偏置 0.03 rad/s）
        res_imu = evaluate_scene(seed=7, use_imu=True)
        self.assertEqual(res_imu.stats.imu_samples, 315)
        self.assertLess(res_imu.ate_slam, 0.1)
        self.assertLess(res_imu.landmark["rmse_m"], 0.05)
        self.assertEqual(res_imu.landmark["matched"], 12)
        self.assertEqual(res_imu.stats.dynamic, 0)
        # to_dict / summarize_result 可 JSON 序列化且字段齐全
        d = res_odom.to_dict()
        for key in ("ate_odom_m", "ate_slam_m", "heading_rmse_odom_rad",
                    "heading_rmse_slam_rad", "landmark", "stats", "observations",
                    "landmark_count", "metadata"):
            self.assertIn(key, d)
        self.assertAlmostEqual(d["ate_slam_m"], res_odom.ate_slam, places=5)
        json.dumps(d, allow_nan=False)
        s = summarize_result(res_odom)
        self.assertEqual(s["landmark_rmse_m"], round(res_odom.landmark["rmse_m"], 6))
        self.assertEqual(s["landmark_matched"], 12)
        self.assertEqual(s["landmark_missed"], 0)
        self.assertEqual(s["landmark_false_positives"], 0)
        json.dumps(s, allow_nan=False)

    def test_evaluate_scene_dead_reckoning_imu_heading_benefit(self):
        scene = build_scene(seed=7)
        empty = replace(scene, observations=tuple(() for _ in scene.timestamps_s))
        res_odom = evaluate_scene(scene=empty, use_imu=False)
        res_imu = evaluate_scene(scene=empty, use_imu=True)
        # 空观测：use_imu=False 等价于 raw odom
        self.assertAlmostEqual(res_odom.ate_slam, res_odom.ate_odom, places=9)
        self.assertEqual(res_odom.landmark["estimated"], 0)
        # IMU 融合显著改善航向与 ATE
        self.assertGreater(res_odom.ate_odom, 0.5)
        self.assertLess(res_imu.ate_slam, 0.6 * res_odom.ate_odom)
        self.assertLess(res_imu.heading_rmse_slam, 0.6 * res_odom.heading_rmse_odom)
        self.assertLess(res_imu.heading_rmse_slam, 0.25)
        s = summarize_result(res_imu)
        self.assertEqual(s["observations"], 0)
        self.assertEqual(s["landmark_matched"], 0)
        json.dumps(s, allow_nan=False)

    def test_run_scene_equals_evaluate_scene_and_overrides(self):
        scene = build_scene(seed=3, n_landmarks=6)
        cfg = SlamConfig(use_imu=False)
        res_run = run_scene(scene, cfg)
        res_eval = evaluate_scene(use_imu=False, seed=3, n_landmarks=6)
        self.assertAlmostEqual(res_run.ate_odom, res_eval.ate_odom, places=12)
        self.assertAlmostEqual(res_run.ate_slam, res_eval.ate_slam, places=12)
        self.assertEqual(res_run.landmark["matched"], res_eval.landmark["matched"])
        self.assertEqual([p.to_dict() for p in res_run.poses],
                         [p.to_dict() for p in res_eval.poses])
        # use_imu 参数覆盖 config.use_imu（不修改传入的 config）
        res_override = run_scene(scene, SlamConfig(use_imu=True), use_imu=False)
        self.assertAlmostEqual(res_override.ate_slam, res_run.ate_slam, places=12)
        self.assertEqual(res_override.stats.imu_samples, 0)
        # 默认 evaluate_scene(use_imu=True) 会使用 IMU 样本
        res_default = evaluate_scene(seed=3, n_landmarks=6)
        self.assertEqual(res_default.stats.imu_samples, len(scene.timestamps_s))

    def test_evaluate_scene_with_strict_range_rejects_far_objects(self):
        cfg = SlamConfig(use_imu=False, max_range_m=4.0)
        res = evaluate_scene(cfg, seed=7, use_imu=False)
        # >4m 观测被拒绝（约 150 条），匹配数下降；路标仍可从更近视角建立
        self.assertGreater(res.stats.rejected, 100)
        self.assertLess(res.stats.matched, 1200)
        self.assertEqual(res.stats.created, 12)
        self.assertEqual(res.observations, 1260)
        self.assertEqual(res.landmark["matched"], 12)
        self.assertLess(res.landmark["rmse_m"], 0.06)

    def test_multiple_seeds_converge(self):
        for seed in (0, 1, 2, 11):
            res = evaluate_scene(seed=seed, use_imu=False)
            self.assertLess(res.ate_slam, 0.12, "seed=%d" % seed)
            self.assertLess(res.ate_slam, 0.3 * res.ate_odom, "seed=%d" % seed)
            self.assertEqual(res.landmark["matched"], 12, "seed=%d" % seed)
            self.assertLess(res.landmark["rmse_m"], 0.08, "seed=%d" % seed)
            self.assertEqual(res.stats.dynamic, 0, "seed=%d" % seed)
            # 高 odom 偏航偏置下 SLAM+IMU 仍收敛
            res_imu = evaluate_scene(seed=seed, use_imu=True, odom_yaw_bias=0.06)
            self.assertLess(res_imu.ate_slam, 0.15, "seed=%d" % seed)
            self.assertEqual(res_imu.landmark["matched"], 12, "seed=%d" % seed)
            self.assertLess(res_imu.landmark["rmse_m"], 0.1, "seed=%d" % seed)


if __name__ == "__main__":
    unittest.main()
