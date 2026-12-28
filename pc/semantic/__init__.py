"""纯 Python + numpy 语义 SLAM 核心包（无 ROS/OpenCV/scipy 依赖）。

导出：

- 数据类型：Pose2D、SlamConfig、ObjectObservation、Landmark、SlamStats、
  ObservationResult、SemanticGrid、wrap_angle 与 2D 位姿组合辅助。
- 核心：SemanticSlam（2D EKF-SLAM + IMU 偏航融合 + 动态剔除）、ImuYawIntegrator。
- 栅格：build_semantic_grid / grid_dimensions。
- 评测：build_scene / run_scene / evaluate_scene / compute_ate / landmark_rmse。
"""
from __future__ import annotations

from .eval import (
    EvalResult,
    ImuSample,
    SyntheticScene,
    build_scene,
    compute_ate,
    compute_heading_rmse,
    compute_trajectory_metrics,
    evaluate_scene,
    landmark_rmse,
    run_scene,
    summarize_result,
)
from .grid import build_semantic_grid, grid_dimensions
from .imu import AXIS_INDEX, ImuYawIntegrator, gyro_axis_value, update_bias_ema
from .slam import SemanticSlam, camera_rotation, optical_to_base, predict_measurement
from .types import (
    Landmark,
    ObjectObservation,
    ObservationResult,
    Pose2D,
    SemanticGrid,
    SlamConfig,
    SlamStats,
    compose_pose,
    finite_float,
    inverse_pose,
    relative_pose,
    wrap_angle,
)

__all__ = [
    "Pose2D",
    "SlamConfig",
    "ObjectObservation",
    "Landmark",
    "SlamStats",
    "ObservationResult",
    "SemanticGrid",
    "SemanticSlam",
    "ImuYawIntegrator",
    "build_semantic_grid",
    "grid_dimensions",
    "optical_to_base",
    "camera_rotation",
    "predict_measurement",
    "wrap_angle",
    "finite_float",
    "compose_pose",
    "inverse_pose",
    "relative_pose",
    "gyro_axis_value",
    "update_bias_ema",
    "AXIS_INDEX",
    "ImuSample",
    "SyntheticScene",
    "EvalResult",
    "build_scene",
    "run_scene",
    "evaluate_scene",
    "compute_ate",
    "compute_heading_rmse",
    "compute_trajectory_metrics",
    "landmark_rmse",
    "summarize_result",
]
