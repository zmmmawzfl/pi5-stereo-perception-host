"""合成场景仿真与语义 SLAM 评测指标（纯 Python + numpy，无 ROS/OpenCV 依赖）。

供单测与离线评估复用；``tools/eval_semantic_slam.py`` 另有独立的合成/回放场景实现。主要入口：

- ``build_scene(**kwargs) -> SyntheticScene``：生成真值轨迹、带漂移 odom、IMU 与语义观测。
- ``run_scene(scene, config=None, *, use_imu=None) -> EvalResult``：把场景喂给 SemanticSlam。
- ``evaluate_scene(config=None, *, use_imu=True, seed=7, ...) -> EvalResult``：一步构建+运行。
- ``compute_ate(est_poses, gt_poses, *, align=False) -> float``：位置 RMSE（m）。
- ``compute_trajectory_metrics(est_poses, gt_poses, *, align=False) -> dict``。
- ``compute_heading_rmse(est_poses, gt_poses) -> float``。
- ``landmark_rmse(landmarks, truth, *, class_match=True, max_dist_m=1.0) -> dict``。
- ``summarize_result(result) -> dict``：JSON 可序列化摘要。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from .slam import SemanticSlam
from .types import (
    Landmark,
    ObjectObservation,
    Pose2D,
    SlamConfig,
    SlamStats,
    wrap_angle,
)

__all__ = [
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
    "wrap_angle",
]


# ---------------------------------------------------------------------------
# 指标
# ---------------------------------------------------------------------------
def _poses_to_xy(poses: Sequence[Pose2D]) -> tuple[np.ndarray, np.ndarray]:
    n = len(poses)
    xy = np.empty((n, 2), dtype=float)
    yaw = np.empty(n, dtype=float)
    for i, pose in enumerate(poses):
        if not isinstance(pose, Pose2D):
            raise TypeError("位姿序列元素必须是 Pose2D")
        xy[i, 0] = float(pose.x)
        xy[i, 1] = float(pose.y)
        yaw[i] = float(pose.yaw)
    return xy, yaw


def _align_se2_points(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """最小二乘 2D 刚体对齐 src -> dst（仅平移+旋转，无缩放）。"""
    src_c = src.mean(axis=0)
    dst_c = dst.mean(axis=0)
    a = src - src_c
    b = dst - dst_c
    h = a.T @ b
    theta = math.atan2(h[0, 1] - h[1, 0], h[0, 0] + h[1, 1])
    c, s = math.cos(theta), math.sin(theta)
    rot = np.array([[c, -s], [s, c]], dtype=float)
    return a @ rot.T + dst_c


def compute_trajectory_metrics(est_poses: Sequence[Pose2D], gt_poses: Sequence[Pose2D],
                               *, align: bool = False) -> dict[str, float]:
    """轨迹指标：位置 RMSE/均值/最大误差、航向 RMSE、末位置误差。

    ``align=True`` 时先对估计轨迹做 SE(2) 刚体对齐（去初始位姿偏差）；默认 False，
    直接在地图/真值共享坐标系下比较。
    """
    if len(est_poses) != len(gt_poses):
        raise ValueError("位姿序列长度不一致")
    if len(est_poses) == 0:
        raise ValueError("位姿序列不能为空")
    est_xy, est_yaw = _poses_to_xy(est_poses)
    gt_xy, gt_yaw = _poses_to_xy(gt_poses)
    if align:
        est_xy = _align_se2_points(est_xy, gt_xy)
    err = est_xy - gt_xy
    dist = np.hypot(err[:, 0], err[:, 1])
    heading_err = np.array([wrap_angle(float(a - b)) for a, b in zip(est_yaw, gt_yaw)])
    return {
        "ate_rmse_m": float(math.sqrt(float(np.mean(dist * dist)))),
        "ate_mean_m": float(np.mean(dist)),
        "ate_max_m": float(np.max(dist)),
        "final_position_error_m": float(dist[-1]),
        "final_heading_error_rad": float(abs(heading_err[-1])),
        "heading_rmse_rad": float(math.sqrt(float(np.mean(heading_err * heading_err)))),
    }


def compute_ate(est_poses: Sequence[Pose2D], gt_poses: Sequence[Pose2D],
                *, align: bool = False) -> float:
    """位置 ATE RMSE（m）。"""
    return compute_trajectory_metrics(est_poses, gt_poses, align=align)["ate_rmse_m"]


def compute_heading_rmse(est_poses: Sequence[Pose2D], gt_poses: Sequence[Pose2D]) -> float:
    """航向角 RMSE（rad，按 wrap 后误差）。"""
    return compute_trajectory_metrics(est_poses, gt_poses)["heading_rmse_rad"]


def _landmark_fields(item: Any) -> tuple[str, float, float, str, Optional[int]]:
    """从 Landmark 或 snapshot 字典提取 (class_name, x, y, status, id)。"""
    if isinstance(item, Landmark):
        return item.class_name, float(item.x), float(item.y), item.status, int(item.id)
    if isinstance(item, Mapping):
        cls = item.get("class_name", item.get("class"))
        status = str(item.get("status", "static"))
        lid = item.get("id")
        class_name = str(cls) if cls is not None else ""
        return class_name, float(item["x"]), float(item["y"]), status, (
            int(lid) if isinstance(lid, (int, np.integer)) else None)
    raise TypeError("路标项必须是 Landmark 或映射")


def landmark_rmse(landmarks: Sequence[Any], truth: Sequence[Mapping[str, Any]],
                  *, class_match: bool = True, max_dist_m: float = 1.0) -> dict[str, Any]:
    """路标位置 RMSE（一对一贪心最近匹配，按类别 + 距离阈值）。

    - ``landmarks``：``Slam.landmarks``（Landmark 序列）或 ``snapshot()['landmarks']``；
      dynamic 路标不参与匹配（视为未建图）。
    - ``truth``：真值列表，每项含 ``class_name``（或 ``class``）与 ``x``、``y``，可选 ``id``。
    - 匹配：候选对需类别相容（``class_match=True`` 时同名）且距离 ``<= max_dist_m``，
      按距离升序贪心一对一匹配。
    - 返回 ``rmse_m/mean_m/max_m/matched/estimated/truth/false_positives/missed/pairs``；
      ``matched == 0`` 时 ``rmse_m=0.0``。
    """
    est = []
    for item in landmarks:
        cls, x, y, status, lid = _landmark_fields(item)
        if status == "dynamic":
            continue
        if not (math.isfinite(x) and math.isfinite(y)):
            continue
        est.append((cls, x, y, lid))
    gt = []
    for idx, item in enumerate(truth):
        if not isinstance(item, Mapping):
            raise TypeError("真值路标必须是映射")
        cls = item.get("class_name", item.get("class"))
        tid = item.get("id", idx)
        gt.append((str(cls) if cls is not None else "", float(item["x"]), float(item["y"]), tid))
    pairs: list[tuple[float, int, int]] = []
    for ei, (ecls, ex, ey, _eid) in enumerate(est):
        for gi, (gcls, gx, gy, _tid) in enumerate(gt):
            if class_match and ecls != gcls:
                continue
            d = math.hypot(ex - gx, ey - gy)
            if d <= max_dist_m:
                pairs.append((d, ei, gi))
    pairs.sort(key=lambda t: (t[0], t[1], t[2]))
    used_e: set[int] = set()
    used_g: set[int] = set()
    matched: list[tuple[float, int, int]] = []
    for d, ei, gi in pairs:
        if ei in used_e or gi in used_g:
            continue
        used_e.add(ei)
        used_g.add(gi)
        matched.append((d, ei, gi))
    dists = [d for d, _, _ in matched]
    if dists:
        arr = np.asarray(dists, dtype=float)
        rmse = float(math.sqrt(float(np.mean(arr * arr))))
        mean = float(np.mean(arr))
        mx = float(np.max(arr))
    else:
        rmse = mean = mx = 0.0
    pair_info = []
    for d, ei, gi in matched:
        pair_info.append({
            "landmark_id": est[ei][3],
            "truth_id": gt[gi][3],
            "class_name": est[ei][0],
            "dist_m": round(d, 6),
        })
    return {
        "rmse_m": rmse,
        "mean_m": mean,
        "max_m": mx,
        "matched": len(matched),
        "estimated": len(est),
        "truth": len(gt),
        "false_positives": len(est) - len(matched),
        "missed": len(gt) - len(matched),
        "pairs": pair_info,
    }


# ---------------------------------------------------------------------------
# 合成场景
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ImuSample:
    """一条合成 IMU 样本；``step`` 表示在轨迹第几步之前注入。"""

    step: int
    stamp_s: float
    gyro: tuple[float, float, float]
    accel: tuple[float, float, float] = (0.0, 0.0, 9.8)


@dataclass
class SyntheticScene:
    """合成场景：真值轨迹、带系统漂移 odom、IMU 与逐帧语义观测。"""

    timestamps_s: tuple[float, ...]
    true_poses: tuple[Pose2D, ...]
    odom_poses: tuple[Pose2D, ...]
    imu: tuple[ImuSample, ...]
    observations: tuple[tuple[ObjectObservation, ...], ...]
    landmarks: tuple[dict[str, Any], ...]
    metadata: dict[str, Any] = field(default_factory=dict)


def build_scene(*, seed: int = 7, dt: float = 0.1, laps: float = 2.0,
                radius: float = 1.5, speed: float = 0.6,
                landmark_radius: float = 3.0, n_landmarks: int = 12,
                classes: Sequence[str] = ("person", "chair", "bottle", "box"),
                max_range_m: float = 6.0, fov_deg: float = 120.0,
                obs_noise_std: float = 0.02,
                odom_dist_scale: float = 0.05, odom_yaw_scale: float = 0.0,
                odom_yaw_bias: float = 0.03, odom_xy_noise_std: float = 0.004,
                odom_yaw_noise_std: float = 0.003,
                imu_bias: float = 0.004, imu_noise_std: float = 0.001,
                initial_pose: Optional[Pose2D] = None) -> SyntheticScene:
    """生成圆形巡游合成场景（确定性：同一 seed 输出完全一致）。

    机器人以 ``speed`` 沿半径 ``radius`` 的圆逆时针巡游 ``laps`` 圈；真值路标分布在
    半径 ``landmark_radius`` 的圆环上。odom 带距离比例误差 ``odom_dist_scale``、
    偏航速率偏置 ``odom_yaw_bias`` 与噪声；IMU 陀螺 z 轴 = 真实角速度 + ``imu_bias``
    + 噪声。观测按 FOV/量程生成，噪声加在 base 系 (x, y) 上后转回光学系。
    """
    if dt <= 0.0 or radius <= 0.0 or speed <= 0.0:
        raise ValueError("dt/radius/speed 必须为正")
    if n_landmarks < 1:
        raise ValueError("n_landmarks 必须 >= 1")
    if not classes:
        raise ValueError("classes 不能为空")
    rng = np.random.default_rng(int(seed))
    omega = float(speed) / float(radius)
    lap_time = 2.0 * math.pi / omega
    n_steps = max(1, int(round(float(laps) * lap_time / float(dt))))
    telapsed = np.arange(n_steps + 1, dtype=float) * float(dt)
    x0, y0 = (float(radius), 0.0) if initial_pose is None else (initial_pose.x, initial_pose.y)
    yaw0 = (0.5 * math.pi) if initial_pose is None else float(initial_pose.yaw)
    true_poses: list[Pose2D] = [Pose2D(x0, y0, wrap_angle(yaw0))]
    odom_poses: list[Pose2D] = [Pose2D(x0, y0, wrap_angle(yaw0))]
    omegas = [0.0] * (n_steps + 1)
    tx, ty, tyaw = x0, y0, wrap_angle(yaw0)
    ox, oy, oyaw = x0, y0, wrap_angle(yaw0)
    for k in range(1, n_steps + 1):
        omegas[k] = omega
        # 真值：中点积分（小 dt 下近似精确圆弧）
        yaw_mid = tyaw + 0.5 * omega * dt
        tx += speed * dt * math.cos(yaw_mid)
        ty += speed * dt * math.sin(yaw_mid)
        tyaw = wrap_angle(tyaw + omega * dt)
        true_poses.append(Pose2D(tx, ty, tyaw))
        # odom：带比例误差 + 偏航偏置 + 噪声
        dyaw_o = (omega * dt * (1.0 + odom_yaw_scale) + odom_yaw_bias * dt
                  + float(rng.normal(0.0, odom_yaw_noise_std)))
        dist_o = speed * dt * (1.0 + odom_dist_scale) + float(rng.normal(0.0, odom_xy_noise_std))
        lat_o = float(rng.normal(0.0, odom_xy_noise_std))
        c0, s0 = math.cos(oyaw), math.sin(oyaw)
        ox += c0 * dist_o - s0 * lat_o
        oy += s0 * dist_o + c0 * lat_o
        oyaw = wrap_angle(oyaw + dyaw_o)
        odom_poses.append(Pose2D(ox, oy, oyaw))
    # 真值路标（环上均匀分布，类别循环）
    landmarks: list[dict[str, Any]] = []
    for i in range(int(n_landmarks)):
        ang = 2.0 * math.pi * i / int(n_landmarks) + 0.15
        landmarks.append({
            "id": i + 1,
            "class_name": str(classes[i % len(classes)]),
            "x": float(landmark_radius * math.cos(ang)),
            "y": float(landmark_radius * math.sin(ang)),
        })
    # IMU：每步一个样本（step k 的 gyro 对应区间 (k-1, k] 的真实角速度）
    imu: list[ImuSample] = []
    for k in range(n_steps + 1):
        gz = omegas[k] + imu_bias + float(rng.normal(0.0, imu_noise_std))
        imu.append(ImuSample(step=k, stamp_s=float(telapsed[k]),
                             gyro=(0.0, 0.0, gz), accel=(0.0, 0.0, 9.8)))
    # 观测：按真值位姿生成 base 系观测并加噪后转回光学系
    fov_half = math.radians(float(fov_deg)) * 0.5
    observations: list[tuple[ObjectObservation, ...]] = []
    for k in range(n_steps + 1):
        pose = true_poses[k]
        c, s = math.cos(pose.yaw), math.sin(pose.yaw)
        frame: list[ObjectObservation] = []
        for lm in landmarks:
            dx = lm["x"] - pose.x
            dy = lm["y"] - pose.y
            bx = c * dx + s * dy
            by = -s * dx + c * dy
            rng_m = math.hypot(bx, by)
            if bx <= 0.2 or rng_m > float(max_range_m):
                continue
            if abs(math.atan2(by, bx)) > fov_half:
                continue
            bx_m = bx + float(rng.normal(0.0, obs_noise_std))
            by_m = by + float(rng.normal(0.0, obs_noise_std))
            if bx_m <= 0.15:
                continue
            # base -> camera_left_optical：x_o = -by, y_o = -bz(=0), z_o = bx
            frame.append(ObjectObservation(
                class_name=lm["class_name"],
                center_3d=(-by_m, 0.0, bx_m),
                confidence=0.9,
                reliable=True,
                depth_m=bx_m,
                depth_mad_m=0.0,
            ))
        observations.append(tuple(frame))
    metadata = {
        "seed": int(seed),
        "dt": float(dt),
        "laps": float(laps),
        "radius": float(radius),
        "speed": float(speed),
        "n_steps": int(n_steps),
        "n_landmarks": int(n_landmarks),
        "odom_dist_scale": float(odom_dist_scale),
        "odom_yaw_scale": float(odom_yaw_scale),
        "odom_yaw_bias": float(odom_yaw_bias),
        "imu_bias": float(imu_bias),
        "obs_noise_std": float(obs_noise_std),
    }
    return SyntheticScene(
        timestamps_s=tuple(float(t) for t in telapsed),
        true_poses=tuple(true_poses),
        odom_poses=tuple(odom_poses),
        imu=tuple(imu),
        observations=tuple(observations),
        landmarks=tuple(landmarks),
        metadata=metadata,
    )


@dataclass
class EvalResult:
    """一次场景评测结果。"""

    ate_odom: float
    ate_slam: float
    heading_rmse_odom: float
    heading_rmse_slam: float
    landmark: dict[str, Any]
    stats: SlamStats
    landmarks: tuple[Landmark, ...]
    poses: tuple[Pose2D, ...]
    odom_poses: tuple[Pose2D, ...]
    true_poses: tuple[Pose2D, ...]
    observations: int
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ate_odom_m": round(float(self.ate_odom), 6),
            "ate_slam_m": round(float(self.ate_slam), 6),
            "heading_rmse_odom_rad": round(float(self.heading_rmse_odom), 6),
            "heading_rmse_slam_rad": round(float(self.heading_rmse_slam), 6),
            "landmark": self.landmark,
            "stats": self.stats.to_dict(),
            "observations": int(self.observations),
            "landmark_count": len(self.landmarks),
            "metadata": self.metadata,
        }


def run_scene(scene: SyntheticScene, config: Optional[SlamConfig] = None,
              *, use_imu: Optional[bool] = None) -> EvalResult:
    """按时间顺序把场景送入 SemanticSlam 并计算 ATE / 路标 RMSE。

    ``use_imu`` 非 None 时覆盖 ``config.use_imu``；``config`` 默认 ``SlamConfig()``。
    同一 scene/config 的位姿与路标结果确定（耗时统计除外）。
    """
    if not isinstance(scene, SyntheticScene):
        raise TypeError("scene 必须是 SyntheticScene")
    cfg = SlamConfig() if config is None else config
    if not isinstance(cfg, SlamConfig):
        raise TypeError("config 必须是 SlamConfig")
    if use_imu is not None:
        cfg = replace(cfg, use_imu=bool(use_imu))
    slam = SemanticSlam(cfg)
    imu_by_step: dict[int, list[ImuSample]] = {}
    for sample in scene.imu:
        imu_by_step.setdefault(int(sample.step), []).append(sample)
    poses: list[Pose2D] = []
    obs_count = 0
    for k, t in enumerate(scene.timestamps_s):
        for sample in imu_by_step.get(k, ()):
            slam.on_imu(sample.gyro, sample.stamp_s, accel=sample.accel)
        slam.on_odom(scene.odom_poses[k], float(t))
        frame = scene.observations[k]
        if frame:
            slam.observe(frame, float(t))
            obs_count += len(frame)
        poses.append(slam.pose)
    odom_metrics = compute_trajectory_metrics(scene.odom_poses, scene.true_poses)
    slam_metrics = compute_trajectory_metrics(poses, scene.true_poses)
    lm_metrics = landmark_rmse(slam.landmarks, scene.landmarks, max_dist_m=1.0)
    return EvalResult(
        ate_odom=odom_metrics["ate_rmse_m"],
        ate_slam=slam_metrics["ate_rmse_m"],
        heading_rmse_odom=odom_metrics["heading_rmse_rad"],
        heading_rmse_slam=slam_metrics["heading_rmse_rad"],
        landmark=lm_metrics,
        stats=slam.stats,
        landmarks=slam.landmarks,
        poses=tuple(poses),
        odom_poses=scene.odom_poses,
        true_poses=scene.true_poses,
        observations=obs_count,
        metadata=dict(scene.metadata),
    )


def evaluate_scene(config: Optional[SlamConfig] = None, *, use_imu: bool = True,
                   seed: int = 7, scene: Optional[SyntheticScene] = None,
                   **scene_kwargs: Any) -> EvalResult:
    """构建（或复用）合成场景并运行评测；``scene_kwargs`` 透传给 ``build_scene``。"""
    if scene is None:
        scene = build_scene(seed=seed, **scene_kwargs)
    return run_scene(scene, config, use_imu=use_imu)


def summarize_result(result: EvalResult) -> dict[str, Any]:
    """紧凑 JSON 摘要（不含轨迹明细），便于 CLI/日志。"""
    out = result.to_dict()
    out["landmark_rmse_m"] = round(float(result.landmark.get("rmse_m", 0.0)), 6)
    out["landmark_matched"] = int(result.landmark.get("matched", 0))
    out["landmark_missed"] = int(result.landmark.get("missed", 0))
    out["landmark_false_positives"] = int(result.landmark.get("false_positives", 0))
    return out
