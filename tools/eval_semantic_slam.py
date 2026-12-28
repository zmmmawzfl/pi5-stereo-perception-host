"""语义 SLAM + IMU 评估工具（合成场景 + 真实录制半合成回放）。

用法：
    python3 -m tools.eval_semantic_slam                    # 合成场景报告
    python3 -m tools.eval_semantic_slam --json --out x.json
    python3 -m tools.eval_semantic_slam --mode replay --replay-objects runs/skew_motion_20261213/n20/objects.jsonl

合成场景（synthetic）：
- 机器人 GT 轨迹含静止段（供 IMU 零偏校准）→ 直行 → 左转 → 直行 → 右转 → 直行 → 静止。
- 14 个静态路标（chair/box/bottle）按轨迹前方布置；一个 class=person 的动态行人以 ~0.9 m/s 横穿视野，
  用于检查动态物体标记与排除。
- odom 引入 3% 航向比例误差、2% 距离比例误差与随机噪声；IMU 陀螺含常值零偏与白噪声（200 Hz）。
- 对比三组：raw odom、SLAM（use_imu=False）、SLAM（use_imu=True）；输出 ATE/航向误差/路标误差/动态计数/
  observe 耗时/stats。
说明：合成场景中相机外参默认全零（与 bench 一致）；IMU 零偏估计用默认配置，静止段长度需足以收敛。

半合成回放（replay）：
- 读取真实录制的 objects.jsonl（如 runs/skew_motion_20261213/n20/objects.jsonl），按 5 Hz 回放真实检测列表，
  机器人保持静止（odom 仅含很小抖动），没有真值位姿，因此不报告 ATE；用于验证真实检测流下的关联/聚类/
  动态标记与 observe 耗时。JSON 中显式标注 has_ground_truth=false。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

from pc.semantic import Pose2D, SlamConfig, SemanticSlam

DT = 0.05  # 20 Hz 主循环
OBSERVE_EVERY = 4  # 5 Hz 观测
STATIC_CLASSES = ("chair", "box", "bottle")
DYNAMIC_CLASS = "person"


# ---------------------------------------------------------------------------
# 合成场景数据生成
# ---------------------------------------------------------------------------
def velocity_profile(t: float) -> tuple[float, float]:
    """GT 速度 (v m/s, w rad/s)：静止(0-4s) -> 直行 -> 左转 -> 直行 -> 右转 -> 直行 -> 静止。"""
    if t < 4.0:
        return 0.0, 0.0
    if t < 10.0:
        return 0.22, 0.0
    if t < 14.0:
        return 0.14, 0.35
    if t < 20.0:
        return 0.22, 0.0
    if t < 24.0:
        return 0.14, -0.35
    if t < 29.0:
        return 0.22, 0.0
    return 0.0, 0.0


def _wrap(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def _integrate_pose(pose: tuple[float, float, float], ds: float, dyaw: float) -> tuple[float, float, float]:
    x, y, yaw = pose
    mid = yaw + 0.5 * dyaw
    return x + ds * math.cos(mid), y + ds * math.sin(mid), _wrap(yaw + dyaw)


def _gt_trajectory(steps: int) -> list[tuple[float, float, float, float, float]]:
    """返回每步 (t, x, y, yaw, v, w)，长度 steps+1。"""
    out: list[tuple[float, float, float, float, float]] = []
    x = y = yaw = 0.0
    for i in range(steps + 1):
        t = i * DT
        v, w = velocity_profile(t)
        out.append((t, x, y, yaw, v, w))
        if i < steps:
            x, y, yaw = _integrate_pose((x, y, yaw), v * DT, w * DT)
    return out


def generate_landmarks(
    gt: Sequence[tuple[float, float, float, float, float]], rng: np.random.Generator,
    max_landmarks: int = 12,
) -> list[dict[str, Any]]:
    """沿 GT 轨迹前方布置静态路标（保证每个至少可被观测若干次）。"""
    landmarks: list[dict[str, Any]] = []
    t_end = min(28.0, max(4.0, float(gt[-1][0]) - 0.2))
    try_times = list(np.arange(4.0, t_end, 0.5))
    for t in try_times:
        if len(landmarks) >= max_landmarks:
            break
        # 找到最近的 GT 位姿
        idx = min(len(gt) - 1, max(0, int(round(t / DT))))
        _, px, py, pyaw, _, _ = gt[idx]
        dist = float(rng.uniform(1.4, 2.6))
        ang = math.radians(float(rng.uniform(-25.0, 25.0)))
        lx = px + dist * math.cos(pyaw + ang)
        ly = py + dist * math.sin(pyaw + ang)
        cls = STATIC_CLASSES[len(landmarks) % len(STATIC_CLASSES)]
        # 与动态行人通道 (x≈2.6, y∈[-1.8,1.8]) 至少 1.0m，避免类别/位置混淆
        if abs(lx - 2.6) < 0.9 and abs(ly) < 1.9:
            continue
        if any(math.hypot(lx - lm["x"], ly - lm["y"]) < 0.7 for lm in landmarks):
            continue
        landmarks.append({"id": len(landmarks), "class": cls, "x": lx, "y": ly})
    return landmarks


def _camera_to_base_measure(pose: tuple[float, float, float], obj_xy: tuple[float, float]) -> Optional[tuple[float, float, float]]:
    """把世界系目标位置从位姿 pose 投影到机体系；返回 (range, base_x, base_y) 或 None（SE2 下恒可见）。"""
    x, y, yaw = pose
    dx, dy = obj_xy[0] - x, obj_xy[1] - y
    c, s = math.cos(yaw), math.sin(yaw)
    bx = c * dx + s * dy
    by = -s * dx + c * dy
    return math.hypot(bx, by), bx, by


def _observation_dict(
    class_name: str, bx: float, by: float, bz: float, depth_mad_m: float,
    confidence: float = 0.92, reliable: bool = True,
) -> dict[str, Any]:
    """由机体系测量点构造 /stereo/objects 的对象 dict（center_3d 在 optical 系）。"""
    # optical = (-by, -bz, bx)；center_3d 保留 4 位小数（与真实 /stereo/objects 序列化一致）
    center = [-round(by, 4), -round(bz, 4), round(bx, 4)]
    return {
        "class": class_name,
        "confidence": round(float(confidence), 4),
        "bbox_2d": [100.0, 100.0, 200.0, 300.0],
        "center_3d": center,
        "unconstrained_center_3d": center,
        "depth_m": round(float(bx), 4),
        "depth_source": "sgbm",
        "depth_mad_m": round(float(depth_mad_m), 4),
        "depth_iqr_m": round(float(depth_mad_m * 1.4), 4),
        "reliable": bool(reliable),
        "valid_ratio": 0.8,
        "n_pixels": 1200,
        "height_m": None,
        "ground_applied": False,
        "contact_3d": None,
        "extra": {},
    }


def simulate_scenario(
    *, seed: int = 0, steps: int = 500, imu_rate_hz: float = 200.0,
    imu_bias_z: float = 0.008, imu_noise: float = 0.002,
    odom_yaw_scale: float = 1.03, odom_dist_scale: float = 1.02,
    odom_xy_noise: float = 0.01, odom_yaw_noise: float = 0.004,
    dynamic_speed: float = 0.9, observe_every: int = OBSERVE_EVERY,
    max_range_m: float = 5.0, dynamic: bool = True,
) -> dict[str, Any]:
    """生成合成场景的 GT、odom、IMU 与观测流。"""
    rng = np.random.default_rng(seed)
    gt = _gt_trajectory(steps)
    landmarks = generate_landmarks(gt, rng)

    # --- odom（带系统误差 + 噪声） ---
    odom: list[Pose2D] = [Pose2D(0.0, 0.0, 0.0)]
    ox = oy = oyaw = 0.0
    for i in range(1, steps + 1):
        t = gt[i][0]
        _, _, _, _, v, w = gt[i]
        ds = v * DT * odom_dist_scale + float(rng.normal(0.0, odom_xy_noise))
        dyaw = w * DT * odom_yaw_scale + float(rng.normal(0.0, odom_yaw_noise))
        ox, oy, oyaw = _integrate_pose((ox, oy, oyaw), ds, dyaw)
        odom.append(Pose2D(ox, oy, oyaw))

    # --- IMU（200 Hz，含零偏与白噪声；静止时 bias 估计可收敛） ---
    imu: list[tuple[float, tuple[float, float, float], tuple[float, float, float]]] = []
    n_sub = max(1, int(round(imu_rate_hz * DT)))
    sub_dt = DT / n_sub
    imu.append((0.0, (float(rng.normal(0, 0.001)), float(rng.normal(0, 0.001)),
                      imu_bias_z + float(rng.normal(0, imu_noise))),
                (float(rng.normal(0, 0.05)), float(rng.normal(0, 0.05)), 9.81 + float(rng.normal(0, 0.05)))))
    for i in range(1, steps + 1):
        t0 = gt[i - 1][0]
        w = gt[i][4]  # 注意 gt 元组: (t,x,y,yaw,v,w) -> w 在索引 5
        w = gt[i][5]
        for k in range(1, n_sub + 1):
            stamp = t0 + k * sub_dt
            gz = w + imu_bias_z + float(rng.normal(0.0, imu_noise))
            imu.append((
                stamp,
                (float(rng.normal(0.0, 0.001)), float(rng.normal(0.0, 0.001)), gz),
                (float(rng.normal(0.0, 0.05)), float(rng.normal(0.0, 0.05)), 9.81 + float(rng.normal(0.0, 0.05))),
            ))

    # --- 观测（从 GT 位姿生成真实相机测量） ---
    observations: dict[int, list[dict[str, Any]]] = {}
    det_prob = 0.88
    for i in range(0, steps + 1, observe_every):
        t, px, py, pyaw, _, _ = gt[i]
        pose = (px, py, pyaw)
        objs: list[dict[str, Any]] = []
        for lm in landmarks:
            rng_dist, bx, by = _camera_to_base_measure(pose, (lm["x"], lm["y"]))
            if not (0.35 <= bx <= max_range_m):
                continue
            if abs(math.atan2(by, bx)) > math.radians(28.0):
                continue
            if float(rng.random()) > det_prob:
                continue
            depth_sigma = 0.04 + 0.015 * bx
            lateral_sigma = max(0.02, 0.05 * bx)
            bx_meas = bx + float(rng.normal(0.0, depth_sigma))
            by_meas = by + float(rng.normal(0.0, lateral_sigma))
            if bx_meas <= 0.05:
                continue
            objs.append(_observation_dict(lm["class"], bx_meas, by_meas, -0.2, depth_sigma))
        # 动态行人：从 (2.6, -1.5) 沿 +y 以 dynamic_speed 移动
        if dynamic:
            person_x = 2.6
            person_y = -1.5 + dynamic_speed * (t - 6.0)
            if -1.7 <= person_y <= 1.7:
                _, bx, by = _camera_to_base_measure(pose, (person_x, person_y))
                if 0.35 <= bx <= max_range_m and abs(math.atan2(by, bx)) <= math.radians(28.0):
                    bx_meas = bx + float(rng.normal(0.0, 0.05))
                    by_meas = by + float(rng.normal(0.0, max(0.02, 0.05 * bx)))
                    objs.append(_observation_dict(DYNAMIC_CLASS, bx_meas, by_meas, -0.2, 0.05 + 0.02 * bx, confidence=0.9))
        # 每 10 次观测掺入一个不可靠检测（应被 only_reliable 过滤）
        if i % (observe_every * 10) == 0:
            objs.append(_observation_dict("box", 2.0, 0.1, -0.2, 0.5, confidence=0.95, reliable=False))
        observations[i] = objs

    return {
        "gt": gt,
        "landmarks": landmarks,
        "odom": odom,
        "imu": imu,
        "observations": observations,
        "meta": {
            "seed": seed, "steps": steps, "imu_rate_hz": imu_rate_hz,
            "imu_bias_z": imu_bias_z, "imu_noise": imu_noise,
            "odom_yaw_scale": odom_yaw_scale, "odom_dist_scale": odom_dist_scale,
            "odom_xy_noise": odom_xy_noise, "odom_yaw_noise": odom_yaw_noise,
            "dynamic_speed": dynamic_speed, "observe_every": observe_every,
            "max_range_m": max_range_m, "dynamic": dynamic,
        },
    }


# ---------------------------------------------------------------------------
# 运行与指标
# ---------------------------------------------------------------------------
def _timing_summary(samples: list[float]) -> dict[str, float]:
    if not samples:
        return {"count": 0, "p50": 0.0, "p95": 0.0, "mean": 0.0, "max": 0.0}
    arr = np.asarray(samples, dtype=np.float64)
    return {
        "count": int(arr.size),
        "p50": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
        "mean": float(np.mean(arr)),
        "max": float(np.max(arr)),
    }


def _pose_error(est: Pose2D, gt: tuple[float, float, float]) -> tuple[float, float, float]:
    dx = est.x - gt[0]
    dy = est.y - gt[1]
    dyaw = _wrap(est.yaw - gt[2])
    return dx, dy, dyaw


def _pose_metrics(poses: Sequence[Pose2D], gt: Sequence[tuple[float, float, float, float, float]]) -> dict[str, float]:
    pos_err = []
    yaw_err = []
    for est, g in zip(poses, gt):
        dx, dy, dyaw = _pose_error(est, (g[1], g[2], g[3]))
        pos_err.append(math.hypot(dx, dy))
        yaw_err.append(abs(dyaw))
    pos = np.asarray(pos_err, dtype=np.float64)
    yaw = np.asarray(yaw_err, dtype=np.float64)
    return {
        "ate_rmse_m": float(math.sqrt(float(np.mean(pos * pos)))),
        "ate_mean_m": float(np.mean(pos)),
        "ate_max_m": float(np.max(pos)),
        "final_pos_err_m": float(pos[-1]),
        "heading_rmse_deg": float(math.degrees(math.sqrt(float(np.mean(yaw * yaw))))),
        "heading_final_deg": float(math.degrees(yaw[-1])),
    }


def _landmark_metrics(
    slam: SemanticSlam, gt_landmarks: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    est = list(slam.landmarks)
    static = [lm for lm in est if lm.status == "static"]
    tentative = [lm for lm in est if lm.status == "tentative"]
    dynamic = [lm for lm in est if lm.status == "dynamic"]
    used: set[int] = set()
    errors: list[float] = []
    matched_gt = 0
    for lm in static:
        best = None
        best_d = 1e9
        for g in gt_landmarks:
            if g["class"] != lm.class_name or g["id"] in used:
                continue
            d = math.hypot(lm.x - g["x"], lm.y - g["y"])
            if d < best_d:
                best_d = d
                best = g
        if best is not None and best_d <= 0.8:
            used.add(best["id"])
            matched_gt += 1
            errors.append(best_d)
    err_arr = np.asarray(errors, dtype=np.float64)
    return {
        "gt_count": len(gt_landmarks),
        "total": len(est),
        "static": len(static),
        "tentative": len(tentative),
        "dynamic": len(dynamic),
        "dynamic_names": sorted({lm.class_name for lm in dynamic}),
        "matched_gt": matched_gt,
        "static_landmarks": len(static),
        "landmark_rmse_m": float(math.sqrt(float(np.mean(err_arr * err_arr)))) if err_arr.size else 0.0,
        "landmark_mean_m": float(np.mean(err_arr)) if err_arr.size else 0.0,
        "false_positive_static": int(len(static) - matched_gt),
        "missed_gt": int(len(gt_landmarks) - matched_gt),
    }


def _run_slam(
    scenario: dict[str, Any], *, use_imu: bool, collect: bool = True,
) -> dict[str, Any]:
    gt = scenario["gt"]
    odom = scenario["odom"]
    imu = scenario["imu"]
    observations = scenario["observations"]
    cfg = SlamConfig(use_imu=use_imu, max_range_m=float(scenario["meta"]["max_range_m"]))
    slam = SemanticSlam(cfg)
    imu_by_time: list[tuple[float, tuple[float, float, float], tuple[float, float, float]]] = list(imu)
    imu_idx = 0
    observe_times: list[float] = []
    poses: list[Pose2D] = [slam.pose]
    observe_ms: list[float] = []
    # 初始 IMU 样本（t=0 之前/等于 0），随后每个 odom 步前把区间内样本喂入
    while imu_idx < len(imu_by_time) and imu_by_time[imu_idx][0] <= 0.0:
        _, gyro, accel = imu_by_time[imu_idx]
        slam.on_imu(gyro, imu_by_time[imu_idx][0], accel=accel)
        imu_idx += 1
    slam.on_odom(odom[0], float(gt[0][0]))
    for i in range(1, len(gt)):
        t = float(gt[i][0])
        # 喂入 (t_prev, t] 内的全部 IMU 样本（节点里 IMU 与 odom 异步到达，这里按时间排序喂入）
        while imu_idx < len(imu_by_time) and imu_by_time[imu_idx][0] <= t + 1e-12:
            ts, gyro, accel = imu_by_time[imu_idx]
            slam.on_imu(gyro, ts, accel=accel)
            imu_idx += 1
        slam.on_odom(odom[i], t)
        if i in observations:
            t0 = time.perf_counter()
            slam.observe(observations[i], t)
            observe_ms.append((time.perf_counter() - t0) * 1000.0)
            observe_times.append(t)
        if collect:
            poses.append(slam.pose)
    stats = slam.stats.to_dict()
    out: dict[str, Any] = {
        "use_imu": use_imu,
        "pose": _pose_metrics(poses, gt),
        "landmarks": _landmark_metrics(slam, scenario["landmarks"]),
        "observe_ms": _timing_summary(observe_ms),
        "stats": stats,
        "snapshot_keys": sorted(slam.snapshot().keys()),
    }
    return out


def run_synthetic(
    *, seed: int = 0, steps: int = 500, dynamic: bool = True,
    imu_bias_z: float = 0.008, odom_yaw_scale: float = 1.03,
) -> dict[str, Any]:
    scenario = simulate_scenario(
        seed=seed, steps=steps, dynamic=dynamic,
        imu_bias_z=imu_bias_z, odom_yaw_scale=odom_yaw_scale,
    )
    gt = scenario["gt"]
    # 基线：原始 odom（map 系与 odom 系初始对齐）
    odom_errors = []
    odom_heading = []
    for o, g in zip(scenario["odom"], gt):
        dx, dy, dyaw = _pose_error(o, (g[1], g[2], g[3]))
        odom_errors.append(math.hypot(dx, dy))
        odom_heading.append(abs(dyaw))
    pos = np.asarray(odom_errors, dtype=np.float64)
    yaw = np.asarray(odom_heading, dtype=np.float64)
    odom_only = {
        "ate_rmse_m": float(math.sqrt(float(np.mean(pos * pos)))),
        "ate_mean_m": float(np.mean(pos)),
        "ate_max_m": float(np.max(pos)),
        "final_pos_err_m": float(pos[-1]),
        "heading_rmse_deg": float(math.degrees(math.sqrt(float(np.mean(yaw * yaw))))),
        "heading_final_deg": float(math.degrees(yaw[-1])),
    }
    t0 = time.perf_counter()
    slam_odom = _run_slam(scenario, use_imu=False)
    slam_imu = _run_slam(scenario, use_imu=True)
    elapsed = time.perf_counter() - t0
    return {
        "mode": "synthetic",
        "has_ground_truth": True,
        "seed": seed,
        "config": scenario["meta"],
        "landmark_gt": {
            "count": len(scenario["landmarks"]),
            "classes": sorted({lm["class"] for lm in scenario["landmarks"]}),
        },
        "odom_only": odom_only,
        "slam_odom": slam_odom,
        "slam_imu": slam_imu,
        "improvement": {
            "ate_rmse_pct_slam_odom": _pct_reduction(odom_only["ate_rmse_m"], slam_odom["pose"]["ate_rmse_m"]),
            "ate_rmse_pct_slam_imu": _pct_reduction(odom_only["ate_rmse_m"], slam_imu["pose"]["ate_rmse_m"]),
            "heading_rmse_pct_slam_odom": _pct_reduction(odom_only["heading_rmse_deg"], slam_odom["pose"]["heading_rmse_deg"]),
            "heading_rmse_pct_slam_imu": _pct_reduction(odom_only["heading_rmse_deg"], slam_imu["pose"]["heading_rmse_deg"]),
        },
        "elapsed_s": round(elapsed, 3),
    }


def _pct_reduction(base: float, new: float) -> float:
    if base <= 1e-12:
        return 0.0
    return round((base - new) / base * 100.0, 2)


def load_objects_jsonl(path: str | Path, max_lines: Optional[int] = None) -> list[list[dict[str, Any]]]:
    """读取录制 objects.jsonl，返回每行 objects 列表；坏行跳过。"""
    frames: list[list[dict[str, Any]]] = []
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"找不到 objects.jsonl: {p}")
    with p.open("r", encoding="utf-8") as fh:
        for line in fh:
            if max_lines is not None and len(frames) >= max_lines:
                break
            text = line.strip()
            if not text:
                continue
            try:
                data = json.loads(text)
            except json.JSONDecodeError:
                continue
            objs = data.get("objects")
            if not isinstance(objs, list):
                continue
            frames.append([o for o in objs if isinstance(o, dict)])
    return frames


def run_replay(
    path: str | Path, *, seed: int = 0, max_lines: int = 300,
    rate_hz: float = 5.0, max_range_m: float = 5.0,
) -> dict[str, Any]:
    frames = load_objects_jsonl(path, max_lines=max_lines)
    if not frames:
        raise ValueError(f"objects.jsonl 中没有可用 frames: {path}")
    rng = np.random.default_rng(seed)
    cfg = SlamConfig(use_imu=False, max_range_m=max_range_m)
    slam = SemanticSlam(cfg)
    dt = 1.0 / rate_hz
    # 半合成回放：机器人保持静止，odom 只有极小随机抖动；无 GT 位姿。
    x = y = yaw = 0.0
    slam.on_odom(Pose2D(0.0, 0.0, 0.0), 0.0)
    observe_ms: list[float] = []
    total_obs = 0
    matched = created = dynamic = rejected = 0
    for j, objects in enumerate(frames):
        t = (j + 1) * dt
        x += float(rng.normal(0.0, 0.0008))
        y += float(rng.normal(0.0, 0.0008))
        yaw = _wrap(yaw + float(rng.normal(0.0, 0.0004)))
        slam.on_odom(Pose2D(x, y, yaw), t)
        total_obs += len(objects)
        t0 = time.perf_counter()
        res = slam.observe(objects, t)
        observe_ms.append((time.perf_counter() - t0) * 1000.0)
        matched += int(getattr(res, "matched", 0))
        created += int(getattr(res, "created", 0))
        dynamic += int(getattr(res, "dynamic", 0))
        rejected += int(getattr(res, "rejected", 0))
    est = list(slam.landmarks)
    grid = slam.grid()
    occ = np.asarray(grid.occupancy())
    return {
        "mode": "replay",
        "has_ground_truth": False,
        "source": str(path),
        "frames": len(frames),
        "rate_hz": rate_hz,
        "seed": seed,
        "observations": total_obs,
        "matched": matched,
        "created": created,
        "dynamic_events": dynamic,
        "rejected": rejected,
        "landmarks": {
            "total": len(est),
            "static": sum(1 for lm in est if lm.status == "static"),
            "tentative": sum(1 for lm in est if lm.status == "tentative"),
            "dynamic": sum(1 for lm in est if lm.status == "dynamic"),
        },
        "grid": {
            "width": int(grid.width), "height": int(grid.height),
            "occupied": int(np.count_nonzero(occ == 100)),
            "free": int(np.count_nonzero(occ == 0)),
            "unknown": int(np.count_nonzero(occ == -1)),
        },
        "observe_ms": _timing_summary(observe_ms),
        "stats": slam.stats.to_dict(),
        "note": "半合成回放（机器人静止 + 微小 odom 抖动，真实检测流）；无 GT 位姿，不报告 ATE。",
    }


# ---------------------------------------------------------------------------
# 报告
# ---------------------------------------------------------------------------
def format_report(result: dict[str, Any]) -> str:
    lines: list[str] = []
    if result["mode"] == "synthetic":
        cfg = result["config"]
        lines.append("== 语义 SLAM 合成场景评估 ==")
        lines.append(
            f"seed={result['seed']} steps={cfg['steps']} ({cfg['steps'] * DT:.1f}s) "
            f"imu={cfg['imu_rate_hz']:.0f}Hz bias_z={cfg['imu_bias_z']} "
            f"odom_yaw_scale={cfg['odom_yaw_scale']} dynamic_speed={cfg['dynamic_speed']} m/s"
        )
        lines.append(f"静态 GT 路标: {result['landmark_gt']['count']} 个，类别 {result['landmark_gt']['classes']}")
        lines.append("")
        header = f"{'配置':<14}{'ATE RMSE':>11}{'ATE max':>10}{'终点误差':>10}{'航向 RMSE':>12}{'航向终点':>10}"
        lines.append(header)
        rows = [
            ("raw odom", result["odom_only"]),
            ("SLAM(odom)", result["slam_odom"]["pose"]),
            ("SLAM+IMU", result["slam_imu"]["pose"]),
        ]
        for name, m in rows:
            lines.append(
                f"{name:<14}{m['ate_rmse_m']:>9.3f}m{m['ate_max_m']:>8.3f}m"
                f"{m['final_pos_err_m']:>8.3f}m{m['heading_rmse_deg']:>10.2f}°{m['heading_final_deg']:>8.2f}°"
            )
        imp = result["improvement"]
        lines.append(
            f"ATE 降低: SLAM(odom) {imp['ate_rmse_pct_slam_odom']:+.1f}% | "
            f"SLAM+IMU {imp['ate_rmse_pct_slam_imu']:+.1f}% ; "
            f"航向 RMSE 降低: SLAM(odom) {imp['heading_rmse_pct_slam_odom']:+.1f}% | "
            f"SLAM+IMU {imp['heading_rmse_pct_slam_imu']:+.1f}%"
        )
        lines.append("")
        for key, label in (("slam_odom", "SLAM(odom)"), ("slam_imu", "SLAM+IMU")):
            lm = result[key]["landmarks"]
            st = result[key]["stats"]
            tm = result[key]["observe_ms"]
            lines.append(
                f"{label}: 路标 static={lm['static']} tentative={lm['tentative']} dynamic={lm['dynamic']} "
                f"matched_gt={lm['matched_gt']}/{lm['gt_count']} 路标 RMSE={lm['landmark_rmse_m']:.3f}m "
                f"假静态={lm['false_positive_static']}"
            )
            lines.append(
                f"  observe: n={tm['count']} p50={tm['p50']:.3f}ms p95={tm['p95']:.3f}ms "
                f"mean={tm['mean']:.3f}ms | stats: obs={st.get('observations')} matched={st.get('matched')} "
                f"created={st.get('created')} dynamic={st.get('dynamic')} rejected={st.get('rejected')}"
            )
        lines.append(f"总评估耗时: {result['elapsed_s']}s")
    else:
        lines.append("== 语义 SLAM 半合成回放（真实 objects.jsonl）==")
        lines.append(
            f"source={result['source']} frames={result['frames']} rate={result['rate_hz']}Hz "
            f"observations={result['observations']}"
        )
        lines.append(
            f"matched={result['matched']} created={result['created']} "
            f"dynamic_events={result['dynamic_events']} rejected={result['rejected']}"
        )
        lm = result["landmarks"]
        lines.append(
            f"landmarks: total={lm['total']} static={lm['static']} tentative={lm['tentative']} dynamic={lm['dynamic']}"
        )
        g = result["grid"]
        lines.append(f"grid: {g['width']}x{g['height']} occupied={g['occupied']} free={g['free']} unknown={g['unknown']}")
        tm = result["observe_ms"]
        lines.append(
            f"observe: n={tm['count']} p50={tm['p50']:.3f}ms p95={tm['p95']:.3f}ms mean={tm['mean']:.3f}ms"
        )
        lines.append(f"注意: {result['note']}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="语义 SLAM + IMU 合成评估 / 真实 objects.jsonl 半合成回放")
    ap.add_argument("--mode", choices=("synthetic", "replay"), default="synthetic")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=500, help="合成模式步数（20 Hz/步）")
    ap.add_argument("--imu-bias-z", type=float, default=0.008)
    ap.add_argument("--odom-yaw-scale", type=float, default=1.03)
    ap.add_argument("--no-dynamic", action="store_true", help="合成场景关闭动态行人")
    ap.add_argument("--replay-objects", default=None, help="回放模式 objects.jsonl 路径")
    ap.add_argument("--max-lines", type=int, default=300, help="回放模式最多读取帧数")
    ap.add_argument("--out", default=None, help="JSON 输出路径")
    ap.add_argument("--json", action="store_true", help="只把 JSON 打印到 stdout")
    return ap.parse_args(argv)


def validate_args(args: argparse.Namespace) -> None:
    if args.mode == "synthetic":
        if isinstance(args.steps, bool) or not isinstance(args.steps, int) or args.steps < 20:
            raise ValueError("--steps 必须是 >= 20 的整数")
        if not math.isfinite(args.imu_bias_z):
            raise ValueError("--imu-bias-z 必须是有限数")
        if not math.isfinite(args.odom_yaw_scale) or args.odom_yaw_scale <= 0:
            raise ValueError("--odom-yaw-scale 必须是有限正数")
    else:
        if not args.replay_objects:
            raise ValueError("replay 模式需要 --replay-objects PATH")
        if isinstance(args.max_lines, bool) or not isinstance(args.max_lines, int) or args.max_lines < 1:
            raise ValueError("--max-lines 必须是 >= 1 的整数")
    if args.out is not None and not str(args.out).strip():
        raise ValueError("--out 不能为空")


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    try:
        validate_args(args)
    except ValueError as exc:
        print(f"[eval_semantic_slam] 参数错误: {exc}", file=sys.stderr)
        return 2
    try:
        if args.mode == "synthetic":
            result = run_synthetic(
                seed=args.seed, steps=args.steps, dynamic=not args.no_dynamic,
                imu_bias_z=args.imu_bias_z, odom_yaw_scale=args.odom_yaw_scale,
            )
        else:
            result = run_replay(
                args.replay_objects, seed=args.seed, max_lines=args.max_lines,
            )
    except (OSError, ValueError) as exc:
        print(f"[eval_semantic_slam] 失败: {exc}", file=sys.stderr)
        return 2
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_path.with_name(out_path.name + ".tmp")
        tmp.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        tmp.replace(out_path)
    if args.json:
        print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    else:
        print(format_report(result))
        if args.out:
            print(f"JSON 已写入: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
