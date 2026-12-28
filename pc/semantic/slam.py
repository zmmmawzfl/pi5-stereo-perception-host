"""2D EKF-SLAM：语义路标、IMU 偏航融合、动态物体剔除（纯 numpy）。

状态向量 ``[x, y, yaw, lx_1, ly_1, ..., lx_N, ly_N]``，维护完整协方差矩阵；
预测用 odom 相对运动，观测模型为 ``b = R(-yaw) * (L - p)``（base 系观测），
更新采用 Joseph 形式并做对称化。
"""
from __future__ import annotations

import math
import time
from dataclasses import replace
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np

from .grid import build_semantic_grid
from .imu import ImuYawIntegrator
from .types import (
    Landmark,
    ObjectObservation,
    ObservationResult,
    Pose2D,
    SemanticGrid,
    SlamConfig,
    SlamStats,
    finite_float,
    wrap_angle,
)

__all__ = ["SemanticSlam", "optical_to_base", "camera_rotation", "predict_measurement"]


def camera_rotation(yaw: float = 0.0, pitch: float = 0.0, roll: float = 0.0) -> np.ndarray:
    """Rz(yaw) · Ry(pitch) · Rx(roll)，与相机外参欧拉角顺序一致。"""
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cr, sr = math.cos(roll), math.sin(roll)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    return rz @ ry @ rx


def optical_to_base(center_3d: Sequence[float], config: SlamConfig) -> tuple[float, float, float]:
    """camera_left_optical (X 右/Y 下/Z 前) -> base_link 坐标。

    先转 camera_left 系 ``(z_o, -x_o, -y_o)``，再按外参
    ``Rz(camera_yaw)·Ry(camera_pitch)·Rx(camera_roll) + t`` 变换到 base。
    """
    x_o, y_o, z_o = (finite_float(center_3d[i], "center_3d") for i in range(3))
    p_cam = np.array([z_o, -x_o, -y_o], dtype=float)
    rot = camera_rotation(config.camera_yaw, config.camera_pitch, config.camera_roll)
    p_base = rot @ p_cam + np.array([config.camera_x, config.camera_y, config.camera_z], dtype=float)
    return float(p_base[0]), float(p_base[1]), float(p_base[2])


def predict_measurement(pose: Pose2D, landmark_xy: Sequence[float],
                        bias_xy: Sequence[float] = (0.5, 0.0)) -> tuple[float, float]:
    """base 系观测预测 ``h = R(-yaw) * (L - p)``（不依赖 EKF 内部状态）。

    ``bias_xy`` 仅为兼容旧调用保留（当前实现不使用）；结果不含观测偏置。
    """
    c, s = math.cos(pose.yaw), math.sin(pose.yaw)
    dx = float(landmark_xy[0]) - pose.x
    dy = float(landmark_xy[1]) - pose.y
    return c * dx + s * dy, -s * dx + c * dy


def _inv2(s: np.ndarray) -> np.ndarray:
    """2x2 对称正定矩阵解析求逆（带退化保护）。"""
    a = float(s[0, 0])
    b = float(s[0, 1])
    c = float(s[1, 0])
    d = float(s[1, 1])
    det = a * d - b * c
    if not math.isfinite(det) or abs(det) < 1e-15:
        a += 1e-9
        d += 1e-9
        det = a * d - b * c
        if not math.isfinite(det) or abs(det) < 1e-18:
            return np.linalg.pinv(s)
    return np.array([[d, -b], [-c, a]], dtype=float) / det


def _rot2(theta: float) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, -s], [s, c]], dtype=float)


class SemanticSlam:
    """2D EKF-SLAM（语义路标）。非线程安全；节点在单线程 executor 中访问。"""

    def __init__(self, config: Optional[SlamConfig] = None, *,
                 clock: Optional[Callable[[], float]] = None) -> None:
        if config is None:
            config = SlamConfig()
        if not isinstance(config, SlamConfig):
            raise TypeError("config 必须是 SlamConfig")
        self.config = config
        self._clock = clock if clock is not None else time.monotonic
        self._R_cam = camera_rotation(config.camera_yaw, config.camera_pitch, config.camera_roll)
        self._t_cam = np.array([config.camera_x, config.camera_y, config.camera_z], dtype=float)
        self.reset()

    # ------------------------------------------------------------------ 生命周期
    def reset(self) -> None:
        """清空地图/位姿/统计，回到未初始化状态（等同新实例）。"""
        self._initialized = False
        self._pose = Pose2D()
        self._odom_pose = Pose2D()
        self._map_to_odom = Pose2D()
        self._state = np.zeros(3, dtype=float)
        self._P = self._initial_pose_cov()
        self._landmarks: list[Landmark] = []
        self._big_counts: list[int] = []
        self._class_order: list[str] = []
        self._next_id = 1
        self._stats = SlamStats()
        self._imu = ImuYawIntegrator(
            axis=self.config.imu_axis,
            sign=self.config.imu_sign,
            bias_auto=self.config.imu_bias_auto,
            static_rate=self.config.imu_static_rate,
            bias_tau_s=self.config.imu_bias_tau_s,
        )
        self._sync_imu_bias()

    def _initial_pose_cov(self) -> np.ndarray:
        cfg = self.config
        sx = max(float(cfg.odom_xy_std), 1e-4)
        syaw = max(float(cfg.odom_yaw_std), 1e-4)
        return np.diag([sx * sx, sx * sx, syaw * syaw]).astype(float)

    # ------------------------------------------------------------------ 只读属性
    @property
    def pose(self) -> Pose2D:
        """当前 map 系位姿估计。"""
        return self._pose

    @property
    def odom_pose(self) -> Pose2D:
        """最近一次 odom 位姿。"""
        return self._odom_pose

    @property
    def map_to_odom(self) -> Pose2D:
        """``T_map_odom = T_map_base ∘ T_odom_base^{-1}``。"""
        return self._map_to_odom

    @property
    def landmarks(self) -> tuple[Landmark, ...]:
        """当前路标副本元组（修改返回值不影响内部状态）。"""
        return tuple(replace(lm) for lm in self._landmarks)

    @property
    def class_names(self) -> tuple[str, ...]:
        """已见类别名（首次出现顺序，决定栅格类别 id）。"""
        return tuple(self._class_order)

    @property
    def stats(self) -> SlamStats:
        """统计副本。"""
        st = self._stats
        return replace(st, imu_bias=tuple(st.imu_bias))

    # ------------------------------------------------------------------ 里程计与 IMU
    def on_odom(self, pose: Pose2D, stamp_s: Optional[float] = None) -> None:
        """输入里程计位姿；首次调用把 map 系对齐到该 odom 位姿。"""
        if not isinstance(pose, Pose2D):
            raise TypeError("pose 必须是 Pose2D")
        x = finite_float(pose.x, "odom.x")
        y = finite_float(pose.y, "odom.y")
        yaw = wrap_angle(finite_float(pose.yaw, "odom.yaw"))
        stamp = None if stamp_s is None else finite_float(stamp_s, "stamp_s")
        cfg = self.config
        if not self._initialized:
            self._initialized = True
            self._odom_pose = Pose2D(x, y, yaw)
            self._pose = Pose2D(x, y, yaw)
            self._state = np.zeros(3, dtype=float)
            self._state[:3] = (x, y, yaw)
            self._P = self._initial_pose_cov()
            self._imu.consume_yaw()
            self._update_map_to_odom()
            self._stats.odom_updates += 1
            return
        prev = self._odom_pose
        dyaw_odom = wrap_angle(yaw - prev.yaw)
        dx_w = x - prev.x
        dy_w = y - prev.y
        c0, s0 = math.cos(prev.yaw), math.sin(prev.yaw)
        dx = c0 * dx_w + s0 * dy_w
        dy = -s0 * dx_w + c0 * dy_w
        dist = math.hypot(dx, dy)
        sigma_odom_yaw = cfg.odom_yaw_std + cfg.odom_yaw_std_rel * abs(dyaw_odom)
        use_imu = bool(cfg.use_imu)
        dyaw_imu, imu_ok, imu_dt = self._imu.consume_yaw() if use_imu else (0.0, False, 0.0)
        w = min(1.0, max(0.0, float(cfg.imu_yaw_weight)))
        if use_imu and imu_ok and w > 0.0:
            dyaw = (1.0 - w) * dyaw_odom + w * dyaw_imu
            sigma_imu_yaw = float(cfg.imu_yaw_std) * math.sqrt(max(float(imu_dt), 1e-9))
            # 偏航过程噪声下限：IMU 融合仍混入 (1-w) 的里程计分量（其偏置/漂移未建模），
            # 若完全按白噪声建模会使滤波器过度自信、路标对航向的修正权重过小。
            sigma_yaw = max(math.hypot((1.0 - w) * sigma_odom_yaw, w * sigma_imu_yaw),
                            0.5 * sigma_odom_yaw)
        else:
            dyaw = dyaw_odom
            sigma_yaw = sigma_odom_yaw
        sigma_xy = cfg.odom_xy_std + cfg.odom_dist_std_rel * dist
        # 位姿均值传播
        c, s = math.cos(self._pose.yaw), math.sin(self._pose.yaw)
        nx = self._pose.x + c * dx - s * dy
        ny = self._pose.y + s * dx + c * dy
        nyaw = wrap_angle(self._pose.yaw + dyaw)
        # 协方差传播 P <- G P G^T + Q
        G = np.eye(self._state.shape[0], dtype=float)
        G[0, 2] = -s * dx - c * dy
        G[1, 2] = c * dx - s * dy
        self._state[:3] = (nx, ny, nyaw)
        self._P = G @ self._P @ G.T
        self._P[0, 0] += sigma_xy * sigma_xy
        self._P[1, 1] += sigma_xy * sigma_xy
        self._P[2, 2] += sigma_yaw * sigma_yaw
        self._symmetrize()
        self._odom_pose = Pose2D(x, y, yaw)
        self._pose = Pose2D(nx, ny, nyaw)
        self._update_map_to_odom()
        self._stats.odom_updates += 1

    def on_imu(self, gyro: Sequence[float], stamp_s: Optional[float] = None,
               accel: Optional[Sequence[float]] = None) -> None:
        """输入一帧 IMU（gyro rad/s，可选 accel）；非有限值抛 ValueError。"""
        pilot = bool(self.config.use_imu)
        if not pilot:
            return
        if (isinstance(gyro, (str, bytes, bytearray))
                or not isinstance(gyro, Sequence) or len(gyro) != 3):
            raise ValueError("gyro 必须是长度 3 的数值序列")
        for i in range(3):
            finite_float(gyro[i], f"gyro[{i}]")
        if accel is not None:
            if (isinstance(accel, (str, bytes, bytearray))
                    or not isinstance(accel, Sequence) or len(accel) != 3):
                raise ValueError("accel 必须是长度 3 的数值序列")
            for i in range(3):
                finite_float(accel[i], f"accel[{i}]")
        stamp = finite_float(self._clock() if stamp_s is None else stamp_s, "stamp_s")
        self._imu.update(gyro, stamp)
        self._stats.imu_samples += 1
        self._sync_imu_bias()

    def _sync_imu_bias(self) -> None:
        self._stats.imu_bias = self._imu.bias_vector
        self._stats.imu_bias_z = self._stats.imu_bias[2]

    def _update_map_to_odom(self) -> None:
        yaw = wrap_angle(self._pose.yaw - self._odom_pose.yaw)
        c, s = math.cos(yaw), math.sin(yaw)
        x = self._pose.x - (c * self._odom_pose.x - s * self._odom_pose.y)
        y = self._pose.y - (s * self._odom_pose.x + c * self._odom_pose.y)
        self._map_to_odom = Pose2D(x, y, yaw)

    # ------------------------------------------------------------------ 观测
    def observe(self, objects: Sequence[Any], stamp_s: Optional[float] = None) -> ObservationResult:
        """处理一帧语义观测，返回本次匹配/新建/动态/拒绝计数与位姿修正量。"""
        t_start = time.perf_counter()
        stamp = finite_float(self._clock() if stamp_s is None else stamp_s, "stamp_s")
        if not self._initialized:
            self._ensure_initialized()
        p0 = self._pose
        cfg = self.config
        result = ObservationResult()
        if objects is None:
            obs_list: tuple[Any, ...] = ()
        elif isinstance(objects, (ObjectObservation, Mapping)):
            obs_list = (objects,)
        else:
            obs_list = tuple(objects)
        gate = float(cfg.gate_chi2)
        max_assoc = float(cfg.max_assoc_dist_m)
        dyn_res = float(cfg.dynamic_residual_m)
        max_landmarks = int(cfg.max_landmarks)
        for item in obs_list:
            self._stats.observations += 1
            obs: Optional[ObjectObservation]
            try:
                if isinstance(item, ObjectObservation):
                    obs = item
                elif isinstance(item, Mapping):
                    obs = ObjectObservation.from_json(item)
                else:
                    obs = None
            except (ValueError, TypeError):
                obs = None
            if obs is None:
                result.rejected += 1
                self._stats.rejected += 1
                continue
            parsed = self._parse_observation(obs)
            if parsed is None:
                result.rejected += 1
                self._stats.rejected += 1
                continue
            bx, by, bz, r_base = parsed
            assoc = self._associate(obs.class_name, bx, by, r_base, gate, max_assoc, dyn_res)
            if assoc is None:
                if len(self._landmarks) >= max_landmarks:
                    result.rejected += 1
                    self._stats.rejected += 1
                    continue
                li = self._create_landmark(obs, bx, by, bz, r_base, stamp)
                result.created += 1
                self._stats.created += 1
                continue
            kind, info = assoc
            li, r, hpose, hlm, dist, _d2, dyn_thresh, _sigma_max = info
            lm = self._landmarks[li]
            result.matched += 1
            self._stats.matched += 1
            if kind == "dynamic" or dist > dyn_thresh:
                # 噪声感知大残差：不更新/不拖偏路标，累计 dynamic_confirm 次后标 dynamic。
                self._big_counts[li] += 1
                lm.last_seen_s = stamp
                confirm = max(1, int(cfg.dynamic_confirm))
                if self._big_counts[li] >= confirm and lm.status != "dynamic":
                    lm.status = "dynamic"
                    result.dynamic += 1
                    self._stats.dynamic += 1
                continue
            self._big_counts[li] = 0
            self._update_with_landmark(li, r, hpose, hlm, r_base)
            lm.observations += 1
            lm.last_seen_s = stamp
            lm.confidence = lm.confidence + (float(obs.confidence) - lm.confidence) / lm.observations
            lm.z = lm.z + (bz - lm.z) / lm.observations
            if lm.status == "tentative" and lm.observations >= int(cfg.min_observations_static):
                lm.status = "static"
            lm.sigma_m = self._landmark_sigma(li)
        new_pose = Pose2D(float(self._state[0]), float(self._state[1]), float(self._state[2]))
        self._pose = new_pose
        self._update_map_to_odom()
        result.pose_correction = (
            new_pose.x - p0.x,
            new_pose.y - p0.y,
            wrap_angle(new_pose.yaw - p0.yaw),
        )
        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        self._stats.last_update_ms = elapsed_ms
        self._stats.total_ms += elapsed_ms
        return result

    def _ensure_initialized(self) -> None:
        if self._initialized:
            return
        self._initialized = True
        self._pose = Pose2D()
        self._odom_pose = Pose2D()
        self._state = np.zeros(3, dtype=float)
        self._P = self._initial_pose_cov()
        self._update_map_to_odom()

    def _parse_observation(self, obs: ObjectObservation):
        """过滤 + 外参变换 + 观测噪声；不合格返回 None。"""
        cfg = self.config
        try:
            x_o = finite_float(obs.center_3d[0], "center_3d[0]")
            y_o = finite_float(obs.center_3d[1], "center_3d[1]")
            z_o = finite_float(obs.center_3d[2], "center_3d[2]")
        except (ValueError, TypeError, IndexError):
            return None
        if not isinstance(obs.class_name, str) or not obs.class_name.strip():
            return None
        if cfg.only_reliable and not bool(obs.reliable):
            return None
        try:
            confidence = finite_float(obs.confidence, "confidence")
        except ValueError:
            return None
        if confidence < float(cfg.min_confidence):
            return None
        p_cam = np.array([z_o, -x_o, -y_o], dtype=float)
        p_base = self._R_cam @ p_cam + self._t_cam
        bx, by, bz = float(p_base[0]), float(p_base[1]), float(p_base[2])
        if not (math.isfinite(bx) and math.isfinite(by) and math.isfinite(bz)):
            return None
        if bx <= 0.1:
            return None
        try:
            depth_field = finite_float(obs.depth_m, "depth_m")
        except ValueError:
            return None
        depth = depth_field if depth_field > 0.0 else z_o
        rng = math.sqrt(x_o * x_o + y_o * y_o + z_o * z_o)
        max_range = float(cfg.max_range_m)
        if depth > max_range or rng > max_range or abs(by) > max_range:
            return None
        try:
            mad = finite_float(obs.depth_mad_m, "depth_mad_m")
        except ValueError:
            return None
        long_std = max(float(cfg.min_sigma_m), float(cfg.depth_std_m),
                       mad if mad > 0.0 else 0.0, 1e-6)
        lat_std = max(float(cfg.min_sigma_m),
                       float(cfg.lateral_rel_std) * max(depth, 0.0), 1e-6)
        r_base = np.array([[long_std * long_std, 0.0], [0.0, lat_std * lat_std]], dtype=float)
        return bx, by, bz, r_base

    def _measurement(self, li: int, bx: float, by: float):
        """对候选路标计算预测、残差、雅可比与欧氏距离。"""
        lm = self._landmarks[li]
        c, s = math.cos(self._state[2]), math.sin(self._state[2])
        dx = lm.x - self._state[0]
        dy = lm.y - self._state[1]
        hx = c * dx + s * dy
        hy = -s * dx + c * dy
        r = np.array([bx - hx, by - hy], dtype=float)
        hpose = np.array([[-c, -s, hy], [s, -c, -hx]], dtype=float)
        hlm = np.array([[c, s], [-s, c]], dtype=float)
        dist = math.hypot(r[0], r[1])
        return r, hpose, hlm, dist

    def _associate(self, cls: str, bx: float, by: float, r_base: np.ndarray,
                   gate: float, max_assoc: float, dyn_res: float):
        """数据关联（class + 马氏门限 + 欧氏上限 + 噪声感知动态判定）。

        关联优先级：
        1. 严格匹配：同类、欧氏 <= ``max_assoc_dist_m`` 且马氏 d2 <= ``gate_chi2``（取 d2 最小）；
        2. 稳健回退：严格门限失败但同类**唯一**候选且 dist 未超出统计噪声包络
           （``dist <= max(dynamic_residual_m, 3*sigma_max)``，sigma_max 为新息协方差
           S 最大特征值平方根）——按正常观测更新，避免 1% 离群制造重复路标；
        3. 动态候选：存在 dist 超出噪声包络的同类候选（取最近）→ 返回 ``dynamic``，
           由 observe 计入大残差但不更新路标；
        4. 其余返回 None（新建路标）。

        返回 ``(kind, info)``，其中 ``info = (li, r, hpose, hlm, dist, d2, dyn_thresh, sigma_max)``。
        """
        P = self._P
        class_match = bool(self.config.class_match)
        strict = None  # (d2, info)
        loose: list[tuple] = []
        c = math.cos(float(self._state[2]))
        s = math.sin(float(self._state[2]))
        px = float(self._state[0])
        py = float(self._state[1])
        for li, lm in enumerate(self._landmarks):
            if lm.status == "dynamic":
                continue
            if class_match and lm.class_name != cls:
                continue
            # 先算标量残差与欧氏距离，超门限的候选不构造矩阵。
            dx = lm.x - px
            dy = lm.y - py
            hx = c * dx + s * dy
            hy = -s * dx + c * dy
            r0 = bx - hx
            r1 = by - hy
            dist = math.hypot(r0, r1)
            if dist > max_assoc:
                continue
            r = np.array([r0, r1], dtype=float)
            hpose = np.array([[-c, -s, hy], [s, -c, -hx]], dtype=float)
            hlm = np.array([[c, s], [-s, c]], dtype=float)
            lidx = 3 + 2 * li
            idx = [0, 1, 2, lidx, lidx + 1]
            p_sub = P[idx][:, idx]
            h_sub = np.hstack((hpose, hlm))
            s_mat = h_sub @ p_sub @ h_sub.T + r_base
            s_mat = 0.5 * (s_mat + s_mat.T)
            d2 = float(r @ _inv2(s_mat) @ r)
            # 新息协方差 S 的最大特征值 -> 噪声感知动态阈值（3 sigma）。
            a = float(s_mat[0, 0])
            d = float(s_mat[1, 1])
            off = float(s_mat[0, 1]) + float(s_mat[1, 0])
            tr = a + d
            disc = math.sqrt((a - d) * (a - d) + off * off)
            eig_max = 0.5 * (tr + disc)
            sigma_max = math.sqrt(max(eig_max, 0.0))
            dyn_thresh = max(dyn_res, 3.0 * sigma_max)
            info = (li, r, hpose, hlm, dist, d2, dyn_thresh, sigma_max)
            loose.append(info)
            if d2 <= gate:
                if strict is None or d2 < strict[0]:
                    strict = (d2, info)
        if strict is not None:
            return "update", strict[1]
        # 严格门限全部失败：未超出噪声包络的候选不算动态。
        inside = [info for info in loose if info[4] <= info[6]]
        if len(inside) == 1:
            # 同类唯一候选且残差在噪声包络内：稳健关联并正常更新，避免重复路标。
            return "update", inside[0]
        outside = [info for info in loose if info[4] > info[6]]
        if outside:
            nearest = min(outside, key=lambda info: info[4])
            return "dynamic", nearest
        return None

    def _create_landmark(self, obs: ObjectObservation, bx: float, by: float, bz: float,
                         r_base: np.ndarray, stamp: float) -> int:
        """按当前位姿与观测新建路标并完整增广协方差（保留与位姿/旧路标相关性）。"""
        cfg = self.config
        P = self._P
        d = self._state.shape[0]
        px, py, yaw = float(self._state[0]), float(self._state[1]), float(self._state[2])
        c, s = math.cos(yaw), math.sin(yaw)
        lx = px + c * bx - s * by
        ly = py + s * bx + c * by
        rot2 = _rot2(yaw)
        r_world = rot2 @ r_base @ rot2.T
        g = np.zeros((2, d), dtype=float)
        g[0, 0] = 1.0
        g[1, 1] = 1.0
        g[0, 2] = -s * bx - c * by
        g[1, 2] = c * bx - s * by
        p_aug = np.zeros((d + 2, d + 2), dtype=float)
        p_aug[:d, :d] = P
        p_aug[:d, d:] = P @ g.T
        p_aug[d:, :d] = g @ P
        p_aug[d:, d:] = g @ P @ g.T + r_world
        p_aug = 0.5 * (p_aug + p_aug.T)
        state_new = np.empty(d + 2, dtype=float)
        state_new[:d] = self._state
        state_new[d] = lx
        state_new[d + 1] = ly
        self._state = state_new
        self._P = p_aug
        if obs.class_name not in self._class_order:
            self._class_order.append(obs.class_name)
        lm_id = self._next_id
        self._next_id += 1
        status = "static" if 1 >= int(cfg.min_observations_static) else "tentative"
        cov = p_aug[d:, d:]
        sigma = math.sqrt(max(0.0, 0.5 * (float(cov[0, 0]) + float(cov[1, 1]))))
        lm = Landmark(
            id=lm_id,
            class_name=obs.class_name,
            x=lx,
            y=ly,
            z=bz,
            observations=1,
            confidence=float(obs.confidence),
            first_seen_s=stamp,
            last_seen_s=stamp,
            status=status,
            sigma_m=sigma,
        )
        self._landmarks.append(lm)
        self._big_counts.append(0)
        return len(self._landmarks) - 1

    def _update_with_landmark(self, li: int, r: np.ndarray, hpose: np.ndarray,
                              hlm: np.ndarray, r_base: np.ndarray) -> None:
        """Joseph 形式 EKF 更新（pose + 该路标，其余路标经 P 相关项自动联动）。

        观测雅可比 H 仅 5 列非零（pose 3 列 + 该路标 2 列），故把 Joseph 展开为
        ``AP = (I-KH)P``、``P_new = AP - AP[:,cols] @ U.T + K R K^T``（U=K·H_sub），
        复杂度 O(D^2) 而非 O(D^3)，在 50 路标/20 观测下显著降低 Pi 上耗时。
        """
        lidx = 3 + 2 * li
        cols = [0, 1, 2, lidx, lidx + 1]
        h_sub = np.hstack((hpose, hlm))
        P = self._P
        p_sub = P[cols][:, cols]
        p_ht = P[:, cols] @ h_sub.T
        s_mat = h_sub @ p_sub @ h_sub.T + r_base
        s_mat = 0.5 * (s_mat + s_mat.T)
        k = p_ht @ _inv2(s_mat)
        state = self._state + k @ r
        state[2] = wrap_angle(float(state[2]))
        u = k @ h_sub
        ap = P - u @ P[cols, :]
        p_new = ap - ap[:, cols] @ u.T + (k @ r_base) @ k.T
        self._state = state
        self._P = 0.5 * (p_new + p_new.T)
        lm = self._landmarks[li]
        lm.x = float(state[lidx])
        lm.y = float(state[lidx + 1])

    def _landmark_sigma(self, li: int) -> float:
        lidx = 3 + 2 * li
        cov = self._P[lidx:lidx + 2, lidx:lidx + 2]
        return math.sqrt(max(0.0, 0.5 * (float(cov[0, 0]) + float(cov[1, 1]))))

    def _symmetrize(self) -> None:
        self._P = 0.5 * (self._P + self._P.T)

    # ------------------------------------------------------------------ 输出
    def grid(self) -> SemanticGrid:
        """由非 dynamic 路标生成语义栅格。"""
        return build_semantic_grid(self._landmarks, self.config, self._class_order)

    def snapshot(self) -> dict[str, Any]:
        """JSON 可序列化快照：pose/odom_pose/map_to_odom/landmarks/stats。"""
        return {
            "pose": self._pose.to_dict(),
            "odom_pose": self._odom_pose.to_dict(),
            "map_to_odom": self._map_to_odom.to_dict(),
            "landmarks": [lm.to_dict() for lm in self._landmarks],
            "stats": self._stats.to_dict(),
        }
