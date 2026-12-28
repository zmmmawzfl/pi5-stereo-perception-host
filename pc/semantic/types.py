"""Semantic SLAM 核心数据类型与纯 2D 几何工具（纯 Python + numpy）。

本模块只包含不可变 / 轻量数据结构与数学辅助函数，不依赖 ROS、OpenCV 或 scipy。
"""
from __future__ import annotations

import base64
import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Sequence

import numpy as np

TWO_PI = 2.0 * math.pi


def wrap_angle(angle: float) -> float:
    """把弧度角规整到 ``[-pi, pi)``。"""
    a = math.fmod(float(angle) + math.pi, TWO_PI)
    if a < 0.0:
        a += TWO_PI
    return a - math.pi


def finite_float(value: Any, name: str = "value") -> float:
    """校验并转换为有限 float；bool 不算数值。"""
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} 必须是数值")
    if not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} 必须是数值")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} 必须是有限数值")
    return out


def _json_float(value: Any, default: float = 0.0, ndigits: int = 6) -> float:
    """把数值规整为 JSON 可序列化（allow_nan=False）的有限 float。"""
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(out):
        return default
    return round(out, ndigits)


@dataclass(frozen=True)
class Pose2D:
    """2D 位姿 (x, y, yaw[rad])；允许构造非有限值，由调用方决定是否校验。"""

    x: float = 0.0
    y: float = 0.0
    yaw: float = 0.0

    def to_dict(self) -> dict[str, float]:
        return {
            "x": _json_float(self.x),
            "y": _json_float(self.y),
            "yaw": _json_float(self.yaw),
        }


def compose_pose(a: Pose2D, b: Pose2D) -> Pose2D:
    """组合位姿 ``a ∘ b``（先 b 后 a，SE(2) 乘法）。"""
    c, s = math.cos(a.yaw), math.sin(a.yaw)
    return Pose2D(
        a.x + c * b.x - s * b.y,
        a.y + s * b.x + c * b.y,
        wrap_angle(a.yaw + b.yaw),
    )


def inverse_pose(p: Pose2D) -> Pose2D:
    """SE(2) 逆。"""
    c, s = math.cos(p.yaw), math.sin(p.yaw)
    return Pose2D(
        -(c * p.x + s * p.y),
        -(-s * p.x + c * p.y),
        wrap_angle(-p.yaw),
    )


def relative_pose(a: Pose2D, b: Pose2D) -> Pose2D:
    """``a`` 坐标系下 ``b`` 的相对位姿 ``a^{-1} ∘ b``。"""
    return compose_pose(inverse_pose(a), b)


def _opt_float(obj: Mapping[str, Any], key: str, default: float = 0.0) -> float:
    raw = obj.get(key, None)
    if raw is None:
        return float(default)
    return finite_float(raw, key)


@dataclass(frozen=True)
class ObjectObservation:
    """单帧语义物体观测。

    ``center_3d`` 为 camera_left_optical 系坐标（X 右 / Y 下 / Z 前，单位 m），
    即 ``/stereo/objects`` 中 objects 项的约定。
    """

    class_name: str
    center_3d: tuple[float, float, float]
    confidence: float = 0.0
    reliable: bool = True
    depth_m: float = 0.0
    depth_mad_m: float = 0.0
    bbox_xyxy: Optional[tuple[float, float, float, float]] = None

    @staticmethod
    def from_json(obj: Mapping[str, Any]) -> "ObjectObservation":
        """解析 /stereo/objects 的单个对象字典；字段缺失/非法抛 ValueError。

        兼容 ``class`` 与 ``class_name`` 两种类别键；``confidence`` 缺省 0.0，
        ``reliable`` 缺省 True，``depth_m``/``depth_mad_m`` 缺省 0.0。
        """
        if not isinstance(obj, Mapping):
            raise ValueError("对象观测必须是映射")
        raw_class = obj.get("class_name", obj.get("class"))
        if not isinstance(raw_class, str) or not raw_class.strip():
            raise ValueError("对象观测缺少有效的 class / class_name")
        center = obj.get("center_3d")
        if (isinstance(center, (str, bytes, bytearray))
                or not isinstance(center, Sequence) or len(center) != 3):
            raise ValueError("center_3d 必须是长度 3 的数值序列")
        center3 = (
            finite_float(center[0], "center_3d[0]"),
            finite_float(center[1], "center_3d[1]"),
            finite_float(center[2], "center_3d[2]"),
        )
        confidence = _opt_float(obj, "confidence", 0.0)
        reliable_raw = obj.get("reliable", True)
        if isinstance(reliable_raw, bool):
            reliable = reliable_raw
        elif isinstance(reliable_raw, (int, np.integer)) and int(reliable_raw) in (0, 1):
            reliable = bool(reliable_raw)
        else:
            raise ValueError("reliable 必须是布尔值")
        depth = _opt_float(obj, "depth_m", 0.0)
        mad = _opt_float(obj, "depth_mad_m", 0.0)
        bbox_raw = obj.get("bbox_xyxy", obj.get("bbox"))
        bbox: Optional[tuple[float, float, float, float]] = None
        if bbox_raw is not None:
            if (isinstance(bbox_raw, (str, bytes, bytearray))
                    or not isinstance(bbox_raw, Sequence) or len(bbox_raw) != 4):
                raise ValueError("bbox_xyxy 必须是长度 4 的数值序列")
            bbox = (
                finite_float(bbox_raw[0], "bbox_xyxy[0]"),
                finite_float(bbox_raw[1], "bbox_xyxy[1]"),
                finite_float(bbox_raw[2], "bbox_xyxy[2]"),
                finite_float(bbox_raw[3], "bbox_xyxy[3]"),
            )
        return ObjectObservation(
            class_name=raw_class.strip(),
            center_3d=center3,
            confidence=confidence,
            reliable=reliable,
            depth_m=depth,
            depth_mad_m=mad,
            bbox_xyxy=bbox,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "class_name": self.class_name,
            "center_3d": [float(v) for v in self.center_3d],
            "confidence": float(self.confidence),
            "reliable": bool(self.reliable),
            "depth_m": float(self.depth_m),
            "depth_mad_m": float(self.depth_mad_m),
            "bbox_xyxy": None if self.bbox_xyxy is None else [float(v) for v in self.bbox_xyxy],
        }


@dataclass
class Landmark:
    """语义路标。``status`` ∈ {"tentative", "static", "dynamic"}。"""

    id: int
    class_name: str
    x: float
    y: float
    z: float = 0.0
    observations: int = 1
    confidence: float = 0.0
    first_seen_s: float = 0.0
    last_seen_s: float = 0.0
    status: str = "tentative"
    sigma_m: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        # 同时给出 ``class``（ROS 节点/旧工具约定）与 ``class_name``。
        return {
            "id": int(self.id),
            "class": self.class_name,
            "class_name": self.class_name,
            "x": _json_float(self.x),
            "y": _json_float(self.y),
            "z": _json_float(self.z),
            "observations": int(self.observations),
            "confidence": _json_float(self.confidence),
            "first_seen_s": _json_float(self.first_seen_s),
            "last_seen_s": _json_float(self.last_seen_s),
            "status": self.status,
            "sigma_m": _json_float(self.sigma_m),
        }


@dataclass
class SlamStats:
    """SLAM 计数器与耗时。"""

    odom_updates: int = 0
    imu_samples: int = 0
    observations: int = 0
    matched: int = 0
    created: int = 0
    dynamic: int = 0
    rejected: int = 0
    last_update_ms: float = 0.0
    total_ms: float = 0.0
    imu_bias_z: float = 0.0
    imu_bias: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "odom_updates": int(self.odom_updates),
            "imu_samples": int(self.imu_samples),
            "observations": int(self.observations),
            "matched": int(self.matched),
            "created": int(self.created),
            "dynamic": int(self.dynamic),
            "rejected": int(self.rejected),
            "last_update_ms": _json_float(self.last_update_ms, ndigits=4),
            "total_ms": _json_float(self.total_ms, ndigits=4),
            "imu_bias_z": _json_float(self.imu_bias_z),
            "imu_bias": [_json_float(v) for v in self.imu_bias],
        }


@dataclass
class ObservationResult:
    """单次 ``observe()`` 的结果；``pose_correction`` 为 map 位姿修正 (dx, dy, dyaw)。"""

    matched: int = 0
    created: int = 0
    dynamic: int = 0
    rejected: int = 0
    pose_correction: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "matched": int(self.matched),
            "created": int(self.created),
            "dynamic": int(self.dynamic),
            "rejected": int(self.rejected),
            "pose_correction": [float(v) for v in self.pose_correction],
        }


@dataclass
class SemanticGrid:
    """2D 语义类别栅格 + 占用栅格转换。

    ``data`` 形状 ``(height, width)``、dtype ``int16``：背景 -1（未知），
    路标圆盘写类别 id = ``1 + class_names.index(class_name)``。
    栅格单元 ``(row, col)`` 中心位于 ``(origin_x + (col+0.5)*resolution,
    origin_y + (row+0.5)*resolution)``，与 nav_msgs/OccupancyGrid 行主序一致。
    """

    resolution: float
    width: int
    height: int
    origin_x: float
    origin_y: float
    data: np.ndarray
    class_names: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        self.resolution = float(self.resolution)
        self.width = int(self.width)
        self.height = int(self.height)
        self.origin_x = float(self.origin_x)
        self.origin_y = float(self.origin_y)
        if not (math.isfinite(self.resolution) and self.resolution > 0.0):
            raise ValueError("resolution 必须是有限正数")
        if self.width <= 0 or self.height <= 0:
            raise ValueError("width/height 必须为正整数")
        arr = np.asarray(self.data)
        if arr.ndim != 2 or arr.shape != (self.height, self.width):
            raise ValueError(
                f"data 形状 {arr.shape} 与栅格 ({self.height}, {self.width}) 不一致")
        self.data = np.ascontiguousarray(arr.astype(np.int16, copy=False))
        self.class_names = tuple(str(name) for name in self.class_names)

    def occupancy(self) -> np.ndarray:
        """返回 ``int8`` 占用数组：-1 未知 / 0 空闲 / 100 占据（路标圆盘）。"""
        data = self.data
        out = np.full(data.shape, -1, dtype=np.int8)
        out[data == 0] = 0
        out[data > 0] = 100
        return out

    def class_id(self, class_name: str) -> int:
        """类别名 -> 栅格 id（1 起）；未登记返回 -1。"""
        try:
            return 1 + self.class_names.index(class_name)
        except ValueError:
            return -1

    def to_dict(self, include_data: bool = False) -> dict[str, Any]:
        """JSON 可序列化摘要；``include_data=True`` 时附带 base64(int16 little-endian)。"""
        payload: dict[str, Any] = {
            "resolution": self.resolution,
            "width": self.width,
            "height": self.height,
            "origin_x": self.origin_x,
            "origin_y": self.origin_y,
            "class_names": list(self.class_names),
            "data_shape": [self.height, self.width],
            "data_dtype": "int16",
            "data_encoding": "base64-int16-le",
        }
        if include_data:
            raw = self.data.astype("<i2", copy=False).tobytes()
            payload["data_b64"] = base64.b64encode(raw).decode("ascii")
        return payload


@dataclass
class SlamConfig:
    """语义 EKF-SLAM 配置（字段与默认值见设计文档）。"""

    # 外参：camera_left -> base_link（Rz(yaw)·Ry(pitch)·Rx(roll) + t）
    camera_x: float = 0.0
    camera_y: float = 0.0
    camera_z: float = 0.0
    camera_yaw: float = 0.0
    camera_pitch: float = 0.0
    camera_roll: float = 0.0
    # 里程计噪声模型
    odom_xy_std: float = 0.01
    odom_yaw_std: float = 0.005
    odom_dist_std_rel: float = 0.02
    odom_yaw_std_rel: float = 0.02
    # IMU 偏航融合
    use_imu: bool = True
    imu_axis: str = "z"
    imu_sign: float = 1.0
    imu_yaw_weight: float = 0.7
    imu_yaw_std: float = 0.002
    imu_bias_auto: bool = True
    imu_static_rate: float = 0.02
    imu_bias_tau_s: float = 5.0
    # 观测模型
    only_reliable: bool = True
    min_confidence: float = 0.2
    max_range_m: float = 6.0
    depth_std_m: float = 0.04
    lateral_rel_std: float = 0.05
    min_sigma_m: float = 0.02
    # 数据关联
    class_match: bool = True
    gate_chi2: float = 9.21
    max_assoc_dist_m: float = 0.8
    # 动态物体
    dynamic_residual_m: float = 0.25
    dynamic_confirm: int = 2
    # 路标与栅格
    min_observations_static: int = 2
    landmark_radius_m: float = 0.15
    grid_resolution_m: float = 0.05
    grid_size_m: float = 12.0
    grid_origin_x: float = -6.0
    grid_origin_y: float = -6.0
    max_landmarks: int = 256

    def __post_init__(self) -> None:
        if self.imu_axis not in ("x", "y", "z"):
            raise ValueError("imu_axis 必须是 x/y/z")
        if not (math.isfinite(self.imu_sign) and self.imu_sign != 0.0):
            raise ValueError("imu_sign 必须是非零有限数")
        if not (math.isfinite(self.grid_resolution_m) and self.grid_resolution_m > 0.0):
            raise ValueError("grid_resolution_m 必须是有限正数")
        if not (math.isfinite(self.grid_size_m) and self.grid_size_m > 0.0):
            raise ValueError("grid_size_m 必须是有限正数")
        if int(self.max_landmarks) < 0:
            raise ValueError("max_landmarks 不能为负")
        if int(self.dynamic_confirm) < 1:
            raise ValueError("dynamic_confirm 必须 >= 1")

    def to_dict(self) -> dict[str, Any]:
        return {
            "camera_x": self.camera_x,
            "camera_y": self.camera_y,
            "camera_z": self.camera_z,
            "camera_yaw": self.camera_yaw,
            "camera_pitch": self.camera_pitch,
            "camera_roll": self.camera_roll,
            "odom_xy_std": self.odom_xy_std,
            "odom_yaw_std": self.odom_yaw_std,
            "odom_dist_std_rel": self.odom_dist_std_rel,
            "odom_yaw_std_rel": self.odom_yaw_std_rel,
            "use_imu": self.use_imu,
            "imu_axis": self.imu_axis,
            "imu_sign": self.imu_sign,
            "imu_yaw_weight": self.imu_yaw_weight,
            "imu_yaw_std": self.imu_yaw_std,
            "imu_bias_auto": self.imu_bias_auto,
            "imu_static_rate": self.imu_static_rate,
            "imu_bias_tau_s": self.imu_bias_tau_s,
            "only_reliable": self.only_reliable,
            "min_confidence": self.min_confidence,
            "max_range_m": self.max_range_m,
            "depth_std_m": self.depth_std_m,
            "lateral_rel_std": self.lateral_rel_std,
            "min_sigma_m": self.min_sigma_m,
            "class_match": self.class_match,
            "gate_chi2": self.gate_chi2,
            "max_assoc_dist_m": self.max_assoc_dist_m,
            "dynamic_residual_m": self.dynamic_residual_m,
            "dynamic_confirm": self.dynamic_confirm,
            "min_observations_static": self.min_observations_static,
            "landmark_radius_m": self.landmark_radius_m,
            "grid_resolution_m": self.grid_resolution_m,
            "grid_size_m": self.grid_size_m,
            "grid_origin_x": self.grid_origin_x,
            "grid_origin_y": self.grid_origin_y,
            "max_landmarks": self.max_landmarks,
        }


__all__ = [
    "Pose2D",
    "SlamConfig",
    "ObjectObservation",
    "Landmark",
    "SlamStats",
    "ObservationResult",
    "SemanticGrid",
    "wrap_angle",
    "finite_float",
    "compose_pose",
    "inverse_pose",
    "relative_pose",
]
