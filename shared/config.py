"""配置：YAML/JSON -> 冻结 dataclass，带默认值与校验。

命令行里所有可调参数最终都落到 AppConfig，方便把一次实验的全部参数
写进报告（可复现）。
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Type, TypeVar, get_type_hints

T = TypeVar("T")

_TRUE_STRINGS = frozenset({"true", "1", "yes", "on"})
_FALSE_STRINGS = frozenset({"false", "0", "no", "off"})


def _parse_bool(value: Any, name: str) -> bool:
    """显式解析布尔配置，避免 ``bool("false") is True`` 这类隐式转换。"""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        token = value.strip().lower()
        if token in _TRUE_STRINGS:
            return True
        if token in _FALSE_STRINGS:
            return False
    elif isinstance(value, int) and value in (0, 1):
        return bool(value)
    raise ValueError(f"{name} 必须是布尔值（true/false），当前 {value!r}")


def _as_float(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} 必须是有限数值，当前 {value!r}")
    try:
        out = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} 必须是有限数值，当前 {value!r}") from exc
    if not math.isfinite(out):
        raise ValueError(f"{name} 必须是有限数值，当前 {value!r}")
    return out


def _as_int(value: Any, name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} 必须是整数，当前 {value!r}")
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer():
            raise ValueError(f"{name} 必须是整数，当前 {value!r}")
        return int(value)
    if isinstance(value, str):
        try:
            return int(value.strip())
        except ValueError as exc:
            raise ValueError(f"{name} 必须是整数，当前 {value!r}") from exc
    raise ValueError(f"{name} 必须是整数，当前 {value!r}")


# --------------------------------------------------------------------------- #
# 各子系统配置
# --------------------------------------------------------------------------- #
@dataclass
class CameraConfig:
    width: int = 640
    height: int = 480
    fps: int = 30
    buffer_count: int = 3
    # Pi 端：True = sensor 仍按 width/height 采集，ISP 直接输出 stream 尺寸。
    # Host 不使用该字段，保留是为了两边配置结构一致。
    isp_output: bool = False
    # "auto" 时按平台自动选：有 Picamera2 用真实相机，否则合成
    backend: str = "auto"
    left_index: int = 0
    right_index: int = 1

    def __post_init__(self) -> None:
        self.isp_output = _parse_bool(self.isp_output, "camera.isp_output")


@dataclass
class SyncConfig:
    enabled: bool = True
    kp: float = 0.05
    target_offset_ns: int = 0
    max_step_us: int = 300
    min_frame_us: int = 30_000
    # 必须覆盖相机标称周期：15 fps = 66_667 us。旧值 40_000 会让 15 fps
    # 配置永远卡在 max，P 控制器无法收敛，左右目相位持续漂移。
    max_frame_us: int = 120_000

    def __post_init__(self) -> None:
        self.enabled = _parse_bool(self.enabled, "sync.enabled")


@dataclass
class StreamConfig:
    # "zmq" | "none" | "file"
    transport: str = "zmq"
    endpoint: str = "tcp://0.0.0.0:5555"
    # "jpeg"（默认，低带宽）| "raw_bgr8"（无损，高带宽；用于 640x640/1GbE 评估）
    encoding: str = "jpeg"
    jpeg_quality: int = 90
    # 推流前把画面缩到这个尺寸（0 = 原样）。640×480 档用它省带宽：
    # 1640×1232 jpeg 约 209 KB/帧，640×480 约 50 KB/帧。
    width: int = 0
    height: int = 0
    # 无损帧旁路（用于压缩伪影量化）
    raw_max_pairs: int = 0
    h264_bitrate_kbps: int = 2500

    def __post_init__(self) -> None:
        self.encoding = str(self.encoding).lower()
        if self.encoding not in ("jpeg", "raw_bgr8"):
            raise ValueError(
                f"stream.encoding={self.encoding!r} 不支持；可选 jpeg/raw_bgr8"
            )
        if not 1 <= int(self.jpeg_quality) <= 100:
            raise ValueError("stream.jpeg_quality 必须在 1..100")
        self.width = int(self.width)
        self.height = int(self.height)
        if (self.width == 0) != (self.height == 0):
            raise ValueError("stream.width / stream.height 要么都设，要么都为 0（原样推流）")
        if self.width < 0 or self.height < 0:
            raise ValueError("stream.width / stream.height 不能为负")


@dataclass
class CalibConfig:
    pattern_cols: int = 9
    pattern_rows: int = 6
    square_mm: float = 30.0
    min_views: int = 10
    clahe: bool = False
    calib_path: str = "data/calib/stereo_calib.npz"

    def __post_init__(self) -> None:
        self.clahe = _parse_bool(self.clahe, "calib.clahe")


@dataclass
class SgbmConfig:
    min_disparity: int = 0
    # 64/96 是实时主线的推荐档位；128 留给近距离/高精度离线场景
    num_disparities: int = 96
    block_size: int = 5
    # 0 = 按 block_size 自动取 8*bs^2 / 32*bs^2；改块大小时不会留下旧惩罚
    p1: int = 0
    p2: int = 0
    uniqueness_ratio: int = 10
    speckle_window_size: int = 150
    speckle_range: int = 2
    disp12_max_diff: int = 1
    mode: str = "sgbm_3way"
    lr_max_diff: float = 1.0
    texture_threshold: float = 6.0
    # 融合阶段是否再按「局部纹理」卡一道门。SGBM 本身不用 texture_threshold；
    # 只有这里为 True 时才按该阈值过滤。默认关，避免把通过左右一致性、纹理偏低
    # 的点也丢掉（640×480 实测覆盖率 32% -> 16%）。
    fuse_texture_gate: bool = False
    min_valid_ratio: float = 0.05
    subpixel: bool = True
    # 视差后处理：median = 3x3/5x5 中值，去椒盐并补 1px 洞；
    # wls = 边缘感知加权最小二乘（需 opencv-contrib，慢）
    postprocess: str = "none"  # none | median | wls
    median_ksize: int = 3
    wls_lambda: float = 8000.0
    wls_sigma_color: float = 1.5
    # 视差范围：min_depth_m > 0 时按 f*B/Z 自动算 num_disparities（16 的倍数），
    # 解决"默认 96 只够测到 1 m"的近距盲区；0 = 用手写的 num_disparities
    min_depth_m: float = 0.0
    max_disparities: int = 256
    # 算力旋钮：scale<1 先降分辨率匹配，再上采样视差；roi_xywh 只算关注区域。
    # 归一化坐标 "x,y,w,h"（0~1），空串 = 全图。降分辨率时要求 min_disparity=0。
    scale: float = 1.0
    # 右目 LR 一致性匹配的额外降采样（相对当前 work 分辨率）：1.0 = 现有行为；
    # 0<lr_scale<1 时右目在更小图上匹配，视差按实际缩放换算回 work/原图。
    # 与 scale 同理，lr_scale<1 时要求 min_disparity=0，避免视差尺度换算歧义。
    lr_scale: float = 1.0
    roi_xywh: str = ""
    # 学习型匹配器（阶段三）
    learned_backend: str = "none"  # none | onnx | tensorrt
    learned_model: str = ""
    learned_provider: str = "auto"     # auto | coreml | cuda | tensorrt | cpu
    learned_input_mode: str = "batch"  # batch(2x3xHxW) | concat(1x6xHxW)
    learned_input_size: str = ""       # 如 "640x480"；空 = 原图尺寸

    def __post_init__(self) -> None:
        self.min_disparity = _as_int(self.min_disparity, "sgbm.min_disparity")
        self.num_disparities = _as_int(self.num_disparities, "sgbm.num_disparities")
        self.block_size = _as_int(self.block_size, "sgbm.block_size")
        self.p1 = _as_int(self.p1, "sgbm.p1")
        self.p2 = _as_int(self.p2, "sgbm.p2")
        self.uniqueness_ratio = _as_int(self.uniqueness_ratio, "sgbm.uniqueness_ratio")
        self.speckle_window_size = _as_int(
            self.speckle_window_size, "sgbm.speckle_window_size"
        )
        self.speckle_range = _as_int(self.speckle_range, "sgbm.speckle_range")
        self.disp12_max_diff = _as_int(self.disp12_max_diff, "sgbm.disp12_max_diff")
        self.mode = str(self.mode or "sgbm_3way").strip().lower()
        self.lr_max_diff = _as_float(self.lr_max_diff, "sgbm.lr_max_diff")
        self.texture_threshold = _as_float(self.texture_threshold, "sgbm.texture_threshold")
        self.fuse_texture_gate = _parse_bool(
            self.fuse_texture_gate, "sgbm.fuse_texture_gate"
        )
        self.min_valid_ratio = _as_float(self.min_valid_ratio, "sgbm.min_valid_ratio")
        self.subpixel = _parse_bool(self.subpixel, "sgbm.subpixel")
        self.postprocess = str(self.postprocess).strip().lower()
        self.median_ksize = _as_int(self.median_ksize, "sgbm.median_ksize")
        self.wls_lambda = _as_float(self.wls_lambda, "sgbm.wls_lambda")
        self.wls_sigma_color = _as_float(self.wls_sigma_color, "sgbm.wls_sigma_color")
        self.min_depth_m = _as_float(self.min_depth_m, "sgbm.min_depth_m")
        self.max_disparities = _as_int(self.max_disparities, "sgbm.max_disparities")
        self.scale = _as_float(self.scale, "sgbm.scale")
        self.lr_scale = _as_float(self.lr_scale, "sgbm.lr_scale")
        self.roi_xywh = "" if self.roi_xywh is None else str(self.roi_xywh)
        self.learned_backend = str(self.learned_backend or "none").strip().lower()
        self.learned_model = "" if self.learned_model is None else str(self.learned_model)
        self.learned_provider = str(self.learned_provider or "auto").strip().lower()
        self.learned_input_mode = str(self.learned_input_mode or "batch").strip().lower()
        self.learned_input_size = (
            "" if self.learned_input_size is None else str(self.learned_input_size).strip()
        )
        if self.postprocess not in ("none", "median", "wls"):
            raise ValueError(f"sgbm.postprocess 需为 none/median/wls，当前 {self.postprocess!r}")
        if int(self.median_ksize) not in (3, 5):
            raise ValueError(f"sgbm.median_ksize 只能是 3 或 5，当前 {self.median_ksize}")
        if float(self.wls_lambda) <= 0.0 or float(self.wls_sigma_color) <= 0.0:
            raise ValueError("sgbm.wls_lambda / wls_sigma_color 需 > 0")
        if float(self.min_depth_m) < 0:
            raise ValueError("sgbm.min_depth_m 不能为负（0 = 不自动算视差范围）")
        if int(self.max_disparities) < 64 or int(self.max_disparities) % 16 != 0:
            raise ValueError("sgbm.max_disparities 需为 >=64 且是 16 的倍数")
        if not (0.0 < float(self.scale) <= 1.0):
            raise ValueError(f"sgbm.scale 必须在 (0,1] 内，当前 {self.scale}")
        if int(self.num_disparities) <= 0 or int(self.num_disparities) % 16 != 0:
            raise ValueError(f"sgbm.num_disparities 必须是 16 的倍数，当前 {self.num_disparities}")
        if self.scale != 1.0 and int(self.min_disparity) != 0:
            raise ValueError("sgbm.scale<1 时要求 min_disparity=0，避免视差尺度换算歧义")
        if not (0.0 < float(self.lr_scale) <= 1.0):
            raise ValueError(f"sgbm.lr_scale 必须在 (0,1] 内，当前 {self.lr_scale}")
        if float(self.lr_scale) != 1.0 and int(self.min_disparity) != 0:
            raise ValueError("sgbm.lr_scale<1 时要求 min_disparity=0，避免视差尺度换算歧义")
        if self.roi_xywh:
            parts = [float(v) for v in str(self.roi_xywh).split(",")]
            if len(parts) != 4 or not (0 <= parts[0] < 1 and 0 <= parts[1] < 1
                                      and parts[2] > 0 and parts[3] > 0
                                      and parts[0] + parts[2] <= 1.0001
                                      and parts[1] + parts[3] <= 1.0001):
                raise ValueError(f"sgbm.roi_xywh 需为归一化 'x,y,w,h'，当前 {self.roi_xywh!r}")
        if str(self.learned_provider).lower() not in ("auto", "coreml", "cuda", "tensorrt", "cpu"):
            raise ValueError(
                f"sgbm.learned_provider 需为 auto/coreml/cuda/tensorrt/cpu，当前 {self.learned_provider!r}"
            )
        if self.mode not in ("sgbm", "hh", "sgbm_3way"):
            raise ValueError(
                f"sgbm.mode 需为 sgbm/hh/sgbm_3way，当前 {self.mode!r}"
            )
        if self.learned_backend not in ("none", "onnx", "tensorrt", "trt"):
            raise ValueError(
                f"sgbm.learned_backend 需为 none/onnx/tensorrt（trt 为 tensorrt 别名），当前 {self.learned_backend!r}"
            )
        if self.learned_input_mode not in ("batch", "concat"):
            raise ValueError(
                f"sgbm.learned_input_mode 需为 batch/concat，当前 {self.learned_input_mode!r}"
            )
        if self.learned_input_size:
            parts = self.learned_input_size.lower().split("x")
            if len(parts) != 2:
                raise ValueError(
                    f"sgbm.learned_input_size 需为 'WxH'（如 640x480）或空，当前 {self.learned_input_size!r}"
                )
            try:
                w_s, h_s = int(parts[0].strip()), int(parts[1].strip())
            except ValueError as exc:
                raise ValueError(
                    f"sgbm.learned_input_size 需为 'WxH'（如 640x480）或空，当前 {self.learned_input_size!r}"
                ) from exc
            if w_s <= 0 or h_s <= 0:
                raise ValueError(
                    f"sgbm.learned_input_size 的宽高必须为正整数，当前 {self.learned_input_size!r}"
                )
            self.learned_input_size = f"{w_s}x{h_s}"


@dataclass
class PointCloudConfig:
    """点云/ROS 2 发布参数（主线：点云 → 体素降采样 → 发布）。"""
    voxel_size_m: float = 0.03          # 0 = 不降采样；0.03 是机器人避障的起点
    max_depth_m: float = 6.0
    stride: int = 2                     # 像素采样步长，先稀疏再体素
    frame_id: str = "camera_left_optical"  # 光学系：x 右、y 下、z 前
    cloud_topic: str = "/stereo/points"
    # 可选：给 Nav2 的避障点云，去掉不可靠物体框内的点；全景点云保持不变。
    publish_obstacle_cloud: bool = False
    obstacle_cloud_topic: str = "/stereo/obstacle_points"
    obstacle_box_margin_px: float = 0.0
    # 可选：把每个可靠框内的局部点云拼成一条带 object_id 的点云；默认关闭。
    publish_object_clouds: bool = False
    object_cloud_topic: str = "/stereo/object_clouds"
    object_cloud_stride: int = 2
    objects_topic: str = "/stereo/objects"
    left_image_topic: str = "/stereo/left/image_rect"
    depth_topic: str = "/stereo/depth"
    motion_mask_topic: str = "/stereo/motion_mask"
    camera_info_topic: str = "/stereo/left/camera_info"
    publish_rate_hz: float = 10.0

    def __post_init__(self) -> None:
        if float(self.voxel_size_m) < 0:
            raise ValueError(f"pointcloud.voxel_size_m 不能为负，当前 {self.voxel_size_m}")
        if int(self.stride) < 1:
            raise ValueError(f"pointcloud.stride 必须 >=1，当前 {self.stride}")
        if float(self.publish_rate_hz) <= 0:
            raise ValueError(f"pointcloud.publish_rate_hz 必须 >0，当前 {self.publish_rate_hz}")
        if float(self.obstacle_box_margin_px) < 0:
            raise ValueError(f"pointcloud.obstacle_box_margin_px 不能为负，当前 {self.obstacle_box_margin_px}")
        if self.publish_obstacle_cloud and not str(self.obstacle_cloud_topic).strip():
            raise ValueError("pointcloud.publish_obstacle_cloud=true 时 obstacle_cloud_topic 不能为空")
        if int(self.object_cloud_stride) < 1:
            raise ValueError(f"pointcloud.object_cloud_stride 必须 >=1，当前 {self.object_cloud_stride}")
        if self.publish_object_clouds and not str(self.object_cloud_topic).strip():
            raise ValueError("pointcloud.publish_object_clouds=true 时 object_cloud_topic 不能为空")


@dataclass
class DetectConfig:
    backend: str = "auto"  # auto | yolo | color | none
    model_path: str = ""
    conf: float = 0.25
    imgsz: int = 640
    classes: Optional[str] = None  # 逗号分隔
    device: str = "auto"  # auto | 0(CUDA) | mps | cpu；.mlpackage 固定走 CoreML
    every: int = 1  # >1 时复用上一帧检测框，降低检测阶段延迟

    def __post_init__(self) -> None:
        if int(self.every) < 1:
            raise ValueError(f"detect.every 必须 >=1，当前 {self.every}")


@dataclass
class ObjectConfig:
    bbox_shrink: float = 0.15
    min_valid_ratio: float = 0.20
    min_pixels: int = 200
    # 物体级 3D 可靠性：框内深度的中位绝对偏差/IQR 超过阈值就标记为不可靠。
    max_depth_mad_m: float = 0.08
    max_depth_iqr_m: float = 0.15
    drop_unreliable: bool = False
    # 需要地面约束的类别；"*" 表示全部
    ground_classes: str = "object,box,cup,bottle,chair"
    ground_band: float = 0.45       # 取图像底部多少比例拟合地面（越大越能覆盖远处地面）
    ransac_iters: int = 300
    ransac_thresh_m: float = 0.02
    min_ground_points: int = 800

    def __post_init__(self) -> None:
        self.bbox_shrink = _as_float(self.bbox_shrink, "objects.bbox_shrink")
        if not (0.0 <= self.bbox_shrink < 1.0):
            raise ValueError(f"objects.bbox_shrink 需在 [0,1) 内，当前 {self.bbox_shrink}")
        self.min_valid_ratio = _as_float(self.min_valid_ratio, "objects.min_valid_ratio")
        if not (0.0 <= self.min_valid_ratio <= 1.0):
            raise ValueError(
                f"objects.min_valid_ratio 需在 [0,1] 内，当前 {self.min_valid_ratio}"
            )
        self.min_pixels = _as_int(self.min_pixels, "objects.min_pixels")
        if self.min_pixels < 1:
            raise ValueError(f"objects.min_pixels 必须 >=1，当前 {self.min_pixels}")
        self.max_depth_mad_m = _as_float(self.max_depth_mad_m, "objects.max_depth_mad_m")
        if self.max_depth_mad_m < 0.0:
            raise ValueError(
                f"objects.max_depth_mad_m 不能为负，当前 {self.max_depth_mad_m}"
            )
        self.max_depth_iqr_m = _as_float(self.max_depth_iqr_m, "objects.max_depth_iqr_m")
        if self.max_depth_iqr_m < 0.0:
            raise ValueError(
                f"objects.max_depth_iqr_m 不能为负，当前 {self.max_depth_iqr_m}"
            )
        self.drop_unreliable = _parse_bool(
            self.drop_unreliable, "objects.drop_unreliable"
        )
        if not isinstance(self.ground_classes, str):
            raise ValueError(
                f"objects.ground_classes 必须是逗号分隔字符串，当前 {self.ground_classes!r}"
            )
        self.ground_classes = self.ground_classes.strip()
        self.ground_band = _as_float(self.ground_band, "objects.ground_band")
        if not (0.0 <= self.ground_band <= 1.0):
            raise ValueError(f"objects.ground_band 需在 [0,1] 内，当前 {self.ground_band}")
        self.ransac_iters = _as_int(self.ransac_iters, "objects.ransac_iters")
        self.ransac_thresh_m = _as_float(
            self.ransac_thresh_m, "objects.ransac_thresh_m"
        )
        if self.ransac_thresh_m <= 0.0:
            raise ValueError(
                f"objects.ransac_thresh_m 必须 >0，当前 {self.ransac_thresh_m}"
            )
        self.min_ground_points = _as_int(
            self.min_ground_points, "objects.min_ground_points"
        )
        if self.min_ground_points < 0:
            raise ValueError(
                f"objects.min_ground_points 不能为负，当前 {self.min_ground_points}"
            )


@dataclass
class TemporalConfig:
    """静态场景视差时间滤波（IIR；默认关；会引入 1–2 帧延迟）。"""
    enabled: bool = False
    alpha: float = 0.5          # 新帧权重；1.0 等于不滤波
    warmup_frames: int = 3
    max_gap: int = 1
    jump_reset_px: float = 1.5  # 视差跳变超过它就采用新值，避免拖影
    hold_frames: int = 1        # 当前帧无效时沿用上一帧的帧数；0 表示不补洞

    def __post_init__(self) -> None:
        self.enabled = _parse_bool(self.enabled, "temporal.enabled")
        self.alpha = float(self.alpha)
        self.warmup_frames = int(self.warmup_frames)
        self.max_gap = int(self.max_gap)
        self.jump_reset_px = float(self.jump_reset_px)
        self.hold_frames = int(self.hold_frames)
        if not (0.0 < self.alpha <= 1.0):
            raise ValueError("temporal.alpha 必须在 (0,1] 内")
        if self.warmup_frames < 1:
            raise ValueError("temporal.warmup_frames 必须 >=1")
        if self.max_gap < 1:
            raise ValueError("temporal.max_gap 必须 >=1")
        if self.jump_reset_px < 0:
            raise ValueError("temporal.jump_reset_px 不能为负")
        if self.hold_frames < 0:
            raise ValueError("temporal.hold_frames 不能为负")


@dataclass
class MotionConfig:
    """静态相机运动检测（默认关；相机一动就会整幅误报）。"""
    enabled: bool = False
    diff_threshold: int = 25
    blur_ksize: int = 5
    min_area_px: int = 64
    background_alpha: float = 0.02
    warmup_frames: int = 5
    max_gap: int = 1
    dilate_iterations: int = 1

    def __post_init__(self) -> None:
        self.enabled = _parse_bool(self.enabled, "motion.enabled")
        self.diff_threshold = int(self.diff_threshold)
        self.blur_ksize = int(self.blur_ksize)
        self.min_area_px = int(self.min_area_px)
        self.background_alpha = float(self.background_alpha)
        self.warmup_frames = int(self.warmup_frames)
        self.max_gap = int(self.max_gap)
        self.dilate_iterations = int(self.dilate_iterations)
        if self.diff_threshold <= 0:
            raise ValueError("motion.diff_threshold 必须 > 0")
        if self.blur_ksize not in (0, 3, 5, 7):
            raise ValueError("motion.blur_ksize 只能取 0/3/5/7")
        if self.min_area_px < 0:
            raise ValueError("motion.min_area_px 不能为负")
        if not (0.0 < self.background_alpha <= 1.0):
            raise ValueError("motion.background_alpha 必须在 (0,1] 内")
        if self.warmup_frames < 1:
            raise ValueError("motion.warmup_frames 必须 >=1")
        if self.max_gap < 1:
            raise ValueError("motion.max_gap 必须 >=1")
        if self.dilate_iterations < 0:
            raise ValueError("motion.dilate_iterations 不能为负")


@dataclass
class ProofConfig:
    """验证用真值（仅离线合成/已知距离场景有）。"""
    enabled: bool = False
    target_depths_m: str = "0.65,1.00,1.50"

    def __post_init__(self) -> None:
        self.enabled = _parse_bool(self.enabled, "proof.enabled")


@dataclass
class AppConfig:
    camera: CameraConfig = field(default_factory=CameraConfig)
    sync: SyncConfig = field(default_factory=SyncConfig)
    stream: StreamConfig = field(default_factory=StreamConfig)
    calib: CalibConfig = field(default_factory=CalibConfig)
    sgbm: SgbmConfig = field(default_factory=SgbmConfig)
    detect: DetectConfig = field(default_factory=DetectConfig)
    objects: ObjectConfig = field(default_factory=ObjectConfig)
    pointcloud: PointCloudConfig = field(default_factory=PointCloudConfig)
    temporal: TemporalConfig = field(default_factory=TemporalConfig)
    motion: MotionConfig = field(default_factory=MotionConfig)
    proof: ProofConfig = field(default_factory=ProofConfig)
    # 合成场景（无相机时使用）
    scene: Dict[str, Any] = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# 反序列化：dict -> dataclass（只认已知字段，拼错立即报错）
# --------------------------------------------------------------------------- #
def _construct(cls: Type[T], data: Mapping[str, Any], _prefix: str = "") -> T:
    if not is_dataclass(cls):
        raise TypeError(f"{cls} 不是 dataclass")
    if not isinstance(data, Mapping):
        where = _prefix or cls.__name__
        raise ValueError(f"{where} 配置必须是映射，当前 {type(data).__name__}: {data!r}")
    known = {f.name: f for f in fields(cls)}
    hints = get_type_hints(cls)
    unknown = set(data) - set(known)
    if unknown:
        raise ValueError(f"{cls.__name__} 未知配置项: {sorted(unknown)}")
    kwargs: Dict[str, Any] = {}
    for name, f in known.items():
        if name not in data:
            continue
        value = data[name]
        hint = hints.get(name, f.type)
        path = f"{_prefix}.{name}" if _prefix else name
        if is_dataclass(hint):
            kwargs[name] = _construct(hint, value, path)
        elif hint is bool:
            kwargs[name] = _parse_bool(value, path)
        else:
            kwargs[name] = value
    return cls(**kwargs)  # type: ignore[call-arg]


def _with_defaults(cls: Type[T], data: Mapping[str, Any]) -> Dict[str, Any]:
    """递归合并：默认值 + 用户覆盖。"""
    if not isinstance(data, Mapping):
        raise ValueError(f"配置必须是映射，当前 {type(data).__name__}: {data!r}")
    merged = asdict(cls())  # type: ignore[call-arg]
    for key, value in data.items():
        if key in merged and isinstance(merged[key], dict):
            if not isinstance(value, Mapping):
                raise ValueError(
                    f"配置项 {key} 必须是映射，当前 {type(value).__name__}: {value!r}"
                )
            merged[key].update(value)
        else:
            merged[key] = value
    return merged


def load_config(path: Optional[str | Path] = None, overrides: Optional[Mapping[str, Any]] = None) -> AppConfig:
    """读取 YAML/JSON 配置并与默认值合并。"""
    data: Dict[str, Any] = {}
    if path is not None:
        p = Path(path)
        text = p.read_text(encoding="utf-8")
        if p.suffix.lower() in (".yaml", ".yml"):
            import yaml

            loaded = yaml.safe_load(text)
            # 只有空文件/纯注释才视为空配置；显式 YAML null/[] 必须按顶层映射错误处理。
            if loaded is None:
                has_content = any(
                    line.split("#", 1)[0].strip() for line in text.splitlines()
                )
                data = {} if not has_content else loaded
            else:
                data = loaded
        else:
            data = json.loads(text)
        if not isinstance(data, dict):
            raise ValueError(f"配置文件顶层必须是映射: {p}")
    if overrides:
        # 父路径先于子路径应用：若同时给出父级标量与子级路径，必定触发清晰冲突错误。
        for key in sorted(overrides, key=lambda k: (str(k).count("."), str(k))):
            if not isinstance(key, str):
                raise ValueError(f"配置覆盖键必须是字符串: {key!r}")
            _deep_update(data, key.split("."), overrides[key])
    merged = _with_defaults(AppConfig, data)
    return _construct(AppConfig, merged)


def _deep_update(target: Dict[str, Any], path: list[str], value: Any) -> None:
    if not path:
        raise ValueError("配置覆盖路径不能为空")
    if not isinstance(target, dict):
        raise ValueError(f"配置覆盖目标必须是映射，当前 {type(target).__name__}")
    cur: Any = target
    for idx, key in enumerate(path[:-1]):
        if key not in cur:
            cur[key] = {}
        child = cur[key]
        if not isinstance(child, dict):
            prefix = ".".join(path[: idx + 1])
            raise ValueError(
                f"配置覆盖冲突: {'.'.join(path)!r} 经过的前缀 {prefix!r} "
                f"不是映射（当前 {type(child).__name__}）"
            )
        cur = child
    cur[path[-1]] = value


def config_to_dict(cfg: AppConfig) -> Dict[str, Any]:
    return asdict(cfg)


def dump_config(cfg: AppConfig, path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.suffix.lower() in (".yaml", ".yml"):
        import yaml

        p.write_text(yaml.safe_dump(asdict(cfg), allow_unicode=True, sort_keys=False), encoding="utf-8")
    else:
        p.write_text(json.dumps(asdict(cfg), ensure_ascii=False, indent=2), encoding="utf-8")
