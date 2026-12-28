"""PC 端处理管线：校正 → 匹配 → 融合 → 检测 → 物体级 3D 感知。

主线目标是实时双目场景感知：恢复视差/深度、生成点云、输出对象级几何与
导航用感知结果。不是完整 3D 建模；不要求可编辑 CAD / 高保真网格。
一次 process() 的产物包含每个阶段的耗时、每像素来源、物体列表与深度图，
报告与 JSON 都从这里取数，避免"报告数字"和"代码行为"各说各话。
"""
from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from pc.calib.calibrate import CalibrationResult, rotate_image
from pc.depth.pointcloud import depth_from_fused
from pc.detect.base import Detection
from pc.detect.factory import build_detector
from pc.fuse.router import FusedDisparity, FuseRouter
from pc.motion import MotionResult, StaticMotionDetector
from pc.objects.aggregator import AggregateResult, ObjectAggregator
from pc.rectify.rectifier import Rectifier, measure_epipolar_residual
from pc.stereo.base import DisparityResult
from pc.stereo.learned import build_learned_matcher
from pc.stereo.sgbm import SGBMMatcher, auto_num_disparities
from pc.stereo.subpixel import refine_disparity_subpixel
from pc.temporal import TemporalDisparityFilter, TemporalResult
from shared.config import AppConfig


@dataclass
class FrameResult:
    frame_id: int
    timings_ms: Dict[str, float]
    detections: List[Detection]
    aggregate: AggregateResult
    fused: FusedDisparity
    depth: np.ndarray
    rectified_left: np.ndarray
    rectified_right: np.ndarray
    sgbm: DisparityResult
    learned: Optional[DisparityResult] = None
    motion: Optional[MotionResult] = None
    temporal: Optional[TemporalResult] = None
    meta: Dict[str, Any] = field(default_factory=dict)

    @property
    def objects(self):
        return self.aggregate.objects

    def object_json(self) -> Dict[str, Any]:
        payload = {
            "frame_id": self.frame_id,
            "timings_ms": {k: round(float(v), 3) for k, v in self.timings_ms.items()},
            "objects": [o.to_dict() for o in self.objects],
            "disparity": copy.deepcopy(self.fused.stats),
            "ground": copy.deepcopy(self.aggregate.diagnostics.get("ground_plane")),
            "skipped": copy.deepcopy(self.aggregate.diagnostics.get("skipped", [])),
            "detections_cached": bool(self.meta.get("detections_cached", False)),
            "learned": None
            if self.learned is None
            else {"source": self.learned.source, "latency_ms": round(self.learned.latency_ms, 3)},
        }
        if self.motion is not None:
            payload["motion"] = self.motion.to_dict()
        if self.temporal is not None:
            payload["temporal"] = self.temporal.to_dict()
        return payload


class StereoPipeline:
    """单帧双目处理管线。

    非线程安全：``process()`` 会更新实例上的 ``_frame_id`` / ``_detect_tick`` /
    ``_last_detections`` 等状态，且默认链路不加锁以避免性能损失。跨线程并发请
    为每个 worker 创建独立的 ``StereoPipeline`` 实例。
    """

    def __init__(self, cfg: AppConfig, calib: CalibrationResult) -> None:
        self.cfg = cfg
        self.calib = calib
        # 转过 90°/270° 的话，标定的宽高是"转正后"的，和相机原生宽高刚好对调
        expect = (cfg.camera.width, cfg.camera.height)
        if calib.rotation_deg % 180 == 90:
            expect = (expect[1], expect[0])
        if tuple(calib.image_size) != expect:
            print(
                f"[pipeline] 注意：标定分辨率 {calib.image_size}（旋转 {calib.rotation_deg}°）与配置 "
                f"{(cfg.camera.width, cfg.camera.height)} 转正后的 {expect} 不一致，将按标定尺寸做校正"
            )
        self.rectifier = Rectifier(calib)
        # 近距盲区：默认 96 只够测到 ~1 m；配了 min_depth_m 就按 f*B/Z 自动放宽
        self.sgbm_cfg = cfg.sgbm
        if float(cfg.sgbm.min_depth_m) > 0.0:
            scale = float(cfg.sgbm.scale)
            n = auto_num_disparities(
                cfg.sgbm.min_depth_m,
                calib.focal_px,
                calib.baseline_m,
                cfg.sgbm.max_disparities,
                scale=scale,
            )
            self.sgbm_cfg = replace(cfg.sgbm, num_disparities=n)
            if n != int(cfg.sgbm.num_disparities):
                where = f"（scale {scale:g} 下的工作分辨率）" if scale < 1.0 else ""
                print(
                    f"[pipeline] sgbm.num_disparities 按最近 {cfg.sgbm.min_depth_m:g} m "
                    f"自动设为 {n}{where}（配置里的 {cfg.sgbm.num_disparities} 被覆盖）"
                )
        self.sgbm = SGBMMatcher(self.sgbm_cfg, compute_right=True)
        self.router = FuseRouter(
            lr_max_diff=self.sgbm_cfg.lr_max_diff,
            texture_threshold=(
                self.sgbm_cfg.texture_threshold if self.sgbm_cfg.fuse_texture_gate else None
            ),
        )
        self.learned = build_learned_matcher(cfg.sgbm)
        self.detector = build_detector(cfg.detect)
        self.aggregator = ObjectAggregator(calib, cfg.objects)
        self.temporal = (
            TemporalDisparityFilter(
                alpha=cfg.temporal.alpha,
                warmup_frames=cfg.temporal.warmup_frames,
                max_gap=cfg.temporal.max_gap,
                jump_reset_px=cfg.temporal.jump_reset_px,
                hold_frames=cfg.temporal.hold_frames,
            )
            if cfg.temporal.enabled
            else None
        )
        self.motion = (
            StaticMotionDetector(
                diff_threshold=cfg.motion.diff_threshold,
                blur_ksize=cfg.motion.blur_ksize,
                min_area_px=cfg.motion.min_area_px,
                background_alpha=cfg.motion.background_alpha,
                warmup_frames=cfg.motion.warmup_frames,
                max_gap=cfg.motion.max_gap,
                dilate_iterations=cfg.motion.dilate_iterations,
            )
            if cfg.motion.enabled
            else None
        )
        self._frame_id = 0
        self._detect_tick = 0
        self._last_detections: Optional[Tuple[Detection, ...]] = None
        self._last_pair_id: Optional[int] = None

    # ------------------------------------------------------------------ #
    def _validate_pair(self, left_bgr: np.ndarray, right_bgr: np.ndarray) -> None:
        if not isinstance(left_bgr, np.ndarray) or not isinstance(right_bgr, np.ndarray):
            raise TypeError("left/right 必须是 numpy.ndarray")
        if left_bgr.shape != right_bgr.shape:
            raise ValueError(
                f"左右图尺寸/通道不一致: left={left_bgr.shape}, right={right_bgr.shape}"
            )
        if not (
            left_bgr.ndim == 2 or (left_bgr.ndim == 3 and left_bgr.shape[2] == 3)
        ):
            raise ValueError(
                f"输入图像需为 (H,W) 灰度或 (H,W,3) BGR，当前 {left_bgr.shape}"
            )
        if left_bgr.dtype != np.uint8 or right_bgr.dtype != np.uint8:
            raise ValueError(
                f"输入图像 dtype 必须为 uint8，当前 left={left_bgr.dtype}, "
                f"right={right_bgr.dtype}"
            )
        cal_w, cal_h = int(self.calib.image_size[0]), int(self.calib.image_size[1])
        rot = int(self.calib.rotation_deg) % 360
        expected = (cal_w, cal_h) if rot % 180 == 90 else (cal_h, cal_w)
        if left_bgr.shape[:2] != expected:
            raise ValueError(
                f"输入图像尺寸与标定不匹配: 当前 {left_bgr.shape[:2]}，按标定 "
                f"image_size={self.calib.image_size} / rotation_deg="
                f"{self.calib.rotation_deg}° 期望 {expected}"
            )

    def _apply_rotation(
        self, left_bgr: np.ndarray, right_bgr: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        rot = self.calib.rotation_deg
        if rot:
            return rotate_image(left_bgr, rot), rotate_image(right_bgr, rot)
        return left_bgr, right_bgr

    def _invalidate_detection_cache(self) -> None:
        self._last_detections = None
        self._detect_tick = 0

    # ------------------------------------------------------------------ #
    def process(
        self, left_bgr: np.ndarray, right_bgr: np.ndarray, pair_id: Optional[int] = None
    ) -> FrameResult:
        timings: Dict[str, float] = {}
        self._validate_pair(left_bgr, right_bgr)

        # 标定时如果转过画面（支架侧躺 / 传感器相对基线转了 90°），运行时必须按
        # 同一角度转，否则 remap 的 K 与输入对不上，校正会整幅错位。
        if self.calib.rotation_deg:
            t = time.perf_counter()
            left_bgr, right_bgr = self._apply_rotation(left_bgr, right_bgr)
            timings["rotate"] = (time.perf_counter() - t) * 1000.0

        t = time.perf_counter()
        rect_l, rect_r = self.rectifier.rectify(left_bgr, right_bgr)
        timings["rectify"] = (time.perf_counter() - t) * 1000.0

        motion: Optional[MotionResult] = None
        if self.motion is not None:
            t = time.perf_counter()
            motion = self.motion.update(rect_l, pair_id)
            timings["motion"] = (time.perf_counter() - t) * 1000.0

        # SGBM 和亚像素细化都需要灰度图；只转一次，避免每帧对左右图各转两遍。
        # 灰度转换计入 sgbm 阶段，保证 timings 的 total 仍覆盖这段工作。
        t = time.perf_counter()
        gray_l = gray_r = None
        if self.cfg.sgbm.subpixel:
            gray_l = rect_l if rect_l.ndim == 2 else _gray(rect_l)
            gray_r = rect_r if rect_r.ndim == 2 else _gray(rect_r)

        sgbm = self.sgbm.compute(
            rect_l if gray_l is None else gray_l,
            rect_r if gray_r is None else gray_r,
        )
        timings["sgbm"] = (time.perf_counter() - t) * 1000.0

        learned: Optional[DisparityResult] = None
        if self.learned is not None:
            t = time.perf_counter()
            learned = self.learned.compute(rect_l, rect_r)  # type: ignore[attr-defined]
            timings["learned"] = (time.perf_counter() - t) * 1000.0

        t = time.perf_counter()
        fused = self.router.fuse(sgbm, learned, rect_l)
        timings["fuse"] = (time.perf_counter() - t) * 1000.0

        if self.cfg.sgbm.subpixel and np.any(fused.valid):
            t = time.perf_counter()
            # learned=None 时 fuse 保证 fused.disp 在无效处恒为 0（where/zeros
            # + copyto），可让 subpixel 跳过重复的整幅 np.where 拷贝。
            sub = refine_disparity_subpixel(
                gray_l,
                gray_r,
                fused.disp,
                fused.valid,
                invalid_is_zero=self.learned is None,
            )
            # refine 已把无效像素置 0，无需再走一遍全图 where。
            fused.disp = sub
            timings["subpixel"] = (time.perf_counter() - t) * 1000.0

        temporal: Optional[TemporalResult] = None
        if self.temporal is not None:
            t = time.perf_counter()
            coverage_before = _coverage_before_temporal(fused.stats, fused.valid)
            temporal = self.temporal.update(fused.disp, fused.valid, fused.source, pair_id)
            fused.disp = temporal.disp
            fused.valid = temporal.valid
            if temporal.source is not None:
                fused.source = temporal.source
            fused.stats["coverage_before_temporal"] = coverage_before
            fused.stats["coverage"] = _mean_bool(fused.valid)
            fused.stats["temporal"] = temporal.to_dict()
            timings["temporal"] = (time.perf_counter() - t) * 1000.0

        if (
            pair_id is not None
            and self._last_pair_id is not None
            and pair_id != self._last_pair_id + 1
        ):
            self._invalidate_detection_cache()
        self._last_pair_id = pair_id

        every = max(1, int(self.cfg.detect.every))
        cached = self._last_detections is not None and self._detect_tick % every != 0
        if cached:
            detections = copy.deepcopy(list(self._last_detections))
            timings["detect"] = 0.0
        else:
            t = time.perf_counter()
            detections = list(self.detector.detect(rect_l))
            timings["detect"] = (time.perf_counter() - t) * 1000.0
            # 缓存与返回值都做深拷贝，避免调用方修改 Detection.extra 等可变字段
            # 反向污染缓存或其它帧的结果；检测框通常只有几个，开销可忽略。
            self._last_detections = tuple(copy.deepcopy(detections))
        self._detect_tick += 1

        t = time.perf_counter()
        aggregate = self.aggregator.aggregate(detections, fused, rect_l)
        timings["aggregate"] = (time.perf_counter() - t) * 1000.0

        t = time.perf_counter()
        depth = depth_from_fused(fused, self.calib)
        timings["depth"] = (time.perf_counter() - t) * 1000.0

        timings["total"] = sum(v for k, v in timings.items() if k != "total")
        result = FrameResult(
            frame_id=self._frame_id,
            timings_ms=timings,
            detections=detections,
            aggregate=aggregate,
            fused=fused,
            depth=depth,
            rectified_left=rect_l,
            rectified_right=rect_r,
            sgbm=sgbm,
            learned=learned,
            motion=motion,
            temporal=temporal,
            meta={"detector": self.detector.name, "detections_cached": cached},
        )
        self._frame_id += 1
        return result

    def epipolar_check(self, left_bgr: np.ndarray, right_bgr: np.ndarray) -> Dict[str, object]:
        self._validate_pair(left_bgr, right_bgr)
        left_bgr, right_bgr = self._apply_rotation(left_bgr, right_bgr)
        rect_l, rect_r = self.rectifier.rectify(left_bgr, right_bgr)
        return measure_epipolar_residual(rect_l, rect_r)


def _coverage_before_temporal(stats: Dict[str, Any], valid: np.ndarray) -> float:
    """覆盖率先用现存 stats；缺失或为 None 时才计算 np.mean(valid)。"""
    raw = stats.get("coverage")
    if raw is None:
        return _mean_bool(valid)
    return float(raw)


def _mean_bool(mask: np.ndarray) -> float:
    """与 np.mean(bool) 逐位一致的快速覆盖率；空数组/非 bool 保留原语义。"""
    arr = np.asarray(mask)
    if arr.dtype != bool or arr.size == 0:
        return float(np.mean(arr))
    return float(np.count_nonzero(arr)) / float(arr.size)


def _gray(img: np.ndarray) -> np.ndarray:
    import cv2

    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def build_pipeline(cfg: AppConfig, calib: CalibrationResult) -> StereoPipeline:
    return StereoPipeline(cfg, calib)
