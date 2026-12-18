"""物体级 3D 感知聚合：框内视差中位数 → 反投影 → 地面约束。

本模块输出的是机器人感知所需的对象级 3D 信息：2D 框、3D 中心、深度来源
和规划/抓取初筛所需要的几何特征。它不是完整的 CAD 建模层，而是场景理解
与导航决策的一部分。

输出契约（全项目共用）::

    {"class", "center_3d", "bbox_2d", "confidence", "depth_source", ...}

地面约束只在"该类物体通常放在支撑平面上"时生效；无约束与有约束两组结果
都会被保留（``center_3d`` 与 ``unconstrained_center_3d``），报告里分列对比，
不允许只报好看的那一组。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from pc.calib.calibrate import CalibrationResult
from pc.detect.base import Detection
from pc.fuse.router import SOURCE_LEARNED, SOURCE_SGBM, FusedDisparity
from shared.config import ObjectConfig


# --------------------------------------------------------------------------- #
# 支撑平面
# --------------------------------------------------------------------------- #
@dataclass
class GroundPlane:
    """Y = p*X + q*Z + r 形式（相机坐标系，Y 向下）。"""

    p: float
    q: float
    r: float
    inlier_ratio: float
    rms_m: float
    n_points: int

    def y_at(self, x: float, z: float) -> float:
        return self.p * x + self.q * z + self.r

    def is_plausible(self) -> bool:
        # 地面法向接近 -Y（相机 Y 向下），且平面在相机下方
        return (
            abs(self.p) < 0.5
            and abs(self.q) < 0.5
            and self.r > 0.02
            and self.inlier_ratio >= 0.25
            and self.rms_m < 0.08
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "p": self.p,
            "q": self.q,
            "r": self.r,
            "inlier_ratio": self.inlier_ratio,
            "rms_m": self.rms_m,
            "n_points": self.n_points,
        }


# RANSAC 假设索引缓存：只缓存常见规模，避免异常大的调用占用内存。
_HYP_CACHE_MAXSIZE = 32
_HYP_CACHE_MAX_POINTS = 8192
_HYP_CACHE_MAX_ITERS = 1024


def _draw_hypotheses(
    n: int, iters: int, max_points: int, seed: Any
) -> Tuple[Optional[np.ndarray], np.ndarray]:
    """按旧实现的 RNG 调用顺序抽取初始子样本与每个假设的三元组索引。"""
    rng = np.random.default_rng(seed)
    idx: Optional[np.ndarray] = None
    m = n
    if n > max_points:
        idx = rng.choice(n, max_points, replace=False)
        m = max_points
    idxs = np.empty((max(iters, 0), 3), dtype=np.int64)
    for k in range(iters):
        idxs[k] = rng.choice(m, 3, replace=False)
    return idx, idxs


@lru_cache(maxsize=_HYP_CACHE_MAXSIZE)
def _cached_hypotheses(
    n: int, iters: int, max_points: int, seed: int
) -> Tuple[Optional[np.ndarray], np.ndarray]:
    """缓存抽样索引。seed 固定时索引只依赖 (n, iters, max_points)。"""
    return _draw_hypotheses(n, iters, max_points, seed)


def fit_ground_plane(
    points: np.ndarray,
    iters: int = 250,
    thresh_m: float = 0.02,
    seed: int = 0,
    max_points: int = 4000,
) -> Optional[GroundPlane]:
    """RANSAC 拟合 Y = pX + qZ + r；点数不足或平面不可信返回 None。

    加速不改变数学与 RNG 抽样顺序：抽样索引仍按旧顺序由 ``default_rng(seed)``
    生成，在 ``(n, iters, max_points, seed)`` 相同时复用；预测与内点计数仍按
    逐元素 ``(c0*x + c1*z) + c2``、``|y - pred| <= thresh`` 的 float64 舍入
    顺序计算，只改为逐假设、连续内存并复用缓冲区；全有限时跳过行过滤复制。
    最佳假设的选择（argmax 取首个最大值）与最小二乘精修保持不变。
    """
    pts = np.asarray(points, np.float64)
    if pts.ndim == 2:
        finite = np.isfinite(pts)
        if not finite.all():
            pts = pts[finite.all(axis=1)]
    else:
        # 保持旧实现在一维输入上的行为（all(axis=1) 抛出相同异常）。
        pts = pts[np.isfinite(pts).all(axis=1)]
    if len(pts) < 50:
        return None
    n_hyp = int(iters)
    n = len(pts)
    cacheable = (
        n_hyp > 0
        and n_hyp <= _HYP_CACHE_MAX_ITERS
        and type(seed) is int
        and type(max_points) is int
        and max_points <= _HYP_CACHE_MAX_POINTS
    )
    if cacheable:
        idx, idxs = _cached_hypotheses(n, n_hyp, max_points, seed)
    else:
        idx, idxs = _draw_hypotheses(n, n_hyp, max_points, seed)
    if idx is not None:
        pts = pts[idx]
    x, y, z = pts[:, :3].T
    # 转成连续一维数组让逐假设的 ufunc 走连续向量化路径；数值与视图完全一致。
    x = np.ascontiguousarray(x)
    y = np.ascontiguousarray(y)
    z = np.ascontiguousarray(z)
    design = np.column_stack([x, z, np.ones(len(pts))])
    if n_hyp <= 0:
        return None
    A_all = design[idxs]
    dets = np.linalg.det(A_all)
    ok = np.abs(dets) >= 1e-9
    coefs = np.full((n_hyp, 3), np.nan, dtype=np.float64)
    if ok.any():
        coefs[ok] = np.linalg.solve(
            A_all[ok], y[idxs[ok]][..., None]
        )[..., 0]
    counts = np.full(n_hyp, -1, dtype=np.int64)
    m = len(x)
    pred = np.empty(m, dtype=np.float64)
    tmp = np.empty(m, dtype=np.float64)
    hit = np.empty(m, dtype=bool)
    for k in range(n_hyp):
        if not ok[k]:
            continue
        c0, c1, c2 = coefs[k]
        # 与旧的二维广播表达式逐元素、同顺序的 float64 运算。
        np.multiply(c0, x, out=pred)
        np.multiply(c1, z, out=tmp)
        np.add(pred, tmp, out=pred)
        np.add(pred, c2, out=pred)
        np.subtract(y, pred, out=pred)
        np.abs(pred, out=pred)
        np.less_equal(pred, thresh_m, out=hit)
        counts[k] = int(np.count_nonzero(hit))
    best = int(np.argmax(counts))
    if counts[best] < 50:
        return None
    pred_best = coefs[best, 0] * x + coefs[best, 1] * z + coefs[best, 2]
    best_inliers = np.abs(y - pred_best) <= thresh_m
    best_count = int(np.count_nonzero(best_inliers))
    if best_count < 50:
        return None

    # 最小二乘精修
    A = design[best_inliers]
    inlier_y = y[best_inliers]
    coef, *_ = np.linalg.lstsq(A, inlier_y, rcond=None)
    pred = A @ coef
    residual = inlier_y - pred
    rms = float(np.sqrt(np.mean(residual**2)))
    inlier_ratio = float(best_count / len(pts))
    return GroundPlane(
        p=float(coef[0]),
        q=float(coef[1]),
        r=float(coef[2]),
        inlier_ratio=inlier_ratio,
        rms_m=rms,
        n_points=int(best_count),
    )


# --------------------------------------------------------------------------- #
# 输出结构
# --------------------------------------------------------------------------- #
@dataclass
class ObjectEstimate:
    class_name: str
    confidence: float
    bbox_2d: Tuple[float, float, float, float]
    center_3d: Tuple[float, float, float]
    unconstrained_center_3d: Tuple[float, float, float]
    depth_m: float
    depth_source: str
    valid_ratio: float
    n_pixels: int
    depth_mad_m: float = 0.0
    depth_iqr_m: float = 0.0
    reliable: bool = True
    reliability: str = "ok"
    height_m: Optional[float] = None
    ground_applied: bool = False
    contact_3d: Optional[Tuple[float, float, float]] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "class": self.class_name,
            "confidence": round(float(self.confidence), 4),
            "bbox_2d": [round(float(v), 2) for v in self.bbox_2d],
            "center_3d": [round(float(v), 4) for v in self.center_3d],
            "unconstrained_center_3d": [round(float(v), 4) for v in self.unconstrained_center_3d],
            "depth_m": round(float(self.depth_m), 4),
            "depth_source": self.depth_source,
            "valid_ratio": round(float(self.valid_ratio), 4),
            "n_pixels": int(self.n_pixels),
            "depth_mad_m": round(float(self.depth_mad_m), 4),
            "depth_iqr_m": round(float(self.depth_iqr_m), 4),
            "reliable": bool(self.reliable),
            "reliability": self.reliability,
            "height_m": None if self.height_m is None else round(float(self.height_m), 4),
            "ground_applied": bool(self.ground_applied),
            "contact_3d": None
            if self.contact_3d is None
            else [round(float(v), 4) for v in self.contact_3d],
            "extra": self.extra,
        }


@dataclass
class AggregateResult:
    objects: List[ObjectEstimate]
    ground_plane: Optional[GroundPlane]
    diagnostics: Dict[str, Any] = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# 聚合器
# --------------------------------------------------------------------------- #
class ObjectAggregator:
    def __init__(self, calib: CalibrationResult, cfg: ObjectConfig) -> None:
        self.calib = calib
        self.cfg = cfg
        self._ground_classes = {c.strip() for c in cfg.ground_classes.split(",") if c.strip()}

    # ---- 地面 -------------------------------------------------------- #
    def fit_ground(self, fused: FusedDisparity) -> Optional[GroundPlane]:
        h = fused.disp.shape[0]
        band_top = max(0, min(h, int((1.0 - self.cfg.ground_band) * h)))
        # nonzero 与原布尔索引同为行优先顺序，保留 RANSAC 抽样所见的点序。
        ys, xs = np.nonzero(fused.valid[band_top:])
        if len(ys) < self.cfg.min_ground_points:
            return None
        ys += band_top
        d = fused.disp[ys, xs]
        Z = self.calib.focal_px * self.calib.baseline_m / np.maximum(d, 1e-6)
        X = (xs - self.calib.cx) * Z / self.calib.focal_px
        Y = (ys - self.calib.cy) * Z / self.calib.focal_px
        pts = np.column_stack([X, Y, Z])
        plane = fit_ground_plane(
            pts,
            iters=self.cfg.ransac_iters,
            thresh_m=self.cfg.ransac_thresh_m,
        )
        if plane is None or not plane.is_plausible():
            return None
        return plane

    # ---- 主流程 ------------------------------------------------------ #
    def aggregate(
        self,
        detections: Sequence[Detection],
        fused: FusedDisparity,
        left_bgr: Optional[np.ndarray] = None,
    ) -> AggregateResult:
        h, w = fused.disp.shape
        f = self.calib.focal_px
        cx, cy = self.calib.cx, self.calib.cy
        plane = self.fit_ground(fused)

        objects: List[ObjectEstimate] = []
        skipped: List[Dict[str, Any]] = []
        for det in detections:
            d = det.clipped(w, h)
            x1, y1, x2, y2 = d.bbox_xyxy
            bw, bh = x2 - x1, y2 - y1
            if bw < 6 or bh < 6:
                skipped.append({"class": d.class_name, "reason": "bbox_too_small"})
                continue
            # 收缩框，避开物体边界处的前景/背景混合像素
            sx = self.cfg.bbox_shrink * bw / 2.0
            sy = self.cfg.bbox_shrink * bh / 2.0
            ix1, iy1 = int(np.floor(x1 + sx)), int(np.floor(y1 + sy))
            ix2, iy2 = int(np.ceil(x2 - sx)), int(np.ceil(y2 - sy))
            ix1, iy1 = max(0, ix1), max(0, iy1)
            ix2, iy2 = min(w - 1, ix2), min(h - 1, iy2)
            if ix2 <= ix1 or iy2 <= iy1:
                skipped.append({"class": d.class_name, "reason": "empty_roi"})
                continue

            roi_valid = fused.valid[iy1 : iy2 + 1, ix1 : ix2 + 1]
            n_valid = int(roi_valid.sum())
            area = float((ix2 - ix1 + 1) * (iy2 - iy1 + 1))
            ratio = n_valid / area if area > 0 else 0.0
            if n_valid < self.cfg.min_pixels or ratio < self.cfg.min_valid_ratio:
                skipped.append(
                    {
                        "class": d.class_name,
                        "reason": "insufficient_valid_pixels",
                        "valid_ratio": round(ratio, 3),
                        "n_pixels": n_valid,
                    }
                )
                continue

            roi_disp = fused.disp[iy1 : iy2 + 1, ix1 : ix2 + 1][roi_valid]
            d_med = float(np.median(roi_disp))
            if d_med <= 0:
                skipped.append({"class": d.class_name, "reason": "bad_disparity"})
                continue
            Z = f * self.calib.baseline_m / d_med
            roi_depth = f * self.calib.baseline_m / np.maximum(roi_disp, 1e-6)
            z_med = float(np.median(roi_depth))
            depth_mad = float(np.median(np.abs(roi_depth - z_med)))
            depth_iqr = float(np.percentile(roi_depth, 75) - np.percentile(roi_depth, 25))
            reliable = (
                depth_mad <= self.cfg.max_depth_mad_m
                and depth_iqr <= self.cfg.max_depth_iqr_m
            )
            reliability = "ok"
            if not reliable:
                reliability = "depth_spread"
            if self.cfg.drop_unreliable and not reliable:
                skipped.append(
                    {
                        "class": d.class_name,
                        "reason": "unreliable_depth",
                        "depth_mad_m": round(depth_mad, 4),
                        "depth_iqr_m": round(depth_iqr, 4),
                    }
                )
                continue
            u_c, v_c = d.center
            X = (u_c - cx) * Z / f
            Y = (v_c - cy) * Z / f
            unconstrained = (float(X), float(Y), float(Z))

            src_roi = fused.source[iy1 : iy2 + 1, ix1 : ix2 + 1][roi_valid]
            n_sgbm = int((src_roi == SOURCE_SGBM).sum())
            n_learned = int((src_roi == SOURCE_LEARNED).sum())
            if n_sgbm and n_learned:
                source = "sgbm" if n_sgbm >= n_learned else "learned"
            elif n_sgbm:
                source = "sgbm"
            elif n_learned:
                source = "learned"
            else:
                source = "unknown"

            center = unconstrained
            height_m: Optional[float] = None
            contact: Optional[Tuple[float, float, float]] = None
            applied = False

            if self._should_constrain(d.class_name) and plane is not None:
                constrained = self._ground_center(d, fused, plane, Z)
                if constrained is not None:
                    center, height_m, contact = constrained
                    applied = True

            objects.append(
                ObjectEstimate(
                    class_name=d.class_name,
                    confidence=d.confidence,
                    bbox_2d=(float(x1), float(y1), float(x2), float(y2)),
                    center_3d=center,
                    unconstrained_center_3d=unconstrained,
                    depth_m=float(Z),
                    depth_source=source,
                    valid_ratio=float(ratio),
                    n_pixels=n_valid,
                    depth_mad_m=depth_mad,
                    depth_iqr_m=depth_iqr,
                    reliable=reliable,
                    reliability=reliability,
                    height_m=height_m,
                    ground_applied=applied,
                    contact_3d=contact,
                )
            )

        diagnostics = {
            "detections": len(detections),
            "accepted": len(objects),
            "skipped": skipped,
            "ground_plane": None if plane is None else plane.to_dict(),
            "ground_valid": plane is not None,
        }
        return AggregateResult(objects=objects, ground_plane=plane, diagnostics=diagnostics)

    # ---- 辅助 -------------------------------------------------------- #
    def _should_constrain(self, class_name: str) -> bool:
        return "*" in self._ground_classes or class_name in self._ground_classes

    def _ground_center(
        self,
        det: Detection,
        fused: FusedDisparity,
        plane: GroundPlane,
        z_hint: float,
        band: float = 0.15,
    ) -> Optional[Tuple[Tuple[float, float, float], float, Tuple[float, float, float]]]:
        h, w = fused.disp.shape
        f = self.calib.focal_px
        x1, y1, x2, y2 = det.bbox_xyxy
        bh = y2 - y1
        bw = x2 - x1

        # 底部条带：物体与支撑面的接触处
        by1 = int(np.floor(y2 - band * bh))
        by2 = int(np.ceil(y2))
        bx1 = int(np.floor(x1 + 0.2 * bw))
        bx2 = int(np.ceil(x2 - 0.2 * bw))
        by1, bx1 = max(0, by1), max(0, bx1)
        by2, bx2 = min(h - 1, by2), min(w - 1, bx2)
        if by2 <= by1 or bx2 <= bx1:
            return None
        bottom = fused.disp[by1 : by2 + 1, bx1 : bx2 + 1]
        bvalid = fused.valid[by1 : by2 + 1, bx1 : bx2 + 1]
        if int(bvalid.sum()) < 20:
            return None
        d_b = float(np.median(bottom[bvalid]))
        if d_b <= 0:
            return None
        z_b = f * self.calib.baseline_m / d_b
        u_b = (bx1 + bx2) / 2.0
        x_b = (u_b - self.calib.cx) * z_b / f
        ground_y = plane.y_at(x_b, z_b)

        # 顶部条带：顶面是水平面 Y = H - h，其上任意点的 Y 都等于物体顶高。
        # 逐像素反投影后取低分位，避免条带下缘混入前表面上部的点。
        ty1 = int(np.floor(y1))
        ty2 = int(np.ceil(y1 + max(2.0, band * bh)))
        tx1, tx2 = max(0, bx1), min(w - 1, bx2)
        ty1, ty2 = max(0, ty1), min(h - 1, ty2)
        top = fused.disp[ty1 : ty2 + 1, tx1 : tx2 + 1]
        tvalid = fused.valid[ty1 : ty2 + 1, tx1 : tx2 + 1]
        if int(tvalid.sum()) < 10:
            return None
        rows = np.arange(ty1, ty2 + 1, dtype=np.float32)[:, None]
        z_top = f * self.calib.baseline_m / np.maximum(top, 1e-6)
        y_map = (rows - self.calib.cy) * z_top / f
        y_top = float(np.percentile(y_map[tvalid], 25))
        z_t = float(np.median(z_top[tvalid]))

        height = ground_y - y_top
        # 物理合理性：高度必须为正、不能超过量程的一半、不能离谱
        if not (0.02 < height < 2.0) or height > 0.8 * min(z_b, z_t):
            return None
        if abs(height - (bh * z_b / f)) > 0.5 * height + 0.05:
            # 顶部条带很可能压到了背景/遮挡物，放弃约束而不是给错误修正
            return None

        # X 用框中心对应的 X（与 z_hint 一致），避免接触点噪声污染水平分量
        x_center = ((x1 + x2) / 2.0 - self.calib.cx) * z_hint / f
        center = (float(x_center), float(ground_y - height / 2.0), float(z_hint))
        contact = (float(x_b), float(ground_y), float(z_b))
        return center, float(height), contact
