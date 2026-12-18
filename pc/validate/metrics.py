"""验证指标：物体级误差、覆盖率、延迟统计、GT 匹配。"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np

from pc.depth.pointcloud import depth_from_fused
from pc.fuse.router import FusedDisparity
from pc.objects.aggregator import ObjectEstimate
from shared.stats import abs_error_stats, signed_error_stats


# --------------------------------------------------------------------------- #
def bbox_iou(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != 4 or len(b) != 4:
        return 0.0
    vals = [float(v) for v in (*a, *b)]
    if not np.all(np.isfinite(vals)):
        return 0.0
    ax1, ay1, ax2, ay2 = vals[:4]
    bx1, by1, bx2, by2 = vals[4:]
    if ax2 <= ax1 or ay2 <= ay1 or bx2 <= bx1 or by2 <= by1:
        return 0.0
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    ua = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return float(inter / ua) if ua > 0 else 0.0


def match_objects_to_gt(
    objects: Sequence[ObjectEstimate],
    gt_objects: Sequence[Dict[str, Any]],
    iou_thresh: float = 0.2,
) -> List[Dict[str, Any]]:
    """按 2D 框 IoU 一对一匹配（贪心，IoU 大者优先）。"""
    pairs: List[tuple[float, int, int]] = []
    for i, est in enumerate(objects):
        for j, gt in enumerate(gt_objects):
            if "bbox_xyxy" not in gt:
                raise ValueError(f"gt_objects[{j}] 缺少 bbox_xyxy")
            iou = bbox_iou(est.bbox_2d, gt["bbox_xyxy"])
            if iou >= iou_thresh:
                pairs.append((iou, i, j))
    pairs.sort(reverse=True)
    used_i, used_j = set(), set()
    out: List[Dict[str, Any]] = []
    for iou, i, j in pairs:
        if i in used_i or j in used_j:
            continue
        used_i.add(i)
        used_j.add(j)
        out.append({"est_index": i, "gt_index": j, "iou": iou})
    return out


def object_error_rows(
    objects: Sequence[ObjectEstimate],
    gt_objects: Sequence[Dict[str, Any]],
    use_constraint: bool = True,
    iou_thresh: float = 0.2,
) -> List[Dict[str, Any]]:
    """逐物体误差行（含 X/Y/Z/3D 与来源、是否地面约束）。"""
    matches = match_objects_to_gt(objects, gt_objects, iou_thresh)
    rows: List[Dict[str, Any]] = []
    for m in matches:
        est = objects[m["est_index"]]
        gt = gt_objects[m["gt_index"]]
        for key in ("name", "class_name", "gt_surface_center_m"):
            if key not in gt:
                raise ValueError(f"gt_objects[{m['gt_index']}] 缺少 {key}")
        gt_c = np.asarray(gt["gt_surface_center_m"], np.float64)
        center = est.center_3d if use_constraint else est.unconstrained_center_3d
        if center is None:
            continue
        est_c = np.asarray(center, np.float64)
        if est_c.shape != (3,) or not np.all(np.isfinite(est_c)) or not np.all(np.isfinite(gt_c)):
            continue
        err = est_c - gt_c
        rows.append(
            {
                "name": gt["name"],
                "class": est.class_name,
                "class_match": est.class_name == gt["class_name"],
                "bbox_iou": round(float(m["iou"]), 3),
                "gt_depth_m": float(gt_c[2]),
                "est_depth_m": float(est_c[2]),
                "dx_m": float(err[0]),
                "dy_m": float(err[1]),
                "dz_m": float(err[2]),
                "depth_abs_err_m": float(abs(err[2])),
                "depth_rel_err": float(abs(err[2]) / max(abs(gt_c[2]), 1e-6)),
                "err_3d_m": float(np.linalg.norm(err)),
                "depth_source": est.depth_source,
                "ground_applied": bool(use_constraint and est.ground_applied),
                "valid_ratio": float(est.valid_ratio),
                "n_pixels": int(est.n_pixels),
                "confidence": float(est.confidence),
            }
        )
    return rows


def summarize_rows(rows: Sequence[Dict[str, Any]], use_constraint: bool = True) -> Dict[str, Any]:
    if not rows:
        return {"n": 0}
    dz = [r["dz_m"] for r in rows]
    rel = [r["depth_rel_err"] for r in rows]
    e3d = [r["err_3d_m"] for r in rows]
    return {
        "n": len(rows),
        "dz": signed_error_stats(dz),
        "depth_abs": abs_error_stats([abs(v) for v in dz]),
        "depth_rel": abs_error_stats(rel),
        "err_3d": abs_error_stats(e3d),
        "ground_applied": sum(1 for r in rows if r.get("ground_applied")) if use_constraint else 0,
    }


# --------------------------------------------------------------------------- #
@dataclass
class CoverageReport:
    total_px: int
    valid_px: int
    coverage: float
    sgbm_px: int
    learned_px: int
    coverage_on_reference_valid: Optional[float]


def coverage_report(fused: FusedDisparity, reference_valid: Optional[np.ndarray] = None) -> CoverageReport:
    from pc.fuse.router import SOURCE_LEARNED, SOURCE_SGBM

    disp = np.asarray(fused.disp)
    valid_mask = np.asarray(fused.valid, dtype=bool)
    if valid_mask.shape != disp.shape:
        raise ValueError(f"valid 形状 {valid_mask.shape} 与 disp 形状 {disp.shape} 不一致")
    total = int(disp.size)
    valid = int(np.count_nonzero(valid_mask))
    cov_ref = None
    if reference_valid is not None:
        ref = np.asarray(reference_valid, dtype=bool)
        if ref.shape != disp.shape:
            raise ValueError(f"reference_valid 形状 {ref.shape} 与 disp 形状 {disp.shape} 不一致")
        n_ref = int(np.count_nonzero(ref))
        cov_ref = float(np.count_nonzero(valid_mask & ref) / n_ref) if n_ref else None
    source = getattr(fused, "source", None)
    if source is None:
        sgbm_px = learned_px = 0
    else:
        src = np.asarray(source)
        if src.ndim == 0:
            val = src.item()
            sgbm_px = total if val == SOURCE_SGBM else 0
            learned_px = total if val == SOURCE_LEARNED else 0
        else:
            if src.shape != disp.shape:
                raise ValueError(f"source 形状 {src.shape} 与 disp 形状 {disp.shape} 不一致")
            sgbm_px = int(np.count_nonzero(src == SOURCE_SGBM))
            learned_px = int(np.count_nonzero(src == SOURCE_LEARNED))
    return CoverageReport(
        total_px=total,
        valid_px=valid,
        coverage=valid / total if total else 0.0,
        sgbm_px=sgbm_px,
        learned_px=learned_px,
        coverage_on_reference_valid=cov_ref,
    )


def depth_error_on_reference(
    fused: FusedDisparity, gt_disp: np.ndarray, reference_valid: np.ndarray
) -> Dict[str, Any]:
    """在真值有效区域计算视差误差，用于压缩伪影等离线对照。"""
    disp = np.asarray(fused.disp)
    if disp.shape != np.asarray(gt_disp).shape or disp.shape != np.asarray(reference_valid).shape:
        raise ValueError("fused.disp / gt_disp / reference_valid 形状不一致")
    v = np.asarray(fused.valid, dtype=bool) & np.asarray(reference_valid, dtype=bool)
    v &= np.isfinite(disp) & np.isfinite(gt_disp)
    if not np.any(v):
        return {"n": 0}
    err = disp[v].astype(np.float64) - np.asarray(gt_disp)[v].astype(np.float64)
    return {
        "n": int(np.count_nonzero(v)),
        "median_abs_px": float(np.median(np.abs(err))),
        "p90_abs_px": float(np.percentile(np.abs(err), 90)),
        "bias_px": float(np.median(err)),
    }


def depth_shift_on_mask(
    fused: FusedDisparity, mask: np.ndarray, calib, reference_fused: FusedDisparity
) -> Optional[float]:
    """同一物体区域内，两组视差换算出的深度中位数之差（米）。"""
    m = np.asarray(mask, dtype=bool) & np.asarray(fused.valid, dtype=bool) & np.asarray(reference_fused.valid, dtype=bool)
    if m.shape != np.asarray(fused.disp).shape or m.shape != np.asarray(reference_fused.disp).shape:
        raise ValueError("mask/fused/reference_fused 形状不一致")
    d1 = np.asarray(fused.disp, dtype=np.float64)
    d2 = np.asarray(reference_fused.disp, dtype=np.float64)
    m &= np.isfinite(d1) & np.isfinite(d2) & (d1 > 0) & (d2 > 0)
    if int(np.count_nonzero(m)) < 20:
        return None
    z1 = calib.focal_px * calib.baseline_m / d1[m]
    z2 = calib.focal_px * calib.baseline_m / d2[m]
    return float(np.median(z1) - np.median(z2))
