"""运动场景时差误差实测：手推目标 + 视频反算速度。

背景
----
两目曝光不同步（右目比左目晚 Δt，默认档 25–34 ms）时，横向运动会把目标
在右目里的像移一个量，SGBM 把它当成视差，深度产生偏差。一阶近似：

    ΔZ/Z ≈ v · Δt / B          （v 沿基线，B 为基线）

本工具用一块刚性纹理板做实拍：先录静止段求基线深度 Z0，再录手推段；
跟踪板上的特征点反算每帧速度 v（f、Z0、像素位移、dt 都由数据本身给出），
同时测该帧深度 Z，得到实测误差 e = Z/Z0 - 1，与解析预测 e_pred = v·Δt/B
对照，给出 |e| 随 v 的分箱中位数和 5%/10% 误差边界。

口径
----
- 速度是"视频反算"的速度：v = dx_px · Z0 / f / dt，不是外部测速；dx 由
  左右帧（校正后左图）之间的 LK 光流给出，dt 用左目时间戳差。
- 深度是整块板的中位视差换算的深度；不宣称逐像素精度。
- 只评估"两目时差 + 运动"这一项，不分解滚动快门；静止场景不适用。
- 手推速度不可控，报告给的是"在这段实拍里，误差到 5% 时速度大约多少"，
  不是受控匀速实验。

两步用法
--------
1) 静止基线（板放在起点，保持不动 2–3 s）::

     python -m tools.motion_speed --static-root data/recordings/motion/static \
         --calib data/calib/stereo_calib_640.npz --config configs/pc640.yaml \
         --out runs/motion/static.json

2) 运动段（板从同一位置沿两镜头连线左右推，先慢后快）::

     python -m tools.motion_speed --replay-root data/recordings/motion/mid \
         --static-json runs/motion/static.json \
         --calib data/calib/stereo_calib_640.npz --config configs/pc640.yaml \
         --out runs/motion/mid.json

板的位置：默认自动找棋盘格内角点，其次找画面里纹理最密的团块；都不行时
先跑一次静止段（会写出带 40 px 坐标网格的 debug PNG），照着图用
--box x1,y1,x2,y2 指定。坐标都是校正后左图（rectified_left）的像素坐标。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np
import yaml

from pc.calib.calibrate import CalibrationResult, detect_corners
from pc.pipeline import build_pipeline
from shared.config import load_config
from shared.recording import PairReplay
from shared.stats import summarize

BBox = Tuple[int, int, int, int]


# --------------------------------------------------------------------------- #
# 参数与几何小工具
# --------------------------------------------------------------------------- #
def parse_pattern(text: str) -> Tuple[int, int]:
    """'9x6' -> (9, 6)；兼容 '9,6'。"""
    raw = text.lower().replace(",", "x")
    parts = raw.split("x")
    if len(parts) != 2:
        raise ValueError(f"--pattern 需要 内角点列x行，例如 9x6，收到 {text!r}")
    cols, rows = int(parts[0]), int(parts[1])
    if cols < 3 or rows < 3:
        raise ValueError("棋盘内角点至少 3x3")
    return cols, rows


def clamp_box(box: BBox, shape: Tuple[int, ...]) -> BBox:
    """把 box 夹到图像内；保证 x1<x2、y1<y2。"""
    h, w = shape[0], shape[1]
    x1, y1, x2, y2 = (int(round(float(v))) for v in box)
    x1 = max(0, min(x1, w - 3))
    y1 = max(0, min(y1, h - 3))
    x2 = max(x1 + 2, min(x2, w - 1))
    y2 = max(y1 + 2, min(y2, h - 1))
    return x1, y1, x2, y2


def parse_box(text: Optional[str], shape: Tuple[int, ...]) -> Optional[BBox]:
    if not text:
        return None
    vals = [int(v) for v in text.replace(" ", "").split(",")]
    if len(vals) != 4:
        raise ValueError("--box 需要 x1,y1,x2,y2")
    x1, x2 = sorted((vals[0], vals[2]))
    y1, y2 = sorted((vals[1], vals[3]))
    return clamp_box((x1, y1, x2, y2), shape)


def shrink_box(box: BBox, frac: float) -> BBox:
    """按边长比例内缩，避开板边/背景。"""
    x1, y1, x2, y2 = box
    dx = int(round((x2 - x1) * frac))
    dy = int(round((y2 - y1) * frac))
    nx1, ny1 = x1 + dx, y1 + dy
    nx2, ny2 = x2 - dx, y2 - dy
    if nx2 - nx1 < 8 or ny2 - ny1 < 8:
        return box
    return nx1, ny1, nx2, ny2


def expand_box(box: BBox, frac: float, shape: Tuple[int, ...]) -> BBox:
    x1, y1, x2, y2 = box
    dx = int(round((x2 - x1) * frac))
    dy = int(round((y2 - y1) * frac))
    return clamp_box((x1 - dx, y1 - dy, x2 + dx, y2 + dy), shape)


def speed_from_shift(dx_px: float, z0_m: float, focal_px: float, dt_s: float) -> float:
    """沿基线速度：v = dx · Z0 / f / dt（m/s）。"""
    if dt_s <= 0 or focal_px <= 0:
        return float("nan")
    return float(dx_px) * float(z0_m) / float(focal_px) / float(dt_s)


def as_gray(img: np.ndarray) -> np.ndarray:
    if img is None:
        raise ValueError("空图像")
    if img.ndim == 2:
        return img
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


# --------------------------------------------------------------------------- #
# 目标板定位
# --------------------------------------------------------------------------- #
def find_chessboard_box(gray: np.ndarray, pattern: Tuple[int, int]) -> Optional[BBox]:
    """找棋盘内角点围成的框；正反两种 pattern 顺序都试。"""
    h, w = gray.shape[:2]
    for pat in (pattern, (pattern[1], pattern[0])):
        if pat[0] >= w or pat[1] >= h:
            continue
        corners = detect_corners(gray, pat, use_sb=False, subpix=False)
        if corners is None or len(corners) < 4:
            continue
        pts = corners.reshape(-1, 2).astype(np.float64)
        x1, y1 = pts.min(axis=0)
        x2, y2 = pts.max(axis=0)
        box = clamp_box((x1, y1, x2, y2), gray.shape)
        if (box[2] - box[0]) >= 16 and (box[3] - box[1]) >= 16:
            return box
    return None


def find_texture_box(gray: np.ndarray, min_area_frac: float = 0.01) -> Optional[BBox]:
    """找画面里纹理最密的连通团块（随机纹理板 / 印刷海报）。"""
    g = cv2.GaussianBlur(gray, (5, 5), 0)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    dens = cv2.blur(mag, (25, 25))
    if float(dens.max()) < 6.0:
        return None
    u8 = cv2.normalize(dens, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    _, otsu = cv2.threshold(u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thr = max(6.0, float(np.percentile(dens, 60)))
    mask = np.where((dens >= thr) & (otsu > 0), 255, 0).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((31, 31), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((11, 11), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    c = max(contours, key=cv2.contourArea)
    x, y, bw, bh = cv2.boundingRect(c)
    if bw * bh < min_area_frac * gray.size:
        return None
    return clamp_box((x, y, x + bw - 1, y + bh - 1), gray.shape)


def locate_box(
    gray: np.ndarray, pattern: Tuple[int, int], box_arg: Optional[str]
) -> Tuple[Optional[BBox], str]:
    """返回 (box, 来源)。来源：arg / chessboard / texture / none。"""
    box = parse_box(box_arg, gray.shape)
    if box is not None:
        return box, "arg"
    box = find_chessboard_box(gray, pattern)
    if box is not None:
        return box, "chessboard"
    box = find_texture_box(gray)
    if box is not None:
        return box, "texture"
    return None, "none"


# --------------------------------------------------------------------------- #
# 深度采样与特征跟踪
# --------------------------------------------------------------------------- #
def region_depth(
    disp: np.ndarray,
    valid: np.ndarray,
    box: BBox,
    focal_px: float,
    baseline_m: float,
) -> Optional[Dict[str, float]]:
    """板区域的中位视差 -> 深度；用 0.7–1.3 倍中位数再滤一次背景。"""
    x1, y1, x2, y2 = box
    d = np.asarray(disp[y1 : y2 + 1, x1 : x2 + 1], dtype=np.float64)
    m = np.asarray(valid[y1 : y2 + 1, x1 : x2 + 1], dtype=bool) & np.isfinite(d) & (d > 0)
    total = int(d.size)
    if total == 0 or int(m.sum()) < 20:
        return None
    vals = d[m]
    d_med = float(np.median(vals))
    if not math.isfinite(d_med) or d_med <= 0:
        return None
    keep = (vals >= 0.7 * d_med) & (vals <= 1.3 * d_med)
    if int(keep.sum()) >= 20:
        d_med = float(np.median(vals[keep]))
    z = float(focal_px) * float(baseline_m) / d_med
    return {
        "disp_px": d_med,
        "depth_m": z,
        "coverage": float(m.sum()) / float(total),
        "kept_ratio": float(keep.sum()) / float(m.sum()) if m.sum() else 0.0,
        "pixels": int(m.sum()),
    }


def detect_points(gray: np.ndarray, box: BBox, max_corners: int = 250) -> np.ndarray:
    mask = np.zeros(gray.shape[:2], dtype=np.uint8)
    x1, y1, x2, y2 = box
    mask[y1 : y2 + 1, x1 : x2 + 1] = 255
    pts = cv2.goodFeaturesToTrack(
        gray,
        maxCorners=max_corners,
        qualityLevel=0.01,
        minDistance=7,
        mask=mask,
        blockSize=7,
    )
    if pts is None:
        return np.zeros((0, 2), dtype=np.float32)
    return pts.reshape(-1, 2).astype(np.float32)


def track_points(
    prev_gray: np.ndarray, gray: np.ndarray, pts: np.ndarray, fb_max: float = 0.8
) -> Tuple[np.ndarray, float, float, int, int]:
    """LK 跟踪 + 前后向一致性 + 刚体位移离群剔除。

    返回 (kept_points, dx_med, dy_med, n_kept, n_input)。
    """
    n_input = int(len(pts))
    if n_input < 3:
        return np.zeros((0, 2), dtype=np.float32), float("nan"), float("nan"), 0, n_input
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01)
    lk = dict(winSize=(31, 31), maxLevel=4, criteria=criteria)
    p0 = pts.reshape(-1, 1, 2).astype(np.float32)
    p1, st1, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, p0, None, **lk)
    p0b, st2, _ = cv2.calcOpticalFlowPyrLK(gray, prev_gray, p1, None, **lk)
    if p1 is None or p0b is None:
        return np.zeros((0, 2), dtype=np.float32), float("nan"), float("nan"), 0, n_input
    cur = p1.reshape(-1, 2)
    back = p0b.reshape(-1, 2)
    fb = np.linalg.norm(back - pts, axis=1)
    ok = (st1.ravel() == 1) & (st2.ravel() == 1) & (fb < fb_max)
    if int(ok.sum()) < 3:
        return np.zeros((0, 2), dtype=np.float32), float("nan"), float("nan"), 0, n_input
    d = cur - pts
    dx0 = float(np.median(d[ok, 0]))
    dy0 = float(np.median(d[ok, 1]))
    inl = ok & (np.abs(d[:, 0] - dx0) < 4.0) & (np.abs(d[:, 1] - dy0) < 4.0)
    if int(inl.sum()) < 3:
        return np.zeros((0, 2), dtype=np.float32), float("nan"), float("nan"), 0, n_input
    dx = float(np.median(d[inl, 0]))
    dy = float(np.median(d[inl, 1]))
    return cur[inl].astype(np.float32), dx, dy, int(inl.sum()), n_input


# --------------------------------------------------------------------------- #
# 统计：拟合、分箱、边界
# --------------------------------------------------------------------------- #
def fit_through_origin(xs: Sequence[float], ys: Sequence[float]) -> Optional[Dict[str, float]]:
    """过原点最小二乘 y = k·x，附 R²（以 y 均值为总平方和）。"""
    x = np.asarray(list(xs), dtype=np.float64)
    y = np.asarray(list(ys), dtype=np.float64)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if x.size < 3:
        return None
    denom = float(np.sum(x * x))
    if denom <= 1e-12:
        return None
    k = float(np.sum(x * y) / denom)
    resid = y - k * x
    ss_res = float(np.sum(resid**2))
    ss_tot = float(np.sum((y - float(np.mean(y))) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-15 else (1.0 if ss_res < 1e-15 else 0.0)
    return {"slope": k, "r2": r2, "n": int(x.size)}


def robust_slope(xs: Sequence[float], ys: Sequence[float], min_abs_x: float = 1e-3) -> Optional[float]:
    x = np.asarray(list(xs), dtype=np.float64)
    y = np.asarray(list(ys), dtype=np.float64)
    ok = np.isfinite(x) & np.isfinite(y) & (np.abs(x) >= min_abs_x)
    if int(ok.sum()) < 5:
        return None
    return float(np.median(y[ok] / x[ok]))


def binned_curve(
    samples: Sequence[Mapping[str, float]], bin_width: float, max_bins: int = 30
) -> List[Dict[str, Any]]:
    """按 |v| 分箱，给每箱 median/p95 |e| 与预测中位数。"""
    speeds = [abs(float(s["speed_mps"])) for s in samples if math.isfinite(float(s["speed_mps"]))]
    if not speeds or bin_width <= 0:
        return []
    vmax = max(speeds)
    nmax = min(max_bins, int(math.floor(vmax / bin_width)) + 1)
    bins: List[Dict[str, Any]] = []
    for i in range(nmax):
        lo = i * bin_width
        hi = lo + bin_width
        group = [
            s
            for s in samples
            if math.isfinite(float(s["speed_mps"]))
            and lo <= abs(float(s["speed_mps"])) < (hi if i < nmax - 1 else hi + 1e-9)
        ]
        if not group:
            continue
        abs_e = np.abs([float(s["error"]) for s in group if math.isfinite(float(s["error"]))])
        abs_p = np.abs([float(s["pred_error"]) for s in group if math.isfinite(float(s["pred_error"]))])
        if abs_e.size == 0:
            continue
        bins.append(
            {
                "v_lo": float(lo),
                "v_hi": float(hi),
                "v_center": float((lo + hi) / 2.0),
                "n": int(abs_e.size),
                "median_abs_error": float(np.median(abs_e)),
                "p95_abs_error": float(np.percentile(abs_e, 95)),
                "median_abs_pred": float(np.median(abs_p)) if abs_p.size else None,
                "median_speed": float(np.median([abs(float(s["speed_mps"])) for s in group])),
            }
        )
    return bins


def crossing_speed(
    bins: Sequence[Mapping[str, Any]],
    threshold: float,
    key: str = "median_abs_error",
    min_count: int = 5,
) -> Dict[str, Any]:
    """在分箱中位曲线上插值求首次越过 threshold 的速度。"""
    usable = [b for b in bins if int(b.get("n", 0)) >= min_count and b.get(key) is not None]
    if not usable:
        return {"v_mps": None, "method": "not_enough_bins", "threshold": threshold}
    if float(usable[0][key]) >= threshold:
        return {
            "v_mps": None,
            "method": "already_above_at_first_bin",
            "threshold": threshold,
            "v_lo": 0.0,
            "v_hi": float(usable[0]["v_hi"]),
        }
    for a, b in zip(usable, usable[1:]):
        ya, yb = float(a[key]), float(b[key])
        if ya < threshold <= yb:
            t = (threshold - ya) / (yb - ya) if yb > ya else 0.0
            v = float(a["v_center"]) + t * (float(b["v_center"]) - float(a["v_center"]))
            return {
                "v_mps": v,
                "method": "bin_interp",
                "threshold": threshold,
                "bracket_v": [float(a["v_center"]), float(b["v_center"])],
            }
    return {
        "v_mps": None,
        "method": "not_reached",
        "threshold": threshold,
        "v_max_used": float(usable[-1]["v_hi"]),
    }


# --------------------------------------------------------------------------- #
# 图像标注
# --------------------------------------------------------------------------- #
def draw_overlay(
    gray: np.ndarray,
    box: BBox,
    points: Optional[np.ndarray],
    lines: Sequence[str],
    out_path: Path,
) -> None:
    canvas = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR) if gray.ndim == 2 else gray.copy()
    h, w = canvas.shape[:2]
    for x in range(0, w, 40):
        cv2.line(canvas, (x, 0), (x, h - 1), (60, 60, 60), 1)
        if x % 80 == 0:
            cv2.putText(canvas, str(x), (x + 2, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 220, 220), 1)
    for y in range(0, h, 40):
        cv2.line(canvas, (0, y), (w - 1, y), (60, 60, 60), 1)
        if y % 80 == 0:
            cv2.putText(canvas, str(y), (2, y + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 220, 220), 1)
    x1, y1, x2, y2 = box
    cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 255, 0), 2)
    if points is not None and len(points):
        for px, py in points:
            cv2.circle(canvas, (int(round(px)), int(round(py))), 2, (0, 0, 255), -1)
    for i, text in enumerate(lines):
        y = 40 + i * 18
        cv2.putText(canvas, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(canvas, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def run_static(
    args: argparse.Namespace,
    pipeline,
    calib: CalibrationResult,
    pattern: Tuple[int, int],
) -> Dict[str, Any]:
    replay = PairReplay(args.static_root)
    f = float(calib.focal_px)
    b = float(calib.baseline_m)
    box: Optional[BBox] = None
    box_source = "none"
    rows: List[Dict[str, Any]] = []
    skews: List[float] = []
    debug_saved = False

    for i, (rec, left, right) in enumerate(replay):
        if i >= args.static_frames:
            break
        result = pipeline.process(left, right)
        gray = as_gray(result.rectified_left)
        if box is None:
            box, box_source = locate_box(gray, pattern, args.box)
            if box is None:
                debug_path = Path(args.out).with_suffix(".debug.png")
                draw_overlay(
                    gray,
                    (0, 0, gray.shape[1] - 1, gray.shape[0] - 1),
                    None,
                    ["No board found", "pass --box x1,y1,x2,y2", "see 40px grid"],
                    debug_path,
                )
                raise RuntimeError(
                    f"静止段第一帧没找到目标板；已写出带坐标网格的图 {debug_path}，"
                    "请用 --box x1,y1,x2,y2 指定板的内接区域后重跑"
                )
            print(f"[motion] 目标框 {box}（来源 {box_source}）")
        sample = region_depth(result.fused.disp, result.fused.valid, box, f, b)
        if sample is None:
            continue
        skews.append(rec.ts_diff_ns / 1e6)
        rows.append(
            {
                "pair_id": rec.pair_id,
                "seq": rec.seq,
                "disp_px": sample["disp_px"],
                "depth_m": sample["depth_m"],
                "coverage": sample["coverage"],
                "kept_ratio": sample["kept_ratio"],
                "skew_ms": rec.ts_diff_ns / 1e6,
            }
        )
        if not debug_saved:
            pts = detect_points(gray, shrink_box(box, 0.1))
            draw_overlay(
                gray,
                box,
                pts,
                [
                    f"static pair {rec.pair_id}",
                    f"Z0(depth)={sample['depth_m']:.3f}m d={sample['disp_px']:.2f}px",
                ],
                Path(args.out).with_suffix(".debug.png"),
            )
            debug_saved = True

    if not rows:
        raise RuntimeError("静止段没有有效深度帧，检查 --box / 曝光 / 标定")

    d0 = float(np.median([r["disp_px"] for r in rows]))
    z0 = f * b / d0
    payload: Dict[str, Any] = {
        "kind": "static",
        "generated_at": _now_iso(),
        "replay_root": str(Path(args.static_root)),
        "calib": str(Path(args.calib)),
        "config": args.config,
        "calib_info": {
            "focal_px": f,
            "baseline_m": b,
            "rotation_deg": int(calib.rotation_deg),
        },
        "box_xyxy": list(box),
        "box_source": box_source,
        "z0_m": z0,
        "d0_px": d0,
        "frames": len(rows),
        "depth_median_m": float(np.median([r["depth_m"] for r in rows])),
        "depth_std_mm": float(np.std([r["depth_m"] for r in rows], ddof=1) * 1000) if len(rows) > 1 else 0.0,
        "coverage_median": float(np.median([r["coverage"] for r in rows])),
        "skew_ms": summarize(skews),
        "per_frame": rows,
        "warnings": [],
    }
    if (payload["box_xyxy"][2] - payload["box_xyxy"][0]) > 0.5 * gray.shape[1]:
        payload["warnings"].append("目标框超过画面宽度一半，自动检测可能框到了背景；建议用 --box 指定")
    return payload


def run_moving(
    args: argparse.Namespace,
    pipeline,
    calib: CalibrationResult,
    pattern: Tuple[int, int],
    baseline: Mapping[str, Any],
) -> Dict[str, Any]:
    replay = PairReplay(args.replay_root)
    f = float(calib.focal_px)
    b = float(calib.baseline_m)
    z0 = float(baseline["z0_m"])
    base_box = tuple(int(v) for v in baseline["box_xyxy"])
    warnings: List[str] = []
    box: Optional[BBox] = None
    points: Optional[np.ndarray] = None
    prev_gray: Optional[np.ndarray] = None
    prev_ts_ns: Optional[int] = None
    prev_box: Optional[BBox] = None
    rows: List[Dict[str, Any]] = []
    skipped: List[Dict[str, Any]] = []
    debug_saved = False
    shape_seen: Optional[Tuple[int, int]] = None

    if baseline.get("calib_info"):
        info = baseline["calib_info"]
        if abs(float(info.get("focal_px", f)) - f) > 0.5 or abs(float(info.get("baseline_m", b)) - b) > 1e-4:
            warnings.append("静止基线与本次标定的 f/B 不一致，速度/预测口径可能混用")

    for i, (rec, left, right) in enumerate(replay):
        if i >= args.max_frames:
            break
        result = pipeline.process(left, right)
        gray = as_gray(result.rectified_left)
        if shape_seen is None:
            shape_seen = gray.shape[:2]
            if abs(shape_seen[1] - (base_box[2] - base_box[0])) > 0.5 * shape_seen[1]:
                warnings.append("当前画面与静止基线宽度差很多，box 可能不适用")
        if box is None:
            # 首次进入：优先 --box，其次静止基线框（夹到当前画面），最后自动找
            box = parse_box(args.box, gray.shape) or clamp_box(base_box, gray.shape)
            points = detect_points(gray, shrink_box(box, 0.1))
            if len(points) < args.min_points:
                alt, src = locate_box(gray, pattern, None)
                if alt is not None:
                    box = alt
                    points = detect_points(gray, shrink_box(box, 0.1))
                    warnings.append(f"起始框特征不足，改用自动框（{src}）")
            if len(points) < args.min_points:
                skipped.append({"pair_id": rec.pair_id, "reason": "init_no_features",
                                "n_points": int(len(points))})
                box, points = None, None
                prev_gray, prev_ts_ns, prev_box = None, None, None
                continue
            prev_gray, prev_ts_ns, prev_box = gray, rec.ts_left_ns, box
            rows.append({"pair_id": rec.pair_id, "seq": rec.seq, "init": True, "n_points": int(len(points))})
            continue

        assert prev_gray is not None and prev_ts_ns is not None and prev_box is not None
        dt_s = (rec.ts_left_ns - prev_ts_ns) / 1e9
        if dt_s <= 0:
            skipped.append({"pair_id": rec.pair_id, "reason": "dt<=0", "dt_s": dt_s})
            prev_gray, prev_ts_ns = gray, rec.ts_left_ns
            continue

        kept, dx, dy, n_kept, n_in = track_points(prev_gray, gray, points)
        if n_kept < args.min_points:
            skipped.append({"pair_id": rec.pair_id, "reason": "track_lost", "n_kept": n_kept, "n_in": n_in})
            # 板可能已离开旧框：用扩大 25% 的框重找一次
            alt = expand_box(prev_box, 0.25, gray.shape)
            points = detect_points(gray, shrink_box(alt, 0.05))
            if len(points) < args.min_points:
                warnings.append(f"pair {rec.pair_id} 跟踪丢失且重找失败，后续不再计入")
                break
            box = alt
            prev_gray, prev_ts_ns, prev_box = gray, rec.ts_left_ns, alt
            continue

        shift = int(round(dx))
        box = clamp_box((prev_box[0] + shift, prev_box[1], prev_box[2] + shift, prev_box[3]), gray.shape)
        if box[2] - box[0] < 16:
            warnings.append("目标框已移出画面，提前结束")
            break

        cur_dt = (rec.ts_left_ns - prev_ts_ns) / 1e9
        v = speed_from_shift(dx, z0, f, cur_dt)
        skew_s = rec.ts_diff_ns / 1e9
        pred = v * skew_s / b if math.isfinite(v) else float("nan")
        sample = region_depth(result.fused.disp, result.fused.valid, shrink_box(box, 0.05), f, b)
        row: Dict[str, Any] = {
            "pair_id": rec.pair_id,
            "seq": rec.seq,
            "t_s": cur_dt,
            "dx_px": dx,
            "dy_px": dy,
            "speed_mps": v,
            "skew_ms": rec.ts_diff_ns / 1e6,
            "pred_error": pred,
            "n_points": n_kept,
            "box_xyxy": list(box),
        }
        if sample is not None:
            e = sample["depth_m"] / z0 - 1.0
            row.update(
                {
                    "disp_px": sample["disp_px"],
                    "depth_m": sample["depth_m"],
                    "error": e,
                    "coverage": sample["coverage"],
                }
            )
            rows.append(row)
        else:
            row["error"] = None
            skipped.append({"pair_id": rec.pair_id, "reason": "no_depth"})
            rows.append(row)

        if not debug_saved:
            draw_overlay(
                gray,
                box,
                kept,
                [
                    f"pair {rec.pair_id} v={v:.3f}m/s e={row.get('error') or 0:.3f}",
                    f"skew={rec.ts_diff_ns/1e6:.1f}ms dt={cur_dt*1000:.1f}ms",
                ],
                Path(args.out).with_suffix(".debug.png"),
            )
            debug_saved = True

        points = detect_points(gray, shrink_box(box, 0.05)) if n_kept < args.min_points * 2 else kept
        prev_gray, prev_ts_ns, prev_box = gray, rec.ts_left_ns, box

    usable = [
        r for r in rows if r.get("error") is not None and r.get("speed_mps") is not None
        and math.isfinite(float(r["speed_mps"])) and math.isfinite(float(r["error"]))
    ]
    for r in usable:
        r["pred_error"] = float(r["speed_mps"]) * float(r["skew_ms"]) / 1000.0 / b
    xs = [float(r["speed_mps"]) * float(r["skew_ms"]) / 1000.0 / b for r in usable]
    ys = [float(r["error"]) for r in usable]
    speed_abs = [abs(float(r["speed_mps"])) for r in usable]
    # 近静止时 e 只是深度噪声，x 也接近 0；此时拟合斜率和外推边界都没有意义。
    fit_ok = bool(speed_abs) and max(speed_abs) >= 0.02
    fit = fit_through_origin(xs, ys) if fit_ok else None
    robust = robust_slope(xs, ys) if fit_ok else None
    bins = binned_curve(usable, args.bin_width)
    thresholds = [float(t) for t in args.thresholds.split(",") if t.strip()]
    bounds = {f"{t:g}": crossing_speed(bins, t) for t in thresholds}
    speeds = [abs(float(r["speed_mps"])) for r in usable]
    abs_e = [abs(float(r["error"])) for r in usable]
    median_skew_s = float(np.median([float(r["skew_ms"]) for r in usable])) / 1000.0 if usable else None
    slope_for_bound = robust if robust is not None else (fit["slope"] if fit else None)
    predicted_v: Dict[str, Optional[float]] = {}
    for t in thresholds:
        if slope_for_bound and median_skew_s and abs(slope_for_bound) > 1e-6:
            predicted_v[f"{t:g}"] = float(t * b / (abs(slope_for_bound) * median_skew_s))
        else:
            predicted_v[f"{t:g}"] = None

    payload: Dict[str, Any] = {
        "kind": "moving",
        "generated_at": _now_iso(),
        "replay_root": str(Path(args.replay_root)),
        "static_json": str(Path(args.static_json)),
        "calib": str(Path(args.calib)),
        "config": args.config,
        "baseline": {
            "z0_m": z0,
            "d0_px": baseline.get("d0_px"),
            "box_xyxy": list(base_box),
        },
        "calib_info": {"focal_px": f, "baseline_m": b, "rotation_deg": int(calib.rotation_deg)},
        "frames_read": len(rows),
        "frames_used": len(usable),
        "speed_mps": summarize(speeds),
        "abs_error": summarize(abs_e),
        "signed_error": summarize(ys),
        "skew_ms": summarize([float(r["skew_ms"]) for r in usable]),
        "fit": fit,
        "fit_robust_slope": robust,
        "predicted_boundary": {
            "formula": "v = threshold*B/|slope|/median_skew（用实测斜率外推；斜率≈1 时即 v=threshold*B/skew）",
            "median_skew_ms": float(np.median([float(r["skew_ms"]) for r in usable])) if usable else None,
            "v_mps": predicted_v,
        },
        "bins": bins,
        "boundaries": bounds,
        "skipped": skipped[:50],
        "per_frame": rows,
        "warnings": warnings,
    }
    if not usable:
        payload["warnings"].append("样本不足，无法做 e–v 拟合")
    elif not fit_ok:
        payload["warnings"].append(
            f"速度范围过小（max |v|={max(speed_abs):.4f} m/s < 0.02）：不做 e–v 拟合与外推，"
            "边界仅由实测分箱给出"
        )
    if robust is not None and abs(abs(robust) - 1.0) > 0.4:
        payload["warnings"].append(
            f"实测斜率 {robust:.2f} 与解析预测 1.0 相差较大：检查推板方向是否沿基线、"
            "板是否前后晃动、跟踪是否跟错"
        )
    return payload


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="运动场景时差误差实测（手推 + 视频反算速度）")
    ap.add_argument("--static-root", default=None, help="静止段录制目录")
    ap.add_argument("--replay-root", default=None, help="运动段录制目录")
    ap.add_argument("--static-json", default=None, help="静止基线 JSON（运动段必填）")
    ap.add_argument("--calib", required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--box", default=None, help="板的内接框 x1,y1,x2,y2（校正后左图坐标）")
    ap.add_argument("--pattern", default="9x6", help="棋盘内角点 列x行")
    ap.add_argument("--static-frames", type=int, default=40)
    ap.add_argument("--max-frames", type=int, default=200)
    ap.add_argument("--min-points", type=int, default=8)
    ap.add_argument("--bin-width", type=float, default=0.05)
    ap.add_argument("--thresholds", default="0.05,0.10")
    args = ap.parse_args(list(argv) if argv is not None else None)

    if not args.static_root and not args.replay_root:
        ap.error("至少给 --static-root 或 --replay-root")
    if args.static_root and args.replay_root:
        ap.error("分两步跑：先 --static-root 写 static.json，再 --replay-root + --static-json")
    if args.replay_root and not args.static_json:
        ap.error("运动段需要 --static-json（先跑静止段）")
    if not str(args.out).strip():
        ap.error("--out 不能为空")
    if args.static_frames < 1:
        ap.error("--static-frames 必须 >= 1")
    if args.max_frames < 1:
        ap.error("--max-frames 必须 >= 1")
    if args.min_points < 2:
        ap.error("--min-points 必须 >= 2")
    if not math.isfinite(args.bin_width) or args.bin_width <= 0.0:
        ap.error(f"--bin-width 必须是有限正数，收到 {args.bin_width!r}")
    try:
        thresholds = [float(t) for t in args.thresholds.split(",") if t.strip()]
    except ValueError as exc:
        ap.error(f"--thresholds 解析失败: {exc}")
    if not thresholds or any(not math.isfinite(t) or t < 0 for t in thresholds):
        ap.error("--thresholds 需为逗号分隔的非负有限数，例如 0.05,0.10")
    args.thresholds = ",".join(f"{t:g}" for t in thresholds)
    try:
        pattern = parse_pattern(args.pattern)
        if args.box is not None:
            parse_box(args.box, (2, 2))
    except ValueError as exc:
        ap.error(str(exc))

    out = Path(args.out)
    try:
        cfg = load_config(args.config)
        calib = CalibrationResult.load(args.calib)
        pipeline = build_pipeline(cfg, calib)
        out.parent.mkdir(parents=True, exist_ok=True)

        if args.static_root:
            payload = run_static(args, pipeline, calib, pattern)
            out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            print(json.dumps({
                k: payload[k]
                for k in ("z0_m", "d0_px", "box_xyxy", "box_source", "frames", "depth_std_mm", "skew_ms", "warnings")
            }, ensure_ascii=False, indent=2))
            print(f"已写入 {out}")
            return 0 if payload.get("frames") else 2

        baseline = json.loads(Path(args.static_json).read_text(encoding="utf-8"))
        if not isinstance(baseline, dict):
            raise ValueError(f"--static-json 顶层必须是对象: {args.static_json}")
        payload = run_moving(args, pipeline, calib, pattern, baseline)
        out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(
            json.dumps(
                {
                    k: payload.get(k)
                    for k in ("frames_used", "speed_mps", "abs_error", "fit", "fit_robust_slope", "boundaries", "warnings")
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        print(f"已写入 {out}")
        return 0 if payload.get("frames_used") else 2
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, yaml.YAMLError) as exc:
        print(f"[motion] 失败: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
