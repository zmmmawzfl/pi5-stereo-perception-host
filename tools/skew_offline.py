"""离线评估双目时间错位（skew）对深度的影响。

做法：用一段**静止**的双目录制当"真值场景"，人为给右目加一个水平重采样，
模拟两目曝光之间整机沿基线方向匀速平移造成的视差变化，再跑真实 StereoPipeline，
量深度相对参考深度的偏差。

模型（一阶，足够指导阈值）::

    ΔB = v · Δt                    # 两目曝光之间基线变化
    Δd = f · ΔB / Z                # 视差变化（Z 为参考深度）
    Z' = f·B' / (d + Δd)           # 用旧基线 B 解算
    |ΔZ|/Z = ΔB / (B + ΔB)         # 与 Z 无关，只由 v·Δt/B 决定

正速度约定：右目在 Δt 内沿 +x（远离左目、基线增大）移动，右目内容向左移 s=Δd 像素。

边界（必须和结论一起说）：

- 只模拟**沿基线方向的平移**，不含绕光轴/俯仰旋转、沿光轴运动、滚动快门；
- 参考深度是同一对"未加错位"的管线输出，不是绝对真值，所以误差里含 SGBM 自身噪声；
- 静态录制本身两目也有时间差（本段约 113 ms），但场景静止，不产生运动误差；
  扫描的 Δt 是**变量**，不是录制自带时间差；
- 不改变默认算法参数，不代表实机运动可用。

用法::

    python -m tools.skew_offline \
        --replay-root ../runs/weak_wall_20261213/wall_174 \
        --calib data/calib/stereo_calib_640.npz \
        --config configs/pc640.yaml \
        --out ../runs/skew-offline-demo --pairs 8

注意：配置里若启用了 temporal（如 pc640_live.yaml），本工具会打印警告并临时关闭它
——扫描的每一对都是独立场景，跨帧 temporal 状态会污染结果。
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import yaml

from pc.calib.calibrate import CalibrationResult, rotate_image
from pc.pipeline import StereoPipeline, build_pipeline
from shared.config import load_config
from shared.recording import PairReplay, RecordedPair

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPLAY = REPO_ROOT.parent / "runs" / "weak_wall_20261213" / "wall_174"
DEFAULT_CALIB = REPO_ROOT / "data" / "calib" / "stereo_calib_640.npz"
DEFAULT_CONFIG = REPO_ROOT / "configs" / "pc640.yaml"


# --------------------------------------------------------------------------- #
# 几何
# --------------------------------------------------------------------------- #
def theory_rel_error(speed_mps: float, dt_s: float, baseline_m: float) -> float:
    """基线平移 v·Δt 造成的深度相对误差（幅值，闭式解）。"""
    db = float(speed_mps) * float(dt_s)
    if not math.isfinite(db):
        raise ValueError("speed_mps/dt_s 必须是有限数")
    if not math.isfinite(float(baseline_m)) or baseline_m <= 0:
        raise ValueError("baseline_m 必须为正")
    return db / (float(baseline_m) + db)


def skew_shift_map(
    depth: np.ndarray,
    focal_px: float,
    speed_mps: float,
    dt_s: float,
    max_frac: float = 0.25,
    mode: str = "perpixel",
) -> np.ndarray:
    """返回右目需要施加的水平位移图 s（像素，正值=内容向左移）。

    深度无效的像素用有效位移的中位数填充，避免在中位数滤波/插值时把 0 混进
    有效区域；位移再夹到 ±max_frac·W，防止近距噪声把某一列拉飞。
    """
    depth = np.asarray(depth, dtype=np.float32)
    if depth.ndim != 2:
        raise ValueError("depth 必须是 HxW")
    h, w = depth.shape
    ok = np.isfinite(depth) & (depth > 0)
    if not ok.any():
        raise ValueError("深度图没有有效像素，无法合成位移")
    db = float(speed_mps) * float(dt_s)
    if mode == "global":
        z0 = float(np.median(depth[ok]))
        s = np.full((h, w), float(focal_px) * db / z0, dtype=np.float32)
    elif mode == "perpixel":
        raw = np.zeros_like(depth)
        np.divide(float(focal_px) * db, depth, out=raw, where=ok)
        raw[~ok] = float(np.median(raw[ok]))
        s = raw
    else:
        raise ValueError(f"未知 mode: {mode}")
    limit = float(max_frac) * w
    return np.clip(s, -limit, limit).astype(np.float32)


def warp_right_for_skew(
    right_bgr: np.ndarray,
    shift: np.ndarray,
    calib: CalibrationResult,
    border: int = cv2.BORDER_REPLICATE,
) -> np.ndarray:
    """把右目按 shift 水平重采样；shift 定义在校正/旋转后的坐标系里。

    先按标定角度旋转，位移，再旋回相机原始方向；交给 pipeline 时它会再转一次，
    净效果正好是"旋转后的右目被平移"。
    """
    rot = int(calib.rotation_deg) % 360
    rr = rotate_image(right_bgr, rot) if rot else right_bgr
    h, w = rr.shape[:2]
    shift = np.asarray(shift, dtype=np.float32)
    if shift.shape != (h, w):
        raise ValueError(f"shift 形状 {shift.shape} 与旋转后右目 {(h, w)} 不一致")
    xs = np.arange(w, dtype=np.float32)[None, :]
    ys = np.arange(h, dtype=np.float32)[:, None]
    map_x = xs + shift
    map_y = np.broadcast_to(ys, (h, w)).copy()
    shifted = cv2.remap(rr, map_x, map_y, cv2.INTER_LINEAR, borderMode=border)
    return rotate_image(shifted, (360 - rot) % 360) if rot else shifted


# --------------------------------------------------------------------------- #
# 指标
# --------------------------------------------------------------------------- #
def depth_error_metrics(
    ref: np.ndarray,
    test: np.ndarray,
    zmin: float = 0.4,
    zmax: float = 3.0,
) -> Dict[str, float]:
    """相对参考深度的误差；只统计两图都有效且在 [zmin,zmax] 的像素。"""
    ref = np.asarray(ref, dtype=np.float32)
    test = np.asarray(test, dtype=np.float32)
    if ref.shape != test.shape:
        raise ValueError("ref/test 形状不一致")
    if not (math.isfinite(zmin) and math.isfinite(zmax)) or zmin <= 0 or zmin >= zmax:
        raise ValueError(f"要求 0 < zmin < zmax 且有限，收到 zmin={zmin!r}, zmax={zmax!r}")
    base_ok = np.isfinite(ref) & (ref >= zmin) & (ref <= zmax)
    n_base = int(base_ok.sum())
    if n_base == 0:
        raise ValueError(f"参考深度在 [{zmin},{zmax}] m 内没有有效像素")
    test_ok = base_ok & np.isfinite(test) & (test > 0)
    n_test = int(test_ok.sum())
    if n_test == 0:
        return {
            "base_px": n_base, "px": 0, "coverage": 0.0,
            "abs_p50": float("nan"), "abs_p95": float("nan"), "abs_mean": float("nan"),
            "rel_p50": float("nan"), "gt5": float("nan"), "gt10": float("nan"),
        }
    rel = (test[test_ok] - ref[test_ok]) / ref[test_ok]
    absrel = np.abs(rel)
    return {
        "base_px": n_base,
        "px": n_test,
        "coverage": n_test / n_base,
        "abs_p50": float(np.median(absrel)),
        "abs_p95": float(np.percentile(absrel, 95)),
        "abs_mean": float(absrel.mean()),
        "rel_p50": float(np.median(rel)),
        "gt5": float((absrel > 0.05).mean()),
        "gt10": float((absrel > 0.10).mean()),
    }


def aggregate_rows(rows: Sequence[Dict[str, Any]], speeds: Sequence[float], skews_ms: Sequence[float]) -> List[Dict[str, Any]]:
    """把逐对结果聚合成 (速度, Δt) 一行：分位数取逐对中位数，比例按像素加权。"""
    out: List[Dict[str, Any]] = []
    for v in speeds:
        for dt_ms in skews_ms:
            sub = [r for r in rows if r["speed_mps"] == v and r["dt_ms"] == dt_ms]
            if not sub:
                continue
            px = sum(r["px"] for r in sub)
            base_px = sum(r["base_px"] for r in sub)

            def wmean(key: str) -> float:
                if px <= 0:
                    return float("nan")
                return sum(r[key] * r["px"] for r in sub) / px

            out.append({
                "speed_mps": v,
                "dt_ms": dt_ms,
                "pairs": len(sub),
                "px": px,
                "coverage": sum(r["coverage"] * r["base_px"] for r in sub) / base_px if base_px else 0.0,
                "abs_p50": float(np.median([r["abs_p50"] for r in sub])),
                "abs_p95": float(np.median([r["abs_p95"] for r in sub])),
                "abs_mean": float(np.median([r["abs_mean"] for r in sub])),
                "rel_p50": float(np.median([r["rel_p50"] for r in sub])),
                "gt5": wmean("gt5"),
                "gt10": wmean("gt10"),
                "theory": theory_rel_error(v, dt_ms / 1000.0, float(sub[0]["baseline_m"])),
            })
    return out


# --------------------------------------------------------------------------- #
# 扫描
# --------------------------------------------------------------------------- #
def select_records(replay: PairReplay, limit: Optional[int]) -> List[RecordedPair]:
    recs = list(replay.records)
    if limit is not None:
        if int(limit) < 1:
            raise ValueError(f"--pairs 必须 >= 1，收到 {limit!r}")
        if int(limit) >= len(recs):
            return recs
    if limit is None:
        return recs
    idx = np.linspace(0, len(recs) - 1, int(limit)).round().astype(int)
    return [recs[i] for i in sorted(set(int(i) for i in idx))]


def run_sweep(
    pipeline: StereoPipeline,
    replay: PairReplay,
    calib: CalibrationResult,
    speeds: Sequence[float],
    skews_ms: Sequence[float],
    limit: Optional[int] = None,
    zmin: float = 0.4,
    zmax: float = 3.0,
    mode: str = "perpixel",
    max_frac: float = 0.25,
    progress: bool = True,
) -> List[Dict[str, Any]]:
    records = select_records(replay, limit)
    if not records:
        raise ValueError("录制目录没有帧对")
    if not (math.isfinite(max_frac) and 0.0 < max_frac <= 1.0):
        raise ValueError(f"max_frac 必须在 (0, 1] 内，收到 {max_frac!r}")
    if not (math.isfinite(zmin) and math.isfinite(zmax)) or zmin <= 0 or zmin >= zmax:
        raise ValueError(f"要求 0 < zmin < zmax 且有限，收到 zmin={zmin!r}, zmax={zmax!r}")
    for v in list(speeds) + list(skews_ms):
        if not math.isfinite(float(v)) or float(v) < 0:
            raise ValueError(f"速度/错位必须是非负有限数，收到 {v!r}")
    if not speeds or not skews_ms:
        raise ValueError("speeds/skews_ms 不能为空")
    rows: List[Dict[str, Any]] = []
    t_start = time.perf_counter()
    for i, rec in enumerate(records):
        left, right = replay.load(rec)
        base = pipeline.process(left, right)
        ref = base.depth
        # v=0 的恒等检查：位移全 0，输出应与基线逐像素一致
        quick = [(0.0, float(skews_ms[0]))] + [(v, dt) for v in speeds for dt in skews_ms]
        for v, dt_ms in quick:
            shift = skew_shift_map(
                ref, calib.focal_px, v, dt_ms / 1000.0, max_frac=max_frac, mode=mode
            )
            shifted_right = warp_right_for_skew(right, shift, calib)
            res = pipeline.process(left, shifted_right)
            m = depth_error_metrics(ref, res.depth, zmin=zmin, zmax=zmax)
            rows.append({
                "pair_index": i,
                "pair_id": rec.pair_id,
                "seq": rec.seq,
                "ts_diff_ms": rec.ts_diff_ns / 1e6,
                "speed_mps": float(v),
                "dt_ms": float(dt_ms),
                "mode": mode,
                "shift_med": float(np.median(shift)),
                "shift_max": float(np.max(np.abs(shift))),
                "baseline_m": float(calib.baseline_m),
                **m,
            })
        if progress:
            elapsed = time.perf_counter() - t_start
            print(
                f"[skew-offline] pair {i + 1}/{len(records)} seq={rec.seq} "
                f"({elapsed:.1f}s, {elapsed / (i + 1):.2f}s/pair)",
                flush=True,
            )
    return rows


# --------------------------------------------------------------------------- #
# 输出
# --------------------------------------------------------------------------- #
def _fmt(x: float, nd: int = 4) -> str:
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return "nan"
    return f"{x:.{nd}f}"


def write_csv(path: Path, rows: Sequence[Dict[str, Any]], fields: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=list(fields), extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(r[k], 6) if isinstance(r.get(k), float) else r.get(k)) for k in fields})


def write_markdown(
    path: Path,
    summary: Sequence[Dict[str, Any]],
    speed_list: Sequence[float],
    skews_ms: Sequence[float],
    meta: Dict[str, Any],
) -> None:
    lines: List[str] = []
    lines.append("# 离线双目错位扫描（合成运动）\n")
    lines.append(f"- 生成时间：{meta['created_at']}")
    lines.append(f"- 主机：{meta.get('host', '?')} / Python {meta.get('python', '?')} / OpenCV {meta.get('opencv', '?')}")
    lines.append(f"- 录制：`{meta['replay_root']}`（{meta['recording_pairs']} 对；本段 ts_diff 中位 {_fmt(meta['ts_diff_median_ms'], 1)} ms，范围 {_fmt(meta['ts_diff_min_ms'], 1)}–{_fmt(meta['ts_diff_max_ms'], 1)} ms）")
    lines.append(f"- 标定：`{meta['calib']}`（B={meta['baseline_m']:.6f} m，f={meta['focal_px']:.3f} px，rotation={meta['rotation_deg']}°）")
    lines.append(f"- 配置：`{meta['config']}`（numDisparities={meta['num_disparities']}，subpixel={meta['subpixel']}）")
    lines.append(f"- 口径：正速度 = 右目在 Δt 内沿 +x（基线增大）移动；右目按 Δd=f·ΔB/Z(x,y) 重采样；参考深度 = 同一对未加错位的管线输出；误差=(Z'−Z)/Z，只统计 {meta['zmin']}–{meta['zmax']} m 内两图都有效的像素。")
    lines.append("")
    lines.append("理论值 = ΔB/(B+ΔB)，与 Z 无关；下表误差是幅值（中位/95 分位/超阈像素占比）。\n")
    for dt_ms in skews_ms:
        sub = [r for r in summary if r["dt_ms"] == dt_ms]
        if not sub:
            continue
        lines.append(f"## Δt = {dt_ms:g} ms\n")
        lines.append("| v (m/s) | p50 | p95 | >5% | >10% | 覆盖 | 理论 |")
        lines.append("|---:|---:|---:|---:|---:|---:|---:|")
        for r in sub:
            lines.append(
                f"| {r['speed_mps']:.2f} | {r['abs_p50']*100:.1f}% | {r['abs_p95']*100:.1f}% | "
                f"{r['gt5']*100:.0f}% | {r['gt10']*100:.0f}% | {r['coverage']*100:.0f}% | {r['theory']*100:.1f}% |"
            )
        lines.append("")
    # 阈值：p95 首次超过 10% 的速度
    lines.append("## 阈值（p95 首次 ≥ 10%）\n")
    lines.append("| Δt (ms) | 首个 v (m/s) | 该点 p95 |")
    lines.append("|---:|---:|---:|")
    for dt_ms in skews_ms:
        sub = sorted([r for r in summary if r["dt_ms"] == dt_ms], key=lambda r: r["speed_mps"])
        hit = next((r for r in sub if r["abs_p95"] >= 0.10), None)
        if hit:
            lines.append(f"| {dt_ms:g} | {hit['speed_mps']:.2f} | {hit['abs_p95']*100:.1f}% |")
        else:
            lines.append(f"| {dt_ms:g} | 未到 10% | — |")
    lines.append("")
    lines.append("## 不能宣称\n")
    lines.append("- 这是**合成**错位，不是实机运动实测；只含沿基线方向平移，不含旋转、沿光轴运动、滚动快门。")
    lines.append("- 参考深度本身来自同一管线，误差含 SGBM 噪声；p95 对弱纹理/边缘敏感。")
    lines.append("- 不改变默认算法参数，不代表实机运动可用。\n")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def _svg_escape(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def write_svg(
    path: Path,
    summary: Sequence[Dict[str, Any]],
    skews_ms: Sequence[float],
    width: int = 760,
    height: int = 460,
) -> None:
    """不依赖 matplotlib 的 p50 曲线（v 为横轴，每个 Δt 一条线）。"""
    colors = ["#1f77b4", "#d62728", "#2ca02c", "#ff7f0e", "#9467bd", "#8c564b"]
    left, right, top, bottom = 70, 20, 30, 55
    pw, ph = width - left - right, height - top - bottom
    speeds = sorted({r["speed_mps"] for r in summary})
    vmax = max(speeds) if speeds else 1.0
    ymax_data = max((r["abs_p50"] for r in summary), default=0.05)
    ymax = max(0.05, ymax_data * 1.15)

    def px(v: float) -> float:
        return left + (v / vmax) * pw

    def py(y: float) -> float:
        return top + ph - (y / ymax) * ph

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{left}" y="20" font-family="sans-serif" font-size="14">离线错位扫描：深度误差 p50 vs 速度</text>',
    ]
    # 网格与刻度
    for k in range(6):
        y = ymax * k / 5
        yy = py(y)
        parts.append(f'<line x1="{left}" y1="{yy:.1f}" x2="{left + pw}" y2="{yy:.1f}" stroke="#e5e5e5"/>')
        parts.append(f'<text x="{left - 8}" y="{yy + 4:.1f}" text-anchor="end" font-family="sans-serif" font-size="11">{y*100:.0f}%</text>')
    for k in range(6):
        v = vmax * k / 5
        xx = px(v)
        parts.append(f'<line x1="{xx:.1f}" y1="{top}" x2="{xx:.1f}" y2="{top + ph}" stroke="#f0f0f0"/>')
        parts.append(f'<text x="{xx:.1f}" y="{top + ph + 20}" text-anchor="middle" font-family="sans-serif" font-size="11">{v:.1f}</text>')
    parts.append(f'<text x="{left + pw / 2:.1f}" y="{height - 12}" text-anchor="middle" font-family="sans-serif" font-size="12">速度 v (m/s)</text>')
    parts.append(f'<text x="16" y="{top + ph / 2:.1f}" text-anchor="middle" font-family="sans-serif" font-size="12" transform="rotate(-90 16 {top + ph / 2:.1f})">相对深度误差 p50</text>')
    # 折线
    for i, dt_ms in enumerate(skews_ms):
        sub = sorted([r for r in summary if r["dt_ms"] == dt_ms], key=lambda r: r["speed_mps"])
        if not sub:
            continue
        pts = " ".join(f"{px(r['speed_mps']):.1f},{py(r['abs_p50']):.1f}" for r in sub)
        color = colors[i % len(colors)]
        parts.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2"/>')
        for r in sub:
            parts.append(f'<circle cx="{px(r["speed_mps"]):.1f}" cy="{py(r["abs_p50"]):.1f}" r="2.5" fill="{color}"/>')
        ly = top + 8 + i * 18
        parts.append(f'<line x1="{left + pw - 130}" y1="{ly}" x2="{left + pw - 110}" y2="{ly}" stroke="{color}" stroke-width="2"/>')
        parts.append(f'<text x="{left + pw - 104}" y="{ly + 4}" font-family="sans-serif" font-size="11">Δt={dt_ms:g} ms</text>')
    parts.append("</svg>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(parts), encoding="utf-8")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def parse_floats(text: str) -> List[float]:
    vals = [float(x) for x in str(text).replace("，", ",").split(",") if x.strip()]
    for v in vals:
        if not math.isfinite(v):
            raise ValueError(f"必须都是有限数，收到 {v!r}")
    return vals


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="离线双目错位扫描（合成基线方向运动）")
    ap.add_argument("--replay-root", type=Path, default=DEFAULT_REPLAY)
    ap.add_argument("--calib", type=Path, default=DEFAULT_CALIB)
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--out", required=True, help="输出目录")
    ap.add_argument("--pairs", type=int, default=None, help="最多用多少对（默认全部，按等间隔取）")
    ap.add_argument("--speeds", default="0.1,0.2,0.35,0.5,1.0", help="m/s，逗号分隔")
    ap.add_argument("--skews-ms", default="10,20,30,40", help="ms，逗号分隔")
    ap.add_argument("--mode", choices=("perpixel", "global"), default="perpixel")
    ap.add_argument("--zmin", type=float, default=0.4)
    ap.add_argument("--zmax", type=float, default=3.0)
    ap.add_argument("--max-shift-frac", type=float, default=0.25)
    ap.add_argument("--no-progress", action="store_true")
    args = ap.parse_args(argv)

    if args.pairs is not None and args.pairs < 1:
        ap.error("--pairs 必须 >= 1")
    if not str(args.out).strip():
        ap.error("--out 不能为空")
    if not (math.isfinite(args.zmin) and math.isfinite(args.zmax)) or args.zmin <= 0 or args.zmin >= args.zmax:
        ap.error(f"要求 0 < --zmin < --zmax 且有限，收到 {args.zmin} / {args.zmax}")
    if not math.isfinite(args.max_shift_frac) or not (0.0 < args.max_shift_frac <= 1.0):
        ap.error(f"--max-shift-frac 必须在 (0, 1] 内，收到 {args.max_shift_frac!r}")
    try:
        speeds = parse_floats(args.speeds)
        skews = parse_floats(args.skews_ms)
    except ValueError as exc:
        ap.error(f"--speeds/--skews-ms 解析失败: {exc}")
    if not speeds or not skews:
        ap.error("--speeds/--skews-ms 不能为空")
    if any(v < 0 for v in speeds) or any(v < 0 for v in skews):
        ap.error("--speeds/--skews-ms 不能为负")
    try:
        cfg = load_config(args.config)
        if getattr(cfg.temporal, "enabled", False):
            print(
                "[skew-offline] 警告: 配置启用了 temporal；本扫描按单帧独立评估，"
                "已临时关闭 temporal（不改配置文件）",
                file=sys.stderr,
            )
            cfg.temporal.enabled = False
        calib = CalibrationResult.load(args.calib)
        pipeline = build_pipeline(cfg, calib)
        replay = PairReplay(args.replay_root)
    except (OSError, ValueError, yaml.YAMLError) as exc:
        print(f"[skew-offline] 错误: {exc}", file=sys.stderr)
        return 2
    if not replay.records:
        print(f"[skew-offline] 错误: 录制目录没有帧对: {args.replay_root}", file=sys.stderr)
        return 2

    t0 = time.perf_counter()
    try:
        rows = run_sweep(
            pipeline, replay, calib, speeds, skews,
            limit=args.pairs, zmin=args.zmin, zmax=args.zmax,
            mode=args.mode, max_frac=args.max_shift_frac,
            progress=not args.no_progress,
        )
    except (OSError, ValueError) as exc:
        print(f"[skew-offline] 错误: {exc}", file=sys.stderr)
        return 2
    summary = aggregate_rows(rows, [0.0] + list(speeds), skews)

    ts = [r.ts_diff_ns / 1e6 for r in replay.records]
    meta = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "replay_root": str(args.replay_root),
        "recording_pairs": len(replay.records),
        "ts_diff_median_ms": float(np.median(ts)),
        "ts_diff_min_ms": float(np.min(ts)),
        "ts_diff_max_ms": float(np.max(ts)),
        "calib": str(args.calib),
        "baseline_m": float(calib.baseline_m),
        "focal_px": float(calib.focal_px),
        "rotation_deg": int(calib.rotation_deg),
        "config": str(args.config),
        "num_disparities": int(pipeline.sgbm_cfg.num_disparities),
        "subpixel": bool(cfg.sgbm.subpixel),
        "mode": args.mode,
        "zmin": args.zmin,
        "zmax": args.zmax,
        "pairs_used": len(select_records(replay, args.pairs)),
        "speeds_mps": speeds,
        "skews_ms": skews,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "python": sys.version.split()[0],
        "opencv": cv2.__version__,
        "host": Path("/proc/sys/kernel/hostname").read_text().strip() if Path("/proc/sys/kernel/hostname").exists() else "?",
    }
    out = Path(args.out)
    try:
        out.mkdir(parents=True, exist_ok=True)
        write_csv(
            out / "summary.csv", summary,
            ["speed_mps", "dt_ms", "pairs", "px", "coverage", "abs_p50", "abs_p95", "abs_mean", "rel_p50", "gt5", "gt10", "theory"],
        )
        write_csv(
            out / "per_pair.csv", rows,
            ["pair_index", "pair_id", "seq", "ts_diff_ms", "speed_mps", "dt_ms", "shift_med", "shift_max",
             "base_px", "px", "coverage", "abs_p50", "abs_p95", "abs_mean", "rel_p50", "gt5", "gt10"],
        )
        write_markdown(out / "summary.md", summary, speeds, skews, meta)
        write_svg(out / "p50_vs_speed.svg", summary, skews)
        (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    except (OSError, ValueError, TypeError) as exc:
        print(f"[skew-offline] 写出失败: {exc}", file=sys.stderr)
        return 2
    print(f"[skew-offline] 写出 {out}（{meta['elapsed_s']}s，{len(rows)} 行）", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
