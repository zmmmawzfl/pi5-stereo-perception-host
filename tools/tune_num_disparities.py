"""离线扫描 numDisparities：在真实/回放帧上比较覆盖率和耗时，不接主line。

用法：
  python -m tools.tune_num_disparities \
    --replay-root runs/weekend/real_desk_20261204 \
    --calib data/calib/stereo_calib_640.npz \
    --config configs/pc640.yaml \
    --candidates 64,80,96,112,128 --max-pairs 30 \
    --out runs/weekend/num_disparities_sweep.json

只做固定 N 的离线比较；不会逐帧切换，也不验证切换时的跳变。
"""
from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import replace
from itertools import islice
from pathlib import Path
from typing import Iterable, Optional, Sequence

import numpy as np
import yaml

from pc.calib.calibrate import CalibrationResult
from pc.pipeline import build_pipeline
from shared.config import AppConfig, load_config
from shared.recording import PairReplay


def parse_candidates(text: str) -> list[int]:
    values = []
    for part in str(text).split(","):
        part = part.strip()
        if not part:
            continue
        n = int(part)
        if n <= 0 or n % 16 != 0:
            raise ValueError(f"numDisparities 必须是 16 的倍数，收到 {n}")
        values.append(n)
    if not values:
        raise ValueError("candidates 不能为空")
    return sorted(set(values))


def _summary(values: Sequence[float]) -> dict:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "p50": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
        "mean": float(arr.mean()),
    }


def evaluate(
    cfg: AppConfig,
    calib: CalibrationResult,
    pairs: Iterable,
    num_disparities: int,
    warmup: int = 2,
    repeats: int = 2,
) -> dict:
    """固定 N 跑一遍，返回覆盖率、深度中位数和端到端耗时。"""
    pairs = list(pairs)
    if not pairs:
        raise ValueError("没有帧对")
    sgbm = replace(cfg.sgbm, min_depth_m=0.0, num_disparities=int(num_disparities))
    pipe = build_pipeline(replace(cfg, sgbm=sgbm), calib)
    for i in range(max(0, int(warmup))):
        _, left, right = pairs[i % len(pairs)]
        pipe.process(left, right)

    wall, coverage, depth_med = [], [], []
    for _ in range(max(1, int(repeats))):
        for _, left, right in pairs:
            start = time.perf_counter()
            result = pipe.process(left, right)
            wall.append((time.perf_counter() - start) * 1000.0)
            coverage.append(float(result.fused.coverage))
            valid = result.fused.valid & np.isfinite(result.depth) & (result.depth > 0)
            if bool(valid.any()):
                depth_med.append(float(np.median(result.depth[valid])))
    return {
        "num_disparities": int(num_disparities),
        "frames": len(pairs),
        "coverage_mean": float(np.mean(coverage)),
        "coverage_p5": float(np.percentile(coverage, 5)),
        "coverage_p95": float(np.percentile(coverage, 95)),
        "depth_median_m": float(np.median(depth_med)) if depth_med else None,
        "wall_ms": _summary(wall),
    }


def recommend(results: Sequence[dict], max_ms: Optional[float] = None) -> Optional[dict]:
    """在延迟预算内选覆盖率最高的固定 N；同覆盖率取更快的。"""
    eligible = [
        r for r in results
        if max_ms is None or float(r["wall_ms"]["p50"]) <= float(max_ms)
    ]
    if not eligible:
        return None
    return max(eligible, key=lambda r: (float(r["coverage_mean"]), -float(r["wall_ms"]["p50"])))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--replay-root", type=Path, required=True, help="含 pairs.jsonl 的录制目录")
    ap.add_argument("--calib", type=Path, required=True, help="与图像对应的标定 NPZ")
    ap.add_argument("--config", type=Path, required=True, help="基准处理配置")
    ap.add_argument("--candidates", default="64,80,96,112,128", help="逗号分隔的 N，16 的倍数")
    ap.add_argument("--max-pairs", type=int, default=30, help="最多回放帧对数")
    ap.add_argument("--warmup", type=int, default=2, help="每个候选的不计时预热帧数")
    ap.add_argument("--repeats", type=int, default=2, help="每个候选重复跑完整帧序列的次数")
    ap.add_argument("--max-ms", type=float, default=None, help="可选的端到端 p50 延迟上限（毫秒）")
    ap.add_argument("--out", type=Path, required=True, help="输出 JSON")
    args = ap.parse_args(argv)
    if args.max_pairs < 1:
        ap.error("--max-pairs 必须 >=1")
    if args.warmup < 0:
        ap.error("--warmup 必须 >=0")
    if args.max_ms is not None and (not math.isfinite(args.max_ms) or args.max_ms <= 0):
        ap.error("--max-ms 必须是有限正数")
    if args.repeats < 1:
        ap.error("--repeats 必须 >=1")
    if str(args.out).strip() in ("", "."):
        ap.error("--out 不能为空或当前目录")
    if args.out.resolve() in {p.resolve() for p in (args.calib, args.config)}:
        ap.error("--out 不能覆盖配置或标定")
    try:
        candidates = parse_candidates(args.candidates)
    except ValueError as exc:
        ap.error(str(exc))

    try:
        cfg = load_config(args.config)
        calib = CalibrationResult.load(args.calib)
        pairs = list(islice(PairReplay(args.replay_root), args.max_pairs))
    except (OSError, ValueError, KeyError, yaml.YAMLError) as exc:
        ap.error(f"加载输入失败: {exc}")
    if not pairs:
        ap.error("回放没有帧对")

    try:
        results = [evaluate(cfg, calib, pairs, n, warmup=args.warmup, repeats=args.repeats) for n in candidates]
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        ap.error(f"运行失败: {exc}")
    best = recommend(results, args.max_ms)
    report = {
        "replay_root": str(args.replay_root),
        "calib": str(args.calib),
        "config": str(args.config),
        "candidates": candidates,
        "max_pairs": args.max_pairs,
        "warmup": args.warmup,
        "repeats": args.repeats,
        "max_ms": args.max_ms,
        "results": results,
        "recommendation": best,
        "note": "固定 N 离线比较；不验证逐帧切换/跳变。",
    }
    try:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    except (OSError, ValueError) as exc:
        ap.error(f"写报告失败: {exc}")

    print("N    coverage   depth_med   p50_ms   p95_ms")
    for r in results:
        print(
            f"{r['num_disparities']:>3}  {r['coverage_mean'] * 100:8.2f}%  "
            f"{r['depth_median_m'] if r['depth_median_m'] is not None else float('nan'):8.3f} m  "
            f"{r['wall_ms']['p50']:7.2f}  {r['wall_ms']['p95']:7.2f}"
        )
    if best is None:
        print(f"没有候选满足 p50 <= {args.max_ms:.1f} ms")
    else:
        print(
            f"推荐 N={best['num_disparities']}：覆盖率 {best['coverage_mean'] * 100:.2f}%，"
            f"p50 {best['wall_ms']['p50']:.2f} ms"
        )
    print(f"报告：{args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
