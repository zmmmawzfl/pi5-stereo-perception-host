"""离线点云滤波 A/B：baseline / ROR / SOR / ROR+SOR。

不依赖 Open3D；读本项目 write_ply 生成的二进制 PLY，输出四份 PLY + report.json。
默认建议先体素降到 0.03 m（--voxel 0.03），否则原始 640 点云约 7.7 万点，
SOR 的 O(N^2) 会超过 --max-points 上限。

用法：
    python3 -m tools.pointcloud_filter_ab \
        --input runs/demo/cloud.ply --out-dir runs/pointcloud_filter_ab \
        --voxel 0.03 --radius 0.05 --min-neighbors 6 --k 20 --std-ratio 1.5
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from pc.depth.filters import (
    filter_points,
    radius_outlier_mask,
    statistical_outlier_mask,
)
from pc.depth.pointcloud import read_ply, voxel_downsample, write_ply


def _summary(name: str, keep: np.ndarray, total: int) -> dict:
    kept = int(keep.sum())
    return {
        "points": kept,
        "removed": int(total - kept),
        "removed_ratio": float((total - kept) / total) if total else 0.0,
        "path": f"{name}.ply",
    }


def run(args: argparse.Namespace) -> int:
    points, colors = read_ply(args.input)
    loaded = len(points)
    if args.voxel > 0:
        points, colors = voxel_downsample(points, colors, args.voxel)
    total = len(points)
    if total == 0:
        print("输入点云为空", flush=True)
        return 2

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ror_keep = radius_outlier_mask(
        points, radius_m=args.radius, min_neighbors=args.min_neighbors
    )
    sor_keep = statistical_outlier_mask(
        points, k=args.k, std_ratio=args.std_ratio,
        max_points=args.max_points, chunk_size=args.chunk_size,
    )
    both_keep = ror_keep & sor_keep

    variants = {
        "baseline": np.ones(total, dtype=bool),
        "ror": ror_keep,
        "sor": sor_keep,
        "ror_sor": both_keep,
    }
    report = {
        "input": str(args.input),
        "loaded_points": loaded,
        "working_points": total,
        "voxel_size_m": float(args.voxel),
        "params": {
            "ror_radius_m": float(args.radius),
            "ror_min_neighbors": int(args.min_neighbors),
            "sor_k": int(args.k),
            "sor_std_ratio": float(args.std_ratio),
            "sor_max_points": int(args.max_points),
        },
        "variants": {},
    }

    print(
        f"输入 {args.input}: {loaded} 点"
        + (f" -> 体素 {args.voxel:g} m 后 {total} 点" if args.voxel > 0 else "")
    )
    print(f"{'variant':<10} {'points':>8} {'removed':>8} {'ratio':>8}")
    for name, keep in variants.items():
        pts, cols = filter_points(points, colors, keep)
        write_ply(out_dir / f"{name}.ply", pts, cols)
        item = _summary(name, keep, total)
        report["variants"][name] = item
        print(
            f"{name:<10} {item['points']:>8d} {item['removed']:>8d} "
            f"{item['removed_ratio'] * 100:>7.2f}%"
        )
        if item["removed_ratio"] > 0.8:
            print(
                f"           WARNING: {name} 删除超过 80%，"
                "半径/邻居数可能过严，先看 baseline 和 ror 的 ply"
            )

    report_path = out_dir / "report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"输出: {out_dir}（report.json + 4 份 ply）")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="离线点云 ROR/SOR A/B")
    ap.add_argument("--input", required=True, help="本项目 write_ply 生成的二进制 PLY")
    ap.add_argument("--out-dir", default="runs/pointcloud_filter_ab")
    ap.add_argument("--voxel", type=float, default=0.0,
                    help="先体素降采样（米）；建议 0.03，0=不降")
    ap.add_argument("--radius", type=float, default=0.05, help="ROR 半径（米）")
    ap.add_argument("--min-neighbors", type=int, default=6,
                    help="ROR 半径内最少邻居数（不含自身）")
    ap.add_argument("--k", type=int, default=20, help="SOR 近邻数")
    ap.add_argument("--std-ratio", type=float, default=1.5,
                    help="SOR 标准差倍数；越小越严格")
    ap.add_argument("--max-points", type=int, default=20000,
                    help="SOR 点数上限；超过请先 --voxel 0.03")
    ap.add_argument("--chunk-size", type=int, default=1024,
                    help="SOR 分块行数，控制内存")
    args = ap.parse_args(argv)
    for name in ("voxel", "radius", "std_ratio"):
        value = float(getattr(args, name))
        if not np.isfinite(value) or value < 0:
            ap.error(f"--{name.replace('_', '-')} 需为非负有限数")
    if args.radius <= 0:
        ap.error("--radius 需 >0")
    if args.min_neighbors < 0:
        ap.error("--min-neighbors 不能为负")
    if args.k < 1:
        ap.error("--k 需 >=1")
    if args.max_points < 1:
        ap.error("--max-points 需 >=1")
    if args.chunk_size < 1:
        ap.error("--chunk-size 需 >=1")
    if not str(args.out_dir).strip():
        ap.error("--out-dir 不能为空")
    if not Path(args.input).is_file():
        print(f"[filter-ab] 输入文件不存在: {args.input}", file=sys.stderr)
        return 2
    try:
        return run(args)
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        print(f"[filter-ab] 失败: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
