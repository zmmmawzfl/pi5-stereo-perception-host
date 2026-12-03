"""离线点云滤波：ROR（半径）与 SOR（统计），纯 NumPy，不依赖 Open3D。

这两个滤波器只用于离线 A/B；默认不接主线。点云密度随深度按 1/Z^2 下降，
在**原始点云**上直接用全局阈值会把远处正常点当成离群点。推荐顺序：

    points -> voxel_downsample(0.03 m) -> ROR / SOR

若必须在体素前做，按深度分层统计，或把半径/阈值随 Z 缩放。

约定：
  * 输入 points 为 (N,3) float32，有限值；
  * colors 为 (N,3) uint8，BGR，和 write_ply 保持一致；
  * ROR 的 min_neighbors **不含自身**；
  * SOR 用 k 个最近邻的平均距离，阈值是全局 mean + std_ratio * std。
"""
from __future__ import annotations

from typing import Tuple

import numpy as np


def _as_points(points: np.ndarray) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"points 需为 (N,3)，收到 {pts.shape}")
    if not np.isfinite(pts).all():
        raise ValueError("points 含 NaN/Inf；请先过滤无效点")
    return pts


def _as_colors(colors: np.ndarray, n: int) -> np.ndarray:
    cols = np.asarray(colors, dtype=np.uint8)
    if cols.shape != (n, 3):
        raise ValueError(f"colors 需为 ({n},3)，收到 {cols.shape}")
    return cols


def radius_outlier_mask(
    points: np.ndarray,
    radius_m: float = 0.05,
    min_neighbors: int = 6,
) -> np.ndarray:
    """ROR：半径 radius_m 内的邻居数（不含自身）少于 min_neighbors 的点标记为 False。

    用体素哈希把候选点限制在 27 个相邻格，避免 O(N^2)。半径应和点云尺度匹配：
    0.05 m 适合 0.03 m 体素后的桌面点云；太大容易保留噪声，太小会误删稀疏表面。
    """
    pts = _as_points(points)
    radius = float(radius_m)
    if not np.isfinite(radius) or radius <= 0.0:
        raise ValueError(f"radius_m 需为有限正数，收到 {radius_m}")
    need = int(min_neighbors)
    if need < 0:
        raise ValueError(f"min_neighbors 不能为负，收到 {min_neighbors}")

    n = len(pts)
    if n == 0:
        return np.zeros(0, dtype=bool)
    if need == 0:
        return np.ones(n, dtype=bool)

    cells = np.floor(pts / radius).astype(np.int64)
    order = np.lexsort((cells[:, 2], cells[:, 1], cells[:, 0]))
    sorted_cells = cells[order]
    new_group = np.ones(n, dtype=bool)
    new_group[1:] = np.any(sorted_cells[1:] != sorted_cells[:-1], axis=1)
    starts = np.flatnonzero(new_group).astype(np.int64)
    counts = np.diff(np.append(starts, n)).astype(np.int64)
    unique_cells = sorted_cells[starts]
    group_id_sorted = np.repeat(np.arange(len(starts), dtype=np.int64), counts)
    group_id = np.empty(n, dtype=np.int64)
    group_id[order] = group_id_sorted

    # 只查 27 个相邻格；格边长 = radius，半径内的点不可能在更远的格里。
    cell_to_group = {
        (int(c[0]), int(c[1]), int(c[2])): i
        for i, c in enumerate(unique_cells)
    }
    offsets = [
        (dx, dy, dz)
        for dx in (-1, 0, 1)
        for dy in (-1, 0, 1)
        for dz in (-1, 0, 1)
    ]
    neighbor_count = np.zeros(n, dtype=np.int64)
    radius_sq = radius * radius

    for dx, dy, dz in offsets:
        tx = cells[:, 0] + dx
        ty = cells[:, 1] + dy
        tz = cells[:, 2] + dz
        target_groups = np.fromiter(
            (
                cell_to_group.get((int(tx[i]), int(ty[i]), int(tz[i])), -1)
                for i in range(n)
            ),
            dtype=np.int64,
            count=n,
        )
        valid = target_groups >= 0
        if not valid.any():
            continue
        src = np.flatnonzero(valid).astype(np.int64)
        groups = target_groups[valid]
        group_counts = counts[groups]
        total = int(group_counts.sum())
        if total == 0:
            continue
        src_rep = np.repeat(src, group_counts)
        start_rep = np.repeat(starts[groups], group_counts)
        inner = np.arange(total, dtype=np.int64) - np.repeat(
            np.cumsum(group_counts) - group_counts, group_counts
        )
        cand = start_rep + inner
        diff = pts[cand] - pts[src_rep]
        dist_sq = np.einsum("ij,ij->i", diff, diff)
        hit = dist_sq <= radius_sq
        neighbor_count += np.bincount(src_rep[hit], minlength=n)

    neighbor_count -= 1  # 去掉自身
    return neighbor_count >= need


def statistical_outlier_mask(
    points: np.ndarray,
    k: int = 20,
    std_ratio: float = 1.5,
    max_points: int = 20000,
    chunk_size: int = 1024,
) -> np.ndarray:
    """SOR：k 个最近邻平均距离超过全局 mean + std_ratio*std 的点标记为 False。

    纯 NumPy 分块算距离，复杂度 O(N^2)；默认最多 20000 点，超过请先体素降采样。
    对 0.03 m 体素后的 640 点云（约 1 万点）足够离线 A/B，不能直接用于原始 7.7 万点。
    """
    pts = _as_points(points)
    kk = int(k)
    if kk < 1:
        raise ValueError(f"k 需 >=1，收到 {k}")
    ratio = float(std_ratio)
    if not np.isfinite(ratio) or ratio < 0.0:
        raise ValueError(f"std_ratio 需为非负有限数，收到 {std_ratio}")
    limit = int(max_points)
    if limit < 1:
        raise ValueError(f"max_points 需 >=1，收到 {max_points}")
    step = int(chunk_size)
    if step < 1:
        raise ValueError(f"chunk_size 需 >=1，收到 {chunk_size}")

    n = len(pts)
    if n == 0:
        return np.zeros(0, dtype=bool)
    if n <= kk:
        return np.ones(n, dtype=bool)
    if n > limit:
        raise ValueError(
            f"SOR 点数 {n} 超过上限 {limit}；请先用 voxel_downsample(0.03 m)"
        )

    norms = np.einsum("ij,ij->i", pts, pts)
    mean_dist = np.empty(n, dtype=np.float32)
    nearest = min(kk, n - 1)
    for start in range(0, n, step):
        end = min(start + step, n)
        block = pts[start:end]
        diff = norms[start:end, None] + norms[None, :] - 2.0 * (block @ pts.T)
        np.maximum(diff, 0.0, out=diff)
        rows = np.arange(end - start)
        diff[rows, start + rows] = np.inf
        idx = np.argpartition(diff, nearest - 1, axis=1)[:, :nearest]
        dist = np.sqrt(np.take_along_axis(diff, idx, axis=1))
        mean_dist[start:end] = dist.mean(axis=1)

    mu = float(mean_dist.mean())
    sigma = float(mean_dist.std())
    threshold = mu + ratio * sigma
    return mean_dist <= threshold


def filter_points(
    points: np.ndarray,
    colors: np.ndarray,
    keep: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """按布尔掩码返回过滤后的 points/colors（复制，不共享输入内存）。"""
    pts = _as_points(points)
    cols = _as_colors(colors, len(pts))
    mask = np.asarray(keep, dtype=bool)
    if mask.shape != (len(pts),):
        raise ValueError(f"keep 需为 ({len(pts)},)，收到 {mask.shape}")
    return pts[mask].copy(), cols[mask].copy()
