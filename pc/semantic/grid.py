"""语义栅格：路标 -> 类别栅格（int16, -1 背景）。"""
from __future__ import annotations

import math
from typing import Iterable, Optional, Sequence

import numpy as np

from .types import Landmark, SemanticGrid, SlamConfig


def grid_dimensions(config: SlamConfig) -> tuple[int, int]:
    """由 ``grid_size_m / grid_resolution_m`` 计算 (width, height)。"""
    res = float(config.grid_resolution_m)
    size = float(config.grid_size_m)
    width = max(1, int(round(size / res)))
    height = max(1, int(round(size / res)))
    return width, height


def build_semantic_grid(landmarks: Iterable[Landmark], config: SlamConfig,
                        class_order: Optional[Sequence[str]] = None) -> SemanticGrid:
    """把非 dynamic 路标栅格化为 ``SemanticGrid``。

    类别 id = ``1 + class_names.index(class_name)``；``class_names`` 顺序优先沿用
    ``class_order``（首次出现顺序），其余按 ``landmarks`` 出现顺序补齐以保持稳定。
    每个路标在 map 系画半径 ``landmark_radius_m`` 的圆盘，落在圆盘内的单元
    （按单元中心距离判定）写类别 id；圆盘完全落在栅格外时忽略，半径过小导致
    无单元被覆盖时至少标记最近单元。
    """
    width, height = grid_dimensions(config)
    res = float(config.grid_resolution_m)
    origin_x = float(config.grid_origin_x)
    origin_y = float(config.grid_origin_y)
    names: list[str] = []
    if class_order is not None:
        for name in class_order:
            if name not in names:
                names.append(name)
    lm_list = list(landmarks)
    for lm in lm_list:
        if lm.class_name not in names:
            names.append(lm.class_name)
    name_to_id = {name: 1 + idx for idx, name in enumerate(names)}
    data = np.full((height, width), -1, dtype=np.int16)
    radius = max(0.0, float(config.landmark_radius_m))
    r_cells = radius / res
    r2 = r_cells * r_cells
    for lm in lm_list:
        if getattr(lm, "status", "static") == "dynamic":
            continue
        cid = name_to_id[lm.class_name]
        try:
            cx = (float(lm.x) - origin_x) / res
            cy = (float(lm.y) - origin_y) / res
        except (TypeError, ValueError):
            continue
        if not (math.isfinite(cx) and math.isfinite(cy)):
            continue
        c0 = max(0, int(math.floor(cx - r_cells)))
        c1 = min(width - 1, int(math.ceil(cx + r_cells)))
        r0 = max(0, int(math.floor(cy - r_cells)))
        r1 = min(height - 1, int(math.ceil(cy + r_cells)))
        marked = False
        if c0 <= c1 and r0 <= r1:
            cols = np.arange(c0, c1 + 1, dtype=np.float64) + 0.5 - cx
            rows = np.arange(r0, r1 + 1, dtype=np.float64) + 0.5 - cy
            dist2 = rows[:, None] ** 2 + cols[None, :] ** 2
            mask = dist2 <= r2 + 1e-9
            if mask.any():
                data[r0:r1 + 1, c0:c1 + 1][mask] = cid
                marked = True
        if not marked:
            col = int(math.floor(cx))
            row = int(math.floor(cy))
            if 0 <= col < width and 0 <= row < height:
                data[row, col] = cid
    return SemanticGrid(
        resolution=res,
        width=width,
        height=height,
        origin_x=origin_x,
        origin_y=origin_y,
        data=data,
        class_names=tuple(names),
    )


__all__ = ["build_semantic_grid", "grid_dimensions"]
