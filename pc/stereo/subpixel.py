"""视差亚像素细化（抛物线拟合匹配代价）。

OpenCV SGBM 的原始 int16 以 1/16 像素为单位；上游已换算成像素，输入 d
不必是整数。这里比较 d-1 / d / d+1 的窗口 SAD，以抛物线拟合给出局部偏移。
无效视差不作为输出，但其位置仍参与原图上的窗口滤波。
"""
from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np


@lru_cache(maxsize=8)
def _row_mapy(h: int, w: int) -> np.ndarray:
    """按 (h, w) 缓存 remap 的行坐标网格（只读，不随帧变化）。"""
    ys = np.arange(h, dtype=np.float32)[:, None]
    mapy = np.broadcast_to(ys, (h, w)).copy(order="C")
    mapy.flags.writeable = False
    return mapy


def _right_shifts(right_gray: np.ndarray, disp: np.ndarray, deltas: tuple[float, ...]):
    h, w = right_gray.shape
    xs = np.arange(w, dtype=np.float32)[None, :]
    base_x = np.broadcast_to(xs - disp, (h, w))
    mapy = _row_mapy(h, w)
    shifted_x = np.empty((h, w), dtype=np.float32)
    for delta in deltas:
        # 各偏移都从同一 base_x 独立计算，保持原 (x - d) - delta 的舍入。
        mapx = base_x if delta == 0 and base_x.dtype == np.float32 else np.subtract(
            base_x, delta, out=shifted_x)
        yield cv2.remap(right_gray, mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _shift_right(right_gray: np.ndarray, disp: np.ndarray, delta: float) -> np.ndarray:
    """在右图上按 x - (d + delta) 采样，返回与左图对齐的图像。"""
    return next(_right_shifts(right_gray, disp, (delta,)))


def refine_disparity_subpixel(
    left_gray: np.ndarray,
    right_gray: np.ndarray,
    disp: np.ndarray,
    valid: np.ndarray,
    window: int = 5,
    max_offset: float = 0.5,
) -> np.ndarray:
    """对 valid 像素做 ±1 px 代价抛物线拟合，返回细化后的 float32 视差。"""
    if left_gray.ndim == 3:
        left_gray = cv2.cvtColor(left_gray, cv2.COLOR_BGR2GRAY)
    if right_gray.ndim == 3:
        right_gray = cv2.cvtColor(right_gray, cv2.COLOR_BGR2GRAY)

    left_f = left_gray.astype(np.float32, copy=False)
    right_f = np.ascontiguousarray(right_gray, dtype=np.float32)
    all_valid = isinstance(valid, np.ndarray) and bool(valid.all())
    if (
        disp.dtype == np.float32
        and all_valid
        and (valid.ndim == 0 or valid.shape == disp.shape)
    ):
        # valid 全真时 np.where 只是拷贝；d 后续不会被写入，可直接复用输入视图。
        d = disp
    else:
        d = np.where(valid, disp, 0.0).astype(np.float32, copy=False)

    costs = []
    for warped in _right_shifts(right_f, d, (-1.0, 0.0, 1.0)):
        # warped 是本次 remap 的私有输出；保留原路径允许的 NumPy 广播。
        sad = np.subtract(left_f, warped, out=warped if left_f.shape == warped.shape else None)
        np.abs(sad, out=sad)
        costs.append(cv2.boxFilter(sad, -1, (window, window), normalize=True))

    # 复用已消费的代价图：denom = (c_m - 2*c_0) + c_p，offset = 0.5*(c_m-c_p)/denom。
    offset, denom, c_p = costs
    denom *= 2.0
    np.subtract(offset, denom, out=denom)
    denom += c_p
    with np.errstate(divide="ignore", invalid="ignore"):
        offset -= c_p
        offset *= 0.5
        offset /= denom
    if type(max_offset) in (float, int) and max_offset > 0:
        # max_offset 为正（含 +inf）的 Python 标量时 clip 保持 float32 且 clip(0, ...) == 0，
        # 因而可以先合并零化掩码再统一清零，避免两次布尔写。
        bad = ~np.isfinite(offset)
        bad |= denom <= 1e-6
        np.clip(offset, -max_offset, max_offset, out=offset)
        offset[bad] = 0.0
    else:
        # 其余情况（0/负/NaN 或 np.float64 等强类型标量会提升 dtype）保持原顺序与提升语义。
        offset[~np.isfinite(offset)] = 0.0
        offset = np.clip(offset, -max_offset, max_offset)
        offset[denom <= 1e-6] = 0.0
    # 代价曲线不呈凸形时保持输入视差（它本身可以是亚像素）。
    # out = d + offset，无效像素置 0.0；常见形状下复用 offset 缓冲区并一步 np.where。
    if d.shape == offset.shape or np.broadcast_shapes(d.shape, offset.shape) == offset.shape:
        np.add(d, offset, out=offset)
        out = offset
    else:
        out = d + offset
    if isinstance(valid, np.ndarray) and (valid.ndim == 0 or valid.shape == out.shape):
        if not all_valid:
            out = np.where(valid, out, 0.0)
    else:
        out[~valid] = 0.0
    return out.astype(np.float32, copy=False)
