"""视差亚像素细化（抛物线拟合匹配代价）。

OpenCV SGBM 的原始 int16 以 1/16 像素为单位；上游已换算成像素，输入 d
不必是整数。这里比较 d-1 / d / d+1 的窗口 SAD，以抛物线拟合给出局部偏移。
无效视差不作为输出，但其位置仍参与原图上的窗口滤波。
"""
from __future__ import annotations

import threading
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


@lru_cache(maxsize=8)
def _row_mapy3(h: int, w: int) -> np.ndarray:
    """三份 remap 纵向拼在一起的行坐标网格；各行互不依赖，结果与三次 remap 相同。"""
    ys = np.arange(h, dtype=np.float32)[:, None]
    mapy = np.broadcast_to(np.tile(ys, (3, 1)), (3 * h, w)).copy(order="C")
    mapy.flags.writeable = False
    return mapy


_TLS = threading.local()
_MAX_SCRATCH_SHAPES = 4


class _Scratch:
    """同一 shape 下按线程复用的 remap 坐标与亚像素中间缓冲。

    这些数组只在模块内部按帧覆写，绝不作为返回值暴露；默认的 _three_right_shifts
    与 refine_disparity_subpixel 的输出仍为独立数组，不与 scratch 共享。

    warped：三次 remap 的纵向合并输出（仅在 refine 内部消费）；sad：单次
    absdiff 的临时图（每次消耗后立即被 boxFilter 读取）；cost1/cost2：第二、
    三张代价图的 boxFilter 输出（第一张仍新分配，因为后续 where 可能返回它）。
    """

    __slots__ = ("xs", "mapx", "warped", "sad", "cost1", "cost2")

    def __init__(self, h: int, w: int) -> None:
        self.xs = np.arange(w, dtype=np.float32)[None, :]
        self.mapx = np.empty((3 * h, w), dtype=np.float32)
        self.warped = np.empty((3 * h, w), dtype=np.float32)
        self.sad = np.empty((h, w), dtype=np.float32)
        self.cost1 = np.empty((h, w), dtype=np.float32)
        self.cost2 = np.empty((h, w), dtype=np.float32)


def _scratch(h: int, w: int) -> _Scratch:
    cache = getattr(_TLS, "subpixel_scratch", None)
    if cache is None:
        cache = _TLS.subpixel_scratch = {}
    sc = cache.get((h, w))
    if sc is None:
        if len(cache) >= _MAX_SCRATCH_SHAPES:
            cache.pop(next(iter(cache)))
        sc = cache[(h, w)] = _Scratch(h, w)
    return sc


def _fill_mapx(sc: _Scratch, d: np.ndarray) -> np.ndarray:
    """把 -1/0/+1 三次 remap 的 x 坐标写进线程局部 scratch，返回 mapx 视图。"""
    h = d.shape[0]
    mapx = sc.mapx
    mid = mapx[h : 2 * h]
    np.subtract(sc.xs, d, out=mid)
    np.add(mid, 1.0, out=mapx[:h])
    np.subtract(mid, 1.0, out=mapx[2 * h :])
    return mapx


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


def _three_right_shifts(right_f: np.ndarray, d: np.ndarray, _out=None):
    """把 -1/0/+1 三次 remap 合并成一次纵向三倍的 remap（每行仍独立插值）。

    d 与 right_f 同形时 base_x = x - d 与旧路径逐元素相同；-1 偏移对应
    base_x - (-1)（即 base_x + 1），+1 偏移对应 base_x - 1。

    mapx 复用线程局部 scratch（省掉每帧 3.7 MB 新分配的首次触页开销）；
    默认（_out=None）仍返回本次 remap 新建的输出，不与任何内部 scratch 共享。
    _out 只供 refine_disparity_subpixel 内部传入线程局部输出缓冲，调用方
    只在本次函数调用内消费返回的视图；该关键字不是公开 API。
    """
    h, w = d.shape
    mapx = _fill_mapx(_scratch(h, w), d)
    if _out is None:
        warped = cv2.remap(
            right_f,
            mapx,
            _row_mapy3(h, w),
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
    else:
        warped = cv2.remap(
            right_f,
            mapx,
            _row_mapy3(h, w),
            cv2.INTER_LINEAR,
            dst=_out,
            borderMode=cv2.BORDER_REPLICATE,
        )
    return warped[:h], warped[h : 2 * h], warped[2 * h :]


def refine_disparity_subpixel(
    left_gray: np.ndarray,
    right_gray: np.ndarray,
    disp: np.ndarray,
    valid: np.ndarray,
    window: int = 5,
    max_offset: float = 0.5,
    *,
    invalid_is_zero: bool = False,
) -> np.ndarray:
    """对 valid 像素做 ±1 px 代价抛物线拟合，返回细化后的 float32 视差。

    invalid_is_zero=True 是调用方给出的前置条件：disp 在 valid 为 False 处必须
    全为 0（例如 fuse 在 learned=None 时的不变量）。此时跳过 np.where(valid, disp,
    0) 的整幅拷贝，直接只读复用 disp；输出与默认路径逐位相同。默认 False 保持
    原有行为（无效处非零会被清零）。
    """
    if left_gray.ndim == 3:
        left_gray = cv2.cvtColor(left_gray, cv2.COLOR_BGR2GRAY)
    if right_gray.ndim == 3:
        right_gray = cv2.cvtColor(right_gray, cv2.COLOR_BGR2GRAY)

    left_f = left_gray.astype(np.float32, copy=False)
    right_f = np.ascontiguousarray(right_gray, dtype=np.float32)
    # 小整数图像转 float32 后所有代价/除法结果有限；NaN/inf 图像保留旧路径的
    # 逐元素 NumPy 语义（含 NaN payload），只对有限输入启用单次 cv2.absdiff。
    finite_images = (
        left_gray.dtype.kind in "uib"
        and left_gray.dtype.itemsize <= 2
        and right_gray.dtype.kind in "uib"
        and right_gray.dtype.itemsize <= 2
    )
    # valid 允许 bool 数组、Python 标量、数值数组或可广播掩码；掩码按自然输出形状
    # 归一化并在结尾用 where 屏蔽。标量不会扩宽 d（否则一行右图的 remap 会被
    # 意外广播成整图）；数组掩码仍按原 np.where 语义与 disp 广播。
    valid = np.asarray(valid, dtype=bool)
    out_shape = np.broadcast_shapes(disp.shape, left_gray.shape[:2], right_gray.shape[:2])
    try:
        valid_out = np.broadcast_to(valid, out_shape)
    except ValueError as exc:
        raise ValueError(
            f"valid 形状 {valid.shape} 无法广播到输出形状 {out_shape}"
        ) from exc
    all_valid = bool(valid_out.all())
    if (
        disp.dtype == np.float32
        and valid.shape == disp.shape
        and valid.shape == out_shape
        and (all_valid or invalid_is_zero)
    ):
        # valid 全真或调用方保证无效处已为 0 时，np.where 只是拷贝/恒等；
        # d 后续只读（fast 路径用 np.add(..., out=offset) 写到新数组，其余分支
        # 结尾按 valid_out 重新屏蔽），可直接复用输入视图。
        d = disp
    else:
        d = np.where(valid, disp, 0.0).astype(np.float32, copy=False)

    costs = []
    use_stack = d.shape == right_f.shape
    # 仅默认三次 remap 路径复用 warp/sad/cost 中间图；空图形状不创建 sc，
    # _three_right_shifts 的 mapx scratch 仍按原逻辑处理。
    sc = _scratch(*d.shape) if use_stack and d.size else None
    if use_stack:
        warp_stream = _three_right_shifts(
            right_f, d, _out=None if sc is None else sc.warped
        )
    else:
        warp_stream = _right_shifts(right_f, d, (-1.0, 0.0, 1.0))
    for i, warped in enumerate(warp_stream):
        if left_f.shape == warped.shape:
            if finite_images:
                # 有限 float32 上 cv2.absdiff(a, b) 与 abs(a - b) 逐位一致，且单遍完成。
                if sc is None:
                    sad = cv2.absdiff(left_f, warped)
                else:
                    sad = cv2.absdiff(left_f, warped, dst=sc.sad)
            else:
                # warped 是本次 remap 的私有输出；保留原路径允许的 NumPy 广播。
                sad = np.subtract(left_f, warped, out=warped)
                np.abs(sad, out=sad)
        else:
            sad = np.subtract(left_f, warped)
            np.abs(sad, out=sad)
        if sc is None:
            cost = cv2.boxFilter(sad, -1, (window, window), normalize=True)
        elif i == 1:
            cost = cv2.boxFilter(sad, -1, (window, window), normalize=True, dst=sc.cost1)
        elif i == 2:
            cost = cv2.boxFilter(sad, -1, (window, window), normalize=True, dst=sc.cost2)
        else:
            cost = cv2.boxFilter(sad, -1, (window, window), normalize=True)
        costs.append(cost)

    # 复用已消费的代价图：denom = (c_m - 2*c_0) + c_p，offset = 0.5*(c_m-c_p)/denom。
    offset, denom, c_p = costs
    denom *= 2.0
    np.subtract(offset, denom, out=denom)
    denom += c_p
    with np.errstate(divide="ignore", invalid="ignore"):
        offset -= c_p
        offset *= 0.5
        offset /= denom
    fast_clip = type(max_offset) in (float, int) and max_offset > 0
    # 常见路径：d 与代价图同形、valid 为同形 bool 数组。此时把“bad/无效像素清零”
    # 折叠进一次 np.where，再 clip、加 d，省掉独立的布尔赋值与末尾 where。
    if (
        fast_clip
        and d.shape == offset.shape
        and isinstance(valid, np.ndarray)
        and valid.shape == d.shape
        and valid.dtype.kind == "b"
    ):
        if finite_images:
            ok = denom > 1e-6
        else:
            ok = np.isfinite(offset)
            ok &= denom > 1e-6
        if not all_valid:
            ok &= valid
        offset = np.where(ok, offset, 0.0)
        np.clip(offset, -max_offset, max_offset, out=offset)
        np.add(d, offset, out=offset)
        return offset.astype(np.float32, copy=False)
    if fast_clip:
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
    if not all_valid:
        out = np.where(valid_out, out, 0.0)
    return out.astype(np.float32, copy=False)
