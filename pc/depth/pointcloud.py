"""深度图 / 点云输出（不依赖 Open3D）。"""
from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING, Sequence, Tuple

import cv2
import numpy as np

if TYPE_CHECKING:  # 只为类型注解，避免运行期循环导入
    from pc.pipeline import FrameResult

from pc.calib.calibrate import CalibrationResult
from pc.fuse.router import FusedDisparity


def depth_from_fused(fused: FusedDisparity, calib: CalibrationResult) -> np.ndarray:
    depth = np.full(fused.disp.shape, np.nan, dtype=np.float32)
    valid = fused.valid & (fused.disp > 0)
    np.divide(calib.focal_px * calib.baseline_m, fused.disp, out=depth, where=valid)
    return depth


def colored_pointcloud(
    left_bgr: np.ndarray,
    fused: FusedDisparity,
    calib: CalibrationResult,
    stride: int = 2,
    max_depth_m: float = 6.0,
    voxel_size_m: float = 0.0,
    *,
    x_offset: int = 0,
    y_offset: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """返回 (N,3) 相机坐标系点与 (N,3) BGR 颜色。

    voxel_size_m > 0 时在反投影后做体素降采样：同一 3D 体素内的点/颜色取均值。
    0.03 m 是机器人避障的常用起点，能把 640×480 的点数压到万级。

    x_offset/y_offset 用于从整幅图中的 ROI 子图提取点云：投影时把 ROI 局部像素
    坐标加回整幅坐标（int 相加在 float64 投影前完成），因此 stride=1 时同一点的
    X/Y/Z 与整幅 colored_pointcloud 逐位一致（旧实现用 float32 补偏移，最多差
    1–2 ulp）。颜色仍从传入的 left_bgr（ROI 子图）提取。
    """
    h, w = fused.disp.shape
    f = calib.focal_px
    cx, cy = calib.cx, calib.cy
    disp = fused.disp[::stride, ::stride]
    valid = fused.valid[::stride, ::stride] & (disp > 0)
    # 整幅采样网格上一次掩码除法求 Z（无效像素填 +inf），再用 valid & (Z<=max)
    # 直接得到最终掩码：省掉 disp[valid] gather、keep 分配与回写。逐元素运算与
    # 旧实现 f * baseline / disp[valid] 相同，dtype 保持原语义（Python float 与
    # 浮点数组按 NEP50 取数组 dtype，整型视差结果为 float64），因此逐位一致。
    fb = f * calib.baseline_m
    z_dtype = disp.dtype if np.issubdtype(disp.dtype, np.floating) else np.float64
    Zf = np.full(disp.shape, np.inf, dtype=z_dtype)
    np.divide(fb, disp, out=Zf, where=valid)
    keep = valid & (Zf <= max_depth_m)
    flat = np.flatnonzero(keep)
    hp, wp = keep.shape
    Z = Zf.reshape(-1)[flat]
    # 快速路径：一次 flatnonzero 同时得到采样网格的行/列，颜色按采样网格的
    # 线性索引 take（连续 gather，比 3D 布尔索引快数倍）。与旧表达式
    # xs[keep]/ys[keep]、left[::stride, ::stride][keep] 的顺序和数值逐位一致；
    # 非连续/非常规形状输入回退旧路径以保持原有行为与异常。
    # 要求左图与视差图尺寸逐像素相同（ceil 尺寸相同但宽度不同时，旧
    # left[::stride, ::stride] 的线性索引与快速路径不同，必须回退）。
    fast = (
        stride > 0
        and left_bgr.ndim == 3
        and left_bgr.shape[2] == 3
        and left_bgr.shape[0] == h
        and left_bgr.shape[1] == w
        and left_bgr.flags["C_CONTIGUOUS"]
    )
    if fast:
        if not flat.size:
            ys = xs = np.empty(0, dtype=np.int64)
            colors = left_bgr.reshape(-1, 3).take(flat, axis=0)
        elif stride == 1:
            ys, xs = np.divmod(flat, w)
            colors = left_bgr.reshape(-1, 3).take(flat, axis=0)
        else:
            ys_s, xs_s = np.divmod(flat, wp)
            ys = ys_s * stride
            xs = xs_s * stride
            colors = left_bgr.reshape(-1, 3).take(
                ys_s * (stride * w) + xs, axis=0
            )
        xo, yo = int(x_offset), int(y_offset)
        if xo:
            xs = xs + xo
        if yo:
            ys = ys + yo
        # 直接写入 (N,3) 输出列：X/Y 的 float64 中间结果在最后一次除法时一并
        # 转成 float32（与原 (xs-cx)*Z/f 的 float64 结果再 stack 转 float32 逐位
        # 相同），省掉 X/Y 的 float32 中间缓冲与 stack 拷贝。
        n = len(Z)
        points = np.empty((n, 3), dtype=np.float32)
        t = xs - cx
        np.multiply(t, Z, out=t)
        np.divide(t, f, out=points[:, 0])
        t = ys - cy
        np.multiply(t, Z, out=t)
        np.divide(t, f, out=points[:, 1])
        points[:, 2] = Z
    else:
        ys, xs = np.broadcast_arrays(*np.ogrid[0:h:stride, 0:w:stride])
        xo, yo = int(x_offset), int(y_offset)
        X = (xs[keep] + xo - cx) * Z / f
        Y = (ys[keep] + yo - cy) * Z / f
        colors = left_bgr[::stride, ::stride][keep].reshape(-1, 3)
        points = np.stack((X, Y, Z), axis=1, dtype=np.float32)
    if voxel_size_m and voxel_size_m > 0:
        points, colors = voxel_downsample(points, colors, voxel_size_m)
    return points, colors


def voxel_downsample(
    points: np.ndarray, colors: np.ndarray, voxel_size_m: float
) -> Tuple[np.ndarray, np.ndarray]:
    """体素栅格降采样：每个体素输出一个质心点与平均颜色。

    按 (x, y, z) 体素索引稳定排序后取均值；空点云或 voxel<=0 时原样返回。
    排序：三轴跨度能放进 uint16 时用 np.lexsort（三键 uint16），否则先用
    int32 混合进制打包（跨度乘积 < 2^31，radix 4 趟），再其次 int64 21-bit
    打包（8 趟），更宽范围/非有限值回退 int64 lexsort。各档都与 (x,y,z) 字典序
    一致且稳定，因此体素顺序、组内 float32 累加次序与输出逐位不变。所有规模
    统一走“单点组直取 + 多点组 reduceat”路径（实测 n=2k 起就比逐组 reduceat
    快，且单点组经 fallback 的 sNaN quiet 语义保持一致）。
    """
    pts = np.asarray(points, dtype=np.float32)
    cols = np.asarray(colors, dtype=np.uint8)
    if voxel_size_m <= 0 or len(pts) == 0:
        return pts, cols
    if pts.ndim != 2 or pts.shape[1] != 3 or cols.shape != pts.shape:
        raise ValueError(f"points/colors 形状不匹配: {pts.shape} vs {cols.shape}")

    n = len(pts)
    # 体素键转置成 (3, n) 连续存放：分轴 min/max 与打包都扫连续内存，比
    # (n,3) 按列归约/跨步读取快数倍；逐元素除法与旧表达式逐位一致。
    keys = np.empty((3, n), dtype=np.float32)
    vs = float(voxel_size_m)
    np.divide(pts[:, 0], vs, out=keys[0])
    np.divide(pts[:, 1], vs, out=keys[1])
    np.divide(pts[:, 2], vs, out=keys[2])
    np.floor(keys, out=keys)
    new_group = np.empty(n, dtype=bool)
    new_group[0] = True
    lo_axis = keys.min(axis=1)
    hi_axis = keys.max(axis=1)
    fallback = False
    order = None
    if np.isfinite(lo_axis).all() and np.isfinite(hi_axis).all():
        lo_i = [int(v) for v in lo_axis]
        hi_i = [int(v) for v in hi_axis]
        # 真实 640×480、5 mm 点云的三轴跨度约 930×647×1058：减去各轴最小值后
        # 能放进 uint16，直接做三键 np.lexsort（稳定），与打包后的字典序完全一
        # 致，同键保持输入顺序；197k 点实测排序约 3.5 ms（原 int32 打包 stable
        # argsort 约 9.5 ms）。更大跨度仍走下面原有三档。
        s0 = hi_i[0] - lo_i[0] + 1
        s1 = hi_i[1] - lo_i[1] + 1
        s2 = hi_i[2] - lo_i[2] + 1
        if s0 <= 65536 and s1 <= 65536 and s2 <= 65536:
            u16 = (keys - np.asarray(lo_i, dtype=np.float32).reshape(3, 1)).astype(np.uint16)
            order = np.lexsort((u16[2], u16[1], u16[0]))
            if s0 * s1 * s2 < (1 << 31):
                # 排序后只需判相邻组：把 uint16 键按原混合进制拼回 int32（无
                # 碰撞），一次 not_equal 即可（0.45 ms）。直接比较三轴要 1.6 ms。
                packed = u16[0].astype(np.int32)
                packed *= np.int32(s1)
                packed += u16[1]
                packed *= np.int32(s2)
                packed += u16[2]
                sorted_keys = packed[order]
                np.not_equal(sorted_keys[1:], sorted_keys[:-1], out=new_group[1:])
            else:
                # 三轴宽度各自 <=65536 但乘积 >=2^31：不能拼 int32，逐轴比较。
                sorted_keys = u16[:, order]
                r0, r1, r2 = sorted_keys
                new_group[1:] = r0[1:] != r0[:-1]
                new_group[1:] |= r1[1:] != r1[:-1]
                new_group[1:] |= r2[1:] != r2[:-1]
        # 键是 floor 后的整数；先减各轴最小值，再按 (x,y,z) 字典序混合进制
        # 打包：packed = ((kx-lo0)*s1 + (ky-lo1))*s2 + (kz-lo2)。三轴跨度
        # 乘积 < 2^31 时所有中间值都在 [0, 2^31) 内、无碰撞且与旧档字典序
        # 相同，可安全用 int32：稳定 argsort 对 int32 走 4 趟 radix、对 int64
        # 走 8 趟，同一输入的稳定排列完全一致（输出/累加次序逐位不变）。
        if (order is None
                and lo_i[0] >= -(1 << 31) and lo_i[1] >= -(1 << 31) and lo_i[2] >= -(1 << 31)
                and hi_i[0] <= (1 << 31) - 1 and hi_i[1] <= (1 << 31) - 1
                and hi_i[2] <= (1 << 31) - 1):
            s0 = hi_i[0] - lo_i[0] + 1
            s1 = hi_i[1] - lo_i[1] + 1
            s2 = hi_i[2] - lo_i[2] + 1
            if s0 * s1 * s2 < (1 << 31):
                tmp = np.empty(n, dtype=np.int32)
                packed = np.empty(n, dtype=np.int32)
                packed[:] = keys[0]
                packed -= np.int32(lo_i[0])
                packed *= np.int32(s1)
                tmp[:] = keys[1]
                tmp -= np.int32(lo_i[1])
                packed += tmp
                packed *= np.int32(s2)
                tmp[:] = keys[2]
                tmp -= np.int32(lo_i[2])
                packed += tmp
                order = np.argsort(packed, kind="stable")
                sorted_keys = packed[order]
                np.not_equal(sorted_keys[1:], sorted_keys[:-1], out=new_group[1:])
    if order is None:
        lo = lo_axis.min()
        hi = hi_axis.max()
        if lo >= -(1 << 20) and hi < (1 << 20):
            # 22-bit/轴档仍装不下时（如 ±2^20 内的大跨度）：每轴 21 bit 拼进
            # int64，无碰撞且与 (x,y,z) 字典序一致，继续用 radix 稳定排序。
            base = 1 << 21
            tmp = np.empty(n, dtype=np.int64)
            packed = np.empty(n, dtype=np.int64)
            packed[:] = keys[0]
            packed *= base
            tmp[:] = keys[1]
            packed += tmp
            packed *= base
            tmp[:] = keys[2]
            packed += tmp
            order = np.argsort(packed, kind="stable")
            sorted_keys = packed[order]
            np.not_equal(sorted_keys[1:], sorted_keys[:-1], out=new_group[1:])
        else:
            # 大范围、NaN/Inf 等仍使用原 int64 转换、排序及异常语义。
            fallback = True
            keys64 = keys.astype(np.int64)
            order = np.lexsort((keys64[2], keys64[1], keys64[0]))
            sorted_keys = keys64[:, order]
            new_group[1:] = np.any(
                sorted_keys[:, 1:] != sorted_keys[:, :-1], axis=0
            )
    starts = np.flatnonzero(new_group)
    ng = len(starts)
    # 组大小：只算差值，避免 append+diff 的额外整块拷贝。
    counts = np.empty(ng, dtype=np.int64)
    counts[:-1] = starts[1:] - starts[:-1]
    counts[-1] = n - starts[-1]
    po = pts.take(order, axis=0)
    co = cols.take(order, axis=0)
    # 多数体素只有一个点（5 mm 实测 ~84%）：单点组直接取排序后的原值/原色，
    # 只对多点组做连续 gather + reduceat；单点组结果与原值逐位相同。
    multi = counts != 1
    if not multi.any():
        # 非 fallback 档位（键范围有限）保证输入无 NaN，无需扫描；fallback 档位
        # 里旧路径对单点组也做 reduceat(f32)→float64→/1.0→float32，有限值/-0/Inf
        # 逐位不变，但 signaling NaN 会被 quiet，含 NaN 时照做以保持逐字节一致。
        if fallback and np.isnan(po).any():
            po = (po.astype(np.float64) / 1.0).astype(np.float32)
        return po, co
    out_points = po.take(starts, axis=0)
    out_colors = co.take(starts, axis=0)
    if fallback and np.isnan(out_points).any():
        # 同 all-single：单点组里的 signaling NaN 在旧路径会经 float64 被 quiet。
        out_points = (out_points.astype(np.float64) / 1.0).astype(np.float32)
    idx_m = np.flatnonzero(multi)
    cnt_m = counts[idx_m]
    # 多点组在排序数组里是连续区间；布尔掩码一次展开后 flatnonzero 即位置。
    # （曾试过 arange+repeat(区间偏移) 直接拼位置：单点组占 90% 的帧略快，
    # 但多点组过半的帧明显更慢，整体 A/B 无稳定收益，故保留原写法。）
    elem_m = np.repeat(multi, counts)
    mp = np.flatnonzero(elem_m)
    pm = po.take(mp, axis=0)
    cm = co.take(mp, axis=0)
    starts_el = np.cumsum(cnt_m) - cnt_m
    counts_m = cnt_m[:, None].astype(np.float64)
    psum_m = np.add.reduceat(pm, starts_el, axis=0).astype(np.float64)
    np.divide(psum_m, counts_m, out=psum_m)
    out_points[idx_m] = psum_m.astype(np.float32)
    # 颜色是整数求和：组内颜色和是精确整数，float64 与整型累加结果相同
    # （n*255 远小于 2^53），整型 reduceat 比 float64 快；再按旧表达式做
    # float64 除法 → rint → clip → uint8。n 很大时退回 int64 防 uint32 溢出。
    csum_m = np.add.reduceat(
        cm, starts_el, axis=0,
        dtype=np.uint32 if n * 255 < (1 << 32) else np.int64,
    )
    vals = csum_m.astype(np.float64)
    vals /= counts_m
    np.rint(vals, out=vals)
    np.clip(vals, 0, 255, out=vals)
    out_colors[idx_m] = vals.astype(np.uint8)
    return out_points, out_colors


def points_in_bbox(
    left_bgr: np.ndarray,
    fused: FusedDisparity,
    calib: CalibrationResult,
    bbox_xyxy: Tuple[int, int, int, int],
    stride: int = 2,
    max_depth_m: float = 6.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """提取一个 2D 框内的彩色点云，供抓取初筛/目标点云使用。"""
    x1, y1, x2, y2 = (int(v) for v in bbox_xyxy)
    h, w = fused.disp.shape
    x1, x2 = max(0, min(x1, x2)), min(w, x2)
    y1, y2 = max(0, min(y1, y2)), min(h, y2)
    if x1 >= x2 or y1 >= y2:
        return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.uint8)
    sub = FusedDisparity(
        disp=fused.disp[y1:y2, x1:x2],
        valid=fused.valid[y1:y2, x1:x2],
        source=fused.source[y1:y2, x1:x2]
        if fused.source is not None
        else np.zeros((y2 - y1, x2 - x1), dtype=np.uint8),
        stats={},
    )
    # 先让 ROI 子图连续（小框一次小拷贝），命中 colored_pointcloud 的颜色快路径；
    # 投影偏移由 colored_pointcloud 在 float64 阶段加回，和整幅点云同点逐位一致。
    roi_left = np.ascontiguousarray(left_bgr[y1:y2, x1:x2])
    pts, cols = colored_pointcloud(
        roi_left, sub, calib, stride=stride, max_depth_m=max_depth_m,
        x_offset=x1, y_offset=y1,
    )
    return pts, cols


def cloud_from_result(
    result: "FrameResult",
    calib: CalibrationResult,
    stride: int = 2,
    max_depth_m: float = 6.0,
    voxel_size_m: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    return colored_pointcloud(
        result.rectified_left,
        result.fused,
        calib,
        stride=stride,
        max_depth_m=max_depth_m,
        voxel_size_m=voxel_size_m,
    )


def exclude_points_in_boxes(
    points: np.ndarray,
    colors: np.ndarray,
    calib: CalibrationResult,
    boxes_xyxy: Sequence[Tuple[float, float, float, float]],
    margin_px: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """从已生成的点云里剔除落在 2D 框内的点。

    框坐标是校正后左图坐标，点云是相机坐标系。只用于生成避障用的局部
    点云；全景点云仍保留，避免把机器人的地面/墙体一起删掉。
    """
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    cols = np.asarray(colors, dtype=np.uint8).reshape(-1, 3)
    if len(pts) != len(cols):
        raise ValueError(f"点数与颜色数不一致: {len(pts)} vs {len(cols)}")
    if boxes_xyxy is None or len(boxes_xyxy) == 0 or len(pts) == 0:
        return pts.copy(), cols.copy()
    z = pts[:, 2].astype(np.float64, copy=False)
    front = z > 1e-6
    n = len(pts)
    all_front = bool(front.all())
    # 先对全体点算 u/v（整块连续运算；旧写法对 front 子集做布尔 gather/scatter，
    # 172k 点时反而慢 3 倍）。乘法保持 float32（focal_px 为 Python float，NEP50
    # 下与 float32 数组相乘仍为 float32）、除法与加法为 float64；u/v 原地完成
    # 除法与加法，少两次 float64 整块分配，与旧表达式逐位一致。
    fu = calib.focal_px * pts[:, 0]
    fv = calib.focal_px * pts[:, 1]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = fu / z
        v = fv / z
    u += calib.cx
    v += calib.cy
    if not all_front:
        u[~front] = -1.0
        v[~front] = -1.0
    # 逐框比较用两块预分配 bool 缓冲原地做 &，避免每框 5–7 个临时 bool 数组；
    # 命中的点直接 keep[mask]=False（掩码写回），代替 ~inside 与 keep&=~inside。
    # 真实点云（z>0）全部是 front，此时省掉逐框的 front 与运算。
    keep = np.ones(n, dtype=bool)
    msk = np.empty(n, dtype=bool)
    tmp = np.empty(n, dtype=bool)
    m = float(margin_px)
    for box in boxes_xyxy:
        x1, y1, x2, y2 = (float(val) for val in box)
        x1, x2 = min(x1, x2), max(x1, x2)
        y1, y2 = min(y1, y2), max(y1, y2)
        np.greater_equal(u, x1 - m, out=msk)
        np.less_equal(u, x2 + m, out=tmp)
        msk &= tmp
        np.greater_equal(v, y1 - m, out=tmp)
        msk &= tmp
        np.less_equal(v, y2 + m, out=tmp)
        msk &= tmp
        if not all_front:
            msk &= front
        keep[msk] = False
    # 框没删点（常见）时整块拷贝即可；否则 flatnonzero + take 比布尔行索引快，
    # 且同样返回新的独立数组（不再多做一次 .copy()）。
    idx = np.flatnonzero(keep)
    if len(idx) == len(pts):
        return pts.copy(), cols.copy()
    return pts.take(idx, axis=0), cols.take(idx, axis=0)


def write_ply(path: str | Path, points: np.ndarray, colors: np.ndarray) -> Path:
    """二进制小端 PLY，Open3D / MeshLab / CloudCompare 都能直接打开。

    写入前校验：points 形状 (N,3)、可安全转为 float32 的有限值；colors 形状
    (N,3) 的整数且每通道 0..255（不再静默截断/回绕）。
    """
    pts = np.asarray(points)
    cols = np.asarray(colors)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"points 形状必须为 (N, 3)，实际 {pts.shape}")
    n = len(pts)
    if cols.shape != (n, 3):
        raise ValueError(f"colors 形状必须为 ({n}, 3)，实际 {cols.shape}")
    if not np.issubdtype(pts.dtype, np.number) or np.issubdtype(pts.dtype, np.complexfloating):
        raise ValueError(f"points 必须为实数数值类型，实际 {pts.dtype}")
    if not np.issubdtype(cols.dtype, np.integer):
        raise ValueError(f"colors 必须为整数类型（0..255），实际 {cols.dtype}")
    pts32 = np.asarray(pts, dtype=np.float32)  # 已是 float32 时零拷贝，仅做有限性校验
    if not np.isfinite(pts32).all():
        raise ValueError("points 含 NaN/Inf 或超出 float32 范围，无法写入 PLY")
    if n:
        cmin, cmax = int(cols.min()), int(cols.max())
        if cmin < 0 or cmax > 255:
            raise ValueError(f"colors 越界（需 0..255）: [{cmin}, {cmax}]")
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {n}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "end_header\n"
    )
    data = np.empty(
        n,
        dtype=[
            ("x", "<f4"),
            ("y", "<f4"),
            ("z", "<f4"),
            ("red", "u1"),
            ("green", "u1"),
            ("blue", "u1"),
        ],
    )
    data["x"], data["y"], data["z"] = pts32[:, 0], pts32[:, 1], pts32[:, 2]
    # OpenCV 是 BGR
    data["red"], data["green"], data["blue"] = cols[:, 2], cols[:, 1], cols[:, 0]
    with open(p, "wb") as fh:
        fh.write(header.encode("ascii"))
        fh.write(data.tobytes())
    return p


def read_ply(path: str | Path) -> Tuple[np.ndarray, np.ndarray]:
    """读取本项目 write_ply 生成的二进制 PLY，返回 (N,3) 点和 BGR 颜色。

    严格校验：仅接受 ``binary_little_endian 1.0``、第一个且唯一的 element 是
    ``vertex``、字段恰为 ``x/y/z float + red/green/blue uchar``，顶点数据之后
    不允许有多余字节；其他 PLY 请用 Open3D/MeshLab 转换。颜色按 BGR 返回，和
    write_ply 的输入约定一致，便于直接做滤波/重写。
    """
    p = Path(path)
    with open(p, "rb") as fh:
        header = []
        header_bytes = 0
        while True:
            line = fh.readline()
            if not line:
                raise ValueError(f"PLY 头不完整（缺少 end_header）: {p}")
            header.append(line)
            header_bytes += len(line)
            if len(header) > 256 or header_bytes > 65536:
                raise ValueError(f"PLY 头过长（>256 行或 >64 KiB）: {p}")
            if line.strip() == b"end_header":
                break

        try:
            text = b"".join(header).decode("ascii", errors="strict")
        except UnicodeDecodeError as exc:
            raise ValueError(f"PLY 头不是 ASCII: {p}") from exc

        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        if not lines or lines[0] != "ply":
            raise ValueError(f"不是 PLY 文件（缺少首行 ply）: {p}")

        n = None
        props: list[tuple[str, str]] = []
        in_vertex = False
        seen_vertex = False
        seen_other_element = False
        fmt_ok = False
        for line in lines[1:]:
            parts = line.split()
            if not parts:
                continue
            key = parts[0]
            if key == "comment" or key == "obj_info" or key == "end_header":
                continue
            if key == "format":
                if len(parts) != 3 or parts[1] != "binary_little_endian" or parts[2] != "1.0":
                    raise ValueError(f"只支持 binary_little_endian 1.0 的 PLY: {p}（format 行: {line!r}）")
                fmt_ok = True
            elif key == "element":
                if len(parts) != 3:
                    raise ValueError(f"不支持的 PLY element 行: {line!r}")
                name = parts[1]
                if name == "vertex":
                    if seen_vertex:
                        raise ValueError(f"PLY 中 vertex element 重复: {p}")
                    if seen_other_element:
                        raise ValueError(f"PLY 中 vertex 必须是首个 element: {p}（实际被 {line!r} 截断）")
                    seen_vertex = True
                    in_vertex = True
                    try:
                        n = int(parts[2])
                    except ValueError as exc:
                        raise ValueError(f"PLY vertex 数量非法: {line!r}") from exc
                    if n < 0:
                        raise ValueError(f"PLY vertex 数量不能为负: {n}（{p}）")
                else:
                    if not seen_vertex:
                        raise ValueError(f"PLY 中 element {name!r} 出现在 vertex 之前: {p}")
                    raise ValueError(f"不支持的 PLY element {name!r}（仅支持 vertex）: {p}")
            elif key == "property":
                if not in_vertex:
                    raise ValueError(f"PLY property 出现在 element 之外: {line!r}")
                if len(parts) != 3:
                    raise ValueError(f"不支持的 PLY 属性行: {line!r}")
                props.append((parts[1], parts[2]))
            else:
                raise ValueError(f"不支持的 PLY 头行: {line!r}")

        if not fmt_ok:
            raise ValueError(f"PLY 头缺少 format binary_little_endian 1.0: {p}")
        expected = [
            ("float", "x"), ("float", "y"), ("float", "z"),
            ("uchar", "red"), ("uchar", "green"), ("uchar", "blue"),
        ]
        if n is None or props != expected:
            raise ValueError(
                f"PLY 顶点字段需为 {expected}，实际 {props}（{p}）"
            )

        dtype = np.dtype([
            ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
            ("red", "u1"), ("green", "u1"), ("blue", "u1"),
        ])
        expected_bytes = n * dtype.itemsize
        raw = fh.read(expected_bytes)
        if len(raw) != expected_bytes:
            raise ValueError(f"PLY 顶点数据不完整: {p}")
        extra = fh.read(1)
        if extra:
            raise ValueError(f"PLY 顶点数据后存在多余字节: {p}")

    data = np.frombuffer(raw, dtype=dtype, count=n)
    points = np.stack((data["x"], data["y"], data["z"]), axis=1)
    colors = np.stack((data["blue"], data["green"], data["red"]), axis=1)
    return points, colors


def depth_visualization(depth: np.ndarray, max_depth_m: float = 3.0) -> np.ndarray:
    """深度伪彩色图（近=暖色），无效点为黑色；max_depth_m 必须为正的有限数。"""
    try:
        max_depth = float(max_depth_m)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"max_depth_m 必须为正的有限数: {max_depth_m!r}") from exc
    if not math.isfinite(max_depth) or max_depth <= 0:
        raise ValueError(f"max_depth_m 必须为正的有限数: {max_depth_m!r}")
    valid = np.isfinite(depth) & (depth > 0)
    norm = np.zeros_like(depth, dtype=np.uint8)
    norm[valid] = np.clip(depth[valid] / max_depth * 255.0, 0, 255).astype(np.uint8)
    color = cv2.applyColorMap(norm, cv2.COLORMAP_TURBO)
    color[~valid] = (0, 0, 0)
    return color
