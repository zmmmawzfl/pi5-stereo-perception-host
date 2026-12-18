"""深度图 / 点云输出（不依赖 Open3D）。"""
from __future__ import annotations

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
) -> Tuple[np.ndarray, np.ndarray]:
    """返回 (N,3) 相机坐标系点与 (N,3) BGR 颜色。

    voxel_size_m > 0 时在反投影后做体素降采样：同一 3D 体素内的点/颜色取均值。
    0.03 m 是机器人避障的常用起点，能把 640×480 的点数压到万级。
    """
    h, w = fused.disp.shape
    f = calib.focal_px
    cx, cy = calib.cx, calib.cy
    disp = fused.disp[::stride, ::stride]
    valid = fused.valid[::stride, ::stride] & (disp > 0)
    Z = f * calib.baseline_m / disp[valid]
    near = Z <= max_depth_m
    # 把距离筛选映回采样网格，只对最终保留的像素求 X/Y 和提取颜色。
    keep = np.zeros_like(valid)
    keep[valid] = near
    Z = Z[near]
    hp, wp = keep.shape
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
        flat = np.flatnonzero(keep)
        if not flat.size:
            ys = xs = np.empty(0, dtype=np.int64)
            colors = left_bgr.reshape(-1, 3).take(flat, axis=0)
        elif stride == 1:
            ys = flat // w
            xs = flat - ys * w
            colors = left_bgr.reshape(-1, 3).take(flat, axis=0)
        else:
            ys_s, xs_s = np.divmod(flat, wp)
            ys = ys_s * stride
            xs = xs_s * stride
            colors = left_bgr.reshape(-1, 3).take(
                ys_s * (stride * w) + xs, axis=0
            )
        X = (xs - cx) * Z / f
        Y = (ys - cy) * Z / f
    else:
        ys, xs = np.broadcast_arrays(*np.ogrid[0:h:stride, 0:w:stride])
        X = (xs[keep] - cx) * Z / f
        Y = (ys[keep] - cy) * Z / f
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
    """
    pts = np.asarray(points, dtype=np.float32)
    cols = np.asarray(colors, dtype=np.uint8)
    if voxel_size_m <= 0 or len(pts) == 0:
        return pts, cols
    if pts.ndim != 2 or pts.shape[1] != 3 or cols.shape != pts.shape:
        raise ValueError(f"points/colors 形状不匹配: {pts.shape} vs {cols.shape}")

    n = len(pts)
    keys = pts / float(voxel_size_m)
    np.floor(keys, out=keys)
    new_group = np.empty(n, dtype=bool)
    new_group[0] = True
    lo = keys.min()
    hi = keys.max()
    fallback = False
    if lo >= -512 and hi < 512:
        # 每轴 1024 个连续整数：(x*1024+y)*1024+z 不溢出 int32、无碰撞，
        # 高位每加 1 都大于全部低位的跨度，含负索引也与 (x,y,z) 字典序相同。
        keys = keys.astype(np.int32)
        packed = (keys[:, 0] * 1024 + keys[:, 1]) * 1024 + keys[:, 2]
        order = np.argsort(packed, kind="stable")  # 同体素内保留原顺序，关系到 float32 累加
        sorted_keys = packed[order]
        np.not_equal(sorted_keys[1:], sorted_keys[:-1], out=new_group[1:])
    elif lo >= -(1 << 20) and hi < (1 << 20):
        # 5 mm 点云的 z 体素索引能到 ~1200，[-512, 512) 装不下，但仍在
        # ±2^20 内：每轴 21 bit 拼进 int64，无碰撞且与 (x,y,z) 字典序一致，
        # 可以继续用 radix 稳定排序，不必退到 int64 lexsort。
        base = 1 << 21
        keys = keys.astype(np.int64)
        packed = (keys[:, 0] * base + keys[:, 1]) * base + keys[:, 2]
        order = np.argsort(packed, kind="stable")
        sorted_keys = packed[order]
        np.not_equal(sorted_keys[1:], sorted_keys[:-1], out=new_group[1:])
    else:
        # 大范围、NaN/Inf 等仍使用原 int64 转换、排序及异常语义。
        fallback = True
        keys = keys.astype(np.int64)
        order = np.lexsort((keys[:, 2], keys[:, 1], keys[:, 0]))
        sorted_keys = keys[order]
        new_group[1:] = np.any(sorted_keys[1:] != sorted_keys[:-1], axis=1)
    starts = np.flatnonzero(new_group)
    ng = len(starts)
    # 组大小：只算差值，避免 append+diff 的额外整块拷贝。
    counts = np.empty(ng, dtype=np.int64)
    counts[:-1] = starts[1:] - starts[:-1]
    counts[-1] = n - starts[-1]
    po = pts.take(order, axis=0)
    co = cols.take(order, axis=0)
    if n < 50000:
        # 小点云按原路径逐体素 reduceat；新路径的固定开销在这里不划算。
        counts_f = counts.astype(np.float64)
        psum = np.add.reduceat(po, starts, axis=0).astype(np.float64)
        csum = np.add.reduceat(co, starts, axis=0, dtype=np.float64)
        out_points = (psum / counts_f[:, None]).astype(np.float32)
        out_colors = np.clip(np.rint(csum / counts_f[:, None]), 0, 255).astype(np.uint8)
        return out_points, out_colors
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
    elem_m = np.repeat(multi, counts)
    mp = np.flatnonzero(elem_m)
    # 多点组在排序数组里连续；用整型位置 take（而非布尔掩码索引）更快。
    pm = po.take(mp, axis=0)
    cm = co.take(mp, axis=0)
    starts_el = np.cumsum(cnt_m) - cnt_m
    counts_m = cnt_m[:, None].astype(np.float64)
    psum_m = np.add.reduceat(pm, starts_el, axis=0).astype(np.float64)
    out_points[idx_m] = (psum_m / counts_m).astype(np.float32)
    csum_m = np.add.reduceat(cm, starts_el, axis=0, dtype=np.float64)
    out_colors[idx_m] = np.clip(
        np.rint(csum_m / counts_m), 0, 255
    ).astype(np.uint8)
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
    pts, cols = colored_pointcloud(
        left_bgr[y1:y2, x1:x2], sub, calib, stride=stride, max_depth_m=max_depth_m
    )
    # colored_pointcloud 以子图左上角为光心，需要补回主点偏移
    if len(pts):
        f = calib.focal_px
        pts[:, 0] += x1 * pts[:, 2] / f
        pts[:, 1] += y1 * pts[:, 2] / f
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
    if not boxes_xyxy or len(pts) == 0:
        return pts.copy(), cols.copy()
    z = pts[:, 2].astype(np.float64, copy=False)
    front = z > 1e-6
    # 先对全体点算 u/v（整块连续运算；旧写法对 front 子集做布尔 gather/scatter，
    # 172k 点时反而慢 3 倍），再把非 front 点覆盖回旧语义的 -1.0。
    # 乘法仍保持 float32（focal_px 为 Python float，NEP50 下与 float32 数组相乘
    # 仍为 float32）、除法与加法为 float64，与旧表达式逐位一致。
    with np.errstate(divide="ignore", invalid="ignore"):
        u = calib.focal_px * pts[:, 0] / z + calib.cx
        v = calib.focal_px * pts[:, 1] / z + calib.cy
    u[~front] = -1.0
    v[~front] = -1.0
    keep = np.ones(len(pts), dtype=bool)
    m = float(margin_px)
    for box in boxes_xyxy:
        x1, y1, x2, y2 = (float(val) for val in box)
        x1, x2 = min(x1, x2), max(x1, x2)
        y1, y2 = min(y1, y2), max(y1, y2)
        inside = front & (u >= x1 - m) & (u <= x2 + m) & (v >= y1 - m) & (v <= y2 + m)
        keep &= ~inside
    # 框没删点（常见）时整块拷贝即可；否则 flatnonzero + take 比布尔行索引快，
    # 且同样返回新的独立数组（不再多做一次 .copy()）。
    idx = np.flatnonzero(keep)
    if len(idx) == len(pts):
        return pts.copy(), cols.copy()
    return pts.take(idx, axis=0), cols.take(idx, axis=0)


def write_ply(path: str | Path, points: np.ndarray, colors: np.ndarray) -> Path:
    """二进制小端 PLY，Open3D / MeshLab / CloudCompare 都能直接打开。"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    n = len(points)
    assert colors.shape == (n, 3)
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
    data["x"], data["y"], data["z"] = points[:, 0], points[:, 1], points[:, 2]
    # OpenCV 是 BGR
    data["red"], data["green"], data["blue"] = colors[:, 2], colors[:, 1], colors[:, 0]
    with open(p, "wb") as fh:
        fh.write(header.encode("ascii"))
        fh.write(data.tobytes())
    return p


def read_ply(path: str | Path) -> Tuple[np.ndarray, np.ndarray]:
    """读取本项目 write_ply 生成的二进制 PLY，返回 (N,3) 点和 BGR 颜色。

    只接受 ``binary_little_endian 1.0`` 且顶点字段为
    ``x/y/z float + red/green/blue uchar``；其他 PLY 请用 Open3D/MeshLab 转换。
    颜色按 BGR 返回，和 write_ply 的输入约定一致，便于直接做滤波/重写。
    """
    p = Path(path)
    with open(p, "rb") as fh:
        header = []
        while True:
            line = fh.readline()
            if not line:
                raise ValueError(f"PLY 头不完整（缺少 end_header）: {p}")
            header.append(line)
            if line.strip() == b"end_header":
                break

        text = b"".join(header).decode("ascii", errors="strict")
        if "format binary_little_endian 1.0" not in text:
            raise ValueError(f"只支持 binary_little_endian 1.0 的 PLY: {p}")

        n = None
        props: list[tuple[str, str]] = []
        in_vertex = False
        for line in text.splitlines():
            parts = line.split()
            if not parts:
                continue
            if parts[0] == "element" and len(parts) >= 3:
                in_vertex = parts[1] == "vertex"
                if in_vertex:
                    n = int(parts[2])
            elif parts[0] == "property" and in_vertex:
                if len(parts) != 3:
                    raise ValueError(f"不支持的 PLY 属性行: {line!r}")
                props.append((parts[1], parts[2]))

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
        raw = fh.read(n * dtype.itemsize)
        if len(raw) != n * dtype.itemsize:
            raise ValueError(f"PLY 顶点数据不完整: {p}")

    data = np.frombuffer(raw, dtype=dtype, count=n)
    points = np.stack((data["x"], data["y"], data["z"]), axis=1).astype(np.float32)
    colors = np.stack((data["blue"], data["green"], data["red"]), axis=1).astype(np.uint8)
    return points, colors


def depth_visualization(depth: np.ndarray, max_depth_m: float = 3.0) -> np.ndarray:
    """深度伪彩色图（近=暖色），无效点为黑色。"""
    valid = np.isfinite(depth) & (depth > 0)
    norm = np.zeros_like(depth, dtype=np.uint8)
    norm[valid] = np.clip(depth[valid] / max_depth_m * 255.0, 0, 255).astype(np.uint8)
    color = cv2.applyColorMap(norm, cv2.COLORMAP_TURBO)
    color[~valid] = (0, 0, 0)
    return color
