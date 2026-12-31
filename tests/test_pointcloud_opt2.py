"""点云生成优化（round 2）的逐字节等价回归测试。

对照实现 ref_* 来自优化前基线 0a9872d（含上一轮体素优化），逐字复制并按函数名
加 ref_ 前缀；本文件验证当前实现在真实规模/边界输入下与基线逐字节一致
（xyz、颜色、点序、dtype/shape、异常语义），并锁定公共行为：
- colored_pointcloud / cloud_from_result：全网格 Z 除法、直写 X/Y、整数 divmod、ROI 偏移；
- voxel_downsample：小点云统一走单点/多点拆分路径、整数颜色累加、uint16 lexsort + int32/int64/lexsort 三档；
- exclude_points_in_boxes：全体投影 + 预分配掩码；
- points_in_bbox / depth_from_fused / PLY 读写的公开语义。
"""
from __future__ import annotations

import tempfile
import unittest
import warnings
from types import SimpleNamespace

import numpy as np

from pc.depth.pointcloud import (
    cloud_from_result,
    colored_pointcloud,
    depth_from_fused,
    exclude_points_in_boxes,
    points_in_bbox,
    read_ply,
    voxel_downsample,
    write_ply,
)
from pc.fuse.router import FusedDisparity

def ref_depth_from_fused(fused: FusedDisparity, calib: CalibrationResult) -> np.ndarray:
    depth = np.full(fused.disp.shape, np.nan, dtype=np.float32)
    valid = fused.valid & (fused.disp > 0)
    np.divide(calib.focal_px * calib.baseline_m, fused.disp, out=depth, where=valid)
    return depth

def ref_colored_pointcloud(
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
    X/Y/Z 与整幅 ref_colored_pointcloud 逐位一致（旧实现用 float32 补偏移，最多差
    1–2 ulp）。颜色仍从传入的 left_bgr（ROI 子图）提取。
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
        xo, yo = int(x_offset), int(y_offset)
        if xo:
            xs = xs + xo
        if yo:
            ys = ys + yo
        X = (xs - cx) * Z / f
        Y = (ys - cy) * Z / f
    else:
        ys, xs = np.broadcast_arrays(*np.ogrid[0:h:stride, 0:w:stride])
        xo, yo = int(x_offset), int(y_offset)
        X = (xs[keep] + xo - cx) * Z / f
        Y = (ys[keep] + yo - cy) * Z / f
        colors = left_bgr[::stride, ::stride][keep].reshape(-1, 3)
    points = np.stack((X, Y, Z), axis=1, dtype=np.float32)
    if voxel_size_m and voxel_size_m > 0:
        points, colors = ref_voxel_downsample(points, colors, voxel_size_m)
    return points, colors

def ref_voxel_downsample(
    points: np.ndarray, colors: np.ndarray, voxel_size_m: float
) -> Tuple[np.ndarray, np.ndarray]:
    """体素栅格降采样：每个体素输出一个质心点与平均颜色。

    按 (x, y, z) 体素索引稳定排序后取均值；空点云或 voxel<=0 时原样返回。
    排序键优先打包成 int32 混合进制（三轴跨度乘积 < 2^31，radix 4 趟），其次
    int64 21-bit 打包（8 趟），更宽范围/非有限值回退 lexsort；三档都保持与
    (x,y,z) 字典序一致的稳定排序，因此体素顺序、组内 float32 累加次序与输出
    逐位不变。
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
        # 键是 floor 后的整数；先减各轴最小值，再按 (x,y,z) 字典序混合进制
        # 打包：packed = ((kx-lo0)*s1 + (ky-lo1))*s2 + (kz-lo2)。三轴跨度
        # 乘积 < 2^31 时所有中间值都在 [0, 2^31) 内、无碰撞且与旧档字典序
        # 相同，可安全用 int32：稳定 argsort 对 int32 走 4 趟 radix、对 int64
        # 走 8 趟，同一输入的稳定排列完全一致（输出/累加次序逐位不变）。
        if (lo_i[0] >= -(1 << 31) and lo_i[1] >= -(1 << 31) and lo_i[2] >= -(1 << 31)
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

def ref_points_in_bbox(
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
    # 先让 ROI 子图连续（小框一次小拷贝），命中 ref_colored_pointcloud 的颜色快路径；
    # 投影偏移由 ref_colored_pointcloud 在 float64 阶段加回，和整幅点云同点逐位一致。
    roi_left = np.ascontiguousarray(left_bgr[y1:y2, x1:x2])
    pts, cols = ref_colored_pointcloud(
        roi_left, sub, calib, stride=stride, max_depth_m=max_depth_m,
        x_offset=x1, y_offset=y1,
    )
    return pts, cols

def ref_cloud_from_result(
    result: "FrameResult",
    calib: CalibrationResult,
    stride: int = 2,
    max_depth_m: float = 6.0,
    voxel_size_m: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    return ref_colored_pointcloud(
        result.rectified_left,
        result.fused,
        calib,
        stride=stride,
        max_depth_m=max_depth_m,
        voxel_size_m=voxel_size_m,
    )

def ref_exclude_points_in_boxes(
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



def assert_same_bits(tc, got, want, msg=""):
    tc.assertEqual(got.dtype, want.dtype, msg + " dtype")
    tc.assertEqual(got.shape, want.shape, msg + " shape")
    if got.tobytes() != want.tobytes():
        tc.fail(f"{msg}: bytes differ (got shape={got.shape}, want shape={want.shape})")


def assert_same_cloud(tc, got, want, msg=""):
    assert_same_bits(tc, got[0], want[0], msg + " points")
    assert_same_bits(tc, got[1], want[1], msg + " colors")


def capture(fn):
    """运行并捕获结果或异常类型/消息，用于比较异常语义。"""
    try:
        res = fn()
        if isinstance(res, tuple):
            return ("ok", res[0].dtype.str, res[0].shape, res[0].tobytes(),
                    res[1].dtype.str, res[1].shape, res[1].tobytes())
        return ("ok", res.dtype.str, res.shape, res.tobytes())
    except Exception as exc:  # noqa: BLE001 - 测试需捕获任意异常做对照
        return ("err", type(exc).__name__, str(exc))


def make_calib(focal=500.0, baseline=0.08, cx=320.0, cy=240.0):
    return SimpleNamespace(focal_px=focal, baseline_m=baseline, cx=cx, cy=cy)


def make_fused(disp, valid=None, source=None):
    if valid is None:
        valid = np.isfinite(disp) & (disp > 0)
    if source is None:
        source = np.ones(disp.shape, dtype=np.uint8)
    return FusedDisparity(disp=disp, valid=valid, source=source, stats={})


def make_scene(h=120, w=160, seed=0, frac_valid=0.8, dmin=8.0, dmax=80.0):
    rng = np.random.default_rng(seed)
    disp = rng.uniform(dmin, dmax, (h, w)).astype(np.float32)
    valid = rng.random((h, w)) < frac_valid
    left = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
    return left, disp, valid


def snan_bits(pos=True):
    bits = 0x7F800001 if pos else 0xFF800001
    return np.array([bits], dtype=np.uint32).view(np.float32)[0]


def make_snan_array(shape, idx_pos, idx_neg=None):
    arr = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
    arr[idx_pos] = snan_bits(True)
    if idx_neg is not None:
        arr[idx_neg] = snan_bits(False)
    return arr


class ColoredPointcloudOptTest(unittest.TestCase):
    def setUp(self):
        self.calib = make_calib()

    def test_stride_depth_voxel_matrix_matches_baseline(self):
        left, disp, valid = make_scene(h=96, w=128, seed=11)
        fused = make_fused(disp, valid)
        for stride in (1, 2, 3, 4):
            for md in (6.0, 2.5):
                for vox in (0.0, 0.005, 0.03):
                    got = colored_pointcloud(left, fused, self.calib, stride=stride,
                                             max_depth_m=md, voxel_size_m=vox)
                    want = ref_colored_pointcloud(left, fused, self.calib, stride=stride,
                                                  max_depth_m=md, voxel_size_m=vox)
                    assert_same_cloud(self, got, want, f"s={stride} md={md} vox={vox}")

    def test_480x640_frame_matches_baseline(self):
        left, disp, valid = make_scene(h=480, w=640, seed=12, frac_valid=0.75)
        fused = make_fused(disp, valid)
        for stride in (1, 2):
            for vox in (0.0, 0.005, 0.03):
                got = colored_pointcloud(left, fused, self.calib, stride=stride,
                                         max_depth_m=6.0, voxel_size_m=vox)
                want = ref_colored_pointcloud(left, fused, self.calib, stride=stride,
                                              max_depth_m=6.0, voxel_size_m=vox)
                assert_same_cloud(self, got, want, f"s={stride} vox={vox}")

    def test_roi_offsets_match_baseline(self):
        left, disp, valid = make_scene(h=160, w=200, seed=13)
        x1, y1, x2, y2 = 37, 21, 150, 120
        roi_left = np.ascontiguousarray(left[y1:y2, x1:x2])
        sub = make_fused(disp[y1:y2, x1:x2], valid[y1:y2, x1:x2])
        for stride in (1, 2):
            for vox in (0.0, 0.005):
                got = colored_pointcloud(roi_left, sub, self.calib, stride=stride,
                                         max_depth_m=6.0, voxel_size_m=vox,
                                         x_offset=x1, y_offset=y1)
                want = ref_colored_pointcloud(roi_left, sub, self.calib, stride=stride,
                                              max_depth_m=6.0, voxel_size_m=vox,
                                              x_offset=x1, y_offset=y1)
                assert_same_cloud(self, got, want, f"ROI s={stride} vox={vox}")

    def test_empty_and_all_filtered(self):
        left, disp, _ = make_scene(h=40, w=56, seed=14)
        cases = [
            ("no_valid", disp, np.zeros(disp.shape, dtype=bool)),
            ("all_too_far", disp, np.ones(disp.shape, dtype=bool)),
            ("one_valid", disp, np.eye(*disp.shape, dtype=bool)),
        ]
        cases[1] = ("all_too_far", np.ones_like(disp), np.ones(disp.shape, dtype=bool))
        for name, d, v in cases:
            fused = make_fused(d, v)
            for stride in (1, 2):
                for vox in (0.0, 0.005):
                    got = colored_pointcloud(left, fused, self.calib, stride=stride,
                                             max_depth_m=2.0, voxel_size_m=vox)
                    want = ref_colored_pointcloud(left, fused, self.calib, stride=stride,
                                                  max_depth_m=2.0, voxel_size_m=vox)
                    assert_same_cloud(self, got, want, f"{name} s={stride} vox={vox}")
                    if name != "one_valid":
                        self.assertEqual(got[0].shape, (0, 3))
                        self.assertEqual(got[1].shape, (0, 3))
                        self.assertEqual(got[0].dtype, np.float32)
                        self.assertEqual(got[1].dtype, np.uint8)

    def test_zero_size_frame(self):
        calib = self.calib
        disp = np.zeros((0, 7), np.float32)
        valid = np.zeros((0, 7), bool)
        left = np.zeros((0, 7, 3), np.uint8)
        fused = make_fused(disp, valid)
        got = colored_pointcloud(left, fused, calib, stride=1, max_depth_m=6.0)
        want = ref_colored_pointcloud(left, fused, calib, stride=1, max_depth_m=6.0)
        assert_same_cloud(self, got, want, "0x7")
        self.assertEqual(got[0].shape, (0, 3))

    def test_special_disparity_values(self):
        h, w = 24, 30
        disp = np.full((h, w), 20.0, np.float32)
        # inf -> Z=0 且 <= max_depth；-inf -> Z=-0.0；nan/0/负数被 valid 或 >0 过滤。
        disp[0, 0] = np.inf
        disp[0, 1] = -np.inf
        disp[0, 2] = np.nan
        disp[0, 3] = 0.0
        disp[0, 4] = -3.0
        disp[0, 5] = np.finfo(np.float32).tiny
        valid = np.ones((h, w), bool)
        # 让 >0 过滤真正生效：valid 全 True 时 disp=0/负 仍被 valid&(disp>0) 排除。
        left = np.arange(h * w * 3, dtype=np.uint8).reshape(h, w, 3)
        fused = make_fused(disp, valid)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for stride in (1, 2):
                got = colored_pointcloud(left, fused, self.calib, stride=stride, max_depth_m=6.0)
                want = ref_colored_pointcloud(left, fused, self.calib, stride=stride, max_depth_m=6.0)
                assert_same_cloud(self, got, want, f"special s={stride}")

    def test_float64_disparity(self):
        left, disp, valid = make_scene(h=48, w=64, seed=15)
        fused = make_fused(disp.astype(np.float64), valid)
        for stride in (1, 2):
            got = colored_pointcloud(left, fused, self.calib, stride=stride, max_depth_m=6.0)
            want = ref_colored_pointcloud(left, fused, self.calib, stride=stride, max_depth_m=6.0)
            assert_same_cloud(self, got, want, f"f64 s={stride}")

    def test_noncontiguous_and_non_bgr_left_fall_back(self):
        left, disp, valid = make_scene(h=60, w=64, seed=16)
        fused = make_fused(disp, valid)
        variants = {
            "flip_x": left[:, ::-1],
            "transpose": left.transpose(1, 0, 2),
            "rgba": np.concatenate([left, left[:, :, :1]], axis=2),
            "gray": left[:, :, 0].copy(),
            "larger_left": np.zeros((70, 80, 3), np.uint8),
        }
        for name, lft in variants.items():
            for stride in (1, 2):
                got = capture(lambda: colored_pointcloud(lft, fused, self.calib, stride=stride, max_depth_m=6.0))
                want = capture(lambda: ref_colored_pointcloud(lft, fused, self.calib, stride=stride, max_depth_m=6.0))
                self.assertEqual(got, want, f"{name} s={stride}")

    def test_invalid_stride_parity(self):
        left, disp, valid = make_scene(h=20, w=24, seed=17)
        fused = make_fused(disp, valid)
        for stride in (0, -1):
            got = capture(lambda: colored_pointcloud(left, fused, self.calib, stride=stride))
            want = capture(lambda: ref_colored_pointcloud(left, fused, self.calib, stride=stride))
            self.assertEqual(got, want, f"stride={stride}")

    def test_inputs_not_mutated(self):
        left, disp, valid = make_scene(h=40, w=48, seed=18)
        fused = make_fused(disp, valid)
        snap = (left.copy(), disp.copy(), valid.copy(), fused.source.copy())
        colored_pointcloud(left, fused, self.calib, stride=1, voxel_size_m=0.005)
        assert_same_bits(self, left, snap[0], "left")
        assert_same_bits(self, disp, snap[1], "disp")
        assert_same_bits(self, valid, snap[2], "valid")
        assert_same_bits(self, fused.source, snap[3], "source")


class VoxelOptTest(unittest.TestCase):
    def test_small_sizes_match_baseline(self):
        rng = np.random.default_rng(20)
        for n in (1, 2, 17, 1000, 49999, 50000, 50001):
            pts = rng.uniform(-0.5, 0.5, (n, 3)).astype(np.float32)
            cols = rng.integers(0, 256, (n, 3), dtype=np.uint8)
            for vs in (0.005, 0.03):
                got = voxel_downsample(pts, cols, vs)
                want = ref_voxel_downsample(pts, cols, vs)
                assert_same_cloud(self, got, want, f"n={n} vs={vs}")

    def _real_like_cloud(self, n=170000, dup=30000, seed=21):
        rng = np.random.default_rng(seed)
        n_unique = n - dup
        cells = rng.integers(0, [120, 90, 40], size=(n_unique, 3))
        dup_cells = cells[rng.integers(0, n_unique, size=dup)]
        allcells = np.vstack([cells, dup_cells])
        jitter = rng.uniform(0.05, 0.95, allcells.shape)
        pts = ((allcells + jitter) * 0.005).astype(np.float32)
        cols = rng.integers(0, 256, (n, 3), dtype=np.uint8)
        return pts, cols

    def test_large_uint16_tier_matches_baseline(self):
        pts, cols = self._real_like_cloud()
        for vs in (0.005, 0.03, 0.05):
            got = voxel_downsample(pts, cols, vs)
            want = ref_voxel_downsample(pts, cols, vs)
            assert_same_cloud(self, got, want, f"large vs={vs}")
        # 确认输出确实小于输入且列数/顺序与体素字典序一致。
        out, out_cols = voxel_downsample(pts, cols, 0.005)
        self.assertLess(len(out), len(pts))
        self.assertEqual(out.shape[1], 3)
        self.assertEqual(out_cols.shape, out.shape)
        self.assertEqual(out.dtype, np.float32)
        self.assertEqual(out_cols.dtype, np.uint8)

    def test_uint16_boundary_and_int32_tier_match_baseline(self):
        # 三轴最大键差 65535（宽度 65536）走新增的 uint16 lexsort 档；
        # 键差 65536（宽度 65537）必须回退 int32 打包档。
        rng = np.random.default_rng(24)
        n = 8000
        for span in (65535, 65536):
            cells = np.zeros((n, 3), dtype=np.int64)
            cells[:, 0] = rng.integers(0, span + 1, n)
            cells[:, 1] = rng.integers(0, 8, n)
            cells[:, 2] = rng.integers(0, 8, n)
            cells[0, 0] = 0
            cells[1, 0] = span
            pts = ((cells + rng.uniform(0.05, 0.95, cells.shape)) * 0.005).astype(np.float32)
            cols = rng.integers(0, 256, (n, 3), dtype=np.uint8)
            got = voxel_downsample(pts, cols, 0.005)
            want = ref_voxel_downsample(pts, cols, 0.005)
            assert_same_cloud(self, got, want, f"span={span}")
        # 跨度大于 uint16、跨度乘积 < 2^31 → 原 int32 打包 argsort 档仍须覆盖并逐位一致。
        cells = np.empty((n, 3), dtype=np.int64)
        cells[:, 0] = rng.integers(0, 70000, n)
        cells[:, 1] = rng.integers(0, 8, n)
        cells[:, 2] = rng.integers(0, 8, n)
        pts = ((cells + rng.uniform(0.05, 0.95, cells.shape)) * 0.005).astype(np.float32)
        cols = rng.integers(0, 256, (n, 3), dtype=np.uint8)
        assert_same_cloud(self, voxel_downsample(pts, cols, 0.005),
                          ref_voxel_downsample(pts, cols, 0.005), "int32 tier")

    def test_uint16_tier_wide_span_product_matches_baseline(self):
        # 三轴宽度都 <=65536（走 uint16 lexsort），但宽度乘积 >=2^31，不能重拼 int32：
        # 此时必须走逐轴比较判组分支，输出仍与基线逐位一致。覆盖乘积 >2^31 与
        # 恰为 2^31（< 与 <= 的边界），并放入全同及部分坐标相同的重复组，
        # 确保逐轴比较真的把同键点归为同组（而不是测试数据恰好全是单点组）。
        rng = np.random.default_rng(25)
        n = 8000
        cases = [
            ((65535, 65535, 8), "uint16 wide product"),
            ((65536, 32768, 2), "uint16 product==2^31"),
        ]
        for shape, label in cases:
            cells = np.empty((n, 3), dtype=np.int64)
            cells[:, 0] = rng.integers(0, shape[0], n)
            cells[:, 1] = rng.integers(0, shape[1], n)
            cells[:, 2] = rng.integers(0, shape[2], n)
            # 强制各轴极值以锁定精确宽度与乘积。
            cells[0] = (0, 0, 0)
            cells[1] = (shape[0] - 1, shape[1] - 1, shape[2] - 1)
            # 重复组：全同、同 x/y、同 x/z、同 y/z（其余坐标取随机值）。
            cells[2:20] = cells[0]
            cells[20:40, 0] = cells[20, 0]
            cells[20:40, 1] = cells[20, 1]
            cells[40:60, 0] = cells[40, 0]
            cells[40:60, 2] = cells[40, 2]
            cells[60:80, 1] = cells[60, 1]
            cells[60:80, 2] = cells[60, 2]
            pts = ((cells + rng.uniform(0.05, 0.95, cells.shape)) * 0.005).astype(np.float32)
            cols = rng.integers(0, 256, (n, 3), dtype=np.uint8)
            got = voxel_downsample(pts, cols, 0.005)
            want = ref_voxel_downsample(pts, cols, 0.005)
            assert_same_cloud(self, got, want, label)
            keys = np.floor(pts.astype(np.float32) / np.float32(0.005)).astype(np.int64)
            widths = keys.max(axis=0) - keys.min(axis=0) + 1
            self.assertEqual(tuple(int(v) for v in widths), shape)
            self.assertLessEqual(int(widths.max()), 65536)
            self.assertGreaterEqual(int(np.prod(widths)), 1 << 31)
            unique = np.unique(keys, axis=0)
            self.assertLess(len(unique), n)
            self.assertEqual(len(got[0]), len(unique))

    def test_large_multi_heavy_and_single_heavy(self):
        rng = np.random.default_rng(22)
        # 全多点组：4 个点/体素，共 150k 点。
        cells = rng.integers(0, [40, 30, 12], size=(37500, 3))
        cells = np.repeat(cells, 4, axis=0)
        jitter = rng.uniform(0.05, 0.95, cells.shape)
        pts_multi = ((cells + jitter) * 0.005).astype(np.float32)
        cols_multi = rng.integers(0, 256, (len(pts_multi), 3), dtype=np.uint8)
        # 全单点组：160k 个唯一体素。
        cells_u = rng.integers(0, [160, 100, 10], size=(160000, 3))
        cells_u = np.unique(cells_u, axis=0)
        pts_single = ((cells_u + 0.5) * 0.005).astype(np.float32)
        cols_single = rng.integers(0, 256, (len(pts_single), 3), dtype=np.uint8)
        for name, pts, cols in (("multi", pts_multi, cols_multi),
                                ("single", pts_single, cols_single)):
            got = voxel_downsample(pts, cols, 0.005)
            want = ref_voxel_downsample(pts, cols, 0.005)
            assert_same_cloud(self, got, want, name)
        self.assertEqual(len(voxel_downsample(pts_single, cols_single, 0.005)[0]), len(pts_single))
        self.assertEqual(
            len(voxel_downsample(pts_multi, cols_multi, 0.005)[0]),
            len(np.unique(cells, axis=0)),
        )

    def test_int64_tier_matches_baseline(self):
        rng = np.random.default_rng(23)
        # z 跨度 100000 放不进 uint16，三轴乘积 > 2^31，键在 ±2^20 内 → int64 21-bit 档。
        keys = rng.integers(0, 3000, size=(120000, 3))
        keys[:, 2] = rng.integers(0, 100000, 120000)
        pts = ((keys + rng.uniform(0.05, 0.95, keys.shape)) * 0.005).astype(np.float32)
        cols = rng.integers(0, 256, (120000, 3), dtype=np.uint8)
        got = voxel_downsample(pts, cols, 0.005)
        want = ref_voxel_downsample(pts, cols, 0.005)
        assert_same_cloud(self, got, want, "int64 tier")

    def test_color_rounding_ties_small_and_large(self):
        # 2 点组：[0,1] 均值 0.5→rint 0；[1,2] 1.5→2；[2,3] 2.5→2；[254,255] 254.5→254。
        pairs = [(0, 1), (1, 2), (2, 3), (254, 255), (3, 4), (128, 129)]
        vs = 0.005
        pts_list, col_list = [], []
        for g, (c0, c1) in enumerate(pairs):
            for j, c in enumerate((c0, c1)):
                pts_list.append([(g + 1 + 0.2 + 0.1 * j) * vs,
                                 (g + 2 + 0.2 + 0.1 * j) * vs,
                                 (g + 3 + 0.2 + 0.1 * j) * vs])
                col_list.append([c, c, c])
        # 3 点组：[1,2,2] 均值 1.667→2；[0,0,1] 0.333→0。
        for g, tri in enumerate(((1, 2, 2), (0, 0, 1))):
            for j, c in enumerate(tri):
                pts_list.append([(g + 10 + 0.2 + 0.1 * j) * vs,
                                 (g + 11 + 0.2 + 0.1 * j) * vs,
                                 (g + 12 + 0.2 + 0.1 * j) * vs])
                col_list.append([c, c, c])
        # 4 点组：[0,0,0,2] 0.5→0；[1,1,1,3] 1.5→2。
        for g, quad in enumerate(((0, 0, 0, 2), (1, 1, 1, 3))):
            for j, c in enumerate(quad):
                pts_list.append([(g + 20 + 0.2 + 0.05 * j) * vs,
                                 (g + 21 + 0.2 + 0.05 * j) * vs,
                                 (g + 22 + 0.2 + 0.05 * j) * vs])
                col_list.append([c, c, c])
        pts = np.array(pts_list, dtype=np.float32)
        cols = np.array(col_list, dtype=np.uint8)
        assert_same_cloud(self, voxel_downsample(pts, cols, vs),
                          ref_voxel_downsample(pts, cols, vs), "ties small")
        out, out_cols = voxel_downsample(pts, cols, vs)
        expected = np.array([0, 2, 2, 254, 4, 128, 2, 0, 0, 2], dtype=np.uint8)
        np.testing.assert_array_equal(out_cols[:, 0], expected)
        self.assertEqual(len(out), len(expected))
        # 大点云（>=50000）走多点组整型颜色求和路径：重复 9000 份 → 81000 点。
        big_pts = np.tile(pts, (9000, 1))
        big_pts[:, 0] += np.repeat(np.arange(9000, dtype=np.float32) * 5.0, len(pts))
        big_cols = np.tile(cols, (9000, 1))
        assert_same_cloud(self, voxel_downsample(big_pts, big_cols, vs),
                          ref_voxel_downsample(big_pts, big_cols, vs), "ties large")

    def test_fallback_tier_with_snan_and_inf(self):
        # ±1.3e6 坐标 → 键超出 ±2^20 → lexsort fallback；sNaN 走 float64 quieting 语义。
        vs = 0.005
        n = 4000
        idx = np.arange(n)
        x = 1.3e6 + (idx % 200) * 100.0
        y = 1.3e6 + ((idx // 200) % 20) * 100.0
        z = 1.3e6 + (idx // 4000) * 100.0
        pts = np.stack([x, y, z], axis=1).astype(np.float32)
        cols = np.arange(n * 3, dtype=np.uint8).reshape(n, 3)
        # 全单点组 + sNaN/±inf 混合（n<50000 走拆分路径；基线小路径 reduceat）。
        noisy = pts.copy()
        noisy[0, 0] = snan_bits(True)
        noisy[1, 1] = snan_bits(False)
        noisy[2, 2] = np.inf
        noisy[3, 0] = -np.inf
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for name, arr in (("finite", pts), ("special", noisy)):
                for nn in (n, 50001):
                    pp = arr[:nn] if nn <= len(arr) else np.vstack([arr, arr])[:nn]
                    cc = np.arange(len(pp) * 3, dtype=np.uint8).reshape(len(pp), 3)
                    got = voxel_downsample(pp, cc, vs)
                    want = ref_voxel_downsample(pp, cc, vs)
                    assert_same_cloud(self, got, want, f"{name} n={len(pp)}")
        # inf 坐标重复 → 多点组里含 inf（无 NaN，不需要 quiet）；与基线逐位一致。
        inf_pts = np.array([[np.inf, 1.3e6, 1.3e6], [np.inf, 1.3e6, 1.3e6],
                            [-np.inf, 1.3e6, 1.3e6], [-np.inf, 1.3e6, 1.3e6],
                            [1.3e6, 1.3e6, 1.3e6]], dtype=np.float32)
        inf_cols = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12], [13, 14, 15]],
                            dtype=np.uint8)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            got = voxel_downsample(inf_pts, inf_cols, vs)
            want = ref_voxel_downsample(inf_pts, inf_cols, vs)
        assert_same_cloud(self, got, want, "inf multi")

    def test_fallback_snan_large_all_single(self):
        vs = 0.005
        n = 50001
        idx = np.arange(n)
        x = 1.3e6 + (idx % 500) * 100.0
        y = 1.3e6 + ((idx // 500) % 100) * 100.0
        z = 1.3e6 + (idx // 50000) * 100.0
        pts = np.stack([x, y, z], axis=1).astype(np.float32)
        pts[7, 0] = snan_bits(True)
        pts[8, 1] = snan_bits(False)
        cols = np.arange(n * 3, dtype=np.uint8).reshape(n, 3)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            got = voxel_downsample(pts, cols, vs)
            want = ref_voxel_downsample(pts, cols, vs)
        assert_same_cloud(self, got, want, "fallback large sNaN all-single")

    def test_subnormal_and_negative_zero(self):
        vs = 0.005
        tiny = np.finfo(np.float32).tiny
        sub = np.nextafter(np.float32(0.0), np.float32(1.0))
        pts = np.array([
            [0.0, 0.0, 0.0], [-0.0, -0.0, -0.0], [sub, sub, sub], [sub, sub, sub],
            [tiny, tiny, tiny], [tiny, tiny, tiny],
            [-tiny, -tiny, -tiny], [sub, 0.0, -sub],
        ], dtype=np.float32)
        cols = np.array([[0, 0, 0], [1, 1, 1], [2, 2, 2], [3, 3, 3],
                         [4, 4, 4], [5, 5, 5], [6, 6, 6], [7, 7, 7]], dtype=np.uint8)
        got = voxel_downsample(pts, cols, vs)
        want = ref_voxel_downsample(pts, cols, vs)
        assert_same_cloud(self, got, want, "subnormal/-0")

    def test_noop_empty_and_errors(self):
        pts = np.zeros((4, 3), np.float32)
        cols = np.zeros((4, 3), np.uint8)
        out, out_cols = voxel_downsample(pts, cols, 0.0)
        self.assertIs(out, pts)
        self.assertIs(out_cols, cols)
        out, out_cols = voxel_downsample(pts, cols, -1.0)
        self.assertIs(out, pts)
        self.assertIs(out_cols, cols)
        empty = voxel_downsample(np.zeros((0, 3), np.float32),
                                 np.zeros((0, 3), np.uint8), 0.03)
        self.assertEqual(empty[0].shape, (0, 3))
        self.assertEqual(empty[1].shape, (0, 3))
        for p, c in (((4, 2), (4, 3)), ((4, 3), (3, 3)), ((4, 3), (4, 4))):
            with self.assertRaises(ValueError):
                voxel_downsample(np.zeros(p, np.float32), np.zeros(c, np.uint8), 0.03)

    def test_noncontiguous_input_not_mutated(self):
        rng = np.random.default_rng(24)
        base = rng.uniform(-0.5, 0.5, (4000, 6)).astype(np.float32)
        pts = base[::2, :3]  # 非连续视图
        cols = rng.integers(0, 256, (4000, 6), dtype=np.uint8)[::2, :3]
        pts_copy, cols_copy = pts.copy(), cols.copy()
        got = voxel_downsample(pts, cols, 0.005)
        want = ref_voxel_downsample(pts, cols, 0.005)
        assert_same_cloud(self, got, want, "noncontig")
        assert_same_bits(self, pts, pts_copy, "pts unchanged")
        assert_same_bits(self, cols, cols_copy, "cols unchanged")
        self.assertFalse(np.shares_memory(got[0], base))
        self.assertFalse(np.shares_memory(got[1], cols))

    def test_group_order_is_lexicographic(self):
        vs = 1.0
        pts = np.array([[2.2, 1.1, 0.1], [0.2, 5.2, 1.2], [1.2, 0.2, 3.2],
                        [0.3, 5.3, 1.3], [2.3, 1.2, 0.2]], dtype=np.float32)
        cols = np.array([[0, 0, 0], [1, 1, 1], [2, 2, 2], [3, 3, 3], [4, 4, 4]],
                        dtype=np.uint8)
        out, _ = voxel_downsample(pts, cols, vs)
        # 体素键 (x,y,z) 字典序：(0,5,1) → (1,0,3) → (2,1,0)。
        np.testing.assert_allclose(out[:, 0], [0.25, 1.2, 2.25], atol=1e-6)
        np.testing.assert_allclose(out[:, 1], [5.25, 0.2, 1.15], atol=1e-6)
        np.testing.assert_allclose(out[:, 2], [1.25, 3.2, 0.15], atol=1e-6)


class ExcludeOptTest(unittest.TestCase):
    def setUp(self):
        self.calib = make_calib()

    def _cloud(self, n=8000, seed=30):
        rng = np.random.default_rng(seed)
        left, disp, valid = make_scene(h=120, w=160, seed=seed)
        fused = make_fused(disp, valid)
        return colored_pointcloud(left, fused, self.calib, stride=1, max_depth_m=6.0)

    def test_boxes_and_margins_match_baseline(self):
        pts, cols = self._cloud()
        boxes_cases = [
            [],
            [(100, 50, 140, 100)],
            [(100, 50, 140, 100), (20, 10, 60, 60)],
            [(140, 100, 100, 50), (20, 10, 60, 60), (0, 0, 30, 30)],
            [(100, 50, 140, 100), (20, 10, 60, 60), (120, 40, 150, 90),
             (60, 30, 90, 70), (10, 80, 50, 120), (130, 90, 160, 120),
             (70, 70, 80, 80), (0, 0, 10, 10)],
            [(1000, 1000, 1200, 1200)],
            [(50, 50, 50, 50)],
        ]
        for margin in (0.0, 5.0, 12.5, -3.0):
            for bi, boxes in enumerate(boxes_cases):
                got = exclude_points_in_boxes(pts, cols, self.calib, boxes, margin_px=margin)
                want = ref_exclude_points_in_boxes(pts, cols, self.calib, boxes, margin_px=margin)
                assert_same_cloud(self, got, want, f"boxes#{bi} margin={margin}")

    def test_empty_and_none_boxes(self):
        pts, cols = self._cloud(n=100)
        for boxes in (None, [], ()):
            got = exclude_points_in_boxes(pts, cols, self.calib, boxes)
            want = ref_exclude_points_in_boxes(pts, cols, self.calib, boxes)
            assert_same_cloud(self, got, want, f"boxes={boxes!r}")
            self.assertFalse(np.shares_memory(got[0], pts))
            self.assertFalse(np.shares_memory(got[1], cols))
        empty = np.zeros((0, 3), np.float32)
        got = exclude_points_in_boxes(empty, np.zeros((0, 3), np.uint8), self.calib,
                                      [(0, 0, 10, 10)])
        self.assertEqual(got[0].shape, (0, 3))
        self.assertEqual(got[1].shape, (0, 3))

    def test_all_kept_returns_copies(self):
        pts, cols = self._cloud(n=2000)
        got = exclude_points_in_boxes(pts, cols, self.calib, [(900, 900, 950, 950)])
        want = ref_exclude_points_in_boxes(pts, cols, self.calib, [(900, 900, 950, 950)])
        assert_same_cloud(self, got, want, "all kept")
        self.assertFalse(np.shares_memory(got[0], pts))
        self.assertFalse(np.shares_memory(got[1], cols))

    def test_all_removed(self):
        pts, cols = self._cloud(n=2000)
        got = exclude_points_in_boxes(pts, cols, self.calib, [(-10, -10, 1000, 1000)])
        want = ref_exclude_points_in_boxes(pts, cols, self.calib, [(-10, -10, 1000, 1000)])
        assert_same_cloud(self, got, want, "all removed")
        self.assertEqual(got[0].shape, (0, 3))
        self.assertEqual(got[1].shape, (0, 3))

    def test_special_points_and_boundaries(self):
        calib = make_calib()
        # 手工构造：z=1 时 u=500*x+320；覆盖边界、nan/inf/负 z/零 z、极小 z。
        xs = np.array([100.0, 101.0, 140.0, 141.0, 0.0, 500.0], dtype=np.float32)
        ys = np.array([50.0, 51.0, 100.0, 101.0, 0.0, 300.0], dtype=np.float32)
        zs = np.array([1.0, 1.0, 1.0, 1.0, 0.0, 1.0], dtype=np.float32)
        X = ((xs - calib.cx) * zs / calib.focal_px).astype(np.float32)
        Y = ((ys - calib.cy) * zs / calib.focal_px).astype(np.float32)
        pts = np.stack([X, Y, zs], axis=1).astype(np.float32)
        # 追加 nan/inf/负 z/1e-7 等特殊点。
        extra = np.array([
            [np.nan, 0.0, 1.0], [0.0, np.nan, 1.0], [np.inf, 0.0, 1.0],
            [0.0, -np.inf, 1.0], [0.0, 0.0, -1.0], [0.0, 0.0, 1e-7],
            [0.0, 0.0, 1e-6], [np.nan, np.nan, np.nan], [0.0, 0.0, np.inf],
        ], dtype=np.float32)
        pts = np.vstack([pts, extra])
        cols = np.arange(len(pts) * 3, dtype=np.uint8).reshape(len(pts), 3)
        boxes = [[(100, 50, 140, 100)], [(100, 50, 140, 100), (0, 0, 600, 600)]]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for margin in (0.0, 1.0):
                for bs in boxes:
                    got = exclude_points_in_boxes(pts, cols, calib, bs, margin_px=margin)
                    want = ref_exclude_points_in_boxes(pts, cols, calib, bs, margin_px=margin)
                    assert_same_cloud(self, got, want, f"special margin={margin}")
        # 非连续输入 + 列表形式的框/颜色输入。
        pts_view = pts[::2]
        cols_view = cols[::2]
        got = exclude_points_in_boxes(pts_view, cols_view.tolist(), calib,
                                      [[100, 50, 140, 100]])
        want = ref_exclude_points_in_boxes(pts_view, cols_view.tolist(), calib,
                                           [[100, 50, 140, 100]])
        assert_same_cloud(self, got, want, "noncontig/list")

    def test_length_mismatch_raises(self):
        calib = self.calib
        with self.assertRaises(ValueError):
            exclude_points_in_boxes(np.zeros((4, 3), np.float32),
                                    np.zeros((3, 3), np.uint8), calib, [(0, 0, 1, 1)])
        with self.assertRaises(ValueError):
            ref_exclude_points_in_boxes(np.zeros((4, 3), np.float32),
                                        np.zeros((3, 3), np.uint8), calib, [(0, 0, 1, 1)])

    def test_inputs_not_mutated(self):
        pts, cols = self._cloud(n=3000)
        pts_copy, cols_copy = pts.copy(), cols.copy()
        exclude_points_in_boxes(pts, cols, self.calib, [(100, 50, 140, 100), (20, 10, 60, 60)])
        assert_same_bits(self, pts, pts_copy, "pts")
        assert_same_bits(self, cols, cols_copy, "cols")


class OtherFunctionsOptTest(unittest.TestCase):
    def setUp(self):
        self.calib = make_calib()

    def test_depth_from_fused_matches_baseline(self):
        rng = np.random.default_rng(40)
        disp = rng.uniform(-2.0, 90.0, (48, 64)).astype(np.float32)
        valid = rng.random((48, 64)) < 0.7
        disp[0, :4] = [0.0, -1.0, np.nan, np.inf]
        fused = make_fused(disp, valid)
        got = depth_from_fused(fused, self.calib)
        want = ref_depth_from_fused(fused, self.calib)
        assert_same_bits(self, got, want, "depth")
        self.assertEqual(got.dtype, np.float32)
        # 无效位置必须是 NaN。
        self.assertTrue(np.isnan(got[~valid]).all())

    def test_points_in_bbox_matches_baseline(self):
        left, disp, valid = make_scene(h=120, w=160, seed=41)
        fused = make_fused(disp, valid)
        boxes = [
            (100, 50, 140, 100),
            (140, 100, 100, 50),
            (-20, -10, 30, 40),
            (150, 110, 300, 300),
            (200, 200, 250, 250),
            (50, 50, 50, 80),
        ]
        for stride in (1, 2, 3):
            for box in boxes:
                got = points_in_bbox(left, fused, self.calib, box, stride=stride, max_depth_m=6.0)
                want = ref_points_in_bbox(left, fused, self.calib, box, stride=stride, max_depth_m=6.0)
                assert_same_cloud(self, got, want, f"bbox={box} s={stride}")

    def test_cloud_from_result_matches_baseline(self):
        left, disp, valid = make_scene(h=96, w=128, seed=42)
        fused = make_fused(disp, valid)
        result = SimpleNamespace(rectified_left=left, fused=fused)
        for stride in (1, 2):
            for md in (6.0, 2.5):
                for vox in (0.0, 0.005, 0.03):
                    got = cloud_from_result(result, self.calib, stride=stride,
                                            max_depth_m=md, voxel_size_m=vox)
                    want = ref_cloud_from_result(result, self.calib, stride=stride,
                                                 max_depth_m=md, voxel_size_m=vox)
                    assert_same_cloud(self, got, want, f"s={stride} md={md} vox={vox}")

    def test_write_read_ply_roundtrip(self):
        rng = np.random.default_rng(43)
        pts = rng.uniform(-2.0, 2.0, (37, 3)).astype(np.float32)
        cols = rng.integers(0, 256, (37, 3), dtype=np.uint8)
        with tempfile.TemporaryDirectory() as tmp:
            p = write_ply(f"{tmp}/cloud.ply", pts, cols)
            rp, rc = read_ply(p)
            assert_same_bits(self, rp, pts, "ply points")
            assert_same_bits(self, rc, cols, "ply colors")
            # 空点云 roundtrip。
            p0 = write_ply(f"{tmp}/empty.ply", np.zeros((0, 3), np.float32),
                           np.zeros((0, 3), np.uint8))
            rp0, rc0 = read_ply(p0)
            self.assertEqual(rp0.shape, (0, 3))
            self.assertEqual(rc0.shape, (0, 3))
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                write_ply(f"{tmp}/bad.ply", np.array([[np.nan, 0.0, 0.0]], np.float32),
                          np.array([[1, 2, 3]], np.uint8))
            with self.assertRaises(ValueError):
                write_ply(f"{tmp}/bad2.ply", np.zeros((1, 3), np.float32),
                          np.array([[1, 2, 300]], np.int16))


if __name__ == "__main__":
    unittest.main()
