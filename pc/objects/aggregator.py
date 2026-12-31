"""物体级 3D 感知聚合：框内视差中位数 → 反投影 → 地面约束。

本模块输出的是机器人感知所需的对象级 3D 信息：2D 框、3D 中心、深度来源
和规划/抓取初筛所需要的几何特征。它不是完整的 CAD 建模层，而是场景理解
与导航决策的一部分。

输出契约（全项目共用）::

    {"class", "center_3d", "bbox_2d", "confidence", "depth_source", ...}

地面约束只在"该类物体通常放在支撑平面上"时生效；无约束与有约束两组结果
都会被保留（``center_3d`` 与 ``unconstrained_center_3d``），报告里分列对比，
不允许只报好看的那一组。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from pc.calib.calibrate import CalibrationResult
from pc.detect.base import Detection
from pc.fuse.router import SOURCE_LEARNED, SOURCE_SGBM, FusedDisparity
from shared.config import ObjectConfig


# --------------------------------------------------------------------------- #
# 支撑平面
# --------------------------------------------------------------------------- #
_GROUND_MIN_INLIER_RATIO = 0.25


@dataclass
class GroundPlane:
    """Y = p*X + q*Z + r 形式（相机坐标系，Y 向下）。"""

    p: float
    q: float
    r: float
    inlier_ratio: float
    rms_m: float
    n_points: int

    def y_at(self, x: float, z: float) -> float:
        return self.p * x + self.q * z + self.r

    def is_plausible(self) -> bool:
        # 地面法向接近 -Y（相机 Y 向下），且平面在相机下方
        return (
            abs(self.p) < 0.5
            and abs(self.q) < 0.5
            and self.r > 0.02
            and self.inlier_ratio >= _GROUND_MIN_INLIER_RATIO
            and self.rms_m < 0.08
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "p": self.p,
            "q": self.q,
            "r": self.r,
            "inlier_ratio": self.inlier_ratio,
            "rms_m": self.rms_m,
            "n_points": self.n_points,
        }


_GROUND_IS_PLAUSIBLE_ORIGINAL = GroundPlane.is_plausible


# RANSAC 假设索引缓存：只缓存常见规模，避免异常大的调用占用内存。
_HYP_CACHE_MAXSIZE = 32
_HYP_CACHE_MAX_POINTS = 8192
_HYP_CACHE_MAX_ITERS = 1024
# 初始子样本抽取后，300 组三元组索引只依赖剩余 RNG 状态；同一状态组内可跨 n 复用。
_TRIPLE_CACHE_MAXSIZE = 32


def _draw_hypotheses(
    n: int, iters: int, max_points: int, seed: Any
) -> Tuple[Optional[np.ndarray], np.ndarray]:
    """按旧实现的 RNG 调用顺序抽取初始子样本与每个假设的三元组索引。"""
    rng = np.random.default_rng(seed)
    idx: Optional[np.ndarray] = None
    m = n
    if n > max_points:
        idx = rng.choice(n, max_points, replace=False)
        m = max_points
    idxs = np.empty((max(iters, 0), 3), dtype=np.int64)
    for k in range(iters):
        idxs[k] = rng.choice(m, 3, replace=False)
    return idx, idxs


def _rng_state_key(rng: np.random.Generator) -> Optional[Tuple[Any, ...]]:
    """返回 PCG64 RNG 完整状态的可哈希键；非 PCG64 返回 None（不走三元组缓存）。"""
    try:
        state = rng.bit_generator.state
        if (
            isinstance(state, dict)
            and state.get("bit_generator") == "PCG64"
            and isinstance(state.get("state"), dict)
            and set(state) == {"bit_generator", "state", "has_uint32", "uinteger"}
            and set(state["state"]) == {"state", "inc"}
        ):
            inner = state["state"]
            return (
                "PCG64",
                int(inner["state"]),
                int(inner["inc"]),
                int(state.get("has_uint32", 0)),
                int(state.get("uinteger", 0)),
            )
    except (AttributeError, KeyError, TypeError, ValueError):
        return None
    return None


def _rng_from_state_key(key: Tuple[Any, ...]) -> np.random.Generator:
    """从 _rng_state_key 的键恢复 PCG64 Generator，复现相同后续抽样序列。"""
    _, state_word, inc, has_uint32, uinteger = key
    bg = np.random.PCG64(0)
    bg.state = {
        "bit_generator": "PCG64",
        "state": {"state": state_word, "inc": inc},
        "has_uint32": has_uint32,
        "uinteger": uinteger,
    }
    return np.random.Generator(bg)


@lru_cache(maxsize=_TRIPLE_CACHE_MAXSIZE)
def _cached_triples(
    state_key: Tuple[Any, ...], iters: int, m: int
) -> np.ndarray:
    """缓存从给定 RNG 状态继续抽取的 iters 组三元组索引；结果只依赖状态与 m。"""
    rng = _rng_from_state_key(state_key)
    idxs = np.empty((iters, 3), dtype=np.int64)
    for k in range(iters):
        idxs[k] = rng.choice(m, 3, replace=False)
    return idxs


def _draw_hypotheses_cached(
    n: int, iters: Any, max_points: Any, seed: Any
) -> Tuple[Optional[np.ndarray], np.ndarray]:
    """与 _draw_hypotheses 逐位一致；三元组索引按初始抽取后的 PCG64 状态缓存。"""
    # 非常规参数（非整数/非整数 seed、max_points/非正 iters）保持旧实现行为。
    if (
        type(seed) is not int
        or type(max_points) is not int
        or not isinstance(iters, (int, np.integer))
        or isinstance(iters, bool)
        or int(iters) <= 0
    ):
        return _draw_hypotheses(n, iters, max_points, seed)
    n_hyp = int(iters)
    rng = np.random.default_rng(seed)
    idx: Optional[np.ndarray] = None
    m = n
    if n > max_points:
        idx = rng.choice(n, max_points, replace=False)
        m = max_points
    key = _rng_state_key(rng)
    if key is None:
        # PCG64 以外的 BitGenerator：退回旧循环（仍与旧 RNG 调用顺序一致）。
        idxs = np.empty((n_hyp, 3), dtype=np.int64)
        for k in range(n_hyp):
            idxs[k] = rng.choice(m, 3, replace=False)
        return idx, idxs
    return idx, _cached_triples(key, n_hyp, m)


@lru_cache(maxsize=_HYP_CACHE_MAXSIZE)
def _cached_hypotheses(
    n: int, iters: int, max_points: int, seed: int
) -> Tuple[Optional[np.ndarray], np.ndarray]:
    """缓存抽样索引。seed 固定时索引只依赖 (n, iters, max_points)。"""
    return _draw_hypotheses_cached(n, iters, max_points, seed)


def _resolve_hypotheses(
    n: int, n_hyp: int, max_points: int, seed: Any
) -> Tuple[Optional[np.ndarray], np.ndarray]:
    """按旧规则选择缓存或直抽路径。"""
    cacheable = (
        n_hyp > 0
        and n_hyp <= _HYP_CACHE_MAX_ITERS
        and type(seed) is int
        and type(max_points) is int
        and max_points <= _HYP_CACHE_MAX_POINTS
    )
    if cacheable:
        return _cached_hypotheses(n, n_hyp, max_points, seed)
    return _draw_hypotheses(n, n_hyp, max_points, seed)


def _fit_plane_core(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    idxs: np.ndarray,
    n_hyp: int,
    thresh_m: float,
    min_inlier_ratio: float = 0.0,
) -> Optional[GroundPlane]:
    """已抽样点的 RANSAC 核心：预测、内点计数、首个最大值选择与最小二乘精修。

    ``min_inlier_ratio`` > 0 时，在逐假设计数后若最优内点比例已低于该值，
    直接返回 None、跳过后面的内点掩码与最小二乘精修；调用方仅在地面判据
    （GroundPlane.is_plausible）必然拒绝该平面时启用，输出与完整计算一致。
    """
    if n_hyp <= 0:
        return None
    design = np.column_stack([x, z, np.ones(len(x))])
    A_all = design[idxs]
    dets = np.linalg.det(A_all)
    ok = np.abs(dets) >= 1e-9
    coefs = np.full((n_hyp, 3), np.nan, dtype=np.float64)
    if ok.any():
        try:
            coefs[ok] = np.linalg.solve(
                A_all[ok], y[idxs[ok]][..., None]
            )[..., 0]
        except np.linalg.LinAlgError:
            # 某些 LAPACK/NumPy 组合会对在浮点意义上奇异的 3x3 假设直接抛
            # LinAlgError；逐行重试，仅把真正奇异的假设标记为无效，保持正常
            # 路径（批量求解成功）的逐位结果不变。
            for k in np.flatnonzero(ok):
                try:
                    coefs[k] = np.linalg.solve(A_all[k], y[idxs[k]])
                except np.linalg.LinAlgError:
                    ok[k] = False
    counts = np.full(n_hyp, -1, dtype=np.int64)
    m = len(x)
    pred = np.empty(m, dtype=np.float64)
    tmp = np.empty(m, dtype=np.float64)
    hit = np.empty(m, dtype=bool)
    # 把系数转为 Python float、ufunc 绑定为局部名，减少 Python/NumPy 调度开销；
    # 每元素运算顺序与上面完全相同，结果逐位一致。
    mul = np.multiply
    add = np.add
    sub = np.subtract
    ab = np.abs
    le = np.less_equal
    nz = np.count_nonzero
    ok_list = ok.tolist()
    triples = [
        (k, c0, c1, c2)
        for k, (c0, c1, c2) in enumerate(coefs.tolist())
        if ok_list[k]
    ]
    for k, c0, c1, c2 in triples:
        # 与旧的二维广播表达式逐元素、同顺序的 float64 运算。
        mul(c0, x, out=pred)
        mul(c1, z, out=tmp)
        add(pred, tmp, out=pred)
        add(pred, c2, out=pred)
        sub(y, pred, out=pred)
        ab(pred, out=pred)
        le(pred, thresh_m, out=hit)
        counts[k] = nz(hit)
    best = int(np.argmax(counts))
    if counts[best] < 50:
        return None
    if min_inlier_ratio > 0.0 and int(counts[best]) / len(x) < min_inlier_ratio:
        return None
    pred_best = coefs[best, 0] * x + coefs[best, 1] * z + coefs[best, 2]
    best_inliers = np.abs(y - pred_best) <= thresh_m
    best_count = int(np.count_nonzero(best_inliers))
    if best_count < 50:
        return None

    # 最小二乘精修
    A = design[best_inliers]
    inlier_y = y[best_inliers]
    coef, *_ = np.linalg.lstsq(A, inlier_y, rcond=None)
    pred = A @ coef
    residual = inlier_y - pred
    rms = float(np.sqrt(np.mean(residual**2)))
    inlier_ratio = float(best_count / len(x))
    return GroundPlane(
        p=float(coef[0]),
        q=float(coef[1]),
        r=float(coef[2]),
        inlier_ratio=inlier_ratio,
        rms_m=rms,
        n_points=int(best_count),
    )


def fit_ground_plane(
    points: np.ndarray,
    iters: int = 250,
    thresh_m: float = 0.02,
    seed: int = 0,
    max_points: int = 4000,
) -> Optional[GroundPlane]:
    """RANSAC 拟合 Y = pX + qZ + r；点数不足或平面不可信返回 None。

    加速不改变数学与 RNG 抽样顺序：抽样索引仍按旧顺序由 ``default_rng(seed)``
    生成，在 ``(n, iters, max_points, seed)`` 相同时复用；初始子样本后的三元组
    索引仅按剩余 PCG64 状态与 (iters, m) 复用，结果与连续抽样逐位一致。预测
    与内点计数仍按逐元素 ``(c0*x + c1*z) + c2``、``|y - pred| <= thresh`` 的
    float64 舍入顺序计算，只改为逐假设、连续内存并复用缓冲区；全有限时跳过行
    过滤复制。最佳假设的选择（argmax 取首个最大值）与最小二乘精修保持不变。
    """
    pts = np.asarray(points, np.float64)
    if pts.ndim == 2:
        finite = np.isfinite(pts)
        if not finite.all():
            pts = pts[finite.all(axis=1)]
    else:
        # 保持旧实现在一维输入上的行为（all(axis=1) 抛出相同异常）。
        pts = pts[np.isfinite(pts).all(axis=1)]
    if len(pts) < 50:
        return None
    n_hyp = int(iters)
    n = len(pts)
    idx, idxs = _resolve_hypotheses(n, n_hyp, max_points, seed)
    if idx is not None:
        pts = pts[idx]
    x, y, z = pts[:, :3].T
    # 转成连续一维数组让逐假设的 ufunc 走连续向量化路径；数值与视图完全一致。
    x = np.ascontiguousarray(x)
    y = np.ascontiguousarray(y)
    z = np.ascontiguousarray(z)
    return _fit_plane_core(x, y, z, idxs, n_hyp, thresh_m)


# 原始函数身份：若外部（测试桩/扩展钩子）替换了 fit_ground_plane，fit_ground 回退到
# 旧的全量建云路径，保证对 fit_ground_plane 调用契约仍可观察；正常运行时走惰性快路径。
_FIT_GROUND_PLANE_ORIGINAL = fit_ground_plane


# --------------------------------------------------------------------------- #
# 输出结构
# --------------------------------------------------------------------------- #
@dataclass
class ObjectEstimate:
    class_name: str
    confidence: float
    bbox_2d: Tuple[float, float, float, float]
    center_3d: Tuple[float, float, float]
    unconstrained_center_3d: Tuple[float, float, float]
    depth_m: float
    depth_source: str
    valid_ratio: float
    n_pixels: int
    depth_mad_m: float = 0.0
    depth_iqr_m: float = 0.0
    reliable: bool = True
    reliability: str = "ok"
    height_m: Optional[float] = None
    ground_applied: bool = False
    contact_3d: Optional[Tuple[float, float, float]] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "class": self.class_name,
            "confidence": round(float(self.confidence), 4),
            "bbox_2d": [round(float(v), 2) for v in self.bbox_2d],
            "center_3d": [round(float(v), 4) for v in self.center_3d],
            "unconstrained_center_3d": [round(float(v), 4) for v in self.unconstrained_center_3d],
            "depth_m": round(float(self.depth_m), 4),
            "depth_source": self.depth_source,
            "valid_ratio": round(float(self.valid_ratio), 4),
            "n_pixels": int(self.n_pixels),
            "depth_mad_m": round(float(self.depth_mad_m), 4),
            "depth_iqr_m": round(float(self.depth_iqr_m), 4),
            "reliable": bool(self.reliable),
            "reliability": self.reliability,
            "height_m": None if self.height_m is None else round(float(self.height_m), 4),
            "ground_applied": bool(self.ground_applied),
            "contact_3d": None
            if self.contact_3d is None
            else [round(float(v), 4) for v in self.contact_3d],
            "extra": self.extra,
        }


@dataclass
class AggregateResult:
    objects: List[ObjectEstimate]
    ground_plane: Optional[GroundPlane]
    diagnostics: Dict[str, Any] = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# 聚合器
# --------------------------------------------------------------------------- #
_FAST_PERCENTILE_MAX_N = {
    np.dtype(np.float32): 1 << 20,
    np.dtype(np.float64): 1 << 52,
}


def _fast_linear_quantiles(
    values: np.ndarray, quantiles: Tuple[float, ...]
) -> Optional[List[Any]]:
    """精确复现 ``np.percentile(values, q*100)``（method='linear'，标量 q）的位级结果。

    NumPy 对 float32 输入把 q 也保持为 float32，并按
    ``_compute_virtual_index -> _get_indexes -> _lerp`` 的顺序舍入；这里用同一
    顺序与 dtype 复算，只做一次 partition 同时取出 25%/75% 所需顺序统计量。
    输入非有限、非 float32/float64、空数组或规模过大时返回 None，调用方回退
    到 ``np.percentile``，保证边界行为逐位不变。
    """
    arr = np.asarray(values)
    dtype = arr.dtype
    limit = _FAST_PERCENTILE_MAX_N.get(dtype)
    if limit is None or arr.ndim != 1:
        return None
    n = arr.shape[0]
    if n == 0 or n > limit or not np.isfinite(arr).all():
        return None
    qvals: List[Any] = []
    for q in quantiles:
        try:
            q_float = float(q)
        except (TypeError, ValueError):
            return None
        if not (0.0 <= q_float <= 1.0):
            return None
        qv = dtype.type(q)
        if not (0.0 <= qv <= 1.0):
            return None
        try:
            _, den = q_float.as_integer_ratio()
        except (OverflowError, ValueError):
            return None
        if den > 1024:
            return None
        qvals.append(qv)
    if n == 1:
        value = dtype.type(arr[0])
        return [value for _ in qvals]
    specs = []
    for qv in qvals:
        pos = dtype.type(n - 1) * qv
        lo = int(pos)
        specs.append((lo, min(lo + 1, n - 1), dtype.type(pos - dtype.type(lo))))
    kth = sorted({k for lo, hi, _ in specs for k in (lo, hi)})
    work = arr.copy()
    work.partition(kth)
    half = dtype.type(0.5)
    one = dtype.type(1)
    results: List[Any] = []
    for lo, hi, t in specs:
        left = dtype.type(work[lo])
        right = dtype.type(work[hi])
        diff = dtype.type(right - left)
        if t >= half:
            value = dtype.type(right - diff * (one - t))
        else:
            value = dtype.type(left + diff * t)
        results.append(value)
    return results


def _percentile_iqr(values: np.ndarray) -> float:
    """与 ``float(np.percentile(values, 75) - np.percentile(values, 25))`` 逐位一致。"""
    arr = np.asarray(values)
    if arr.size == 0:
        return float("nan")
    vals = _fast_linear_quantiles(arr, (0.25, 0.75))
    if vals is not None:
        return float(vals[1] - vals[0])
    return float(np.percentile(arr, 75) - np.percentile(arr, 25))


def _percentile_25(values: np.ndarray) -> Any:
    """与 ``np.percentile(values, 25)`` 逐位一致，用于 _ground_center 的 y_top。"""
    arr = np.asarray(values)
    if arr.size == 0:
        return float("nan")
    vals = _fast_linear_quantiles(arr, (0.25,))
    if vals is not None:
        return vals[0]
    return np.percentile(arr, 25)


def _fast_median(values: np.ndarray, overwrite_input: bool = False) -> Any:
    """与 ``np.median(values, overwrite_input=...)`` 逐位一致的 1D 快路径。

    仅处理有限的 float32/float64 一维数组：对 1 个/奇数个元素取中位顺序统计量
    （``np.median`` 经 mean 会把 -0.0 规整为 +0.0，这里显式复现）；偶数个复现
    ``np.mean`` 在 2 元素上的求和（先加 +0.0）再除 2 的舍入。空数组、非有限值、
    其它 dtype/维度回退到 ``np.median``，保持边界行为与告警不变。
    """
    arr = np.asarray(values)
    dtype = arr.dtype
    if dtype not in (np.dtype(np.float32), np.dtype(np.float64)) or arr.ndim != 1:
        return np.median(arr, overwrite_input=overwrite_input)
    n = arr.shape[0]
    if n == 0 or not np.isfinite(arr).all():
        return np.median(arr, overwrite_input=overwrite_input)
    zero = dtype.type(0.0)
    if n == 1:
        value = dtype.type(arr[0])
        return dtype.type(value + zero) if value == 0 else value
    work = arr if (overwrite_input and arr.flags.c_contiguous) else arr.copy()
    mid = n // 2
    if n & 1:
        work.partition(mid)
        value = dtype.type(work[mid])
        return dtype.type(value + zero) if value == 0 else value
    work.partition((mid - 1, mid))
    left = dtype.type(work[mid - 1])
    right = dtype.type(work[mid])
    return dtype.type((zero + left + right) / dtype.type(2))


def _fast_median_iqr(
    values: np.ndarray, overwrite_input: bool = False
) -> Optional[Tuple[Any, float]]:
    """一次 partition 同时求 ``np.median`` 与 ``_percentile_iqr``（逐位一致）。

    只处理有限的 float32/float64 一维数组；其它情况返回 None，由调用方走
    ``np.median`` / ``_percentile_iqr`` 原路径（含空/非有限/整数等边界）。
    """
    arr = np.asarray(values)
    dtype = arr.dtype
    if dtype not in (np.dtype(np.float32), np.dtype(np.float64)) or arr.ndim != 1:
        return None
    n = arr.shape[0]
    if n == 0 or not np.isfinite(arr).all():
        return None
    zero = dtype.type(0.0)
    if n == 1:
        value = dtype.type(arr[0])
        median = dtype.type(value + zero) if value == 0 else value
        return median, 0.0
    specs = []
    for qv in (dtype.type(0.25), dtype.type(0.75)):
        pos = dtype.type(n - 1) * qv
        lo = int(pos)
        specs.append((lo, min(lo + 1, n - 1), dtype.type(pos - dtype.type(lo))))
    mid = n // 2
    kth = {k for lo, hi, _ in specs for k in (lo, hi)}
    if n & 1:
        kth.add(mid)
    else:
        kth.update((mid - 1, mid))
    work = arr if (overwrite_input and arr.flags.c_contiguous) else arr.copy()
    work.partition(sorted(kth))
    if n & 1:
        value = dtype.type(work[mid])
        median = dtype.type(value + zero) if value == 0 else value
    else:
        left_mid = dtype.type(work[mid - 1])
        right_mid = dtype.type(work[mid])
        median = dtype.type((zero + left_mid + right_mid) / dtype.type(2))
    half = dtype.type(0.5)
    one = dtype.type(1)
    qvals = []
    for lo, hi, t in specs:
        left = dtype.type(work[lo])
        right = dtype.type(work[hi])
        diff = dtype.type(right - left)
        if t >= half:
            value = dtype.type(right - diff * (one - t))
        else:
            value = dtype.type(left + diff * t)
        qvals.append(value)
    return median, float(qvals[1] - qvals[0])


def _as_bool_mask(mask: np.ndarray) -> np.ndarray:
    """把 valid 统一为 bool 语义；正常 bool 零拷贝，非 bool 按真值转换。"""
    if mask.dtype == np.bool_:
        return mask
    return np.asarray(mask, dtype=bool)


def _count_valid(mask: np.ndarray) -> int:
    """布尔掩码计数；bool 走更快的 count_nonzero，其它 dtype 保持 sum 语义。"""
    if mask.dtype == np.bool_:
        return int(np.count_nonzero(mask))
    return int(mask.sum())


def _lazy_cloud_is_safe(
    calib: CalibrationResult, disp_dtype: np.dtype, shape: Tuple[int, int]
) -> bool:
    """判断只对抽样像素计算 X/Y/Z 是否与整幅建云逐位等价。

    对非 NaN 视差 d，``np.maximum(d, 1e-6)`` 恒为 >= 1e-6 或 +inf，因此
    Z=f*B/denom、X=(xs-cx)*Z/f、Y=(ys-cy)*Z/f 在下方界内不会溢出为 inf/NaN；
    旧实现对 float64 点云做 isfinite 行过滤时，仅 NaN 视差会被剔除，+inf 视差
    对应 Z=0 的点仍保留。边界用保守上界确保所有运算保持有限；不满足时调用方
    回退旧的全量建云路径。
    """
    if disp_dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
        return False
    f = float(calib.focal_px)
    b = float(calib.baseline_m)
    cx = float(calib.cx)
    cy = float(calib.cy)
    if not (np.isfinite(f) and np.isfinite(b) and np.isfinite(cx) and np.isfinite(cy)):
        return False
    if f == 0.0:
        return False
    fb = f * b
    if not np.isfinite(fb):
        return False
    h, w = shape
    coord_scale = max(1.0, float(w) + abs(cx), float(h) + abs(cy))
    # denom=np.maximum(d,1e-6) 在 float32 下略小于 1e-6，用 0.5e-6 留余量。
    # 最坏量级：|Z|<=|f*b|/denom；|X|,|Y|<=coord_scale*|b|/denom；
    # 中间量 |(x-cx)*Z|<=coord_scale*|f*b|/denom。取 max(|fb|,|b|)*coord_scale。
    bound = max(abs(fb), abs(b)) * coord_scale / 0.5e-6
    return bool(np.isfinite(bound) and bound < 1e30)


class ObjectAggregator:
    def __init__(self, calib: CalibrationResult, cfg: ObjectConfig) -> None:
        self.calib = calib
        self.cfg = cfg
        self._ground_classes = {c.strip() for c in cfg.ground_classes.split(",") if c.strip()}

    # ---- 地面 -------------------------------------------------------- #
    def fit_ground(self, fused: FusedDisparity) -> Optional[GroundPlane]:
        h, w = fused.disp.shape
        band_top = max(0, min(h, int((1.0 - self.cfg.ground_band) * h)))
        iters = self.cfg.ransac_iters
        n_hyp = int(iters)
        if (
            fit_ground_plane is _FIT_GROUND_PLANE_ORIGINAL
            and GroundPlane.is_plausible is _GROUND_IS_PLAUSIBLE_ORIGINAL
            and n_hyp > 0
            and n_hyp <= _HYP_CACHE_MAX_ITERS
            and fused.valid.dtype == np.bool_
            and _lazy_cloud_is_safe(self.calib, fused.disp.dtype, (h, w))
        ):
            # flatnonzero 与 nonzero 同为行优先顺序；只对 RANSAC 实际抽样到的点建坐标。
            flat = np.flatnonzero(fused.valid[band_top:])
            if len(flat) < self.cfg.min_ground_points:
                return None
            plane = self._fit_ground_lazy(fused, band_top, flat, n_hyp)
        else:
            # 非常规输入（iters 不缓存/异常 dtype/标定）或 fit_ground_plane 被替换时，
            # 保持旧的全量建云路径。
            # nonzero 与原布尔索引同为行优先顺序，保留 RANSAC 抽样所见的点序。
            ys, xs = np.nonzero(fused.valid[band_top:])
            if len(ys) < self.cfg.min_ground_points:
                return None
            ys += band_top
            d = fused.disp[ys, xs]
            Z = self.calib.focal_px * self.calib.baseline_m / np.maximum(d, 1e-6)
            X = (xs - self.calib.cx) * Z / self.calib.focal_px
            Y = (ys - self.calib.cy) * Z / self.calib.focal_px
            pts = np.column_stack([X, Y, Z])
            plane = fit_ground_plane(
                pts,
                iters=iters,
                thresh_m=self.cfg.ransac_thresh_m,
            )
        if plane is None or not plane.is_plausible():
            return None
        return plane

    def _fit_ground_lazy(
        self,
        fused: FusedDisparity,
        band_top: int,
        flat: np.ndarray,
        n_hyp: int,
    ) -> Optional[GroundPlane]:
        """与旧建云 + fit_ground_plane 逐位一致，仅对抽样到的点计算 X/Y/Z。"""
        h, w = fused.disp.shape
        d = fused.disp[band_top:].ravel()[flat]
        nan_mask = np.isnan(d)
        if nan_mask.any():
            finite_pos = np.flatnonzero(~nan_mask)
            n = len(finite_pos)
            if n < 50:
                return None
        else:
            finite_pos = None
            n = len(flat)
            if n < 50:
                return None
        idx, idxs = _resolve_hypotheses(n, n_hyp, 4000, 0)
        if finite_pos is None:
            sel = idx
        elif idx is None:
            sel = finite_pos
        else:
            sel = finite_pos[idx]
        if sel is None:
            sel_flat = flat
            d_sel = d
        else:
            sel_flat = flat[sel]
            d_sel = d[sel]
        xs = sel_flat % w
        ys = sel_flat // w + band_top
        f = self.calib.focal_px
        b = self.calib.baseline_m
        Z = f * b / np.maximum(d_sel, 1e-6)
        X = (xs - self.calib.cx) * Z / f
        Y = (ys - self.calib.cy) * Z / f
        x = np.ascontiguousarray(X, dtype=np.float64)
        y = np.ascontiguousarray(Y, dtype=np.float64)
        z = np.ascontiguousarray(Z, dtype=np.float64)
        return _fit_plane_core(
            x, y, z, idxs, n_hyp, self.cfg.ransac_thresh_m,
            min_inlier_ratio=_GROUND_MIN_INLIER_RATIO,
        )

    # ---- 主流程 ------------------------------------------------------ #
    def aggregate(
        self,
        detections: Sequence[Detection],
        fused: FusedDisparity,
        left_bgr: Optional[np.ndarray] = None,
    ) -> AggregateResult:
        h, w = fused.disp.shape
        f = self.calib.focal_px
        fb = f * self.calib.baseline_m
        cx, cy = self.calib.cx, self.calib.cy
        valid_mask = _as_bool_mask(fused.valid)
        plane = self.fit_ground(fused)

        objects: List[ObjectEstimate] = []
        skipped: List[Dict[str, Any]] = []
        for det in detections:
            d = det.clipped(w, h)
            x1, y1, x2, y2 = d.bbox_xyxy
            bw, bh = x2 - x1, y2 - y1
            if bw < 6 or bh < 6:
                skipped.append({"class": d.class_name, "reason": "bbox_too_small"})
                continue
            # 收缩框，避开物体边界处的前景/背景混合像素
            sx = self.cfg.bbox_shrink * bw / 2.0
            sy = self.cfg.bbox_shrink * bh / 2.0
            ix1, iy1 = int(np.floor(x1 + sx)), int(np.floor(y1 + sy))
            ix2, iy2 = int(np.ceil(x2 - sx)), int(np.ceil(y2 - sy))
            ix1, iy1 = max(0, ix1), max(0, iy1)
            ix2, iy2 = min(w - 1, ix2), min(h - 1, iy2)
            if ix2 <= ix1 or iy2 <= iy1:
                skipped.append({"class": d.class_name, "reason": "empty_roi"})
                continue

            roi_valid = valid_mask[iy1 : iy2 + 1, ix1 : ix2 + 1]
            n_valid = _count_valid(roi_valid)
            area = float((ix2 - ix1 + 1) * (iy2 - iy1 + 1))
            ratio = n_valid / area if area > 0 else 0.0
            if n_valid == 0 or n_valid < self.cfg.min_pixels or ratio < self.cfg.min_valid_ratio:
                skipped.append(
                    {
                        "class": d.class_name,
                        "reason": "insufficient_valid_pixels",
                        "valid_ratio": round(ratio, 3),
                        "n_pixels": n_valid,
                    }
                )
                continue

            roi_disp = fused.disp[iy1 : iy2 + 1, ix1 : ix2 + 1][roi_valid]
            if roi_disp.size == 0:
                skipped.append({"class": d.class_name, "reason": "bad_disparity"})
                continue
            finite_disp = np.isfinite(roi_disp)
            if not finite_disp.all():
                skipped.append(
                    {
                        "class": d.class_name,
                        "reason": "bad_disparity",
                        "nonfinite_pixels": int(
                            roi_disp.size - np.count_nonzero(finite_disp)
                        ),
                    }
                )
                continue
            d_med = float(_fast_median(roi_disp, overwrite_input=True))
            if not np.isfinite(d_med) or d_med <= 0:
                skipped.append({"class": d.class_name, "reason": "bad_disparity"})
                continue
            Z = fb / d_med
            if not np.isfinite(Z):
                skipped.append({"class": d.class_name, "reason": "bad_disparity"})
                continue
            # roi_disp 此后不再使用：原地 max/div 与旧表达式逐位一致，少两次分配。
            np.maximum(roi_disp, 1e-6, out=roi_disp)
            np.divide(fb, roi_disp, out=roi_disp)
            roi_depth = roi_disp
            # 深度、MAD、IQR 都只依赖元素的多重集，先原地取中位与分位，再把同一
            # 缓冲改写成 |depth - z_med| 取 MAD；逐位结果与旧顺序一致。
            med_iqr = _fast_median_iqr(roi_depth, overwrite_input=True)
            if med_iqr is None:
                z_med = float(np.median(roi_depth))
                depth_iqr = _percentile_iqr(roi_depth)
            else:
                z_med = float(med_iqr[0])
                depth_iqr = med_iqr[1]
            np.subtract(roi_depth, z_med, out=roi_depth)
            np.abs(roi_depth, out=roi_depth)
            depth_mad = float(_fast_median(roi_depth, overwrite_input=True))
            if not (
                np.isfinite(z_med)
                and np.isfinite(depth_mad)
                and np.isfinite(depth_iqr)
            ):
                skipped.append({"class": d.class_name, "reason": "bad_disparity"})
                continue
            reliable = (
                depth_mad <= self.cfg.max_depth_mad_m
                and depth_iqr <= self.cfg.max_depth_iqr_m
            )
            reliability = "ok"
            if not reliable:
                reliability = "depth_spread"
            if self.cfg.drop_unreliable and not reliable:
                skipped.append(
                    {
                        "class": d.class_name,
                        "reason": "unreliable_depth",
                        "depth_mad_m": round(depth_mad, 4),
                        "depth_iqr_m": round(depth_iqr, 4),
                    }
                )
                continue
            u_c, v_c = d.center
            X = (u_c - cx) * Z / f
            Y = (v_c - cy) * Z / f
            if not (np.isfinite(X) and np.isfinite(Y)):
                skipped.append({"class": d.class_name, "reason": "bad_disparity"})
                continue
            unconstrained = (float(X), float(Y), float(Z))

            src_roi = fused.source[iy1 : iy2 + 1, ix1 : ix2 + 1][roi_valid]
            n_sgbm = int(np.count_nonzero(src_roi == SOURCE_SGBM))
            n_learned = int(np.count_nonzero(src_roi == SOURCE_LEARNED))
            if n_sgbm and n_learned:
                source = "sgbm" if n_sgbm >= n_learned else "learned"
            elif n_sgbm:
                source = "sgbm"
            elif n_learned:
                source = "learned"
            else:
                source = "unknown"

            center = unconstrained
            height_m: Optional[float] = None
            contact: Optional[Tuple[float, float, float]] = None
            applied = False

            if self._should_constrain(d.class_name) and plane is not None:
                constrained = self._ground_center(d, fused, plane, Z)
                if constrained is not None:
                    center, height_m, contact = constrained
                    applied = True

            objects.append(
                ObjectEstimate(
                    class_name=d.class_name,
                    confidence=d.confidence,
                    bbox_2d=(float(x1), float(y1), float(x2), float(y2)),
                    center_3d=center,
                    unconstrained_center_3d=unconstrained,
                    depth_m=float(Z),
                    depth_source=source,
                    valid_ratio=float(ratio),
                    n_pixels=n_valid,
                    depth_mad_m=depth_mad,
                    depth_iqr_m=depth_iqr,
                    reliable=reliable,
                    reliability=reliability,
                    height_m=height_m,
                    ground_applied=applied,
                    contact_3d=contact,
                )
            )

        diagnostics = {
            "detections": len(detections),
            "accepted": len(objects),
            "skipped": skipped,
            "ground_plane": None if plane is None else plane.to_dict(),
            "ground_valid": plane is not None,
        }
        return AggregateResult(objects=objects, ground_plane=plane, diagnostics=diagnostics)

    # ---- 辅助 -------------------------------------------------------- #
    def _should_constrain(self, class_name: str) -> bool:
        return "*" in self._ground_classes or class_name in self._ground_classes

    def _ground_center(
        self,
        det: Detection,
        fused: FusedDisparity,
        plane: GroundPlane,
        z_hint: float,
        band: float = 0.15,
    ) -> Optional[Tuple[Tuple[float, float, float], float, Tuple[float, float, float]]]:
        h, w = fused.disp.shape
        f = self.calib.focal_px
        fb = f * self.calib.baseline_m
        x1, y1, x2, y2 = det.bbox_xyxy
        bh = y2 - y1
        bw = x2 - x1

        # 底部条带：物体与支撑面的接触处
        by1 = int(np.floor(y2 - band * bh))
        by2 = int(np.ceil(y2))
        bx1 = int(np.floor(x1 + 0.2 * bw))
        bx2 = int(np.ceil(x2 - 0.2 * bw))
        by1, bx1 = max(0, by1), max(0, bx1)
        by2, bx2 = min(h - 1, by2), min(w - 1, bx2)
        if by2 <= by1 or bx2 <= bx1:
            return None
        bottom = fused.disp[by1 : by2 + 1, bx1 : bx2 + 1]
        bvalid = _as_bool_mask(fused.valid[by1 : by2 + 1, bx1 : bx2 + 1])
        if _count_valid(bvalid) < 20:
            return None
        d_b = float(_fast_median(bottom[bvalid], overwrite_input=True))
        if d_b <= 0:
            return None
        z_b = fb / d_b
        u_b = (bx1 + bx2) / 2.0
        x_b = (u_b - self.calib.cx) * z_b / f
        ground_y = plane.y_at(x_b, z_b)

        # 顶部条带：顶面是水平面 Y = H - h，其上任意点的 Y 都等于物体顶高。
        # 逐像素反投影后取低分位，避免条带下缘混入前表面上部的点。
        ty1 = int(np.floor(y1))
        ty2 = int(np.ceil(y1 + max(2.0, band * bh)))
        tx1, tx2 = max(0, bx1), min(w - 1, bx2)
        ty1, ty2 = max(0, ty1), min(h - 1, ty2)
        top = fused.disp[ty1 : ty2 + 1, tx1 : tx2 + 1]
        tvalid = _as_bool_mask(fused.valid[ty1 : ty2 + 1, tx1 : tx2 + 1])
        if _count_valid(tvalid) < 10:
            return None
        rows = np.arange(ty1, ty2 + 1, dtype=np.float32)[:, None]
        z_top = fb / np.maximum(top, 1e-6)
        y_map = (rows - self.calib.cy) * z_top / f
        y_top = float(_percentile_25(y_map[tvalid]))
        z_t = float(_fast_median(z_top[tvalid], overwrite_input=True))

        height = ground_y - y_top
        # 物理合理性：高度必须为正、不能超过量程的一半、不能离谱
        if not (0.02 < height < 2.0) or height > 0.8 * min(z_b, z_t):
            return None
        if abs(height - (bh * z_b / f)) > 0.5 * height + 0.05:
            # 顶部条带很可能压到了背景/遮挡物，放弃约束而不是给错误修正
            return None

        # X 用框中心对应的 X（与 z_hint 一致），避免接触点噪声污染水平分量
        x_center = ((x1 + x2) / 2.0 - self.calib.cx) * z_hint / f
        center = (float(x_center), float(ground_y - height / 2.0), float(z_hint))
        contact = (float(x_b), float(ground_y), float(z_b))
        return center, float(height), contact
