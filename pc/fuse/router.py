"""SGBM 优先的融合路由。

规则（阶段三，不可协商）：
  1. SGBM 有效、且通过左右一致性检查、且局部纹理达标 → 直接用 SGBM；
  2. 只有不满足 1 的像素，才允许采用学习型匹配器输出；
  3. **不做加权平均**，每个像素的深度来源唯一且可追溯；
  4. 学习型输出也要通过自身 valid 掩码，不用它覆盖可信的 SGBM。

输出 source 图（每像素来源）会被物体聚合与报告使用，因此"某个物体深度
来自 SGBM 还是补全"是可审计的，而不是一句口头结论。
"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Dict, Optional

import cv2
import numpy as np

from pc.stereo.base import DisparityResult

SOURCE_INVALID = 0
SOURCE_SGBM = 1
SOURCE_LEARNED = 2


def _pixel_count(mask: np.ndarray) -> int:
    # 在不同 NumPy 版本间都返回可直接 JSON 序列化的 Python int。
    return int(np.count_nonzero(mask))


# 逐帧中间缓冲区只在内部使用，绝不作为返回值暴露；按线程隔离，避免同一个
# FuseRouter 被多个回放 worker 共享时互相踩缓冲。key 为 (h, w)，最多留 4 个
# shape，防止非常规调用无限占内存。
_TLS = threading.local()
_FLOAT_DTYPES = (np.float32, np.float64)
_MAX_BUF_SHAPES = 4


class _FrameBufs:
    """同一 shape 下可复用的中间数组（不含任何会被返回的数组）。"""

    __slots__ = (
        "xs64",
        "row64",
        "buf64",
        "xr",
        "idx64",
        "diff32",
        "diff64",
        "tmp_b",
        "fill",
    )

    def __init__(self, h: int, w: int) -> None:
        # xs 是 0..w-1 的整数：转成 float64 后与视差相减，等价于旧实现里
        # int64 - float32 向 float64 的提升（整数在 float64 中精确表示）。
        self.xs64 = np.arange(w, dtype=np.float64)[None, :]
        # 行优先展平后的行偏移 ys * w，配合 int64 下标做一维 gather。
        self.row64 = (np.arange(h, dtype=np.int64) * np.int64(w))[:, None]
        self.buf64 = np.empty((h, w), dtype=np.float64)
        self.xr = np.empty((h, w), dtype=np.int32)
        self.idx64 = np.empty((h, w), dtype=np.int64)
        self.diff32 = np.empty((h, w), dtype=np.float32)
        self.diff64 = None  # 仅在左/右视差包含 float64 时按需分配
        self.tmp_b = np.empty((h, w), dtype=np.bool_)
        self.fill = np.empty((h, w), dtype=np.bool_)


def _frame_bufs(h: int, w: int) -> _FrameBufs:
    cache = getattr(_TLS, "frame_bufs", None)
    if cache is None:
        cache = _TLS.frame_bufs = {}
    bufs = cache.get((h, w))
    if bufs is None:
        if len(cache) >= _MAX_BUF_SHAPES:
            cache.pop(next(iter(cache)))
        bufs = cache[(h, w)] = _FrameBufs(h, w)
    return bufs


@dataclass
class FusedDisparity:
    disp: np.ndarray
    valid: np.ndarray
    source: np.ndarray  # uint8 每像素来源
    stats: Dict[str, object] = field(default_factory=dict)

    @property
    def coverage(self) -> float:
        return float(self.valid.mean())

    def source_coverage(self, source_id: int) -> float:
        return float((self.source == source_id).mean())


class FuseRouter:
    def __init__(
        self, lr_max_diff: float = 1.0, texture_threshold: Optional[float] = None
    ) -> None:
        """texture_threshold=None 表示不做第二道纹理门（默认）。

        SGBM 在匹配阶段已经按 sgbm.texture_threshold 过滤过，这里再按同一幅
        灰度图卡一次只会重复扣点；需要更保守时可以显式传阈值打开。
        """
        self.lr_max_diff = float(lr_max_diff)
        self.texture_threshold = (
            None if texture_threshold is None else float(texture_threshold)
        )

    # ------------------------------------------------------------------ #
    @staticmethod
    def texture_score(gray: np.ndarray, window: int = 5) -> np.ndarray:
        """局部标准差，作为"纹理是否足够支持 SGBM"的判据。"""
        g = gray.astype(np.float32)
        mean = cv2.boxFilter(g, -1, (window, window), normalize=True)
        sq = cv2.boxFilter(g * g, -1, (window, window), normalize=True)
        var = np.maximum(sq - mean * mean, 0.0)
        return np.sqrt(var)

    @staticmethod
    def _can_fast_lr(
        left_disp: np.ndarray,
        left_valid: np.ndarray,
        right_disp: np.ndarray,
        right_valid: np.ndarray,
    ) -> bool:
        """快速路径只接受同 shape 的 2D float32/float64 视差与 bool 掩码。"""
        if left_disp.ndim != 2:
            return False
        h, w = left_disp.shape
        return (
            w <= 0x7FFFFFFF
            and left_disp.dtype in _FLOAT_DTYPES
            and right_disp.dtype in _FLOAT_DTYPES
            and left_valid.dtype == np.bool_
            and right_valid.dtype == np.bool_
            and left_valid.shape == (h, w)
            and right_disp.shape == (h, w)
            and right_valid.shape == (h, w)
        )

    def _lr_fast(
        self,
        left_disp: np.ndarray,
        left_valid: np.ndarray,
        right_disp: np.ndarray,
        right_valid: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, bool]:
        h, w = left_disp.shape
        bufs = _frame_bufs(h, w)
        # 旧实现：np.rint(xs - left_disp).astype(np.int32, order="C")。
        # xs 为整数，float64 精确；float32 视差提升到 float64 后再相减/取整，
        # 半整数取偶的舍入语义与旧实现逐位一致（不能改到 float32 相减）。
        np.subtract(bufs.xs64, left_disp, out=bufs.buf64)
        np.rint(bufs.buf64, out=bufs.buf64)
        np.copyto(bufs.xr, bufs.buf64, casting="unsafe")
        # (xr >= 0) & (xr < w) 等价于把 int32 位模式当 uint32 后 < w：
        # 负数会变成 >= 2^31 的大值。一次比较代替两次比较 + 两次 AND。
        np.less(bufs.xr.view(np.uint32), np.uint32(w), out=bufs.tmp_b)
        evaluated = np.empty((h, w), dtype=np.bool_)
        np.logical_and(left_valid, bufs.tmp_b, out=evaluated)
        # clip 与旧实现相同；越界像素 evaluated=False，读到什么都不影响 ok。
        np.clip(bufs.xr, 0, w - 1, out=bufs.xr)
        # 行优先下 right[ys, xr] 等价于 right.reshape(-1)[ys * w + xr]。
        # 用 int64 下标避免 NumPy 在 fancy indexing 内部再做 int32→intp 转换；
        # right_disp 非 C 连续时 reshape(-1) 会按 C 顺序拷贝，索引仍逐位一致。
        np.add(bufs.row64, bufs.xr, out=bufs.idx64)
        d_r = right_disp.reshape(-1)[bufs.idx64]
        v_r = right_valid.reshape(-1)[bufs.idx64]
        diff_dtype = np.result_type(left_disp.dtype, right_disp.dtype)
        if diff_dtype == np.float32:
            diff = bufs.diff32
        else:
            if bufs.diff64 is None:
                bufs.diff64 = np.empty((h, w), dtype=np.float64)
            diff = bufs.diff64
        np.subtract(left_disp, d_r, out=diff)
        np.abs(diff, out=diff)
        ok = np.empty((h, w), dtype=np.bool_)
        # <= 的标量提升规则与旧表达式完全一致（同一个 ufunc 调用）。
        np.less_equal(diff, self.lr_max_diff, out=ok)
        np.logical_and(ok, v_r, out=ok)
        np.logical_and(ok, evaluated, out=ok)
        return ok, evaluated, True

    def lr_consistent(
        self,
        left_disp: np.ndarray,
        left_valid: np.ndarray,
        right_disp: Optional[np.ndarray],
        right_valid: Optional[np.ndarray],
    ) -> tuple[np.ndarray, np.ndarray, bool]:
        """左右一致性：|d_L(x) - d_R(x - d_L)| <= lr_max_diff。

        返回 (ok, evaluated, available)。right_disp 为正值视差。
        """
        if right_disp is None or right_valid is None:
            return left_valid.copy(), left_valid.copy(), False

        if self._can_fast_lr(left_disp, left_valid, right_disp, right_valid):
            return self._lr_fast(left_disp, left_valid, right_disp, right_valid)

        # 非常规 dtype/shape（广播掩码、非 float 视差等）回退到原来的稠密实现。
        h, w = left_disp.shape
        # 广播整数坐标，仍先相减再取整（半整数取偶数）；保留原密集网格的行优先布局。
        ys, xs = np.ogrid[:h, :w]
        xr = np.rint(xs - left_disp).astype(np.int32, order="C")
        evaluated = left_valid & (xr >= 0) & (xr < w)
        np.clip(xr, 0, w - 1, out=xr)
        d_r = right_disp[ys, xr]
        v_r = right_valid[ys, xr]
        ok = evaluated & v_r & (np.abs(left_disp - d_r) <= self.lr_max_diff)
        return ok, evaluated, True

    # ------------------------------------------------------------------ #
    def fuse(
        self,
        sgbm: DisparityResult,
        learned: Optional[DisparityResult],
        left_bgr: np.ndarray,
    ) -> FusedDisparity:
        texture = None
        if self.texture_threshold is not None:
            gray = left_bgr if left_bgr.ndim == 2 else cv2.cvtColor(left_bgr, cv2.COLOR_BGR2GRAY)
            texture = self.texture_score(gray)

        lr_ok, lr_eval, lr_available = self.lr_consistent(
            sgbm.disp, sgbm.valid, sgbm.right_disp, sgbm.right_valid
        )
        # lr_consistent 的 ok 一定包含于 left_valid（右目缺失时等于 left_valid
        # 的副本）；fuse 传入的 left_valid 就是 sgbm.valid，所以旧实现里的
        # sgbm.valid & lr_ok 恒等于 lr_ok。自身实现 + bool 同形时省掉这次全图
        # AND；子类覆写或非常规输入仍按旧式计算，保持行为不变。
        if (
            type(self).lr_consistent is FuseRouter.lr_consistent
            and sgbm.valid.dtype == np.bool_
            and lr_ok.dtype == np.bool_
            and lr_ok.shape == sgbm.valid.shape
        ):
            sgbm_ok = lr_ok
        else:
            sgbm_ok = sgbm.valid & lr_ok
        lr_accepted_px = _pixel_count(sgbm_ok)
        if texture is None:
            sgbm_accepted_px = lr_accepted_px
        else:
            if sgbm_ok.dtype == np.bool_ and texture.shape == sgbm_ok.shape:
                bufs = _frame_bufs(*sgbm_ok.shape)
                np.greater_equal(texture, self.texture_threshold, out=bufs.tmp_b)
                np.logical_and(sgbm_ok, bufs.tmp_b, out=sgbm_ok)
            else:
                sgbm_ok &= texture >= self.texture_threshold
            sgbm_accepted_px = _pixel_count(sgbm_ok)

        # 常见路径（float32 视差、同形 bool 掩码）用 where/view-copy 少写一遍全图；
        # 其他 dtype/shape 仍走原来的 zeros_like + copyto，语义不变。
        fast_pix = (
            sgbm.disp.dtype == np.float32
            and sgbm.disp.shape == sgbm_ok.shape
            and sgbm_ok.dtype == np.bool_
            and (
                learned is None
                or (
                    learned.disp.dtype == np.float32
                    and learned.disp.shape == sgbm.disp.shape
                    and learned.valid.dtype == np.bool_
                    and learned.valid.shape == sgbm_ok.shape
                )
            )
        )
        if fast_pix and learned is None:
            # 旧实现：zeros + copyto(sgbm, where=ok) + source[ok]=1。
            # 对 float32 而言 where 直接拷贝原始位模式（含 -0/NaN 位），与 copyto 逐位一致。
            disp = np.where(sgbm_ok, sgbm.disp, np.float32(0.0))
            # sgbm_ok 是自身逻辑运算产生的新 bool 数组（0/1 字节），view 成 uint8
            # 再 copy 即得独立的 source 数组，等价于 zeros + fancy 赋值。
            source = sgbm_ok.view(np.uint8).copy()
            valid = sgbm_ok
            learned_valid_px = learned_used_px = 0
        elif fast_pix:
            disp = np.where(sgbm_ok, sgbm.disp, np.float32(0.0))
            bufs = _frame_bufs(*sgbm_ok.shape)
            fill = bufs.fill
            np.logical_not(sgbm_ok, out=fill)
            np.logical_and(fill, learned.valid, out=fill)
            # fill 与 sgbm_ok 互斥：先铺 SGBM，再用 fill 覆盖学习型。
            np.copyto(disp, learned.disp, where=fill)
            source = sgbm_ok.view(np.uint8).copy()
            source[fill] = SOURCE_LEARNED
            valid = sgbm_ok | fill
            learned_valid_px = _pixel_count(learned.valid)
            learned_used_px = _pixel_count(fill)
        else:
            disp = np.zeros_like(sgbm.disp, dtype=np.float32)
            source = np.zeros(sgbm.disp.shape, dtype=np.uint8)
            if learned is None:
                valid = sgbm_ok
                learned_valid_px = learned_used_px = 0
            else:
                fill = ~sgbm_ok & learned.valid
                np.copyto(disp, learned.disp, where=fill)
                source[fill] = SOURCE_LEARNED
                valid = sgbm_ok | fill
                learned_valid_px = _pixel_count(learned.valid)
                learned_used_px = _pixel_count(fill)
            np.copyto(disp, sgbm.disp, where=sgbm_ok)
            source[sgbm_ok] = SOURCE_SGBM

        # fill 与 sgbm_ok 互斥；重叠是 learned.valid 中未被用于补全的部分。
        total = np.float64(sgbm.valid.size)
        stats: Dict[str, object] = {
            "texture_gate": self.texture_threshold,
            "lr_available": lr_available,
            "lr_evaluated_px": _pixel_count(lr_eval),
            "lr_rejected_px": _pixel_count(sgbm.valid) - lr_accepted_px,
            "low_texture_rejected_px": lr_accepted_px - sgbm_accepted_px,
            "sgbm_accepted_px": sgbm_accepted_px,
            "learned_present": learned is not None,
            "learned_valid_px": learned_valid_px,
            "learned_used_px": learned_used_px,
            "learned_overlap_px": learned_valid_px - learned_used_px,
            "sgbm_share": float(sgbm_accepted_px / total),
            "learned_share": float(learned_used_px / total),
            "coverage": float((sgbm_accepted_px + learned_used_px) / total),
            "policy": "sgbm_priority_no_average",
        }
        if learned is not None:
            stats["learned_source"] = learned.source
            stats["learned_latency_ms"] = learned.latency_ms
        return FusedDisparity(disp=disp, valid=valid, source=source, stats=stats)


def fuse_default(sgbm: DisparityResult, learned: Optional[DisparityResult], left_bgr: np.ndarray) -> FusedDisparity:
    return FuseRouter().fuse(sgbm, learned, left_bgr)
