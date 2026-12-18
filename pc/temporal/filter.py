"""静态场景的视差时间滤波（IIR + 掉号重置）。

只处理视差图，不改变几何链路：输出仍是 float32 视差、bool 有效掩码和
可选的来源图。默认语义是"有效才平均"，不会把无效像素当成 0 参与平均，
也不会凭空扩大覆盖；仅当 hold_frames>0 时用上一帧补当前帧的空洞。

边界：
- 只适合静态相机、静态场景；运动物体会被 IIR 拖出短拖影，跳变阈值可缓解。
- 会引入 1–2 帧延迟（alpha 越小、warmup 越长延迟越大）。
- 曝光/AWB 跳变不属于运动，建议配合锁曝光使用。
- pair_id 不连续（丢帧/回绕）时重建历史，避免跨时间空洞平均。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np


@dataclass
class TemporalResult:
    """一帧时间滤波的结果。"""

    disp: np.ndarray
    valid: np.ndarray
    source: Optional[np.ndarray]
    warm: bool
    reset: bool
    frames: int
    filled_px: int = 0
    smoothed_px: int = 0
    changed_px: int = 0

    def to_dict(self) -> dict:
        return {
            "warm": bool(self.warm),
            "reset": bool(self.reset),
            "frames": int(self.frames),
            "filled_px": int(self.filled_px),
            "smoothed_px": int(self.smoothed_px),
            "changed_px": int(self.changed_px),
        }


class TemporalDisparityFilter:
    """对视差图做逐像素 IIR 平滑，并对无效像素做有限帧补洞。"""

    def __init__(
        self,
        alpha: float = 0.5,
        warmup_frames: int = 3,
        max_gap: int = 1,
        jump_reset_px: float = 1.5,
        hold_frames: int = 1,
    ) -> None:
        self.alpha = float(alpha)
        self.warmup_frames = int(warmup_frames)
        self.max_gap = int(max_gap)
        self.jump_reset_px = float(jump_reset_px)
        self.hold_frames = int(hold_frames)
        if not (0.0 < self.alpha <= 1.0):
            raise ValueError("alpha 必须在 (0,1] 内")
        if self.warmup_frames < 1:
            raise ValueError("warmup_frames 必须 >=1")
        if self.max_gap < 1:
            raise ValueError("max_gap 必须 >=1")
        if self.jump_reset_px < 0:
            raise ValueError("jump_reset_px 不能为负")
        if self.hold_frames < 0:
            raise ValueError("hold_frames 不能为负")
        self._prev_disp: Optional[np.ndarray] = None
        self._prev_valid: Optional[np.ndarray] = None
        self._prev_source: Optional[np.ndarray] = None
        self._hold: Optional[np.ndarray] = None
        self._frames = 0
        self._last_pair_id: Optional[int] = None
        # 仅用于帧内计算的复用缓冲（不保存任何历史语义，也不暴露给返回数组）。
        self._scratch: dict[str, np.ndarray] = {}

    def reset(self) -> None:
        """清空历史；下一帧重新进入 warmup。"""
        self._clear_history()

    def _clear_history(self) -> None:
        self._prev_disp = None
        self._prev_valid = None
        self._prev_source = None
        self._hold = None
        self._frames = 0
        self._last_pair_id = None

    def update(
        self,
        disp: np.ndarray,
        valid: np.ndarray,
        source: Optional[np.ndarray] = None,
        pair_id: Optional[int] = None,
    ) -> TemporalResult:
        disp = np.asarray(disp, dtype=np.float32)
        valid = np.asarray(valid, dtype=bool)
        if disp.shape != valid.shape:
            raise ValueError("disp 与 valid 形状必须一致")
        if source is not None:
            source = np.asarray(source, dtype=np.uint8)
            if source.shape != disp.shape:
                raise ValueError("source 与 disp 形状必须一致")

        reset = False
        if (
            self._prev_disp is not None
            and pair_id is not None
            and self._last_pair_id is not None
        ):
            gap = int(pair_id) - int(self._last_pair_id)
            if gap < 0 or gap > self.max_gap:
                self._clear_history()
                reset = True
        if pair_id is not None:
            self._last_pair_id = int(pair_id)

        # 用复用缓冲承载中间掩码：结果 cur_valid 必须是本帧私有数组（会作为返回值
        # 或在其上写 hold），临时掩码不暴露给调用方。
        cur_valid = np.empty(disp.shape, dtype=bool)
        mask_a = self._buf("prev_ok", disp.shape, bool)
        mask_b = self._buf("both", disp.shape, bool)
        np.greater(disp, 0, out=mask_a)
        np.isfinite(disp, out=mask_b)
        np.logical_and(valid, mask_a, out=cur_valid)
        np.logical_and(cur_valid, mask_b, out=cur_valid)
        cur_disp = np.where(cur_valid, disp, 0.0).astype(np.float32)
        self._frames += 1
        warm = self._frames >= self.warmup_frames

        if self._prev_disp is None:
            self._hold = np.zeros(disp.shape, dtype=np.int32)
            out_disp = cur_disp
            out_valid = cur_valid
            out_source = None if source is None else source.copy()
            filled = smoothed = changed = 0
        elif not warm:
            self._hold[cur_valid] = 0
            self._hold[~cur_valid] = 0
            out_disp = cur_disp
            out_valid = cur_valid
            out_source = None if source is None else source.copy()
            filled = smoothed = changed = 0
        else:
            assert self._prev_disp is not None
            assert self._prev_valid is not None
            assert self._hold is not None
            prev_disp = self._prev_disp
            prev_valid = self._prev_valid
            prev_source = self._prev_source
            hold = self._hold
            if (
                prev_disp.shape == cur_disp.shape
                and prev_valid.shape == cur_valid.shape
                and hold.shape == cur_disp.shape
            ):
                filled, smoothed, changed, out_disp, out_valid, out_source = (
                    self._update_steady(cur_disp, cur_valid, source, prev_disp, prev_source)
                )
            else:
                # 形状跨帧变化时保留原实现（含其广播/报错语义）。
                both = cur_valid & prev_valid & (prev_disp > 0)
                delta = np.abs(cur_disp - prev_disp)
                jump = both & (delta > self.jump_reset_px)
                smooth = both & ~jump

                out_disp = cur_disp.copy()
                out_valid = cur_valid.copy()
                out_source = None if source is None else source.copy()
                if smooth.any():
                    out_disp[smooth] = (
                        self.alpha * cur_disp[smooth]
                        + (1.0 - self.alpha) * prev_disp[smooth]
                    ).astype(np.float32)

                can_hold = (
                    (~cur_valid)
                    & prev_valid
                    & (prev_disp > 0)
                    & (self._hold < self.hold_frames)
                )
                if can_hold.any():
                    out_disp[can_hold] = prev_disp[can_hold]
                    out_valid[can_hold] = True
                    if out_source is not None and prev_source is not None:
                        out_source[can_hold] = prev_source[can_hold]
                    self._hold[can_hold] += 1
                self._hold[cur_valid] = 0
                exhausted = (~cur_valid) & (~can_hold)
                self._hold[exhausted] = 0

                filled = int(np.count_nonzero(can_hold))
                smoothed = int(np.count_nonzero(smooth))
                changed = int(np.count_nonzero(jump))

        self._prev_disp = out_disp.copy()
        self._prev_valid = out_valid.copy()
        self._prev_source = None if out_source is None else out_source.copy()

        return TemporalResult(
            disp=out_disp,
            valid=out_valid,
            source=out_source,
            warm=warm,
            reset=reset,
            frames=self._frames,
            filled_px=filled,
            smoothed_px=smoothed,
            changed_px=changed,
        )

    def _buf(self, name: str, shape: tuple[int, ...], dtype) -> np.ndarray:
        scratch = self._scratch
        arr = scratch.get(name)
        if arr is None or arr.shape != shape or arr.dtype != dtype:
            arr = np.empty(shape, dtype=dtype)
            scratch[name] = arr
        return arr

    def _update_steady(
        self,
        cur_disp: np.ndarray,
        cur_valid: np.ndarray,
        source: Optional[np.ndarray],
        prev_disp: np.ndarray,
        prev_source: Optional[np.ndarray],
    ):
        shape = cur_disp.shape
        n = cur_disp.size
        alpha = self.alpha
        one_minus_alpha = 1.0 - alpha
        hold = self._hold

        # 状态不变量：out_disp 只在 cur_valid 或 hold（要求 prev_disp > 0 且
        # prev_valid）处为正，因此 out_disp > 0 必然 out_valid；旧的
        # prev_valid & (prev_disp > 0) 等价于 prev_disp > 0（省一遍 AND）。
        # both = cur_valid & prev_ok。
        prev_ok = self._buf("prev_ok", shape, bool)
        np.greater(prev_disp, 0, out=prev_ok)
        both = self._buf("both", shape, bool)
        np.logical_and(cur_valid, prev_ok, out=both)

        delta = self._buf("delta", shape, np.float32)
        if shape and n:
            # 有限/特殊值上 cv2.absdiff 与 abs(a-b) 逐位一致（含 NaN payload、±0）；
            # 空数组 cv2 返回 None，0-d 保持 NumPy 路径。
            cv2.absdiff(cur_disp, prev_disp, dst=delta)
        else:
            np.subtract(cur_disp, prev_disp, out=delta)
            np.abs(delta, out=delta)

        # both 内像素的 delta 有限：smooth = both & (delta <= jump_reset)；
        # 只有 jump_reset 为 NaN 时旧语义为 smooth == both，单独分支处理。
        jump = self.jump_reset_px
        jm = self._buf("mask_a", shape, bool)
        if jump != jump:
            smooth = both
            smoothed = int(np.count_nonzero(both))
            changed = 0
        else:
            np.less_equal(delta, jump, out=jm)
            smooth = self._buf("smooth", shape, bool)
            np.logical_and(both, jm, out=smooth)
            smoothed = int(np.count_nonzero(smooth))
            # both = jump ⊔ smooth（不交并），无需再单独构造/计数 jump。
            changed = int(np.count_nonzero(both)) - smoothed

        out_disp = cur_disp
        out_valid = cur_valid
        out_source = None if source is None else source.copy()

        if smoothed:
            if smoothed * 4 >= n:
                # 平滑像素占多数时，全幅计算再用掩码写回，避免布尔索引 gather/scatter。
                tmp = self._buf("tmp_f32", shape, np.float32)
                np.multiply(out_disp, alpha, out=delta)
                np.multiply(prev_disp, one_minus_alpha, out=tmp)
                np.add(delta, tmp, out=delta)
                np.copyto(out_disp, delta, where=smooth)
            else:
                out_disp[smooth] = (
                    alpha * out_disp[smooth] + one_minus_alpha * prev_disp[smooth]
                ).astype(np.float32)

        filled = 0
        if self.hold_frames > 0:
            # can_hold = prev_ok & ~cur_valid & (hold < hold_frames)
            # prev_ok & ~cur_valid == prev_ok ^ both（both 是 prev_ok 的子集），
            # 省掉 ~cur_valid 与一次 AND；结果写回已消费的 both 缓冲。
            np.logical_xor(prev_ok, both, out=both)
            np.less(hold, self.hold_frames, out=prev_ok)
            np.logical_and(both, prev_ok, out=both)
            can_hold = both
            filled = int(np.count_nonzero(can_hold))
            if filled:
                # 少量补洞时布尔索引 scatter 反而比全幅 where/logical_or 慢，且
                # in-place copyto 省掉全幅新数组；out_disp/out_source 是本帧私有数组，
                # 与内部 prev 状态及输入均不共享内存。
                np.copyto(out_disp, prev_disp, where=can_hold)
                np.logical_or(out_valid, can_hold, out=out_valid)
                if out_source is not None and prev_source is not None:
                    np.copyto(out_source, prev_source, where=can_hold)
                if filled * 4 < n:
                    old = hold[can_hold].copy()
                    hold.fill(0)
                    hold[can_hold] = old + 1
                else:
                    hold[can_hold] += 1
                    np.logical_not(can_hold, out=prev_ok)
                    hold[prev_ok] = 0
            else:
                hold.fill(0)
        else:
            hold.fill(0)

        return filled, smoothed, changed, out_disp, out_valid, out_source
