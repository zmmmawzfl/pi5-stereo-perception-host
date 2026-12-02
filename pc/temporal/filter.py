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

        cur_valid = valid & (disp > 0) & np.isfinite(disp)
        cur_disp = np.where(cur_valid, disp, 0.0).astype(np.float32)
        self._frames += 1
        warm = self._frames >= self.warmup_frames

        if self._prev_disp is None:
            self._hold = np.zeros(disp.shape, dtype=np.int32)
            out_disp = cur_disp.copy()
            out_valid = cur_valid.copy()
            out_source = None if source is None else source.copy()
            filled = smoothed = changed = 0
        elif not warm:
            self._hold[cur_valid] = 0
            self._hold[~cur_valid] = 0
            out_disp = cur_disp.copy()
            out_valid = cur_valid.copy()
            out_source = None if source is None else source.copy()
            filled = smoothed = changed = 0
        else:
            assert self._prev_disp is not None
            assert self._prev_valid is not None
            assert self._hold is not None
            prev_disp = self._prev_disp
            prev_valid = self._prev_valid
            prev_source = self._prev_source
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
