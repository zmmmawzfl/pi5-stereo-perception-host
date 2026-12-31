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
        # 上一帧是否有补洞像素（维护 _hold 全零不变量，省掉无效清零）。
        self._hold_any = False
        # hold_frames==1 的快速路径：用 bool 缓冲记录上一帧的 can_hold，
        # 避免每帧对 int32 _hold 做整幅读改写。
        self._held: Optional[np.ndarray] = None
        # _held 只在 hold_frames==1 且 warm 稳态下有意义；记录它对应的快速
        # 路径，属性在运行中被改写（或 warm 状态回退）时用 _hold>0 重建。
        self._held_mode: Optional[int] = None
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
        self._hold_any = False
        self._held = None
        self._held_mode = None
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
        if self._prev_disp is not None and disp.shape != self._prev_disp.shape:
            raise ValueError(
                f"TemporalDisparityFilter 不支持帧形状变化: {self._prev_disp.shape} -> "
                f"{disp.shape}；请先 reset()，或让 pair_id gap 触发历史重置"
            )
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
        # np.where 必然返回新数组（float32 输入时结果已是 float32），copy=False
        # 省掉一次整幅重复拷贝；输出语义/别名关系不变（不会与 disp 共享内存）。
        cur_disp = np.where(cur_valid, disp, 0.0).astype(np.float32, copy=False)
        self._frames += 1
        warm = self._frames >= self.warmup_frames

        if self._prev_disp is None:
            self._hold = np.zeros(disp.shape, dtype=np.int32)
            self._hold_any = False
            held = self._buf("held", disp.shape, bool)
            held.fill(False)
            self._held = held
            self._held_mode = None
            out_disp = cur_disp
            out_valid = cur_valid
            out_source = None if source is None else source.copy()
            filled = smoothed = changed = 0
        elif not warm:
            if self._hold_any:
                self._hold.fill(0)
                self._hold_any = False
            self._held_mode = None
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
            filled, smoothed, changed, out_disp, out_valid, out_source = (
                self._update_steady(cur_disp, cur_valid, source, prev_disp, prev_source)
            )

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
        if cur_disp.ndim == 2 and shape and n:
            # 2D 下 cv2.absdiff 与 abs(a-b) 逐位一致（含 NaN payload、±0）；仅 2D 走
            # OpenCV（N-D absdiff 行为依赖版本），0-d/空数组/其他 ndim 保持 NumPy 路径。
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
                # 掩码密度约 50% 时 np.copyto(where=...) 逐元素散写远慢于
                # np.where 新建数组（~0.6ms vs ~1.6ms），且 out_disp 本就是本帧
                # 私有数组、返回值允许重新绑定；逐像素选择结果与 copyto 相同。
                out_disp = np.where(smooth, delta, out_disp)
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
            if self.hold_frames == 1:
                # hold 只可能是 0/1：can_hold = prev_ok & ~cur_valid & ~held，
                # 用上一帧的 bool held 缓冲代替整幅 int32 读取；hold = can_hold
                # 用一次 copyto 写出，省掉散点 gather/scatter 与全零填充。
                held = self._held
                if self._held_mode != 1 or held is None or held.shape != shape:
                    # hold_frames 可能在运行时被切换（或 warm 状态回退后重新
                    # 进入稳态）；此时缓存 held 可能与 _hold 不一致，按旧逻辑
                    # 的 can_hold 条件 hold < 1 重建为 hold > 0。
                    held = self._buf("held", shape, bool)
                    np.greater(hold, 0, out=held)
                    self._held = held
                    self._held_mode = 1
                np.logical_not(held, out=prev_ok)
                np.logical_and(both, prev_ok, out=held)
                filled = int(np.count_nonzero(held))
                if filled:
                    # in-place copyto 省掉全幅新数组；out_disp/out_source 是本帧私有
                    # 数组，与内部 prev 状态及输入均不共享内存。
                    np.copyto(out_disp, prev_disp, where=held)
                    np.logical_or(out_valid, held, out=out_valid)
                    if out_source is not None and prev_source is not None:
                        np.copyto(out_source, prev_source, where=held)
                    np.copyto(hold, held)
                    self._hold_any = True
                elif self._hold_any:
                    hold.fill(0)
                    self._hold_any = False
            else:
                self._held_mode = None
                np.less(hold, self.hold_frames, out=prev_ok)
                np.logical_and(both, prev_ok, out=both)
                can_hold = both
                filled = int(np.count_nonzero(can_hold))
                if filled:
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
                    self._hold_any = True
                elif self._hold_any:
                    hold.fill(0)
                    self._hold_any = False
        elif self._hold_any:
            self._held_mode = None
            hold.fill(0)
            self._hold_any = False

        return filled, smoothed, changed, out_disp, out_valid, out_source
