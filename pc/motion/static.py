"""静态相机下的运动检测（离线/无硬件可测）。

定位：相机刚性固定、场景整体静止时，用背景建模找“画面里在动的东西”。
它不是光流，也不做物体跟踪；相机一移动就会整幅误报，属于静态阶段专用。

做法刻意保守，便于在没有实机时用合成序列验收：

1. 灰度 + 高斯模糊，压像素噪声；
2. 维护浮点背景图 bg，仅用“当前判定为静止”的像素更新；
3. 帧差先减去全图中位亮度偏移，抵消自动曝光/AWB 造成的整体漂移；
4. 阈值 -> 开运算 -> 膨胀 -> 连通域，按面积过滤后输出掩码与框；
5. 用 pair_id 检测掉号；掉号超过 max_gap 就重置背景，避免把
   “停机期间场景变了”误判成运动。

已知边界：物体停住后会被慢慢吸收进背景，掩码随之消失；这是“运动”
检测而不是“异物”检测。真实曝光锁定、运动模糊、滚动快门仍需实机验证。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import cv2
import numpy as np

Box = Tuple[int, int, int, int]


@dataclass
class MotionResult:
    """一帧的运动检测结果。mask 为 uint8 0/255，boxes 为 (x,y,w,h)。"""

    mask: np.ndarray
    boxes: List[Box] = field(default_factory=list)
    changed_ratio: float = 0.0
    warm: bool = False
    reset: bool = False

    def to_dict(self) -> dict:
        return {
            "changed_ratio": round(float(self.changed_ratio), 5),
            "boxes": [[int(v) for v in b] for b in self.boxes],
            "warm": bool(self.warm),
            "reset": bool(self.reset),
        }


class StaticMotionDetector:
    """背景减除式运动检测；第一帧只建背景，warmup 内不报运动。"""

    def __init__(
        self,
        diff_threshold: int = 25,
        blur_ksize: int = 5,
        min_area_px: int = 64,
        background_alpha: float = 0.02,
        warmup_frames: int = 5,
        max_gap: int = 1,
        dilate_iterations: int = 1,
    ) -> None:
        if int(diff_threshold) <= 0:
            raise ValueError("diff_threshold 必须 > 0")
        if int(blur_ksize) not in (0, 3, 5, 7):
            raise ValueError("blur_ksize 只能取 0/3/5/7")
        if int(min_area_px) < 0:
            raise ValueError("min_area_px 不能为负")
        if not (0.0 < float(background_alpha) <= 1.0):
            raise ValueError("background_alpha 必须在 (0,1] 内")
        if int(warmup_frames) < 1:
            raise ValueError("warmup_frames 必须 >=1")
        if int(max_gap) < 1:
            raise ValueError("max_gap 必须 >=1")
        if int(dilate_iterations) < 0:
            raise ValueError("dilate_iterations 不能为负")
        self.diff_threshold = int(diff_threshold)
        self.blur_ksize = int(blur_ksize)
        self.min_area_px = int(min_area_px)
        self.background_alpha = float(background_alpha)
        self.warmup_frames = int(warmup_frames)
        self.max_gap = int(max_gap)
        self.dilate_iterations = int(dilate_iterations)
        self.reset()

    def reset(self) -> None:
        self._bg: Optional[np.ndarray] = None
        self._last_pair_id: Optional[int] = None
        self._seen = 0
        self._warm = False

    def _grayscale(self, image: np.ndarray) -> np.ndarray:
        if image.ndim == 2:
            gray = image
        elif image.ndim == 3:
            channels = int(image.shape[2])
            if channels == 1:
                gray = image[:, :, 0]
            elif channels == 3:
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            elif channels == 4:
                gray = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
            else:
                raise ValueError(f"不支持的通道数: {image.shape}")
        else:
            raise ValueError(f"不支持的图像维度: {image.shape}")
        if gray.dtype != np.uint8:
            gray = np.clip(gray, 0, 255).astype(np.uint8)
        if self.blur_ksize:
            gray = cv2.GaussianBlur(gray, (self.blur_ksize, self.blur_ksize), 0)
        return gray

    def update(self, image: np.ndarray, pair_id: Optional[int] = None) -> MotionResult:
        gray = self._grayscale(image)

        reset = False
        if pair_id is not None and self._last_pair_id is not None:
            gap = int(pair_id) - int(self._last_pair_id)
            if gap < 0 or gap > self.max_gap:
                self.reset()
                reset = True
        if pair_id is not None:
            self._last_pair_id = int(pair_id)

        shape_changed = self._bg is not None and self._bg.shape != gray.shape
        if self._bg is None or shape_changed:
            if shape_changed:
                reset = True
            self._bg = gray.astype(np.float32)
            self._seen = 1
            self._warm = self._seen >= self.warmup_frames
            return self._empty(gray.shape, reset=reset)

        # warmup 的前 warmup_frames 帧只学习背景，不输出运动；这样第一帧里
        # 已经存在的物体不会在第二帧被当成“刚动过”。
        can_detect = self._seen >= self.warmup_frames
        delta = gray.astype(np.float32) - self._bg
        # 全图亮度整体漂移（曝光/AWB）先扣掉，只留下局部变化。
        shift = float(np.median(delta))
        residual = np.abs(delta - shift)
        mask = (residual > self.diff_threshold).astype(np.uint8) * 255

        if self.min_area_px > 0 or self.dilate_iterations > 0:
            kernel = np.ones((3, 3), np.uint8)
            if self.min_area_px > 0:
                mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            if self.dilate_iterations > 0:
                mask = cv2.dilate(mask, kernel, iterations=self.dilate_iterations)

        boxes = self._boxes(mask)
        changed_ratio = float(np.count_nonzero(mask)) / float(mask.size)

        alpha = self.background_alpha
        if can_detect:
            # 只让“当前静止”的像素进背景，避免运动物体把自己的轨迹写进背景。
            still = mask == 0
            self._bg[still] = (1.0 - alpha) * self._bg[still] + alpha * gray[still]
        else:
            self._bg = (1.0 - alpha) * self._bg + alpha * gray

        self._seen += 1
        self._warm = can_detect
        if not can_detect:
            mask[:] = 0
            boxes = []
            changed_ratio = 0.0
        return MotionResult(
            mask=mask, boxes=boxes, changed_ratio=changed_ratio, warm=self._warm, reset=reset
        )

    def _empty(self, shape: Tuple[int, int], reset: bool = False) -> MotionResult:
        return MotionResult(
            mask=np.zeros(shape, dtype=np.uint8), boxes=[], changed_ratio=0.0,
            warm=self._warm, reset=reset,
        )

    def _boxes(self, mask: np.ndarray) -> List[Box]:
        n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        boxes: List[Box] = []
        for i in range(1, n):
            x, y, w, h, area = (int(v) for v in stats[i])
            if area >= self.min_area_px:
                boxes.append((x, y, w, h))
        boxes.sort(key=lambda b: (b[1], b[0], b[2], b[3]))
        return boxes
