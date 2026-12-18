"""彩色连通域检测器：YOLO 权重未就位时的链路占位检测器。

按色相分桶做连通域，避免相邻的不同颜色物体被形态学闭运算粘成一个框。
它的职责不是"替代 YOLO 做识别"，而是让接收→校正→匹配→聚合→输出的
数据通路在没有权重的情况下也能被端到端验证。报告里会明确标注
``detector=color``，不能把它的精度当作检测指标。
"""
from __future__ import annotations

from typing import List, Tuple

import cv2
import numpy as np

from .base import Detection

# OpenCV 色相范围 0..179；红色跨 0 边界，单独处理
_HUE_BINS: Tuple[Tuple[int, int], ...] = (
    (0, 12),
    (12, 28),
    (28, 48),
    (48, 85),
    (85, 110),
    (110, 140),
    (140, 160),
    (160, 180),
)

# 3x3 开运算核；常量复用，避免每帧/每 bin 重复分配
_OPEN_KERNEL = np.ones((3, 3), np.uint8)

# 8U HSV 的 H 为 0..179 的整数，按 _HUE_BINS 映射为 bin 序号(0..7)；其余置 255。
_HUE_BIN_LUT = np.full(256, 255, np.uint8)
for _bin_index, (_hue_lo, _hue_hi) in enumerate(_HUE_BINS):
    _HUE_BIN_LUT[_hue_lo:_hue_hi] = _bin_index


def _iou(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    ua = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / ua if ua > 0 else 0.0


def _nms(boxes: List[Tuple[float, float, float, float, float]], iou_thr: float = 0.45):
    """boxes: (x1,y1,x2,y2,score)。"""
    boxes = sorted(boxes, key=lambda b: b[4], reverse=True)
    keep: List[Tuple[float, float, float, float, float]] = []
    for b in boxes:
        if all(_iou(b[:4], k[:4]) < iou_thr for k in keep):
            keep.append(b)
    return keep


def _bin_masks(hsv: np.ndarray, sat_min: int, val_min: int) -> List[np.ndarray]:
    """生成 8 个 hue bin 的 0/255 uint8 mask（与逐 bin numpy 比较逐像素等价）。

    参考式：``(H >= lo) & (H < hi) & (S >= sat_min) & (V >= val_min)``。
    8U HSV 的 H 是 0..179 的整数，故 ``H < hi`` 等价于 ``H <= hi-1``，
    ``cv2.inRange`` 的闭区间判断与上述条件逐像素一致；阈值按 numpy 比较语义
    处理：<0 时夹到 0（全部像素通过），任一阈值 >255 时没有像素通过、直接
    返回空。先一次性得到饱和/亮度合格掩码，再用 LUT 把 H 映射到 bin 序号，合并成
    bin 图（合格像素值 0..7，其余 255），每个 bin 只需一次单通道
    ``cv2.inRange``，避免 8 次 3 通道扫描。
    """
    if sat_min > 255 or val_min > 255:
        # 没有任何像素能同时满足 S/V 条件；参考实现同样得到全 0 mask、无检测。
        return []
    sat = sat_min if sat_min > 0 else 0
    val = val_min if val_min > 0 else 0
    valid = cv2.inRange(hsv, (0, sat, val), (179, 255, 255))
    bin_map = cv2.LUT(hsv[:, :, 0], _HUE_BIN_LUT)
    bin_map = cv2.bitwise_or(bin_map, cv2.bitwise_not(valid))
    return [cv2.inRange(bin_map, k, k) for k in range(len(_HUE_BINS))]


def _extract_components(
    mask: np.ndarray, min_area: float
) -> List[Tuple[int, int, int, int, int]]:
    """对单个 bin 的 0/255 mask 做 3x3 开运算 + 8 连通域，返回过滤后的统计量。

    返回 ``(x, y, w, h, area)``（全图坐标，按连通域标签顺序）；过滤条件与
    参考实现一致：``area < min_area or w < 8 or h < 8`` 的组件丢弃。

    与全图直接 ``morphologyEx(MORPH_OPEN) + connectedComponentsWithStats``
    逐项一致：
      * 开运算是反扩张的，结果必在原 mask 包围盒内，故先按 mask 包围盒裁 ROI；
        四周保留 1px 真实零像素（mask 贴图像边缘时 ROI 也贴边，边界语义不变），
        使开运算在 ROI 边界处的行为与全图相同；
      * 连通域再按开运算结果的包围盒裁剪；组件标签按光栅扫描顺序生成，裁剪
        不改变组件顺序与统计值，坐标加回偏移即可。
    """
    h, w = mask.shape[:2]
    bx, by, bw0, bh0 = cv2.boundingRect(mask)
    if bw0 < 8 or bh0 < 8 or bw0 * bh0 < min_area:
        return []
    x0 = bx - 1 if bx > 0 else 0
    y0 = by - 1 if by > 0 else 0
    x1 = bx + bw0 + 1 if bx + bw0 < w else w
    y1 = by + bh0 + 1 if by + bh0 < h else h
    opened = cv2.morphologyEx(mask[y0:y1, x0:x1], cv2.MORPH_OPEN, _OPEN_KERNEL)
    ox, oy, ow, oh = cv2.boundingRect(opened)
    if ow < 8 or oh < 8 or ow * oh < min_area:
        return []
    n, _, stats, _ = cv2.connectedComponentsWithStats(
        opened[oy : oy + oh, ox : ox + ow], connectivity=8
    )
    if n <= 1:
        return []
    st = stats[1:]
    keep = ~(st[:, 4] < min_area) & (st[:, 2] >= 8) & (st[:, 3] >= 8)
    off_x = x0 + ox
    off_y = y0 + oy
    return [
        (x + off_x, y + off_y, bw, bh, area)
        for x, y, bw, bh, area in st[np.nonzero(keep)[0]]
    ]


class ColorBlobDetector:
    name = "color"

    def __init__(
        self,
        min_area_ratio: float = 0.0015,
        sat_min: int = 80,
        val_min: int = 45,
        class_name: str = "object",
    ) -> None:
        self.min_area_ratio = float(min_area_ratio)
        self.sat_min = int(sat_min)
        self.val_min = int(val_min)
        self.class_name = class_name

    def detect(self, bgr: np.ndarray) -> List[Detection]:
        if not isinstance(bgr, np.ndarray):
            raise TypeError("bgr 必须是 numpy.ndarray")
        if bgr.ndim != 3 or bgr.shape[2] not in (3, 4):
            raise ValueError(
                f"bgr 需为 HxWx3 BGR 或 HxWx4 BGRA 图像，收到 shape={bgr.shape}"
            )
        if bgr.dtype not in (np.uint8, np.float32):
            raise ValueError(f"bgr dtype 仅支持 uint8 或 float32，收到 {bgr.dtype}")
        h, w = bgr.shape[:2]
        if h == 0 or w == 0:
            return []
        if bgr.dtype != np.uint8:
            # 非 8U 输入的 HSV 值域不同（例如 float32 的 H 为 0..360），走原实现保证逐项一致。
            return self._detect_reference(bgr)
        if h < 8 or w < 8:
            # 连通域必须同时满足 bw>=8 且 bh>=8；宽或高不足 8 时参考实现必然无检测。
            return []
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        min_area = self.min_area_ratio * w * h
        candidates: List[Tuple[float, float, float, float, float]] = []
        for mask in _bin_masks(hsv, self.sat_min, self.val_min):
            for x, y, bw, bh, area in _extract_components(mask, min_area):
                conf = float(np.clip(0.35 + 0.6 * min(1.0, area / (0.03 * w * h)), 0.0, 0.99))
                candidates.append(
                    (float(x), float(y), float(x + bw - 1), float(y + bh - 1), conf)
                )
        kept = _nms(candidates)
        out = [
            Detection(self.class_name, (x1, y1, x2, y2), conf)
            for x1, y1, x2, y2, conf in kept
        ]
        out.sort(key=lambda d: d.confidence, reverse=True)
        return out

    def _detect_reference(self, bgr: np.ndarray) -> List[Detection]:
        """优化前的逐位等价实现；仅非 uint8 输入使用（HSV 值域与 8U 不同）。"""
        h, w = bgr.shape[:2]
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        sat_ok = (hsv[:, :, 1] >= self.sat_min) & (hsv[:, :, 2] >= self.val_min)
        kernel = np.ones((3, 3), np.uint8)
        min_area = self.min_area_ratio * w * h

        candidates: List[Tuple[float, float, float, float, float]] = []
        for lo, hi in _HUE_BINS:
            hue_ok = (hsv[:, :, 0] >= lo) & (hsv[:, :, 0] < hi)
            mask = (sat_ok & hue_ok).astype(np.uint8) * 255
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
            for i in range(1, n):
                x, y, bw, bh, area = stats[i]
                if area < min_area or bw < 8 or bh < 8:
                    continue
                conf = float(np.clip(0.35 + 0.6 * min(1.0, area / (0.03 * w * h)), 0.0, 0.99))
                candidates.append((float(x), float(y), float(x + bw - 1), float(y + bh - 1), conf))

        kept = _nms(candidates)
        out = [
            Detection(self.class_name, (x1, y1, x2, y2), conf)
            for x1, y1, x2, y2, conf in kept
        ]
        out.sort(key=lambda d: d.confidence, reverse=True)
        return out


class NullDetector:
    name = "none"

    def detect(self, bgr: np.ndarray) -> List[Detection]:
        return []
