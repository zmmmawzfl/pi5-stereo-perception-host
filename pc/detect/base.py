"""检测器统一接口。"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Protocol, Tuple

import numpy as np


@dataclass
class Detection:
    class_name: str
    bbox_xyxy: Tuple[float, float, float, float]
    confidence: float
    extra: Dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        try:
            bbox = tuple(float(v) for v in self.bbox_xyxy)
        except (TypeError, ValueError) as exc:
            raise ValueError("bbox_xyxy 需为 4 个有限数") from exc
        if len(bbox) != 4 or not all(np.isfinite(v) for v in bbox):
            raise ValueError(f"bbox_xyxy 需为 4 个有限数，收到 {self.bbox_xyxy!r}")
        try:
            confidence = float(self.confidence)
        except (TypeError, ValueError) as exc:
            raise ValueError("confidence 需为有限数") from exc
        if not np.isfinite(confidence):
            raise ValueError(f"confidence 需为有限数，收到 {self.confidence!r}")
        self.bbox_xyxy = bbox
        self.confidence = confidence
        self.extra = dict(self.extra) if self.extra is not None else {}

    @property
    def width(self) -> float:
        return max(0.0, self.bbox_xyxy[2] - self.bbox_xyxy[0])

    @property
    def height(self) -> float:
        return max(0.0, self.bbox_xyxy[3] - self.bbox_xyxy[1])

    @property
    def center(self) -> Tuple[float, float]:
        x1, y1, x2, y2 = self.bbox_xyxy
        return (x1 + x2) / 2.0, (y1 + y2) / 2.0

    def clipped(self, width: int, height: int) -> "Detection":
        if isinstance(width, bool) or isinstance(height, bool):
            raise ValueError("clipped 需要正整数 width/height")
        try:
            wi, hi = int(width), int(height)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("clipped 需要正整数 width/height") from exc
        if wi != width or hi != height or wi <= 0 or hi <= 0:
            raise ValueError(f"clipped 需要正整数 width/height，收到 ({width!r}, {height!r})")
        x1, y1, x2, y2 = self.bbox_xyxy
        if not all(np.isfinite(float(v)) for v in (x1, y1, x2, y2)):
            raise ValueError("bbox_xyxy 含非有限值")
        return Detection(
            self.class_name,
            (
                float(np.clip(x1, 0, wi - 1)),
                float(np.clip(y1, 0, hi - 1)),
                float(np.clip(x2, 0, wi - 1)),
                float(np.clip(y2, 0, hi - 1)),
            ),
            self.confidence,
            dict(self.extra),
        )

    def to_dict(self) -> Dict[str, object]:
        return {
            "class": self.class_name,
            "bbox_xyxy": [round(float(v), 2) for v in self.bbox_xyxy],
            "confidence": round(float(self.confidence), 4),
        }


class Detector(Protocol):
    name: str

    def detect(self, bgr: np.ndarray) -> List[Detection]: ...
