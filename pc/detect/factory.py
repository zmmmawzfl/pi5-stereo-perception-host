"""检测器工厂：显式选择，错误可见。

auto 的选择规则：
  1. 配了 model_path 且文件存在 → YOLO；
  2. 否则 → ColorBlobDetector（报告里会写 detector=color）。
显式指定 yolo 而权重缺失时直接报错，不静默降级。
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import numpy as np

from shared.config import DetectConfig

from .base import Detection, Detector
from .color import ColorBlobDetector, NullDetector
from .yolo import DetectorUnavailable, YoloDetector


def build_detector(cfg: DetectConfig) -> Detector:
    raw_backend = cfg.backend
    backend = (raw_backend.strip().lower() if isinstance(raw_backend, str) else "auto") or "auto"
    if backend == "none":
        return NullDetector()
    if backend == "color":
        return ColorBlobDetector()
    def _parse_classes() -> Optional[List[int]]:
        if not cfg.classes:
            return None
        values: List[int] = []
        for part in str(cfg.classes).split(","):
            part = part.strip()
            if not part:
                continue
            try:
                value = int(part)
            except ValueError as exc:
                raise ValueError(
                    f"detect.classes 需为逗号分隔的非负整数列表，收到 {cfg.classes!r}"
                ) from exc
            if value < 0:
                raise ValueError(
                    f"detect.classes 不能包含负数，收到 {cfg.classes!r}"
                )
            values.append(value)
        return values or None
    if backend == "yolo":
        return YoloDetector(cfg.model_path, cfg.conf, cfg.imgsz, _parse_classes(), cfg.device)
    if backend == "auto":
        if cfg.model_path and Path(cfg.model_path).is_file():
            try:
                return YoloDetector(
                    cfg.model_path, cfg.conf, cfg.imgsz, _parse_classes(), cfg.device
                )
            except DetectorUnavailable as exc:
                print(f"[detect] YOLO 不可用（{exc}），使用 ColorBlobDetector（仅用于链路验证）")
        else:
            print("[detect] 未找到 YOLO 权重，使用 ColorBlobDetector（仅用于链路验证）")
        return ColorBlobDetector()
    raise ValueError(f"未知 detect.backend: {cfg.backend}")
