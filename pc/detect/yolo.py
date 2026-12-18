"""YOLOv8 检测器（TensorRT / PyTorch），YOLO 权重不在仓库内。

用法：
  * Linux/NVIDIA：``yolo export model=yolov8n.pt format=engine half=True``，
    配置 ``detect.model_path`` 指向 ``.engine``；
  * macOS：``yolo export model=models/yolov8n.pt format=coreml nms=True``，
    配置指向 ``.mlpackage``；CoreML 由 ANE/GPU 执行，但 ``device=cpu`` 只表示
    ultralytics 的输入侧设备，别把它当成"CPU 推理"；
  * 缺权重时不会静默降级，而是抛 DetectorUnavailable，由上层决定是否改用
    ColorBlobDetector（并在报告里写明"未使用 YOLO"）。
"""
from __future__ import annotations

import platform
from pathlib import Path
from typing import List, Optional

import numpy as np

from .base import Detection

_COREML_SUFFIXES = {".mlpackage", ".mlmodel"}


def resolve_device(requested: str, model_path: str) -> str:
    """把 ``auto`` 解析成当前平台可用的 ultralytics device。

    - macOS + CoreML 包：``cpu``（只是输入侧；模型由 CoreML 执行）
    - macOS + .pt：``mps``（PyTorch MPS），否则 ``cpu``
    - Linux + CUDA：``0``，否则 ``cpu``
    """
    tag = (requested or "auto").strip().lower()
    suffix = Path(model_path).suffix.lower()
    if suffix in _COREML_SUFFIXES:
        return "cpu"
    if tag and tag != "auto":
        return tag
    if platform.system() == "Darwin":
        try:
            import torch
        except ImportError:  # pragma: no cover - ultralytics 会带 torch
            return "cpu"
        return "mps" if torch.backends.mps.is_available() else "cpu"
    try:
        import torch
    except ImportError:  # pragma: no cover
        return "cpu"
    return "0" if torch.cuda.is_available() else "cpu"


class DetectorUnavailable(RuntimeError):
    pass


class YoloDetector:
    name = "yolo"

    def __init__(
        self,
        model_path: str,
        conf: float = 0.25,
        imgsz: int = 640,
        classes: Optional[List[int]] = None,
        device: str = "auto",
    ) -> None:
        try:
            conf_f = float(conf)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"conf 需为 [0,1] 内的有限数，收到 {conf!r}") from exc
        if not np.isfinite(conf_f) or not 0.0 <= conf_f <= 1.0:
            raise ValueError(f"conf 需为 [0,1] 内的有限数，收到 {conf!r}")
        if isinstance(imgsz, bool) or not isinstance(imgsz, (int, np.integer)) or int(imgsz) <= 0:
            raise ValueError(f"imgsz 需为正整数，收到 {imgsz!r}")
        classes_clean: Optional[List[int]] = None
        if classes is not None:
            try:
                seq = list(classes)
            except TypeError as exc:
                raise ValueError(f"classes 需为非负整数序列或 None，收到 {classes!r}") from exc
            classes_clean = []
            for value in seq:
                if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or int(value) < 0:
                    raise ValueError(f"classes 需为非负整数序列或 None，收到 {classes!r}")
                classes_clean.append(int(value))
        if not model_path:
            raise DetectorUnavailable("未配置 detect.model_path（YOLO 权重/引擎路径）")
        model_file = Path(model_path)
        if not model_file.is_file():
            raise DetectorUnavailable(f"YOLO 模型不存在或不是文件: {model_path}")
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise DetectorUnavailable(
                "缺少 ultralytics：pip install ultralytics；或用 --detect-backend color 先跑通链路"
            ) from exc
        try:
            self.model = YOLO(str(model_file))
        except Exception as exc:  # noqa: BLE001 - 权重损坏/格式错误统一成 DetectorUnavailable
            raise DetectorUnavailable(f"加载 YOLO 模型失败: {model_path}: {exc}") from exc
        self.conf = conf_f
        self.imgsz = int(imgsz)
        self.classes = classes_clean
        self.is_coreml = Path(model_path).suffix.lower() in _COREML_SUFFIXES
        self.device = resolve_device(device, model_path)
        self.names = getattr(self.model, "names", None)

    def detect(self, bgr: np.ndarray) -> List[Detection]:
        if not isinstance(bgr, np.ndarray):
            raise TypeError("bgr 必须是 numpy.ndarray")
        if bgr.ndim != 3 or bgr.shape[2] != 3:
            raise ValueError(f"bgr 需为 HxWx3 BGR 图像，收到 shape={bgr.shape}")
        if bgr.dtype != np.uint8:
            raise ValueError(f"bgr dtype 需为 uint8，收到 {bgr.dtype}")
        h, w = bgr.shape[:2]
        if h == 0 or w == 0:
            return []
        results = self.model.predict(
            bgr,
            conf=self.conf,
            imgsz=self.imgsz,
            classes=self.classes,
            device=self.device,
            verbose=False,
        )
        out: List[Detection] = []
        if not results:
            return out
        result = results[0]
        boxes = getattr(result, "boxes", None)
        if boxes is None:
            return out
        names = getattr(result, "names", None)
        if names is None:
            names = self.names
        if names is None:
            raise DetectorUnavailable("YOLO 模型缺少 names 类别表，无法映射类别名")
        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        clss = boxes.cls.cpu().numpy().astype(int)
        for (x1, y1, x2, y2), c, k in zip(xyxy, confs, clss):
            k = int(k)
            if isinstance(names, dict):
                name = names.get(k, names.get(str(k), str(k)))
            elif isinstance(names, (list, tuple)):
                name = str(names[k]) if 0 <= k < len(names) else str(k)
            else:
                name = str(k)
            det = Detection(str(name), (float(x1), float(y1), float(x2), float(y2)), float(c))
            out.append(det.clipped(w, h))
        return out
