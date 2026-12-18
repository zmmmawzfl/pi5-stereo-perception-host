"""可视化辅助：物体框 + 3D 中心回投、视差来源图。"""
from __future__ import annotations

import cv2
import numpy as np

from pc.calib.calibrate import CalibrationResult
from pc.fuse.router import SOURCE_LEARNED, SOURCE_SGBM


def draw_objects(
    image: np.ndarray,
    objects,
    calib: CalibrationResult,
    show_source: bool = True,
) -> np.ndarray:
    """在（校正后的）左图上画框、质心与深度来源。"""
    if not isinstance(image, np.ndarray) or image.ndim < 2:
        raise ValueError("image 必须是二维或三维 ndarray")
    img = image.copy()
    for obj in objects:
        bbox = getattr(obj, "bbox_2d", None)
        if bbox is None or len(bbox) != 4 or not np.all(np.isfinite(np.asarray(bbox, dtype=np.float64))):
            continue
        x1, y1, x2, y2 = (int(round(v)) for v in bbox)
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 255), 2)
        center = getattr(obj, "center_3d", None)
        Z = float("nan")
        if center is not None:
            c = np.asarray(center, dtype=np.float64)
            if c.shape == (3,):
                X, Y, Z = c
                if np.isfinite(Z) and Z > 1e-6 and calib is not None:
                    u = int(round(calib.P1[0, 0] * X / Z + calib.cx))
                    v = int(round(calib.P1[1, 1] * Y / Z + calib.cy))
                    cv2.circle(img, (u, v), 5, (0, 0, 255), -1)
        label = f"{obj.class_name} Z={Z:.2f}m"
        if show_source:
            label += f" {obj.depth_source}"
        cv2.putText(
            img, label, (x1, max(14, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA,
        )
    return img


def source_map(fused) -> np.ndarray:
    disp_shape = np.asarray(fused.disp).shape
    if len(disp_shape) != 2:
        raise ValueError("fused.disp 必须是二维")
    vis = np.zeros((*disp_shape, 3), np.uint8)
    source = getattr(fused, "source", None)
    if source is None:
        return vis
    src = np.asarray(source)
    if src.ndim == 0:
        if src.item() == SOURCE_SGBM:
            vis[:] = (0, 200, 0)
        elif src.item() == SOURCE_LEARNED:
            vis[:] = (255, 128, 0)
        return vis
    if src.shape != disp_shape:
        raise ValueError(f"source 形状 {src.shape} 与 disp 形状 {disp_shape} 不一致")
    vis[src == SOURCE_SGBM] = (0, 200, 0)
    vis[src == SOURCE_LEARNED] = (255, 128, 0)
    return vis
