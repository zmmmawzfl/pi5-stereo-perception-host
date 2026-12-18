"""极线校正：去畸变 + 行对齐，并给出可在线检查的极线残差。

校正后的两幅图满足：同名点在同一行，视差 d = u_L - u_R > 0。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

from pc.calib.calibrate import CalibrationResult
from shared.stats import summarize


@dataclass
class Rectifier:
    calib: CalibrationResult

    def __post_init__(self) -> None:
        size = self.calib.image_size
        if not (isinstance(size, (tuple, list)) and len(size) == 2):
            raise ValueError("calib.image_size 需为 (width, height)")
        w_raw, h_raw = size
        if (isinstance(w_raw, bool) or isinstance(h_raw, bool)
                or not isinstance(w_raw, (int, np.integer))
                or not isinstance(h_raw, (int, np.integer))
                or int(w_raw) <= 0 or int(h_raw) <= 0):
            raise ValueError(f"calib.image_size 需为两个正整数，收到 {size}")
        w, h = int(w_raw), int(h_raw)
        focal = float(self.calib.focal_px)
        baseline = float(self.calib.baseline_m)
        cx, cy = float(self.calib.cx), float(self.calib.cy)
        if not np.isfinite(focal) or focal <= 0.0:
            raise ValueError(f"calib.focal_px 需为有限正数，收到 {self.calib.focal_px!r}")
        if not np.isfinite(baseline) or baseline <= 0.0:
            raise ValueError(f"calib.baseline_m 需为有限正数，收到 {self.calib.baseline_m!r}")
        if not (np.isfinite(cx) and np.isfinite(cy)):
            raise ValueError(f"calib.cx/cy 需为有限数，收到 ({self.calib.cx!r}, {self.calib.cy!r})")
        self.map_lx, self.map_ly = cv2.initUndistortRectifyMap(
            self.calib.K1,
            self.calib.D1,
            self.calib.R1,
            self.calib.P1,
            (w, h),
            cv2.CV_32FC1,
        )
        self.map_rx, self.map_ry = cv2.initUndistortRectifyMap(
            self.calib.K2,
            self.calib.D2,
            self.calib.R2,
            self.calib.P2,
            (w, h),
            cv2.CV_32FC1,
        )

    @property
    def image_size(self) -> Tuple[int, int]:
        return self.calib.image_size

    def rectify_left(self, img: np.ndarray) -> np.ndarray:
        self._validate_image(img, "left")
        return cv2.remap(img, self.map_lx, self.map_ly, cv2.INTER_LINEAR)

    def rectify_right(self, img: np.ndarray) -> np.ndarray:
        self._validate_image(img, "right")
        return cv2.remap(img, self.map_rx, self.map_ry, cv2.INTER_LINEAR)

    def _validate_image(self, img: np.ndarray, name: str) -> None:
        if not isinstance(img, np.ndarray):
            raise TypeError(f"{name} 必须是 numpy.ndarray")
        if img.ndim != 3 or img.shape[2] != 3:
            raise ValueError(f"{name} 需为 HxWx3 BGR 图像，收到 shape={img.shape}")
        if img.dtype != np.uint8:
            raise ValueError(f"{name} dtype 需为 uint8，收到 {img.dtype}")
        w, h = (int(self.calib.image_size[0]), int(self.calib.image_size[1]))
        if img.shape[:2] != (h, w):
            raise ValueError(f"{name} 尺寸 {img.shape[:2]} 与标定 {(h, w)} 不一致")

    def rectify(self, left: np.ndarray, right: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        return self.rectify_left(left), self.rectify_right(right)

    def reproject_disparity(self, disp: np.ndarray) -> np.ndarray:
        """视差 -> 3D（校正坐标系），返回 HxWx3，无效点为 nan。"""
        if not isinstance(disp, np.ndarray):
            raise TypeError("disp 必须是 numpy.ndarray")
        if disp.ndim != 2:
            raise ValueError(f"disp 需为 2D 数组，收到 shape={disp.shape}")
        if not np.issubdtype(disp.dtype, np.number) or np.issubdtype(disp.dtype, np.complexfloating):
            raise TypeError(f"disp dtype 需为实数，收到 {disp.dtype}")
        w, h = int(self.calib.image_size[0]), int(self.calib.image_size[1])
        if disp.shape != (h, w):
            raise ValueError(f"disp 尺寸 {disp.shape} 与标定 {(h, w)} 不一致；ROI 视差需先还原整图")
        f = float(self.calib.focal_px)
        cx, cy = float(self.calib.cx), float(self.calib.cy)
        ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            Z = self.calib.disparity_to_depth(disp)
            X = (xs - cx) * Z / f
            Y = (ys - cy) * Z / f
            valid = (
                np.isfinite(disp) & (disp > 0) & np.isfinite(Z)
                & np.isfinite(X) & np.isfinite(Y)
            )
        out = np.stack([X, Y, Z], axis=-1)
        if not bool(np.all(valid)):
            out[~valid] = np.nan
        return out


def measure_epipolar_residual(
    rect_left: np.ndarray,
    rect_right: np.ndarray,
    max_features: int = 1200,
    min_dx: float = 2.0,
) -> Dict[str, object]:
    """用 ORB 稀疏匹配检查校正质量：同名点的 |dy| 应接近 0。

    只统计水平视差 > min_dx 的匹配（排除地面/背景中重复纹理造成的误配）；
    min_dx 需为有限非负数，max_features 需为正整数。
    这是实机上每次启动都可以跑的一次性自检。
    """
    if isinstance(max_features, bool) or not isinstance(max_features, (int, np.integer)) or int(max_features) <= 0:
        raise ValueError(f"max_features 需为正整数，收到 {max_features!r}")
    if (isinstance(min_dx, bool) or not isinstance(min_dx, (int, float, np.integer, np.floating))
            or not np.isfinite(min_dx) or float(min_dx) < 0.0):
        raise ValueError(f"min_dx 需为有限非负数，收到 {min_dx!r}")
    min_dx = float(min_dx)
    empty = {"n_matches": 0, "median_abs_dy_px": None, "p90_abs_dy_px": None,
             "median_dx_px": None}
    for name, img in (("rect_left", rect_left), ("rect_right", rect_right)):
        if not isinstance(img, np.ndarray):
            raise TypeError(f"{name} 必须是 numpy.ndarray")
        if img.ndim == 2:
            continue
        if img.ndim == 3 and img.shape[2] == 3:
            continue
        raise ValueError(f"{name} 需为 2D 灰度或 HxWx3 BGR 图像，收到 shape={img.shape}")
    if rect_left.shape[:2] != rect_right.shape[:2]:
        raise ValueError(
            f"左右图尺寸不一致: {rect_left.shape[:2]} vs {rect_right.shape[:2]}"
        )
    if rect_left.dtype != np.uint8 or rect_right.dtype != np.uint8:
        raise ValueError("rect_left/rect_right dtype 需为 uint8")
    if rect_left.shape[0] == 0 or rect_left.shape[1] == 0:
        raise ValueError(f"rect_left/rect_right 不能为空图，收到 shape={rect_left.shape}")
    gray_l = rect_left if rect_left.ndim == 2 else cv2.cvtColor(rect_left, cv2.COLOR_BGR2GRAY)
    gray_r = rect_right if rect_right.ndim == 2 else cv2.cvtColor(rect_right, cv2.COLOR_BGR2GRAY)
    orb = cv2.ORB_create(nfeatures=int(max_features), fastThreshold=12)
    kp_l, des_l = orb.detectAndCompute(gray_l, None)
    kp_r, des_r = orb.detectAndCompute(gray_r, None)
    if des_l is None or des_r is None or len(kp_l) < 10 or len(kp_r) < 10:
        return empty

    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = bf.match(des_l, des_r)
    dys = []
    dxs = []
    for m in matches:
        pl = kp_l[m.queryIdx].pt
        pr = kp_r[m.trainIdx].pt
        dx = pl[0] - pr[0]
        if dx <= min_dx:
            continue
        dys.append(abs(pl[1] - pr[1]))
        dxs.append(dx)
    if not dys:
        return empty
    stats = summarize(dys)
    return {
        "n_matches": len(dys),
        "median_abs_dy_px": stats["median"],
        "p90_abs_dy_px": float(np.percentile(dys, 90)),
        "median_dx_px": float(np.median(dxs)),
    }
