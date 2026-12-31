"""SGBM：全项目的度量锚点（阶段三之前唯一的深度来源）。

实现要点：
  * 视差原始值为 int16 * 16，必须除以 16 再进深度公式；
  * 同时计算"右目为参考"的视差，供左右一致性检查使用；
  * 先按配置做 ROI 裁剪 / 降分辨率匹配，再把视差上采样回原图（scale 换算）；
  * 可选 WLS 滤波（需要 opencv-contrib），默认关闭，因为 Pi 5 上代价明显；
  * 参数全部来自配置，报告里会原样记录，保证实验可复现。

降分辨率的尺度关系：缩到 scale 倍后，视差也变成 d*scale；上采样时除以
scale 才回到原图视差。若 min_disparity != 0，SGBM 内部的 minDisparity 不会
自动缩放，因此配置层禁止 scale<1 与 min_disparity!=0 同时出现。

可选右目 LR 降采样（lr_scale<1）：左目仍在 work 图匹配；右目把 work_l/work_r
再按 lr_scale 用 INTER_AREA 缩一次后匹配。右目 matcher 使用按实际缩放换算的
numDisparities（16 倍数、最小 16、不超过左目 N），让搜索范围仍对应左目的 work
像素量程；右目视差先乘 work_w/lr_w 换回 work 像素单位，再按同一 N 判有效并走
同一 _restore（上采样 + /scale）。极小尺寸时目标至少 16 且不超过 work（见 _lr_size）。
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

from shared.config import SgbmConfig

from .base import DisparityResult

try:  # opencv-contrib 才有；缺失时退化为不做 LR 检查
    _HAS_XIMGPROC = hasattr(cv2, "ximgproc")
except Exception:  # pragma: no cover
    _HAS_XIMGPROC = False


def _to_gray(img: np.ndarray) -> np.ndarray:
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def auto_num_disparities(min_depth_m: float, focal_px: float, baseline_m: float,
                         max_disparities: int = 256, scale: float = 1.0) -> int:
    """按"最近要测多近"反推视差搜索范围（16 的倍数）。

    d = f*B/Z：想在 Z=min_depth_m 处还能测，视差范围至少要 f*B/Z。默认 96 只够
    到 1 m 左右（f=1231、B=0.08 时 1.03 m），桌面/机械臂近距场景会直接测不到。
    上限由 max_disparities 兜住（越大越慢，SGBM 代价与范围成正比）；
    max_disparities 需为 >= 64 的 16 的倍数（与 SgbmConfig 校验一致）。

    scale<1 时 SGBM 在缩放后的图上匹配，视差也要按同一比例缩：
    0.5 倍图上 208 全分辨率像素的视差范围只需要 104（向上取 16 的倍数 → 112）。
    返回的是**工作分辨率**下的范围，SGBMMatcher 会按实际工作缩放 sx 还原
    （ROI/scale 取整或 16px 钳位后 sx 可能偏离配置 scale）。
    """
    _num = (int, float, np.integer, np.floating)
    for name, value in (("min_depth_m", min_depth_m), ("focal_px", focal_px),
                        ("baseline_m", baseline_m)):
        if not (isinstance(value, _num) and np.isfinite(value) and float(value) > 0.0):
            raise ValueError(f"{name} 需为有限正数")
    if not (isinstance(scale, _num) and np.isfinite(scale) and 0.0 < float(scale) <= 1.0):
        raise ValueError("scale 需在 (0, 1]")
    if isinstance(max_disparities, bool):
        raise ValueError("max_disparities 需为 >=64 的 16 的倍数")
    try:
        max_d = int(max_disparities)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("max_disparities 需为 >=64 的 16 的倍数") from exc
    if max_d != max_disparities or max_d < 64 or max_d % 16 != 0:
        raise ValueError("max_disparities 需为 >=64 的 16 的倍数")
    need = float(focal_px) * float(baseline_m) / float(min_depth_m)
    n_full = int(np.ceil(need / 16.0)) * 16
    n_full = int(max(64, min(max_d, n_full)))
    if float(scale) >= 1.0:
        return n_full
    n_work = int(np.ceil(n_full * float(scale) / 16.0)) * 16
    cap = max(16, int(np.ceil(max_d * float(scale) / 16.0)) * 16)
    return int(max(16, min(cap, n_work)))


def median_filter_disparity(
    disp: np.ndarray, valid: np.ndarray, ksize: int = 3
) -> Tuple[np.ndarray, np.ndarray]:
    """中值滤波视差：去孤立尖刺，顺带补 1 px 的洞。

    无效像素先置 0 再滤波，滤波后 >0 才算有效——所以大片无效区不会被"填"出
    伪深度，只有被有效邻居包围的 1 px 洞会被补上。属 opt-in 行为（默认不开）。
    """
    k = int(ksize)
    if k not in (3, 5):
        raise ValueError(f"median_ksize 只能是 3 或 5，收到 {ksize}")
    filled = np.where(valid, disp, 0.0).astype(np.float32, copy=False)
    out = cv2.medianBlur(filled, k)
    out_valid = out > 0.0
    out[~out_valid] = 0.0
    return out, out_valid


@dataclass(frozen=True)
class _Geometry:
    """一次 ROI/缩放计算在原图中的位置与比例。"""

    x0: int
    y0: int
    cw: int
    ch: int
    scale: float
    full_w: int
    full_h: int
    # 实际工作分辨率 / ROI 尺寸；ROI/scale 取整或 16px 钳位后可能不等于 scale。
    # None 表示旧调用方未提供，此时回退到 scale。
    sx: Optional[float] = None
    sy: Optional[float] = None


class SGBMMatcher:
    name = "sgbm"

    def __init__(self, cfg: SgbmConfig, compute_right: bool = True, use_wls: bool = False) -> None:
        self.cfg = cfg
        self.compute_right = compute_right
        self.postprocess = str(cfg.postprocess).lower()
        # 老参数 use_wls 仍然认；config 里 postprocess="wls" 也等价开启
        self.use_wls = bool((use_wls or self.postprocess == "wls") and _HAS_XIMGPROC)
        self.scale = float(cfg.scale)
        self.lr_scale = float(cfg.lr_scale)
        self.roi = self._parse_roi(cfg.roi_xywh)
        self.matcher = self._build_sgbm_matcher(int(cfg.num_disparities))
        self.right_matcher = None
        self._lr_right_base = None
        self._lr_right_matcher = None
        self._lr_right_num_disparities: Optional[int] = None
        if compute_right and _HAS_XIMGPROC:
            if self.lr_scale == 1.0:
                self.right_matcher = cv2.ximgproc.createRightMatcher(self.matcher)
            else:
                # 初始按 cfg*lr_scale 预估；首帧 compute 会按实际 work/LR 尺寸校正
                n0 = self._round_lr_num_disparities(
                    float(cfg.num_disparities) * self.lr_scale,
                    int(cfg.num_disparities),
                )
                self._build_lr_right_matcher(n0)

    @staticmethod
    def _parse_roi(spec: str) -> Optional[Tuple[float, float, float, float]]:
        if not spec:
            return None
        x, y, w, h = (float(v) for v in str(spec).split(","))
        return (x, y, w, h)

    def _build_sgbm_matcher(self, num_disparities: int):
        """按当前配置构造 StereoSGBM；右目 LR 用不同 numDisparities 时复用。"""
        bs = self.cfg.block_size
        p1 = self.cfg.p1 if self.cfg.p1 > 0 else 8 * bs * bs
        p2 = self.cfg.p2 if self.cfg.p2 > 0 else 32 * bs * bs
        mode_name = str(self.cfg.mode).lower()
        mode_map = {
            "sgbm": cv2.STEREO_SGBM_MODE_SGBM,
            "hh": cv2.STEREO_SGBM_MODE_HH,
            "sgbm_3way": cv2.STEREO_SGBM_MODE_SGBM_3WAY,
        }
        if mode_name not in mode_map:
            raise ValueError(
                f"未知 SGBM mode: {self.cfg.mode!r}，可选 sgbm / hh / sgbm_3way"
            )
        mode = mode_map[mode_name]
        return cv2.StereoSGBM_create(
            minDisparity=self.cfg.min_disparity,
            numDisparities=int(num_disparities),
            blockSize=bs,
            P1=p1,
            P2=p2,
            disp12MaxDiff=self.cfg.disp12_max_diff,
            uniquenessRatio=self.cfg.uniqueness_ratio,
            speckleWindowSize=self.cfg.speckle_window_size,
            speckleRange=self.cfg.speckle_range,
            preFilterCap=63,
            mode=mode,
        )

    @staticmethod
    def _round_lr_num_disparities(need: float, n_left: int) -> int:
        """把 LR 右目需要的像素量程向上取 16 的倍数，最小 16、不超过左目 N。"""
        n = int(np.ceil(float(need) / 16.0)) * 16
        return int(max(16, min(int(n_left), n)))

    def _build_lr_right_matcher(self, num_disparities: int) -> None:
        base = self._build_sgbm_matcher(int(num_disparities))
        right = cv2.ximgproc.createRightMatcher(base)
        self._lr_right_base = base
        self._lr_right_matcher = right
        self._lr_right_num_disparities = int(num_disparities)
        self.right_matcher = right

    def _ensure_lr_right_matcher(self, work_w: int, lr_w: int):
        """按实际 work_w/lr_w 选右目量程；外部替换 right_matcher 时尊重替换。"""
        if work_w <= 0 or lr_w <= 0:
            n_lr = 16
        else:
            n_lr = self._round_lr_num_disparities(
                float(self.cfg.num_disparities) * float(lr_w) / float(work_w),
                int(self.cfg.num_disparities),
            )
        current = self.right_matcher
        if current is not None and current is not self._lr_right_matcher:
            return current, n_lr
        if current is None and not (self.compute_right and _HAS_XIMGPROC):
            return None, n_lr
        if current is None or self._lr_right_num_disparities != n_lr:
            self._build_lr_right_matcher(n_lr)
        return self.right_matcher, int(n_lr)

    # ------------------------------------------------------------------ #
    def _geometry(self, h: int, w: int) -> _Geometry:
        if self.roi is None:
            x0, y0, x1, y1 = 0, 0, w, h
        else:
            rx, ry, rw, rh = self.roi
            x0 = int(round(rx * w))
            y0 = int(round(ry * h))
            x1 = int(round((rx + rw) * w))
            y1 = int(round((ry + rh) * h))
            x0, y0 = max(0, min(x0, w - 1)), max(0, min(y0, h - 1))
            x1, y1 = max(x0 + 1, min(x1, w)), max(y0 + 1, min(y1, h))
        cw, ch = x1 - x0, y1 - y0
        sx = sy = 1.0
        if self.scale != 1.0:
            ww = max(16, int(round(cw * self.scale)))
            wh = max(16, int(round(ch * self.scale)))
            sx = ww / float(cw)
            sy = wh / float(ch)
        return _Geometry(x0, y0, cw, ch, self.scale, w, h, sx, sy)

    def _prepare(self, gl: np.ndarray, gr: np.ndarray, geo: _Geometry) -> Tuple[np.ndarray, np.ndarray]:
        wl = gl[geo.y0 : geo.y0 + geo.ch, geo.x0 : geo.x0 + geo.cw]
        wr = gr[geo.y0 : geo.y0 + geo.ch, geo.x0 : geo.x0 + geo.cw]
        if self.scale != 1.0:
            sx = geo.sx if geo.sx is not None else self.scale
            sy = geo.sy if geo.sy is not None else self.scale
            ww = max(16, int(round(geo.cw * sx)))
            wh = max(16, int(round(geo.ch * sy)))
            wl = cv2.resize(wl, (ww, wh), interpolation=cv2.INTER_AREA)
            wr = cv2.resize(wr, (ww, wh), interpolation=cv2.INTER_AREA)
        return wl, wr

    def _lr_size(self, work_w: int, work_h: int) -> Tuple[int, int]:
        """右目 LR 匹配目标尺寸：相对 work 再缩 lr_scale，最小 16 且不超过 work。

        work 尺寸通常已 >=16（scale<1 时 _prepare 已做 max(16, ...)）；极小 ROI
        （scale=1 且宽/高 <16）时不放大，直接沿用 work 尺寸；实际生效的缩放
        系数记录在 meta["lr_effective_scale"]。
        """
        lw = min(work_w, max(16, int(round(work_w * self.lr_scale))))
        lh = min(work_h, max(16, int(round(work_h * self.lr_scale))))
        return int(lw), int(lh)

    def _prepare_lr(
        self, work_l: np.ndarray, work_r: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, int, int]:
        """把已过 ROI/scale 的 work 图再按 lr_scale 用 INTER_AREA 缩小。"""
        work_h, work_w = work_l.shape[:2]
        lw, lh = self._lr_size(work_w, work_h)
        if (lw, lh) == (work_w, work_h):
            return work_l, work_r, lw, lh
        lr_l = cv2.resize(work_l, (lw, lh), interpolation=cv2.INTER_AREA)
        lr_r = cv2.resize(work_r, (lw, lh), interpolation=cv2.INTER_AREA)
        return lr_l, lr_r, lw, lh

    def _right_raw_for_wls(
        self, raw_r: np.ndarray, work_w: int, work_h: int, lr_w: int
    ) -> np.ndarray:
        """把 LR 右目 raw 视差最近邻上采样并换算回 work 单位，供 WLS 使用。

        WLS 的 right 引导图要求与 left/disparity 同分辨率且同视差单位（1/16 px），
        因此先 INTER_NEAREST 上采样到 work 尺寸，再乘 work_w/lr_w 并四舍五入回 int16。
        """
        if raw_r.shape[1] == work_w and raw_r.shape[0] == work_h:
            up = raw_r
        else:
            up = cv2.resize(
                raw_r.astype(np.float32, copy=False),
                (work_w, work_h),
                interpolation=cv2.INTER_NEAREST,
            )
        factor = float(work_w) / float(lr_w)
        if factor == 1.0 and up.dtype == raw_r.dtype:
            return up
        scaled = np.rint(up.astype(np.float32, copy=False) * factor)
        # int16 溢出会回绕成错误视差，先饱和钳位。
        scaled = np.clip(scaled, -32768.0, 32767.0)
        return scaled.astype(np.int16)

    def _restore(
        self,
        small: np.ndarray,
        small_valid: np.ndarray,
        geo: _Geometry,
        *,
        prevalidated: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """把工作分辨率视差还原到原图坐标；无效像素统一为 0。

        prevalidated=True 表示 small 已是 C 连续 float32、small_valid 已是 bool，
        且调用方已把无效像素置 0；仅当无需 resize（形状已等于目标 ROI 尺寸）时
        跳过重复的 isfinite/>0 全图扫描与清零，输出与默认校验路径逐位一致。

        resize 路径会先把无效像素置 0 再用 INTER_LINEAR 插值，避免无效 raw
        （如 -1/负值）混入有效邻居；掩码仍由 INTER_NEAREST 决定。缩放使用实际
        工作缩放 sx（_Geometry.sx），而不是配置 scale。
        """
        size = (geo.cw, geo.ch)
        sx = geo.scale if geo.sx is None else float(geo.sx)
        if small.shape[::-1] != size:
            src = small.astype(np.float32, copy=False)
            if not bool(np.all(small_valid)):
                src = src.copy()
                src[~small_valid] = 0.0
            disp = cv2.resize(src, size, interpolation=cv2.INTER_LINEAR)
            disp /= sx
            valid = cv2.resize(
                small_valid.astype(np.uint8, copy=False), size, interpolation=cv2.INTER_NEAREST
            ).astype(bool)
        else:
            # 已是目标 dtype/布局时复用数组，避免每帧再拷两份全图；下方会
            # 原地屏蔽无效值，调用方之后不再使用 small/small_valid。
            disp = small if small.dtype == np.float32 and small.flags.c_contiguous else small.astype(np.float32, order="C")
            valid = small_valid if small_valid.dtype == bool and small_valid.flags.c_contiguous else small_valid.astype(bool, order="C")
        if not (prevalidated and small.shape[::-1] == size):
            valid &= np.isfinite(disp) & (disp > 0.0)
            disp[~valid] = 0.0

        if (geo.x0, geo.y0, geo.cw, geo.ch) == (0, 0, geo.full_w, geo.full_h):
            return disp, valid

        full_disp = np.zeros((geo.full_h, geo.full_w), dtype=np.float32)
        full_valid = np.zeros((geo.full_h, geo.full_w), dtype=bool)
        full_disp[geo.y0 : geo.y0 + geo.ch, geo.x0 : geo.x0 + geo.cw] = disp
        full_valid[geo.y0 : geo.y0 + geo.ch, geo.x0 : geo.x0 + geo.cw] = valid
        return full_disp, full_valid

    # ------------------------------------------------------------------ #
    def compute(self, left_bgr: np.ndarray, right_bgr: np.ndarray) -> DisparityResult:
        t0 = time.perf_counter()
        gl = _to_gray(left_bgr)
        gr = _to_gray(right_bgr)
        if gl.shape != gr.shape:
            raise ValueError(f"左右图尺寸不一致: {gl.shape} vs {gr.shape}")
        md = int(self.cfg.min_disparity)
        if md != self.cfg.min_disparity:
            raise ValueError("min_disparity 需为整数")
        nd = int(self.cfg.num_disparities)
        if md + nd <= 0:
            raise ValueError("min_disparity + num_disparities 必须 > 0（仅支持正视差）")
        if self.scale != 1.0 and md != 0:
            raise ValueError("scale<1 时 min_disparity 必须为 0")
        if self.lr_scale != 1.0 and md != 0:
            raise ValueError("lr_scale<1 时 min_disparity 必须为 0")

        geo = self._geometry(*gl.shape)
        work_l, work_r = self._prepare(gl, gr, geo)
        work_w, work_h = int(work_l.shape[1]), int(work_l.shape[0])
        raw_l = self.matcher.compute(work_l, work_r)
        raw_l_i16 = raw_l.dtype == np.int16
        left_prezeroed = False
        if raw_l_i16:
            # 1/16 是 2 的幂，float32 下 astype+乘与 divide(..., 16) 逐位一致；
            # 先保留无效像素的原始值供 WLS 使用，_restore 前再统一清零。
            # min_disparity>0 时 SGBM 的无效哨兵为 (md-1)，需要按 md*16 下界过滤。
            if md == 0:
                # md==0 时左目有效视差恰为 raw>0、无效 raw<=0：直接乘 1/16（精确
                # 2 的幂缩放）再把非正值原地取 0，输出与 astype+乘+掩码清零逐位
                # 一致，省掉布尔取反和一次按掩码写全图。WLS 读 raw_l 不受影响；
                # 若 WLS 失败/median 开启，后续路径拿到的是同样的无效处为 0 的视差。
                disp_small = np.multiply(
                    raw_l, np.float32(1.0 / 16.0), dtype=np.float32
                )
                np.maximum(disp_small, np.float32(0.0), out=disp_small)
                valid_small = raw_l > 0
                left_prezeroed = True
            else:
                disp_small = raw_l.astype(np.float32)
                disp_small *= np.float32(1.0 / 16.0)
                valid_small = raw_l >= md * 16 if md > 0 else raw_l > 0
        else:
            disp_small = np.divide(raw_l, 16.0, dtype=np.float32)
            valid_small = np.isfinite(disp_small) & (disp_small > 0.0)
            if md > 0:
                valid_small &= disp_small >= float(md)
        sx = float(geo.sx) if geo.sx is not None else self.scale
        sy = float(geo.sy) if geo.sy is not None else self.scale
        meta = {"raw_scale": 16.0, "used_wls": False, "scale": self.scale,
                "roi": self.cfg.roi_xywh, "work_size": [work_w, work_h],
                "lr_scale": self.lr_scale, "min_disparity": md,
                "effective_scale": [sx, sy],
                "full_disparity_range": [float(md) / sx, float(md + nd) / sx]}

        raw_r = None
        lr_info: Optional[Tuple[int, int]] = None
        lr_l = lr_r = None
        if self.lr_scale != 1.0:
            lr_w, lr_h = self._lr_size(work_w, work_h)
            lr_info = (lr_w, lr_h)
            meta["lr_work_size"] = [int(lr_w), int(lr_h)]
            meta["lr_effective_scale"] = [
                float(lr_w) / float(work_w), float(lr_h) / float(work_h)]
            meta["lr_size_rule"] = "max(16,round(work*lr_scale)) capped at work"
            meta["lr_restore"] = (
                "rd_lr*(work_w/lr_w) -> _restore(INTER_LINEAR disp/scale, INTER_NEAREST mask)"
            )
            if self.right_matcher is not None:
                lr_l, lr_r, lr_w, lr_h = self._prepare_lr(work_l, work_r)

        if self.right_matcher is not None:
            if lr_info is not None:
                right_matcher, n_lr = self._ensure_lr_right_matcher(work_w, lr_info[0])
                meta["lr_num_disparities"] = int(n_lr)
                if right_matcher is not None:
                    raw_r = right_matcher.compute(lr_r, lr_l)
            else:
                raw_r = self.right_matcher.compute(work_r, work_l)

        if self.use_wls and raw_r is not None:
            try:
                wls = cv2.ximgproc.createDisparityWLSFilter(self.matcher)
                wls.setLambda(float(self.cfg.wls_lambda))
                wls.setSigmaColor(float(self.cfg.wls_sigma_color))
                raw_r_wls = raw_r
                if lr_info is not None:
                    # WLS 需要与左目/视差同分辨率、同单位的 right 引导图
                    raw_r_wls = self._right_raw_for_wls(
                        raw_r, work_w, work_h, lr_info[0]
                    )
                    meta["lr_wls_right"] = (
                        "INTER_NEAREST upsample to work then * (work_w/lr_w) -> int16"
                    )
                filtered = wls.filter(raw_l, work_l, None, raw_r_wls)
                if filtered is not None:
                    # OpenCV WLS 的整数输出（CV_16S 等）单位是 1/16 px；浮点输出按
                    # 像素单位处理。按输出 dtype 契约换算，不再用幅度上限猜单位。
                    if np.issubdtype(filtered.dtype, np.integer):
                        f = np.array(filtered, dtype=np.float32, copy=True)
                        f *= np.float32(1.0 / 16.0)
                        units = "1/16"
                    else:
                        f = np.array(filtered, dtype=np.float32, copy=True)
                        units = "px"
                    f[~np.isfinite(f)] = 0.0
                    max_disp = float(md + nd)
                    valid_small = (f > 0.0) & (f < max_disp)
                    if md > 0:
                        valid_small &= f >= float(md)
                    f[~valid_small] = 0.0
                    disp_small = f
                    meta["used_wls"] = True
                    meta["wls_units"] = units
            except cv2.error as exc:  # pragma: no cover - 依赖 contrib 行为
                meta["wls_error"] = str(exc)

        if self.postprocess == "median":
            disp_small, valid_small = median_filter_disparity(
                disp_small, valid_small, self.cfg.median_ksize
            )

        # 仅在 int16 快路径、未被 WLS/median 改写且无需 resize 时预清零并跳过
        # _restore 的重复校验；其余路径保持原有行为以避免改变插值/边界语义。
        work_shape = (geo.cw, geo.ch)
        if (
            raw_l_i16
            and not meta["used_wls"]
            and self.postprocess != "median"
            and disp_small.shape[::-1] == work_shape
        ):
            if not left_prezeroed:
                np.copyto(disp_small, 0.0, where=~valid_small)
            disp, valid = self._restore(
                disp_small, valid_small, geo, prevalidated=True
            )
        else:
            disp, valid = self._restore(disp_small, valid_small, geo)

        right_disp: Optional[np.ndarray] = None
        right_valid: Optional[np.ndarray] = None
        if raw_r is not None:
            # 右目参考视差为负值（匹配点在右侧），取绝对值方便比较
            raw_r_i16 = raw_r.dtype == np.int16
            right_prezeroed = False
            if raw_r_i16:
                if (
                    lr_info is None
                    and md == 0
                    and raw_r.flags.c_contiguous
                    and 0 < nd <= 2048
                ):
                    # md==0 且无 LR 降采样时右目有效区间是 raw_r ∈ [-16*nd+1, -1]。
                    # 按 uint16 位模式看，该区间恰为 ru > 65536-16*nd：一次无符号
                    # 比较即可替代 (raw_r<0)&(raw_r>-16*nd) 的两次比较+按位与；
                    # 同时把无效项直接清零，后续无需再按掩码写一遍全图。区间外的
                    # 位模式（raw_r>=0 或 raw_r<=-16*nd）全部落在 ru<=阈值一侧。
                    # 该推导要求正 int16（ru<=32767）也全落在无效侧，即
                    # 65536-16*nd >= 32768，等价于 nd<=2048；nd>2048 时正 raw
                    # 的一部分会越过阈值被误判有效，必须走下面的旧比较路径。
                    ru = raw_r.view(np.uint16)
                    invalid = ru <= np.uint16(65536 - 16 * nd)
                    rd = np.multiply(
                        raw_r, np.float32(-1.0 / 16.0), dtype=np.float32
                    )
                    np.copyto(rd, 0.0, where=invalid)
                    rv = np.logical_not(invalid, out=invalid)
                    right_prezeroed = True
                else:
                    rd = raw_r.astype(np.float32)
                    rd *= np.float32(-1.0 / 16.0)
            else:
                rd = np.negative(raw_r, dtype=np.float32)
                rd /= 16.0
            if not right_prezeroed:
                if lr_info is not None:
                    # raw_r 是 LR 图像素单位（1/16 px）；先乘 work_w/lr_w 换回 work
                    # 像素单位，再按与左目一致的 work 像素量程 num_disparities 判有效，
                    # 随后 _restore 走与左目完全相同的上采样/除 scale 路径还原到原图。
                    rd *= float(work_w) / float(lr_info[0])
                    rv = (raw_r < 0) & (rd > 0) & (rd < nd)
                elif raw_r_i16:
                    # raw_r<0 时 rd=-raw_r/16 恒 >0；正视差有效范围 [md, md+N)
                    # 对应 raw_r ∈ [-16*md, 0)（md<=0 时下界仍为 0），同时排除哨兵
                    # (-N-md)*16。
                    rv = (raw_r < 0) & (raw_r > -16 * (md + nd))
                    if md > 0:
                        rv &= raw_r <= -16 * md
                else:
                    rv = (raw_r < 0) & (rd > 0) & (rd < md + nd)
                    if md > 0:
                        rv &= rd >= float(md)
            if rd.shape[::-1] == work_shape:
                # 无 resize 时先清零无效值再走 prevalidated 快路径；有 resize 时
                # 由 _restore 先清零无效值再插值，避免负 raw 混入有效邻居。
                if not right_prezeroed:
                    np.copyto(rd, 0.0, where=~rv)
                right_disp, right_valid = self._restore(
                    rd, rv, geo, prevalidated=True
                )
            else:
                right_disp, right_valid = self._restore(rd, rv, geo)

        latency = (time.perf_counter() - t0) * 1000.0
        meta["num_disparities"] = self.cfg.num_disparities
        meta["postprocess"] = self.postprocess
        if self.postprocess == "wls":
            if _HAS_XIMGPROC:
                meta["wls_params"] = {
                    "lambda": float(self.cfg.wls_lambda),
                    "sigma_color": float(self.cfg.wls_sigma_color),
                }
            else:
                meta["wls_unavailable"] = True
        return DisparityResult(
            disp=disp,
            valid=valid,
            source="sgbm",
            latency_ms=latency,
            right_disp=right_disp,
            right_valid=right_valid,
            meta=meta,
        )


def build_sgbm(cfg: SgbmConfig, use_wls: bool = False) -> SGBMMatcher:
    return SGBMMatcher(cfg, compute_right=True, use_wls=use_wls)
