"""学习型匹配器的延迟加载适配器。

阶段三要用 Fast-FoundationStereo 先实测；HITNet 作为超延迟预算时的备选。
模型与 GPU 都不在当前机器上，所以这里：
  * 定义与 SGBM 完全一致的接口；
  * 在缺模型/缺运行时时**明确报错**，绝不悄悄退回 SGBM 冒充补全；
  * ONNX 路径支持 CoreML EP（macOS 原生）与 CUDA EP（Linux/NVIDIA）；
  * TensorRT 只在 Linux/NVIDIA 上启用，Docker 容器内没有 GPU。
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

from pc.runtime import select_onnx_providers
from shared.config import SgbmConfig

from .base import DisparityResult


class LearnedMatcherUnavailable(RuntimeError):
    pass


def _validate_input_size(size: object) -> Optional[Tuple[int, int]]:
    """校验 (width, height)；None 表示使用输入图原尺寸。"""
    if size is None:
        return None
    try:
        vals = tuple(size)  # type: ignore[arg-type]
    except TypeError as exc:
        raise ValueError("input_size 需为 (width, height) 正整数对") from exc
    if len(vals) != 2:
        raise ValueError("input_size 需为 (width, height) 正整数对")
    out = []
    for value in vals:
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or int(value) <= 0:
            raise ValueError("input_size 需为 (width, height) 正整数对")
        out.append(int(value))
    return (out[0], out[1])


def _unpack_disparity_output(out: np.ndarray) -> np.ndarray:
    """严格解包模型输出：只接受明确约定的 NCHW/CHW 布局，拒绝 channel-last 错位。"""
    arr = np.asarray(out)
    if arr.ndim == 2:
        return arr
    if arr.ndim == 3 and arr.shape[0] == 1:
        return arr[0]
    if arr.ndim == 4 and arr.shape[0] in (1, 2) and arr.shape[1] == 1:
        # 兼容 (1,1,H,W) 与双路输出 (2,1,H,W)（旧实现取 [0] 分支）。
        return arr[0, 0]
    raise LearnedMatcherUnavailable(
        f"模型输出维度异常: {arr.shape}（仅支持 (H,W)/(1,H,W)/(1,1,H,W)/(2,1,H,W)，"
        "拒绝 HWC 等非约定布局）"
    )


class OnnxDisparityMatcher:
    """通用 ONNX 视差模型适配器（输出单通道视差图）。

    约定：模型输入为 1x3xHxW float32，0~255 均值方差归一（按导出脚本配置）；
    输出为 1x1xHxW 视差（像素），无效点 <=0。若模型输出分辨率不同，视差按
    宽度比缩放回原图。
    """

    name = "learned_onnx"

    def __init__(
        self,
        model_path: str,
        input_size: Optional[Tuple[int, int]] = None,
        max_disp: float = 192.0,
        input_mode: str = "batch",
        provider: str = "auto",
        mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
        std: Tuple[float, float, float] = (0.229, 0.224, 0.225),
    ) -> None:
        size = _validate_input_size(input_size)
        if not (isinstance(max_disp, (int, float, np.integer, np.floating))
                and not isinstance(max_disp, bool)
                and np.isfinite(max_disp) and float(max_disp) > 0.0):
            raise ValueError("max_disp 需为有限正数")
        if input_mode not in ("batch", "concat"):
            raise ValueError("input_mode 必须是 batch 或 concat")
        mean_a = np.asarray(mean, np.float32).reshape(-1)
        std_a = np.asarray(std, np.float32).reshape(-1)
        if (mean_a.shape != (3,) or std_a.shape != (3,)
                or not np.all(np.isfinite(mean_a)) or not np.all(np.isfinite(std_a))
                or np.any(std_a == 0.0)):
            raise ValueError("mean/std 需为 3 个有限数且 std 非零")
        try:
            import onnxruntime as ort
        except ImportError as exc:  # pragma: no cover - 依赖环境
            raise LearnedMatcherUnavailable(
                "缺少 onnxruntime：macOS 用 pip install onnxruntime；Linux/NVIDIA 用 onnxruntime-gpu"
            ) from exc
        p = Path(model_path)
        if not p.exists():
            raise LearnedMatcherUnavailable(f"模型不存在: {p}")
        try:
            providers = select_onnx_providers(provider, ort.get_available_providers())
        except RuntimeError as exc:
            raise LearnedMatcherUnavailable(str(exc)) from exc
        try:
            self.session = ort.InferenceSession(str(p), providers=providers)
        except Exception as exc:  # noqa: BLE001 - 把 provider 失败变成可读错误
            raise LearnedMatcherUnavailable(
                f"无法用 providers={providers} 创建 ONNX session：{exc}；"
                "CoreML EP 对动态 shape/算子支持有限，可先用 learned_provider=cpu 做正确性对照"
            ) from exc
        self.input_name = self.session.get_inputs()[0].name
        self.input_size = size
        self.max_disp = float(max_disp)
        self.input_mode = input_mode
        self.mean = mean_a.reshape(1, 1, 3)
        self.std = std_a.reshape(1, 1, 3)

    def compute(self, left_bgr: np.ndarray, right_bgr: np.ndarray) -> DisparityResult:
        t0 = time.perf_counter()
        if left_bgr.ndim != 3 or right_bgr.ndim != 3 or left_bgr.shape[2] != 3 or right_bgr.shape[2] != 3:
            raise ValueError("learned 输入需为 BGR 三通道图像")
        if left_bgr.shape[:2] != right_bgr.shape[:2]:
            raise ValueError(f"左右图尺寸不一致: {left_bgr.shape[:2]} vs {right_bgr.shape[:2]}")
        if left_bgr.dtype != np.uint8 or right_bgr.dtype != np.uint8:
            raise ValueError("learned 输入需为 uint8 图像（内部按 /255 归一化）")
        h, w = left_bgr.shape[:2]
        # input_size 契约为 (width, height)，与 cv2.resize 的 (w, h) 顺序一致。
        in_w, in_h = self.input_size if self.input_size else (w, h)
        left = cv2.resize(left_bgr, (in_w, in_h), interpolation=cv2.INTER_AREA)
        right = cv2.resize(right_bgr, (in_w, in_h), interpolation=cv2.INTER_AREA)
        # BGR->RGB, 归一化, NCHW
        l = (left[:, :, ::-1].astype(np.float32) / 255.0 - self.mean) / self.std
        r = (right[:, :, ::-1].astype(np.float32) / 255.0 - self.mean) / self.std
        l = l.transpose(2, 0, 1)
        r = r.transpose(2, 0, 1)
        if self.input_mode == "concat":
            batch = np.concatenate([l, r], axis=0)[None]
        else:
            batch = np.stack([l, r], axis=0)
        out = np.asarray(self.session.run(None, {self.input_name: batch})[0])
        pred = np.asarray(_unpack_disparity_output(out), dtype=np.float32)
        if pred.ndim != 2 or pred.shape[0] <= 0 or pred.shape[1] <= 0:
            raise LearnedMatcherUnavailable(f"模型输出维度异常: {out.shape}")
        out_h, out_w = int(pred.shape[0]), int(pred.shape[1])
        pred = cv2.resize(pred, (w, h), interpolation=cv2.INTER_LINEAR)
        # 视差按模型输出宽度缩放回原图，而不是按输入宽度 in_w。
        pred = pred * (w / float(out_w))
        valid = np.isfinite(pred) & (pred > 0) & (pred < self.max_disp)
        disp = np.where(valid, pred, 0.0).astype(np.float32)
        return DisparityResult(
            disp=disp,
            valid=valid,
            source="learned",
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            meta={
                "backend": "onnx",
                "input_size": [in_w, in_h],
                "output_size": [out_w, out_h],
                "input_mode": self.input_mode,
                "providers": self.session.get_providers(),
            },
        )


class TensorRTDisparityMatcher:
    """TensorRT 引擎适配器（通过 polygraphy / tensorrt Python API 加载）。

    这里只做显存与延迟的常规调用封装；具体引擎由
    docs/SCOPE.md 的后续阶段说明生成；当前仓库没有可用的导出脚本。
    """

    name = "learned_tensorrt"

    def __init__(self, engine_path: str, input_size: Tuple[int, int], max_disp: float = 192.0) -> None:
        try:
            import tensorrt as trt  # noqa: F401
            import pycuda.driver as cuda  # noqa: F401
            import pycuda.autoinit  # noqa: F401
        except ImportError as exc:  # pragma: no cover - 依赖环境
            raise LearnedMatcherUnavailable(
                "缺少 tensorrt/pycuda：阶段三需在 PC（NVIDIA GPU、TensorRT 10.x）上运行"
            ) from exc
        p = Path(engine_path)
        if not p.exists():
            raise LearnedMatcherUnavailable(f"引擎不存在: {p}")
        raise LearnedMatcherUnavailable(
            "TensorRT 推理封装需要在目标 PC 上按 docs/SCOPE.md 的路线完成精度/延迟验收后启用；"
            "当前仓库默认走 ONNX 路径，避免在无 GPU 环境伪造延迟数据。"
        )


def build_learned_matcher(cfg: SgbmConfig) -> Optional[object]:
    """按配置构建学习型匹配器；未配置则返回 None。"""
    backend = (cfg.learned_backend or "none").lower()
    if backend in ("none", ""):
        return None
    if backend == "onnx":
        size = None
        if cfg.learned_input_size:
            raw = str(cfg.learned_input_size).strip().lower().replace(" ", "")
            parts = raw.split("x")
            if len(parts) != 2:
                raise ValueError(
                    f"learned_input_size 需为 WxH（例如 640x480），收到 {cfg.learned_input_size!r}"
                )
            try:
                w_s, h_s = int(parts[0]), int(parts[1])
            except ValueError as exc:
                raise ValueError(
                    f"learned_input_size 需为 WxH（例如 640x480），收到 {cfg.learned_input_size!r}"
                ) from exc
            size = _validate_input_size((w_s, h_s))
        return OnnxDisparityMatcher(
            cfg.learned_model,
            input_size=size,
            max_disp=float(cfg.num_disparities),
            input_mode=cfg.learned_input_mode,
            provider=cfg.learned_provider,
        )
    if backend in ("tensorrt", "trt"):
        raise LearnedMatcherUnavailable(
            "TensorRT 后端需要目标 PC 的引擎文件；请先用 --learned-backend onnx 做精度对照，"
            "再按 docs/SCOPE.md 的后续阶段在目标机导出并验收 FP16 引擎。"
        )
    raise ValueError(f"未知 learned_backend: {cfg.learned_backend}")
