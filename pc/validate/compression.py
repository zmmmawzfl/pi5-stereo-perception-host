"""压缩伪影量化：无损 vs JPEG vs H.264，对 SGBM 结果的影响。

验收口径（阶段一）：
  * 有效视差像素数变化；
  * 弱纹理区视差误差；
  * 物体质心深度偏移（有真值掩码时）；
  * 深度偏移 < 基线 1~2% 才认为压缩流可用于测距。
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from pc.calib.calibrate import CalibrationResult
from pc.fuse.router import FuseRouter
from pc.stereo.sgbm import SGBMMatcher
from shared.config import SgbmConfig
from shared.stats import abs_error_stats, summarize


@dataclass
class CompressionSetting:
    name: str
    kind: str  # "raw" | "jpeg" | "h264"
    quality: int = 90
    bitrate_kbps: int = 2500


def _validate_frame(img: np.ndarray, where: str) -> Tuple[int, int]:
    if not isinstance(img, np.ndarray):
        raise TypeError(f"{where} 必须是 numpy 数组")
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"{where} 必须是 HxWx3 BGR 图像，实际 shape={img.shape}")
    if img.dtype != np.uint8:
        raise ValueError(f"{where} 必须是 uint8，实际 dtype={img.dtype}")
    h, w = img.shape[:2]
    if h <= 0 or w <= 0:
        raise ValueError(f"{where} 尺寸必须为正，实际 shape={img.shape}")
    return int(h), int(w)


def _validate_frames(frames: Sequence[np.ndarray], label: str) -> Tuple[int, int]:
    if len(frames) == 0:
        raise ValueError(f"{label} 不能为空")
    h, w = _validate_frame(frames[0], f"{label}[0]")
    for i, img in enumerate(frames[1:], start=1):
        hi, wi = _validate_frame(img, f"{label}[{i}]")
        if (hi, wi) != (h, w):
            raise ValueError(
                f"{label} 各帧尺寸必须一致: [0]={w}x{h}, [{i}]={wi}x{hi}"
            )
    return h, w


def jpeg_roundtrip(frames: Sequence[np.ndarray], quality: int) -> Tuple[List[np.ndarray], int]:
    _validate_frames(frames, "JPEG 帧")
    if not 0 <= int(quality) <= 100:
        raise ValueError(f"JPEG quality 必须在 0..100，实际 {quality}")
    out: List[np.ndarray] = []
    total = 0
    for img in frames:
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
        if not ok:
            raise RuntimeError("JPEG 编码失败")
        total += len(buf)
        dec = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if dec is None:
            raise RuntimeError("JPEG 解码失败: cv2.imdecode 返回 None")
        out.append(dec)
    return out, total


def h264_roundtrip(
    frames: Sequence[np.ndarray],
    fps: int,
    bitrate_kbps: int,
    keyint: int = 30,
) -> Tuple[List[np.ndarray], int]:
    """用 ffmpeg libx264 编码再解码，返回帧与码流字节数。"""
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("未找到 ffmpeg，无法做 H.264 量化（apt install ffmpeg）")
    if len(frames) < 2:
        raise ValueError("H.264 对照至少需要 2 帧")
    if not (isinstance(fps, (int, float)) and fps > 0 and np.isfinite(fps)):
        raise ValueError(f"fps 必须为正有限数，实际 {fps}")
    if not (isinstance(bitrate_kbps, (int, float)) and bitrate_kbps > 0 and np.isfinite(bitrate_kbps)):
        raise ValueError(f"bitrate_kbps 必须为正有限数，实际 {bitrate_kbps}")
    if not (isinstance(keyint, int) and keyint > 0):
        raise ValueError(f"keyint 必须为正整数，实际 {keyint}")
    h, w = _validate_frames(frames, "H.264 帧")
    timeout_s = max(30.0, min(300.0, 10.0 + len(frames) * 0.5))

    def _run(cmd: List[str], what: str) -> None:
        try:
            subprocess.run(cmd, check=True, timeout=timeout_s)
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(f"{what}超时（>{timeout_s:.0f}s）") from exc
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f"{what}失败，退出码 {exc.returncode}") from exc
        except OSError as exc:
            raise RuntimeError(f"{what}无法执行 ffmpeg: {exc}") from exc

    with tempfile.TemporaryDirectory(prefix="sd_h264_") as tmp:
        tmp_path = Path(tmp)
        in_raw = tmp_path / "in.raw"
        mp4 = tmp_path / "out.mp4"
        out_raw = tmp_path / "out.raw"
        with open(in_raw, "wb") as fh:
            for img in frames:
                fh.write(np.ascontiguousarray(img).tobytes())
        cmd_enc = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
            "-r", str(fps), "-i", str(in_raw),
            "-c:v", "libx264", "-preset", "veryfast", "-tune", "zerolatency",
            "-b:v", f"{int(bitrate_kbps)}k", "-g", str(keyint), "-bf", "0",
            "-pix_fmt", "yuv420p", str(mp4),
        ]
        _run(cmd_enc, "H.264 编码")
        cmd_dec = [
            "ffmpeg", "-y", "-loglevel", "error", "-i", str(mp4),
            "-f", "rawvideo", "-pix_fmt", "bgr24", str(out_raw),
        ]
        _run(cmd_dec, "H.264 解码")
        arr = np.fromfile(out_raw, dtype=np.uint8)
        n = len(frames)
        if arr.size != n * h * w * 3:
            raise RuntimeError(f"解码帧数不符: {arr.size} != {n * h * w * 3}")
        decoded = [arr[i * h * w * 3 : (i + 1) * h * w * 3].reshape(h, w, 3) for i in range(n)]
        size = mp4.stat().st_size
    return decoded, size


def _stack_frames(frames: Sequence[np.ndarray]) -> np.ndarray:
    return np.stack(frames, axis=0)


def benchmark_compression(
    left_frames: Sequence[np.ndarray],
    right_frames: Sequence[np.ndarray],
    calib: CalibrationResult,
    sgbm_cfg: SgbmConfig,
    fps: int = 30,
    object_masks: Optional[Sequence[Dict[str, Any]]] = None,
    settings: Optional[Sequence[CompressionSetting]] = None,
    texture_threshold: Optional[float] = None,
) -> Dict[str, Any]:
    if len(left_frames) != len(right_frames) or len(left_frames) < 2:
        raise ValueError("左右帧数量必须一致且不少于 2")
    h, w = _validate_frames(left_frames, "左帧")
    rh, rw = _validate_frames(right_frames, "右帧")
    if (rh, rw) != (h, w):
        raise ValueError(f"左右帧尺寸必须一致: 左={w}x{h}, 右={rw}x{rh}")
    if not (isinstance(fps, (int, float)) and fps > 0 and np.isfinite(fps)):
        raise ValueError(f"fps 必须为正有限数，实际 {fps}")
    settings = list(
        settings
        or [
            CompressionSetting("raw", "raw"),
            CompressionSetting("jpeg_q95", "jpeg", quality=95),
            CompressionSetting("jpeg_q80", "jpeg", quality=80),
            CompressionSetting("h264_2500k", "h264", bitrate_kbps=2500),
            CompressionSetting("h264_800k", "h264", bitrate_kbps=800),
        ]
    )
    for setting in settings:
        if not isinstance(setting, CompressionSetting):
            raise TypeError(f"settings 元素必须是 CompressionSetting，实际 {type(setting)!r}")
        if setting.kind not in ("raw", "jpeg", "h264"):
            raise ValueError(f"未知压缩类型: {setting.kind}")
        if setting.kind == "jpeg" and not 0 <= int(setting.quality) <= 100:
            raise ValueError(f"JPEG quality 必须在 0..100，实际 {setting.quality}")
        if setting.kind == "h264" and not (
            isinstance(setting.bitrate_kbps, (int, float))
            and setting.bitrate_kbps > 0
            and np.isfinite(setting.bitrate_kbps)
        ):
            raise ValueError(f"bitrate_kbps 必须为正有限数，实际 {setting.bitrate_kbps}")
    thr = float(texture_threshold if texture_threshold is not None else sgbm_cfg.texture_threshold)
    if not np.isfinite(thr):
        raise ValueError(f"texture_threshold 必须为有限数，实际 {thr}")
    router = FuseRouter(lr_max_diff=sgbm_cfg.lr_max_diff, texture_threshold=thr)
    matcher = SGBMMatcher(sgbm_cfg)
    n = len(left_frames)
    mask_items: List[Tuple[str, np.ndarray]] = []
    if object_masks:
        for i, m in enumerate(object_masks):
            if not isinstance(m, dict) or "name" not in m or "mask" not in m:
                raise ValueError(f"object_masks[{i}] 必须包含 name 与 mask")
            mask = np.asarray(m["mask"])
            if mask.shape != (h, w):
                raise ValueError(
                    f"object_masks[{i}].mask 尺寸 {mask.shape} 与帧 {(h, w)} 不一致"
                )
            mask_items.append((str(m["name"]), mask.astype(bool, copy=False)))

    # 无损参考
    ref_fused = []
    ref_sgbm = []
    ref_texture = []
    for i in range(n):
        res = matcher.compute(left_frames[i], right_frames[i])
        ref_sgbm.append(res)
        fused = router.fuse(res, None, left_frames[i])
        ref_fused.append(fused)
        gray = cv2.cvtColor(left_frames[i], cv2.COLOR_BGR2GRAY)
        ref_texture.append(router.texture_score(gray))
    ref_valid_px = float(np.mean([f.valid.sum() for f in ref_fused]))
    ref_coverage = float(np.mean([f.coverage for f in ref_fused]))

    # 每个物体的参考深度中位数（用于把"深度偏移"换算成相对误差）
    ref_object_depth: Dict[str, float] = {}
    if mask_items:
        for name, mask in mask_items:
            zs = []
            for f in ref_fused:
                sel = mask & f.valid & np.isfinite(f.disp) & (f.disp > 0)
                if int(sel.sum()) >= 20:
                    zs.append(float(np.median(calib.focal_px * calib.baseline_m / f.disp[sel])))
            if zs:
                ref_object_depth[name] = float(np.median(zs))

    results: List[Dict[str, Any]] = []
    for setting in settings:
        if setting.kind == "raw":
            left_dec, right_dec = list(left_frames), list(right_frames)
            bytes_total = sum(int(img.nbytes) for img in left_frames) + sum(
                int(img.nbytes) for img in right_frames
            )
        elif setting.kind == "jpeg":
            left_dec, sz_l = jpeg_roundtrip(left_frames, setting.quality)
            right_dec, sz_r = jpeg_roundtrip(right_frames, setting.quality)
            bytes_total = sz_l + sz_r
        elif setting.kind == "h264":
            left_dec, sz_l = h264_roundtrip(left_frames, fps, setting.bitrate_kbps)
            right_dec, sz_r = h264_roundtrip(right_frames, fps, setting.bitrate_kbps)
            bytes_total = sz_l + sz_r
        else:
            raise ValueError(f"未知压缩类型: {setting.kind}")

        disp_errs: List[np.ndarray] = []
        weak_errs: List[np.ndarray] = []
        valid_counts: List[int] = []
        object_shifts: Dict[str, List[float]] = {}
        for name, _mask in mask_items:
            object_shifts[name] = []

        for i in range(n):
            res = matcher.compute(left_dec[i], right_dec[i])
            fused = router.fuse(res, None, left_dec[i])
            valid_counts.append(int(fused.valid.sum()))
            # 视差误差用原始 SGBM 有效区（不经纹理门限），否则弱纹理区永远没有样本
            common = res.valid & ref_sgbm[i].valid
            if np.any(common):
                err = np.abs(res.disp[common] - ref_sgbm[i].disp[common])
                disp_errs.append(err)
                weak = common & (ref_texture[i] < thr)
                if np.any(weak):
                    weak_errs.append(np.abs(res.disp[weak] - ref_sgbm[i].disp[weak]))
            if object_masks:
                for name, mask in mask_items:
                    both = (
                        mask
                        & fused.valid
                        & ref_fused[i].valid
                        & np.isfinite(fused.disp)
                        & (fused.disp > 0)
                        & np.isfinite(ref_fused[i].disp)
                        & (ref_fused[i].disp > 0)
                    )
                    if int(both.sum()) >= 20:
                        z1 = calib.focal_px * calib.baseline_m / fused.disp[both]
                        z2 = calib.focal_px * calib.baseline_m / ref_fused[i].disp[both]
                        object_shifts[name].append(float(np.median(z1) - np.median(z2)))

        all_err = np.concatenate(disp_errs) if disp_errs else np.array([])
        all_weak = np.concatenate(weak_errs) if weak_errs else np.array([])
        entry: Dict[str, Any] = {
            "name": setting.name,
            "kind": setting.kind,
            "param": setting.quality if setting.kind == "jpeg" else setting.bitrate_kbps,
            "frames": n,
            "bytes_per_pair": int(bytes_total / n),
            "bitrate_mbps": float(bytes_total * 8 / n * fps / 1e6),
            "valid_px_mean": float(np.mean(valid_counts)),
            "valid_ratio_vs_ref": float(np.mean(valid_counts) / max(ref_valid_px, 1e-6)),
            "coverage_mean": float(np.mean(valid_counts) / ref_fused[0].disp.size),
            "disp_err": abs_error_stats(all_err.tolist()) if all_err.size else {"n": 0},
            "weak_texture_err": abs_error_stats(all_weak.tolist()) if all_weak.size else {"n": 0},
            "object_depth_shift_m": {
                k: (summarize(v) if v else {"n": 0}) for k, v in object_shifts.items()
            },
            "object_depth_shift_rel": {
                k: (
                    abs(summarize(v)["median"]) / max(ref_object_depth.get(k, 1e-9), 1e-9)
                    if v
                    else None
                )
                for k, v in object_shifts.items()
            },
            "ref_object_depth_m": ref_object_depth,
        }
        results.append(entry)
        print(
            f"[compression] {setting.name}: valid={entry['valid_ratio_vs_ref']:.3f} "
            f"disp_med={entry['disp_err'].get('median')} px "
            f"({entry['bitrate_mbps']:.2f} Mbps)"
        )

    return {
        "reference": {
            "valid_px_mean": ref_valid_px,
            "coverage_mean": ref_coverage,
            "texture_threshold": thr,
        },
        "settings": results,
        "frames": n,
        "fps": fps,
        "object_masks": [name for name, _mask in mask_items] if object_masks else [],
    }


def write_compression_json(path: str | Path, result: Dict[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(result, ensure_ascii=False, indent=2)
    tmp_name: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", dir=str(p.parent),
            prefix=f".{p.name}.", suffix=".tmp", delete=False,
        ) as fh:
            tmp_name = fh.name
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, p)
        tmp_name = None
    finally:
        if tmp_name is not None:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
