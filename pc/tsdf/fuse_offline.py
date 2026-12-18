"""离线 TSDF 融合（延伸项，需要 Open3D）。

先决条件（阶段四开始前必须确认）：
  * 位姿来源：转台/机械臂（可信）还是手持 VO（漂移不可控）；
  * 深度图已按同一标定换算成米，且与彩色图对齐。

本模块不生成位姿，也不猜位姿。没有位姿就不要融合——用错误的位姿做 TSDF
只会得到一团看似平滑的垃圾。
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import numpy as np


class TSDFUnavailable(RuntimeError):
    pass


def _require_open3d():
    try:
        import open3d as o3d
    except ImportError as exc:
        raise TSDFUnavailable(
            "缺少 open3d：pip install open3d（PC 端，Python 3.10 环境）"
        ) from exc
    return o3d


def fuse_sequence(
    color_paths: Sequence[str],
    depth_paths: Sequence[str],
    poses_c2w: np.ndarray,
    calib,
    out_mesh: str,
    voxel_m: float = 0.01,
    sdf_trunc_m: float = 0.04,
    depth_scale: float = 1000.0,
    depth_trunc_m: float = 3.0,
) -> Dict[str, Any]:
    """融合彩色图 + 16 位深度图序列，输出三角网格。

    poses_c2w: (N,4,4) 相机到世界变换；depth 图为 uint16 毫米（或按 depth_scale）。
    """
    if len(color_paths) != len(depth_paths) or len(color_paths) != len(poses_c2w):
        raise ValueError("彩色图/深度图/位姿数量必须一致")
    n = len(color_paths)
    if n == 0:
        raise ValueError("至少需要一帧彩色图/深度图/位姿")
    for name, value in (
        ("voxel_m", voxel_m), ("sdf_trunc_m", sdf_trunc_m),
        ("depth_scale", depth_scale), ("depth_trunc_m", depth_trunc_m),
    ):
        try:
            fv = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} 需为正有限值，当前 {value!r}") from exc
        if not np.isfinite(fv) or fv <= 0.0:
            raise ValueError(f"{name} 需为正有限值，当前 {value!r}")
    poses = np.asarray(poses_c2w, dtype=float)
    if poses.ndim != 3 or poses.shape != (n, 4, 4):
        raise ValueError(f"poses_c2w 形状应为 ({n},4,4)，得到 {poses.shape}")
    if not np.isfinite(poses).all():
        raise ValueError("poses_c2w 含 NaN/Inf")
    inv_poses = np.empty_like(poses)
    for i, pose in enumerate(poses):
        try:
            inv_poses[i] = np.linalg.inv(pose)
        except np.linalg.LinAlgError as exc:
            raise ValueError(f"第 {i} 个 poses_c2w 不可逆") from exc
    try:
        image_size = tuple(int(v) for v in calib.image_size)
        p1 = np.asarray(calib.P1, dtype=float)
    except (AttributeError, TypeError, ValueError) as exc:
        raise ValueError("calib 需要有效的 image_size 与 P1") from exc
    if len(image_size) != 2 or image_size[0] <= 0 or image_size[1] <= 0:
        raise ValueError(f"calib.image_size 非法: {image_size}")
    if p1.shape != (3, 4) or not np.isfinite(p1).all():
        raise ValueError("calib.P1 需为有限的 3x4 矩阵")

    o3d = _require_open3d()
    intrinsic = o3d.camera.PinholeCameraIntrinsic(
        int(image_size[0]), int(image_size[1]),
        float(p1[0, 0]), float(p1[1, 1]),
        float(p1[0, 2]), float(p1[1, 2]),
    )
    volume = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=float(voxel_m),
        sdf_trunc=float(sdf_trunc_m),
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
    )
    t0 = time.perf_counter()
    for i, (cpath, dpath, inv_pose) in enumerate(zip(color_paths, depth_paths, inv_poses)):
        color = o3d.io.read_image(str(cpath))
        depth = o3d.io.read_image(str(dpath))
        try:
            cw, ch = int(color.width), int(color.height)
            dw, dh = int(depth.width), int(depth.height)
        except (AttributeError, TypeError, ValueError) as exc:
            raise ValueError(f"第 {i} 帧图像读取结果异常: {cpath} / {dpath}") from exc
        if cw <= 0 or ch <= 0 or dw <= 0 or dh <= 0:
            raise ValueError(f"第 {i} 帧图像为空或读取失败: {cpath} / {dpath}")
        if (cw, ch) != (dw, dh):
            raise ValueError(
                f"第 {i} 帧彩色/深度尺寸不一致: {cw}x{ch} vs {dw}x{dh}（{cpath} / {dpath}）"
            )
        if (cw, ch) != image_size:
            raise ValueError(
                f"第 {i} 帧图像尺寸 {cw}x{ch} 与 calib.image_size {image_size[0]}x{image_size[1]} 不一致"
            )
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            color, depth, depth_scale=float(depth_scale), depth_trunc=float(depth_trunc_m),
            convert_rgb_to_intensity=False,
        )
        volume.integrate(rgbd, intrinsic, inv_pose)
    integrate_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    mesh = volume.extract_triangle_mesh()
    extract_s = time.perf_counter() - t1
    mesh.compute_vertex_normals()
    out = Path(out_mesh)
    out.parent.mkdir(parents=True, exist_ok=True)
    o3d.io.write_triangle_mesh(str(out), mesh)

    stats = {
        "frames": len(color_paths),
        "integrate_s": integrate_s,
        "integrate_fps": len(color_paths) / integrate_s if integrate_s > 0 else None,
        "extract_s": extract_s,
        "extract_fps_equivalent": 1.0 / extract_s if extract_s > 0 else None,
        "vertices": int(len(mesh.vertices)),
        "triangles": int(len(mesh.triangles)),
        "voxel_m": voxel_m,
        "sdf_trunc_m": sdf_trunc_m,
        "out": str(out),
    }
    out.with_suffix(".json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    return stats


def load_poses(path: str) -> np.ndarray:
    p = Path(path)
    if p.suffix == ".npy":
        poses = np.load(p)
    elif p.suffix == ".json":
        poses = np.asarray(json.loads(p.read_text(encoding="utf-8")), dtype=float)
    else:
        raise ValueError("位姿文件只支持 .npy / .json（N,4,4）")
    if poses.ndim != 3 or poses.shape[1:] != (4, 4):
        raise ValueError(f"位姿形状应为 (N,4,4)，得到 {poses.shape}")
    if not np.isfinite(poses).all():
        raise ValueError("位姿含 NaN/Inf")
    return poses
