"""点云路径基准：真实回放帧上分别计时建云/剔除/框内点云并记录逐位指纹。"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import struct
import sys
import time
from dataclasses import fields, is_dataclass
from itertools import islice
from pathlib import Path

import cv2
import numpy as np
import yaml

from pc.calib.calibrate import CalibrationResult
from pc.depth.pointcloud import cloud_from_result, exclude_points_in_boxes, points_in_bbox
from pc.pipeline import build_pipeline
from shared.config import config_to_dict, load_config
from shared.recording import PairReplay


def _snapshot(value):
    """只用于 check 的紧凑指纹；数组保留 dtype/shape/逐字节 sha256。"""
    if isinstance(value, np.ndarray):
        dtype, shape = value.dtype.str, list(value.shape)
        digest = hashlib.sha256(json.dumps([dtype, shape]).encode("ascii") + b"\0")
        digest.update(value.tobytes(order="C"))
        return {"dtype": dtype, "shape": shape, "sha256": digest.hexdigest()}
    if isinstance(value, np.generic):
        return _snapshot(np.asarray(value))
    if is_dataclass(value):
        return {f.name: _snapshot(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, dict):
        return {k: _snapshot(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_snapshot(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return {"float64_bits": struct.pack(">d", value).hex()}
    return value


def _summary(ms):
    p50, p95 = np.percentile(ms, [50, 95])
    return {"count": len(ms), "p50": float(p50), "p95": float(p95), "mean": float(np.mean(ms))}


def _boxes(result, w, h):
    """确定性的框来源：优先对象 bbox，其次检测 bbox，最后退化为整幅中心框。"""
    objs = [tuple(float(v) for v in o.bbox_2d) for o in result.objects]
    if objs:
        return objs
    dets = [tuple(float(v) for v in d.bbox_xyxy) for d in result.detections]
    if dets:
        return dets
    return [(0.25 * w, 0.25 * h, 0.75 * w, 0.75 * h)]


def _run_frame(cfg, calib, result, *, collect=False):
    """执行一帧的三段点云工作，返回各段耗时（ms）与可选输出。"""
    pc = cfg.pointcloud
    h, w = result.fused.disp.shape
    boxes = _boxes(result, w, h)
    points = colors = None
    t = time.perf_counter()
    points, colors = cloud_from_result(
        result, calib, stride=pc.stride, max_depth_m=pc.max_depth_m, voxel_size_m=pc.voxel_size_m,
    )
    cloud_ms = (time.perf_counter() - t) * 1000.0
    t = time.perf_counter()
    ex_pts, ex_cols = exclude_points_in_boxes(
        points, colors, calib, boxes, pc.obstacle_box_margin_px,
    )
    exclude_ms = (time.perf_counter() - t) * 1000.0
    t = time.perf_counter()
    obj_results = []
    stride = max(1, int(pc.object_cloud_stride))
    for box in boxes:
        obj_results.append(points_in_bbox(
            result.rectified_left, result.fused, calib, box,
            stride=stride, max_depth_m=pc.max_depth_m,
        ))
    bbox_ms = (time.perf_counter() - t) * 1000.0
    timings = {"cloud": cloud_ms, "exclude": exclude_ms, "bbox": bbox_ms}
    if not collect:
        return timings, None
    snap = {
        "cloud": {"xyz": _snapshot(points), "bgr": _snapshot(colors)},
        "exclude": {"xyz": _snapshot(ex_pts), "bgr": _snapshot(ex_cols)},
        "bbox": [{"xyz": _snapshot(p), "bgr": _snapshot(c)} for p, c in obj_results],
        "boxes": [_snapshot(list(b)) for b in boxes],
    }
    return timings, snap


def _build_results(cfg, calib, pairs):
    pipe = build_pipeline(cfg, calib)
    out = []
    for rec, left, right in pairs:
        out.append((rec, pipe.process(left, right)))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--replay-root", type=Path, required=True, help="含 pairs.jsonl 的录制目录")
    ap.add_argument("--calib", type=Path, required=True, help="与回放图像对应的标定 NPZ")
    ap.add_argument("--config", type=Path, required=True, help="处理管线 YAML/JSON 配置")
    ap.add_argument("--max-pairs", type=int, default=8, help="最多预加载的帧对数（不补帧）")
    ap.add_argument("--warmup", type=int, default=2, help="不计时的预热帧数")
    ap.add_argument("--repeats", type=int, default=3, help="完整帧序列的计时次数")
    ap.add_argument("--opencv-threads", type=int, default=None, help="仅此进程设置 OpenCV 线程数")
    ap.add_argument("--samples", action="store_true", help="在 timing 中输出逐帧样本供 A/B 配对统计")
    ap.add_argument("--out", type=Path, required=True, help="写入 JSON 报告")
    args = ap.parse_args(argv)
    if args.max_pairs < 1 or args.warmup < 0 or args.repeats < 1:
        ap.error("--max-pairs 和 --repeats 必须 >=1，--warmup 必须 >=0")
    if args.opencv_threads is not None and args.opencv_threads < 1:
        ap.error("--opencv-threads 必须 >=1")
    if args.out.resolve() in {p.resolve() for p in (args.calib, args.config)}:
        ap.error("--out 不能覆盖配置或标定")
    if str(args.out).strip() in ("", "."):
        ap.error("--out 不能为空或当前目录")
    try:
        cfg = load_config(args.config)
        calib = CalibrationResult.load(args.calib)
        pairs = list(islice(PairReplay(args.replay_root), args.max_pairs))
    except (OSError, ValueError, KeyError, yaml.YAMLError) as exc:
        ap.error(f"加载输入失败: {exc}")
    if not pairs:
        ap.error("回放没有帧对")
    previous_threads = cv2.getNumThreads()
    if args.opencv_threads is not None:
        cv2.setNumThreads(args.opencv_threads)
    try:
        results = _build_results(cfg, calib, pairs)
        for i in range(args.warmup):
            _run_frame(cfg, calib, results[i % len(results)][1])
        wall = []
        stages = {"cloud": [], "exclude": [], "bbox": []}
        for _ in range(args.repeats):
            for _rec, result in results:
                timings, _ = _run_frame(cfg, calib, result)
                total_ms = timings["cloud"] + timings["exclude"] + timings["bbox"]
                wall.append(total_ms)
                for name in stages:
                    stages[name].append(timings[name])
        # 独立重建一次结果，避免预热/重复次数影响逐帧指纹。
        fresh = _build_results(cfg, calib, pairs)
        frames = []
        for rec, result in fresh:
            _timings, snap = _run_frame(cfg, calib, result, collect=True)
            frames.append({"input": {"record": _snapshot(rec)}, "output": snap})
    except (OSError, ValueError, KeyError) as exc:
        ap.error(f"运行失败: {exc}")
    finally:
        if args.opencv_threads is not None:
            cv2.setNumThreads(previous_threads)
    effective_threads = args.opencv_threads if args.opencv_threads is not None else cv2.getNumThreads()
    timing = {"wall_ms": _summary(wall), "total_wall_ms": sum(wall), "fps": len(wall) * 1000 / sum(wall),
              "stages_ms": {k: _summary(v) for k, v in stages.items()}}
    if args.samples:
        timing["wall_samples_ms"] = wall
        timing["stage_samples_ms"] = {k: list(v) for k, v in stages.items()}
    report = {
        "environment": {"platform": platform.platform(), "python": platform.python_version(),
                        "machine": platform.machine(), "numpy": np.__version__, "opencv": cv2.__version__,
                        "opencv_threads": effective_threads, "opencl": cv2.ocl.useOpenCL(),
                        "opencl_runtime": os.environ.get("OPENCV_OPENCL_RUNTIME"),
                        "ximgproc": hasattr(cv2, "ximgproc")},
        "run": {"replay_root": str(args.replay_root), "calib": str(args.calib), "config": str(args.config),
                "max_pairs": args.max_pairs, "pairs": len(pairs), "warmup": args.warmup, "repeats": args.repeats,
                "opencv_threads": effective_threads, "samples": bool(args.samples), "mode": "pointcloud"},
        "timing": timing,
        "check": {"schema": 1, "calib_sha256": hashlib.sha256(args.calib.read_bytes()).hexdigest(),
                  "config": _snapshot(config_to_dict(cfg)), "frames": frames},
    }
    try:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    except (OSError, ValueError) as exc:
        ap.error(f"写报告失败: {exc}")
    w = timing["wall_ms"]
    print(f"pointcloud: {w['count']} 帧，p50={w['p50']:.3f} p95={w['p95']:.3f} mean={w['mean']:.3f} ms，"
          f"{timing['fps']:.2f} FPS；cloud={timing['stages_ms']['cloud']['p50']:.2f} "
          f"exclude={timing['stages_ms']['exclude']['p50']:.2f} bbox={timing['stages_ms']['bbox']['p50']:.2f} ms；报告：{args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
