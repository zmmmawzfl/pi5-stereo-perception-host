"""固定回放基准：只计 StereoPipeline.process；逐帧等价检查走独立、未计时的管线。"""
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
from collections import defaultdict
from dataclasses import fields, is_dataclass
from itertools import islice
from pathlib import Path

import cv2
import numpy as np
import yaml

from pc.calib.calibrate import CalibrationResult
from pc.depth.pointcloud import cloud_from_result
from pc.pipeline import build_pipeline
from shared.config import config_to_dict, load_config
from shared.recording import PairReplay


# 计时字段在 FrameResult、DisparityResult、fused.stats 和 object_json 中出现。
_TIMINGS = {"timings_ms", "latency_ms", "learned_latency_ms"}


def _snapshot(value, omit=()):
    """数组保留 dtype、shape 与按 C 顺序的每个字节；其余公开字段保留可比较的值。"""
    if isinstance(value, np.ndarray):
        dtype, shape = value.dtype.str, list(value.shape)
        digest = hashlib.sha256(json.dumps([dtype, shape]).encode("ascii") + b"\0")
        digest.update(value.tobytes(order="C"))  # 保留 NaN 的位模式；空点云也有 dtype/shape
        return {"dtype": dtype, "shape": shape, "sha256": digest.hexdigest()}
    if isinstance(value, np.generic):
        return _snapshot(np.asarray(value))
    if is_dataclass(value):  # 不用 asdict 深拷贝整帧图像
        value = {f.name: getattr(value, f.name) for f in fields(value)}
    if isinstance(value, dict):
        return {k: _snapshot(v, omit) for k, v in value.items() if k not in omit}
    if isinstance(value, (tuple, list)):
        return [_snapshot(v, omit) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return {"float64_bits": struct.pack(">d", value).hex()}
    return value


def _first_difference(expected, actual, path="check"):
    """只返回首个不同字段；数字也区分类型与正负零。"""
    if type(expected) is not type(actual):
        return path
    if isinstance(expected, dict):
        for k in sorted(expected.keys() | actual.keys()):
            sub = f"{path}.{k}"
            if k not in expected or k not in actual:
                return sub
            diff = _first_difference(expected[k], actual[k], sub)
            if diff:
                return diff
    elif isinstance(expected, list):
        if len(expected) != len(actual):
            return f"{path}.length"
        for i, (a, b) in enumerate(zip(expected, actual)):
            diff = _first_difference(a, b, f"{path}[{i}]")
            if diff:
                return diff
    elif json.dumps(expected) != json.dumps(actual):
        return path
    return None


def _summary(ms):
    p50, p95 = np.percentile(ms, [50, 95])
    return {"count": len(ms), "p50": float(p50), "p95": float(p95), "mean": float(np.mean(ms))}


def _measure(cfg, calib, pairs, warmup, repeats, samples=False):
    pipe = build_pipeline(cfg, calib)
    for i in range(warmup):
        _, left, right = pairs[i % len(pairs)]
        pipe.process(left, right)

    wall = []
    stages = defaultdict(list)
    for _ in range(repeats):
        for _, left, right in pairs:
            start = time.perf_counter()
            result = pipe.process(left, right)  # 与生产路径相同，包括标定所需的旋转
            elapsed = time.perf_counter() - start
            wall.append(elapsed * 1000)
            for name, ms in result.timings_ms.items():
                stages[name].append(ms)
            del result  # 不把释放旧结果的时间算到下一次 process 上
    total_ms = sum(wall)
    timing = {"wall_ms": _summary(wall), "total_wall_ms": total_ms, "fps": len(wall) * 1000 / total_ms,
              "stages_ms": {k: _summary(v) for k, v in stages.items()}}
    if samples:
        # 外部 A/B 工具需要逐帧配对样本；默认不写入，保持历史报告格式稳定。
        timing["wall_samples_ms"] = wall
        timing["stage_samples_ms"] = {k: list(v) for k, v in stages.items()}
    return timing


def _frames(cfg, calib, pairs):
    pipe = build_pipeline(cfg, calib)  # 从 frame_id=0 开始，与测速的预热和重复次数无关
    frames = []
    for rec, left, right in pairs:
        inputs = {"record": _snapshot(rec), "left": _snapshot(left), "right": _snapshot(right)}
        result = pipe.process(left, right)
        xyz, bgr = cloud_from_result(result, calib, stride=cfg.pointcloud.stride,
                                     max_depth_m=cfg.pointcloud.max_depth_m,
                                     voxel_size_m=cfg.pointcloud.voxel_size_m)
        frames.append({
            "input": inputs, "result": _snapshot(result, _TIMINGS),
            "object_json": _snapshot(result.object_json(), _TIMINGS),
            "detections_json": _snapshot([d.to_dict() for d in result.detections]),
            "cloud": {"xyz": _snapshot(xyz), "bgr": _snapshot(bgr)},
        })
    return frames


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--replay-root", type=Path, required=True, help="含 pairs.jsonl 的录制目录；按索引顺序回放")
    ap.add_argument("--calib", type=Path, required=True, help="与回放图像对应的标定 NPZ")
    ap.add_argument("--config", type=Path, required=True, help="处理管线 YAML/JSON 配置")
    ap.add_argument("--max-pairs", type=int, default=8, help="最多预加载的帧对数（不补帧）")
    ap.add_argument("--warmup", type=int, default=2, help="不计时的预热帧对数，按顺序循环")
    ap.add_argument("--repeats", type=int, default=3, help="完整帧序列的计时次数")
    ap.add_argument("--opencv-threads", type=int, default=None,
                    help="仅此进程设置 OpenCV 线程数；省略则沿用环境默认")
    ap.add_argument("--samples", action="store_true",
                    help="在报告 timing 中额外输出逐帧耗时样本（供 A/B 配对统计；不影响 check）")
    ap.add_argument("--out", type=Path, required=True, help="写入 JSON 报告（耗时和等价指纹）")
    ap.add_argument("--reference", type=Path, help="本工具生成的基线 JSON；非耗时输出或配置/标定不同时返回 1")
    args = ap.parse_args(argv)
    if args.max_pairs < 1 or args.warmup < 0 or args.repeats < 1:
        ap.error("--max-pairs 和 --repeats 必须 >=1，--warmup 必须 >=0")
    if args.opencv_threads is not None and args.opencv_threads < 1:
        ap.error("--opencv-threads 必须 >=1")
    if args.out.resolve() in {p.resolve() for p in (args.calib, args.config, args.reference) if p}:
        ap.error("--out 不能覆盖配置、标定或基线")
    if str(args.out).strip() in ("", "."):
        ap.error("--out 不能为空或当前目录")
    try:
        reference = json.loads(args.reference.read_text(encoding="utf-8")) if args.reference else None
    except (OSError, ValueError) as exc:
        ap.error(f"读取 --reference 失败: {exc}")
    if args.reference and (not isinstance(reference, dict) or "check" not in reference):
        ap.error("--reference 缺少 check 字段，请使用本工具生成的基线报告")

    try:
        cfg = load_config(args.config)
        calib = CalibrationResult.load(args.calib)
        pairs = list(islice(PairReplay(args.replay_root), args.max_pairs))  # 解码在计时之前
    except (OSError, ValueError, KeyError, yaml.YAMLError) as exc:
        ap.error(f"加载输入失败: {exc}")
    if not pairs:
        ap.error("回放没有帧对")
    previous_threads = cv2.getNumThreads()
    if args.opencv_threads is not None:
        cv2.setNumThreads(args.opencv_threads)
    try:
        timing = _measure(cfg, calib, pairs, args.warmup, args.repeats, samples=bool(args.samples))
        check = {"schema": 1, "calib_sha256": hashlib.sha256(args.calib.read_bytes()).hexdigest(),
                 "config": _snapshot(config_to_dict(cfg)), "frames": _frames(cfg, calib, pairs)}
    except (OSError, ValueError, KeyError) as exc:
        ap.error(f"运行失败: {exc}")
    finally:
        if args.opencv_threads is not None:
            cv2.setNumThreads(previous_threads)
    effective_threads = args.opencv_threads if args.opencv_threads is not None else cv2.getNumThreads()
    report = {
        "environment": {"platform": platform.platform(), "python": platform.python_version(),
                        "machine": platform.machine(), "numpy": np.__version__, "opencv": cv2.__version__,
                        "opencv_threads": effective_threads, "opencl": cv2.ocl.useOpenCL(),
                        "opencl_runtime": os.environ.get("OPENCV_OPENCL_RUNTIME"),
                        "ximgproc": hasattr(cv2, "ximgproc")},
        "run": {"replay_root": str(args.replay_root), "calib": str(args.calib), "config": str(args.config),
                "max_pairs": args.max_pairs, "pairs": len(pairs), "warmup": args.warmup, "repeats": args.repeats,
                "opencv_threads": effective_threads, "samples": bool(args.samples)},
        "timing": timing, "check": check,
    }
    diff = None
    if reference is not None:
        diff = _first_difference(reference["check"], check)
        report["comparison"] = {"reference": str(args.reference), "match": diff is None, "first_difference": diff}
    try:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    except (OSError, ValueError) as exc:
        ap.error(f"写报告失败: {exc}")
    wall = timing["wall_ms"]
    print(f"process: {wall['count']} 帧，p50={wall['p50']:.3f} p95={wall['p95']:.3f} "
          f"mean={wall['mean']:.3f} ms，{timing['fps']:.2f} FPS；报告：{args.out}")
    if diff:
        print(f"基线不匹配：{diff}", file=sys.stderr)
        return 1
    if reference is not None:
        print(f"{len(pairs)} 对逐帧等价，配置与标定一致")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
