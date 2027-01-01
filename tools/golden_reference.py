"""Build the fixed GCD-SGBM golden reference for GPU-baseline comparisons.

The JSON manifest is directly usable as tools.benchmark_pipeline --reference.
The sidecar NPZ keeps the numeric sgbm.disp/sgbm.valid arrays plus the
pre-registered full-valid and near/mid masks; all other pipeline outputs are
covered by the per-frame byte-exact hashes in the manifest.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from itertools import islice
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from pc.calib.calibrate import CalibrationResult
from pc.depth.pointcloud import cloud_from_result
from pc.pipeline import build_pipeline
from shared.config import config_to_dict, load_config
from shared.recording import PairReplay
from tools.benchmark_pipeline import _TIMINGS, _snapshot

NEAR_MIN_M = 0.3
NEAR_MAX_M = 3.0


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git(repo: Path, *args: str) -> str:
    try:
        return subprocess.run(["git", "-C", str(repo), *args], check=True,
                              capture_output=True, text=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unavailable"


def _array_sha256(arr: np.ndarray) -> str:
    return _snapshot(np.ascontiguousarray(arr))["sha256"]


def build(args: argparse.Namespace) -> dict[str, Any]:
    replay_root = Path(args.replay_root)
    calib_path = Path(args.calib)
    config_path = Path(args.config)
    out_path = Path(args.out)
    arrays_path = Path(args.arrays_out)
    if args.max_pairs < 1 or args.opencv_threads < 1:
        raise ValueError("--max-pairs/--opencv-threads 必须 >=1")
    cfg = load_config(config_path)
    calib = CalibrationResult.load(calib_path)
    pairs = list(islice(PairReplay(replay_root), args.max_pairs))
    if not pairs:
        raise ValueError("回放没有帧对")

    prev_threads = cv2.getNumThreads()
    cv2.setNumThreads(args.opencv_threads)
    try:
        pipe = build_pipeline(cfg, calib)
        frames, disp_all, valid_all, fvalid_all, near_all = [], [], [], [], []
        effective_meta = None
        for rec, left, right in pairs:
            result = pipe.process(left, right)
            if effective_meta is None:
                effective_meta = dict(result.sgbm.meta)
            xyz, bgr = cloud_from_result(
                result, calib, stride=cfg.pointcloud.stride,
                max_depth_m=cfg.pointcloud.max_depth_m,
                voxel_size_m=cfg.pointcloud.voxel_size_m,
            )
            frames.append({
                "input": {"record": _snapshot(rec), "left": _snapshot(left), "right": _snapshot(right)},
                "result": _snapshot(result, _TIMINGS),
                "object_json": _snapshot(result.object_json(), _TIMINGS),
                "detections_json": _snapshot([d.to_dict() for d in result.detections]),
                "cloud": {"xyz": _snapshot(xyz), "bgr": _snapshot(bgr)},
            })
            d = np.asarray(result.sgbm.disp, dtype=np.float32).copy()
            v = np.asarray(result.sgbm.valid, dtype=bool).copy()
            fv = np.asarray(result.fused.valid, dtype=bool).copy()
            depth = np.asarray(result.depth, dtype=np.float32)
            near = fv & np.isfinite(depth) & (depth >= NEAR_MIN_M) & (depth <= NEAR_MAX_M)
            if _array_sha256(d) != frames[-1]["result"]["sgbm"]["disp"]["sha256"]:
                raise RuntimeError("sgbm.disp array hash mismatch")
            if _array_sha256(v) != frames[-1]["result"]["sgbm"]["valid"]["sha256"]:
                raise RuntimeError("sgbm.valid array hash mismatch")
            disp_all.append(d)
            valid_all.append(v)
            fvalid_all.append(fv)
            near_all.append(near)
    finally:
        cv2.setNumThreads(prev_threads)

    pair_ids = np.asarray([int(f["input"]["record"]["pair_id"]) for f in frames], dtype=np.int64)
    arrays = {
        "pair_ids": pair_ids,
        "sgbm_disp": np.stack(disp_all),
        "sgbm_valid": np.stack(valid_all),
        "fused_valid": np.stack(fvalid_all),
        "near_mid_mask": np.stack(near_all),
    }
    arrays_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(arrays_path, **arrays)

    repo = Path(__file__).resolve().parent.parent
    head = _git(repo, "rev-parse", "HEAD")
    dirty = _git(repo, "status", "--porcelain", "--untracked-files=no")
    info = cv2.getBuildInformation()
    check = {
        "schema": 1,
        "calib_sha256": _sha256_file(calib_path),
        "config": _snapshot(config_to_dict(cfg)),
        "frames": frames,
    }
    requested = dict(config_to_dict(cfg).get("sgbm", {}))
    manifest: dict[str, Any] = {
        "schema": 1,
        "kind": "gcd_sgbm_golden",
        "purpose": "Fixed GCD-SGBM golden reference for all GPU baseline accuracy checks",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "host_commit": head,
        "host_worktree_dirty_tracked": bool(dirty),
        "host_platform": platform.platform(),
        "python": platform.python_version(),
        "opencv": {
            "version": cv2.__version__,
            "threads": int(args.opencv_threads),
            "opencl": bool(cv2.ocl.useOpenCL()),
            "opencl_runtime": os.environ.get("OPENCV_OPENCL_RUNTIME"),
            "build_info_sha256": hashlib.sha256(info.encode("utf-8")).hexdigest(),
            "build_info": info,
        },
        "replay": {
            "root": str(replay_root),
            "pairs_jsonl_sha256": _sha256_file(replay_root / "pairs.jsonl"),
            "dataset_pairs": sum(1 for _ in (replay_root / "pairs.jsonl").open(encoding="utf-8")),
            "selected_pairs": len(frames),
            "selection": "first N via PairReplay order (--max-pairs)",
            "pair_ids": pair_ids.tolist(),
        },
        "sgbm": {
            "requested_config": requested,
            "effective_result_meta": effective_meta,
            "effective_num_disparities": int(effective_meta["num_disparities"]) if effective_meta else None,
            "note": "min_depth_m auto-overrides num_disparities; effective result meta is authoritative",
        },
        "critical_regions": {
            "full_valid": "sgbm_valid in the sidecar NPZ",
            "near_mid": "fused_valid & finite depth in [0.3, 3.0] m (near_mid_mask in NPZ)",
            "note": "masks are pre-registered now; numeric tolerances are calibrated after the first GPU round",
        },
        "arrays": {
            "file": arrays_path.name,
            "sha256": _sha256_file(arrays_path),
            "fields": {k: {"dtype": v.dtype.str, "shape": list(v.shape)} for k, v in arrays.items()},
        },
        "timing_omitted": True,
        "check": check,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                        encoding="utf-8")
    return manifest


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--replay-root", type=Path, required=True)
    ap.add_argument("--calib", type=Path, required=True)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--max-pairs", type=int, default=30)
    ap.add_argument("--opencv-threads", type=int, default=2)
    ap.add_argument("--out", type=Path, required=True, help="manifest JSON (usable as benchmark --reference)")
    ap.add_argument("--arrays-out", type=Path, required=True, help="sidecar NPZ with numeric SGBM arrays")
    args = ap.parse_args(argv)
    try:
        manifest = build(args)
    except (OSError, ValueError, KeyError) as exc:
        ap.error(f"生成失败: {exc}")
    print(f"golden: {args.out} ({len(manifest['check']['frames'])} frames), arrays: {args.arrays_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
