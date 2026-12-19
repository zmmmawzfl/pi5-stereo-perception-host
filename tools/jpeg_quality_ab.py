"""JPEG 质量 A/B：同一批录制帧重编码后跑同一条 pipeline。

只评估可重复的相对差异（覆盖率、深度中位、相邻帧抖动、编码耗时/字节），
没有真实距离真值，不能把结果当成绝对精度。运行示例::

    python tools/jpeg_quality_ab.py --replay-root runs/weekend/real_desk_20261204 \
        --qualities 90 80 75 --max-pairs 50
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

from pc.calib.calibrate import CalibrationResult
from pc.pipeline import build_pipeline
from shared.config import load_config
from shared.recording import PairReplay


def _encode_pair(left: np.ndarray, right: np.ndarray, quality: int):
    out = []
    nbytes = 0
    for img in (left, right):
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
        if not ok:
            raise RuntimeError("JPEG 编码失败")
        nbytes += int(buf.size)
        out.append(cv2.imdecode(buf, cv2.IMREAD_COLOR))
    return out[0], out[1], nbytes


def evaluate(cfg, calib, pairs, quality: int, max_pairs: int):
    pipe = build_pipeline(cfg, calib)
    coverage = []
    depths = []
    jitter = []
    encode_ms = []
    bytes_per_pair = []
    prev = None
    for rec, left, right in pairs:
        if len(coverage) >= max_pairs:
            break
        import time

        t0 = time.perf_counter()
        l, r, nbytes = _encode_pair(left, right, quality)
        encode_ms.append((time.perf_counter() - t0) * 1000.0)
        bytes_per_pair.append(nbytes)
        res = pipe.process(l, r, pair_id=rec.pair_id)
        coverage.append(float(res.fused.coverage))
        valid = np.isfinite(res.depth) & (res.depth > 0)
        if valid.any():
            depths.append(float(np.median(res.depth[valid])))
            if prev is not None:
                both = valid & prev[0]
                if both.any():
                    jitter.append(float(np.median(np.abs(res.depth[both] - prev[1][both]))) * 1000.0)
            prev = (valid, res.depth)
        else:
            prev = None
    if not coverage:
        raise ValueError("回放没有帧对")
    return {
        "quality": int(quality),
        "pairs": len(coverage),
        "coverage_mean": float(np.mean(coverage)) if coverage else None,
        "depth_median_m": float(np.median(depths)) if depths else None,
        "depth_jitter_mm": float(np.median(jitter)) if jitter else None,
        "encode_ms_median": float(np.median(encode_ms)) if encode_ms else None,
        "pair_kb_median": float(np.median(bytes_per_pair) / 1024.0) if bytes_per_pair else None,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--replay-root", required=True)
    ap.add_argument("--config", default="configs/pc640_live.yaml")
    ap.add_argument("--calib", default="data/calib/stereo_calib_640.npz")
    ap.add_argument("--qualities", type=int, nargs="+", default=[90, 80, 75])
    ap.add_argument("--max-pairs", type=int, default=50)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    if args.max_pairs < 1 or any(not 1 <= q <= 100 for q in args.qualities):
        ap.error("--max-pairs 必须为正，quality 必须在 1..100")
    if args.out is not None and not str(args.out).strip():
        ap.error("--out 不能为空")
    out = Path(args.out) if args.out is not None else None
    root = Path(args.replay_root)
    if not root.is_dir():
        print(f"[jpeg-ab] 回放目录不存在: {root}", file=sys.stderr)
        return 2
    try:
        cfg = load_config(args.config)
        calib = CalibrationResult.load(args.calib)
        rows = [evaluate(cfg, calib, PairReplay(root), q, args.max_pairs) for q in args.qualities]
        payload = {"replay_root": str(root), "config": args.config, "rows": rows,
                   "note": "相对指标；没有真实距离真值，不能当绝对精度。"}
        text = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)
        if out is not None:
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(text + "\n", encoding="utf-8")
    except (OSError, ValueError, KeyError, RuntimeError, yaml.YAMLError) as exc:
        print(f"[jpeg-ab] 失败: {exc}", file=sys.stderr)
        return 2
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
