"""在固定 pc640 档筛选现有后处理。合成真值评分；可选真实回放只测时，不估精度。"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from dataclasses import asdict, dataclass, replace
from itertools import islice
from pathlib import Path

import cv2
import numpy as np

from pc.calib.calibrate import CalibrationResult, rotate_image
from pc.pipeline import StereoPipeline
from shared.config import load_config
from shared.recording import PairReplay
from shared.synthetic import SceneConfig, SceneObject, SyntheticScene, default_objects

ROOT = Path(__file__).resolve().parents[1]
PRESET = ROOT / "configs/pc640.yaml"
REPORT_DIR = ROOT.parent / "runs" / "v4-quality-lab"
SCENES = ("desk", "occluders", "exposure_noise")
# 名字仅作报告标签；生产配置叫 median（不是 median3）。各方案只改下面列出的字段。
VARIANTS = {"baseline": {}, "median3": {"postprocess": "median", "median_ksize": 3},
            "wls": {"postprocess": "wls"}}


def _render(calib, name, seed, jpeg_quality):
    boxes = default_objects()
    if name == "occluders":
        boxes = [SceneObject("near_post", -0.02, -0.004, 0.57, 0.64, 0.32, (43, 97, 204)),
                 SceneObject("rear_box", -0.17, 0.20, 0.94, 1.09, 0.30, (120, 154, 63)),
                 SceneObject("far_post", 0.26, 0.30, 1.52, 1.62, 0.29, (169, 65, 35))]
    # exposure_noise 与 desk 保持视点、物体、纹理、噪声种子相同，只改变成像条件。
    noisy = name == "exposure_noise"
    w, h = calib.image_size
    cfg = SceneConfig(width=w, height=h, fx=calib.focal_px, fy=float(calib.P1[1, 1]),
                      cx=calib.cx, cy=calib.cy, baseline=calib.baseline_m, camera_height=0.35,
                      noise_sigma=7.0 if noisy else 1.5, exposure_gain_right=0.88 if noisy else 1.02)
    gt = SyntheticScene(objects=boxes, config=cfg).render(seed)

    def raw_jpeg(view):
        raw = rotate_image(view, -calib.rotation_deg)  # JPEG 分块在传感器朝向；生产入口负责转正
        ok, buf = cv2.imencode(".jpg", raw, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
        if not ok:
            raise RuntimeError("合成 JPEG 编码失败")
        return cv2.imdecode(buf, cv2.IMREAD_COLOR)

    return gt, (raw_jpeg(gt.left), raw_jpeg(gt.right))


def _identity_remap(calib):
    # 光线投射得到的是 P1/P2 平行针孔坐标。仅在合成评分的内存副本去掉二次去畸变；
    # 原标定不写回。实时管线仍执行原 rotate / remap / 全部后续阶段，回放取真实标定。
    return replace(calib, K1=calib.P1[:, :3], K2=calib.P2[:, :3], D1=np.zeros(5), D2=np.zeros(5),
                   R1=np.eye(3), R2=np.eye(3))


def _truth_regions(gt):
    surface = np.isfinite(gt.depth) & (gt.depth > 0) & (gt.disp > 0)
    width = gt.disp.shape[1]
    xr = np.rint(np.arange(width, dtype=np.float32) - gt.disp)  # 同生成器的最近像素规则
    in_right = (xr >= 0) & (xr < width)
    visible = surface & gt.valid
    k = np.ones((5, 5), np.uint8)
    edge = cv2.dilate(gt.instances, k) != cv2.erode(gt.instances, k)
    scored = {"visible": visible, "ground": visible & (gt.instances == -1),
              "objects": visible & (gt.instances >= 0), "edge": visible & edge}
    unsupported = {"occluded": surface & in_right & ~gt.valid, "outside_right": surface & ~in_right,
                   "no_surface_gt": ~surface}
    return scored, unsupported


@dataclass
class Prediction:
    disp: np.ndarray
    depth: np.ndarray
    valid: np.ndarray

    @classmethod
    def from_result(cls, result):
        d, z = result.fused.disp, result.depth
        return cls(d, z, result.fused.valid & np.isfinite(d) & (d > 0) & np.isfinite(z) & (z > 0))


def _count(mask):
    return int(np.count_nonzero(mask))


def _ratio(n, d):
    return n / d if d else None


def _errors(gt, pred, selected):
    err = np.abs(pred.disp[selected] - gt.disp[selected])
    dz = np.abs(pred.depth[selected] - gt.depth[selected])
    n, bad1 = err.size, _count(err > 1.0)
    return {"mae_px": float(err.mean(dtype=np.float64)) if n else None,
            "p95_abs_px": float(np.percentile(err, 95)) if n else None,
            "depth_mae_m": float(dz.mean(dtype=np.float64)) if n else None,
            "bad1_px": bad1, "bad1_rate": _ratio(bad1, n),
            "bad3_rate": _ratio(_count(err > 3.0), n)}


def _score(gt, pred, region):
    selected = region & pred.valid
    den, n = _count(region), _count(selected)
    errors = _errors(gt, pred, selected)
    good = n - errors["bad1_px"]
    return {"gt_px": den, "valid_px": n, "coverage": _ratio(n, den), "good1_px": good,
            "good1_of_gt": _ratio(good, den), **errors}


def _compare(gt, region, baseline, candidate):
    common = region & baseline.valid & candidate.valid
    return {"common_px": _count(common), "gained_px": _count(region & candidate.valid & ~baseline.valid),
            "lost_px": _count(region & baseline.valid & ~candidate.valid),
            "baseline": _errors(gt, baseline, common), "candidate": _errors(gt, candidate, common)}


def _check_mode(name, frame):
    if not frame.fused.stats["lr_available"]:
        raise ValueError("pc640 双向基线不可用：需要 opencv-contrib 的右目匹配，不能用单目掩码代替")
    if name == "wls" and not frame.sgbm.meta.get("used_wls"):
        raise ValueError(f"WLS 未实际执行，拒绝记作 WLS：{frame.sgbm.meta}。可改 --variants baseline median3")


def _native_left(pipe):
    matcher = pipe.sgbm.matcher
    return {"disp12_max_diff": matcher.getDisp12MaxDiff(), "uniqueness_ratio": matcher.getUniquenessRatio(),
            "speckle_window_size": matcher.getSpeckleWindowSize()}


def _quality(configs, calib, scenes, seed):
    pipes = {n: StereoPipeline(c, _identity_remap(calib)) for n, c in configs.items()}
    effective = pipes["baseline"].sgbm_cfg  # StereoPipeline 自己用 fB/min_depth 调整搜索范围
    native = {n: {"cold": _native_left(p)} for n, p in pipes.items()}
    rows = {}
    for i, scene in enumerate(scenes):
        gt, pair = _render(calib, scene, seed, configs["baseline"].stream.jpeg_quality)
        if i == 0:
            # OpenCV WLS 构造器可能改变后续帧的原生左 matcher；各方案同帧预热，报告实际状态。
            for n, pipe in pipes.items():
                _check_mode(n, pipe.process(*pair))
                native[n]["after_first_process"] = _native_left(pipe)
        scored, unsupported = _truth_regions(gt)
        visible = scored["visible"]
        predictions, scores = {}, {}
        for n, pipe in pipes.items():
            result = pipe.process(*pair)
            _check_mode(n, result)
            pred = predictions[n] = Prediction.from_result(result)
            row = {k: _score(gt, pred, mask) for k, mask in scored.items()}
            row["unsupported"] = {k: {"gt_px": _count(mask), "predicted_px": _count(pred.valid & mask),
                                       "predicted_rate": _ratio(_count(pred.valid & mask), _count(mask))}
                                  for k, mask in unsupported.items()}
            if n != "baseline":
                row["paired_visible_vs_baseline"] = _compare(gt, visible, predictions["baseline"], pred)
            scores[n] = row
        in_search = (gt.disp >= effective.min_disparity) & (gt.disp < effective.min_disparity + effective.num_disparities)
        rows[scene] = {"seed": seed, "visible_outside_search_px": _count(visible & ~in_search),
                       "decoded_input_sha256": [hashlib.sha256(img).hexdigest() for img in pair],
                       "variants": scores}
    return asdict(effective), native, rows


def _replay_timing(configs, calib, root, limit, warmup, repeats):
    pairs = list(islice(PairReplay(root), limit))  # 预解码不计时；绝不把无真值的实录输入评分器
    w, h = configs["baseline"].camera.width, configs["baseline"].camera.height
    if not pairs or any(im.shape[:2] != (h, w) for _, l, r in pairs for im in (l, r)):
        raise ValueError(f"需要非空、未二次旋转的 {w}×{h} v4 原始回放")
    pipes = {n: StereoPipeline(c, calib) for n, c in configs.items()}
    for n, pipe in pipes.items():
        for i in range(warmup):
            _check_mode(n, pipe.process(*pairs[i % len(pairs)][1:]))
    names = list(pipes)
    times = {n: [] for n in names}
    for rep in range(repeats):
        for i, (_, left, right) in enumerate(pairs):
            start = (rep * len(pairs) + i) % len(names)  # 配对同图，轮换各方案先后
            for n in names[start:] + names[:start]:
                t0 = time.perf_counter()
                result = pipes[n].process(left, right)
                elapsed = (time.perf_counter() - t0) * 1000
                _check_mode(n, result)  # 不计入 wall
                times[n].append(elapsed)
                del result
    stats = {}
    for n, ms in times.items():
        p50, p95 = np.percentile(ms, [50, 95])
        stats[n] = {"count": len(ms), "p50_ms": float(p50), "p95_ms": float(p95),
                    "mean_ms": sum(ms) / len(ms), "process_fps": 1000 * len(ms) / sum(ms)}
    return {"root": str(root), "pair_ids": [p.pair_id for p, _, _ in pairs], "warmup_per_variant": warmup,
            "repeats": repeats, "variants": stats,
            "scope": "wall of StereoPipeline.process on predecoded pairs; includes rotation and full real remap; "
                     "excludes IO/decode, cloud/preview, ROS, network and display. Not live FPS or accuracy."}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--scenes", choices=SCENES, nargs="+", default=SCENES)
    ap.add_argument("--variants", choices=VARIANTS, nargs="+", default=tuple(VARIANTS), help="总是额外保留 baseline")
    ap.add_argument("--seed", type=int, default=19, help="固定左右独立传感器噪声")
    ap.add_argument("--timing-replay", type=Path, help="已有 v4 原生 640×480 录制目录，仅用于 process 墙钟测速")
    ap.add_argument("--max-pairs", type=int, default=8)
    ap.add_argument("--warmup", type=int, default=2, help="实录每个变体的预热帧数（不计时）")
    ap.add_argument("--repeats", type=int, default=3, help="实录有界帧序列的完整计时次数")
    ap.add_argument("--opencv-threads", type=int, help="仅此离线进程；不指定则保留当前 OpenCV 线程设置")
    ap.add_argument("--out", type=Path, default=REPORT_DIR / "quality.json",
                    help="报告目的地：仅允许 runs/v4-quality-lab 下的 .json")
    args = ap.parse_args(argv)
    out = args.out.resolve()
    if out.suffix.lower() != ".json" or out.parent != REPORT_DIR:
        ap.error("--out 必须是 runs/v4-quality-lab 下的 .json 文件")
    if args.seed < 0 or args.max_pairs < 1 or args.warmup < 0 or args.repeats < 1:
        ap.error("--seed / --warmup 不可为负，--max-pairs / --repeats 必须为正")
    if not hasattr(getattr(cv2, "ximgproc", None), "createRightMatcher"):
        ap.error("真实 pc640 评分需要 opencv-contrib (ximgproc.createRightMatcher)，不会回退到单向匹配")
    if args.opencv_threads is not None:
        if args.opencv_threads < 1:
            ap.error("--opencv-threads 必须为正")
        cv2.setNumThreads(args.opencv_threads)
    base = load_config(PRESET)
    calib_path = ROOT / base.calib.calib_path
    calib = CalibrationResult.load(calib_path)
    configs = {n: replace(base, sgbm=replace(base.sgbm, **overrides)) for n, overrides in VARIANTS.items()
               if n == "baseline" or n in args.variants}
    if "wls" in configs and not hasattr(cv2.ximgproc, "createDisparityWLSFilter"):
        ap.error("缺少 ximgproc.createDisparityWLSFilter；可用 --variants baseline median3，不伪报 WLS")
    try:
        effective, native, quality = _quality(configs, calib, dict.fromkeys(args.scenes), args.seed)
        timing = (_replay_timing(configs, calib, args.timing_replay, args.max_pairs, args.warmup, args.repeats)
                  if args.timing_replay else None)
    except (ValueError, FileNotFoundError) as exc:
        ap.error(str(exc))
    report = {
        "schema": 1, "environment": {"platform": platform.platform(), "python": platform.python_version(),
                                    "numpy": np.__version__, "opencv": cv2.__version__, "opencv_threads": cv2.getNumThreads()},
        "setup": {"preset": str(PRESET.relative_to(ROOT)), "preset_sha256": hashlib.sha256(PRESET.read_bytes()).hexdigest(),
                  "calib": base.calib.calib_path, "calib_sha256": hashlib.sha256(calib_path.read_bytes()).hexdigest(),
                  "effective_sgbm": effective, "variant_overrides": {n: VARIANTS[n] for n in configs},
                  "native_left_matcher": native,
                  "raw_wh": [base.camera.width, base.camera.height], "rectified_wh": list(calib.image_size),
                  "rotation_deg": calib.rotation_deg, "focal_px": calib.focal_px, "baseline_m": calib.baseline_m,
                  "jpeg_quality": base.stream.jpeg_quality},
        "definitions": {
            "truth": "Ray-cast textured ground and boxes with known left depth Z; d=fB/Z. Two object layouts. "
                     "exposure_noise uses desk geometry with higher independent noise and changed right gain. "
                     "Q90 JPEG in native orientation; ideal rectified optics. No 1640 acquisition/downsample, "
                     "real warp residuals, sensor ISP, motion or sync errors. Not real-world accuracy.",
            "steady_state": "One unscored production process per variant before synthetic scoring. OpenCV WLS may "
                            "mutate native left matcher gates (see cold/after_first_process). This is the shipped "
                            "stream behavior, not an isolated filter on identical raw disparities. Outer LR unchanged.",
            "visible": "All finite left surfaces in the right FOV and not occluded by the renderer's right Z-buffer "
                       "(nearest projected right pixel, occluded if nearer by >2% Z + 1 cm). No border/ROI/GT range crop.",
            "regions": "ground/objects partition visible GT. edge = visible within 5x5 window containing a change "
                       "of left instance ID (including ground and unlabeled sky). Regions overlap edge.",
            "quality": "valid = final fused-valid, finite positive refined disparity and depth; coverage = valid_px/gt_px. "
                       "MAE, p95, bad1 (>1 px), bad3 (>3 px) over valid within the region; depth_mae_m is abs Z error. "
                       "good1_of_gt = valid AND |d-GT|<=1 px / ALL region GT; missing cannot improve this metric. "
                       "Paired errors use exactly the common valid visible pixels of baseline and candidate. Empty = null.",
            "unsupported": "Occluded: finite left point with in-frame projection but hidden in right; outside_right and "
                           "no_surface_gt counted separately. predicted_rate divides by that category, not total image. "
                           "These predictions receive no binocular GT credit; a fill is not a measured correspondence."},
        "synthetic_quality": quality, "replay_timing_only": timing}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"已保存 {len(quality)} 个合成场景 / {len(configs)} 个方案：{out}；真值评分与实录计时分开。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
