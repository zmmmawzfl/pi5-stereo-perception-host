"""PC 端在线处理：订阅 Pi 推流（或回放录制目录）→ 实时双目 3D 感知输出。

默认就是 640×480 / 30 fps：不需要参数，直接运行
    python -m pc.receive.live

需要回放、换标定或换端点时再传对应参数。
"""
from __future__ import annotations

import argparse
import collections
import json
import queue
import sys
import threading
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from pc.calib.calibrate import CalibrationResult
from pc.depth.pointcloud import cloud_from_result, write_ply
from pc.pipeline import build_pipeline
from pc.receive.pool import CloudWorker, PipelinePool, auto_workers
from pc.receive.preview import PreviewServer, PreviewWorker, validate_depth_range
from pc.receive.sources import PairFeed
from pc.validate.resources import ResourceMonitor
from pc.validate.visualize import draw_objects, source_map
from shared.config import load_config
from shared.stats import summarize


# 低照度只做告警，不改帧率/曝光。8/255 约为室内正常画面的 1/10，
# 0.35 lux 白墙实测约 2.7，会稳定落在告警区。
LOW_LIGHT_MEAN = 8.0


class _OverlaySaver:
    """每 N 帧的 overlay/source PNG 落盘放到独立线程。

    draw_objects + source_map + 两次 PNG 编码在 Pi 上约 25 ms，留在结果消费
    线程里会每 30 帧抖一次 age；这里用深度 2 的队列异步写，队列满时阻塞提交
    方以保持落盘顺序、不丢文件。关闭时排空队列。
    """

    def __init__(self, out: Path, queue_depth: int = 2) -> None:
        self._out = Path(out)
        self._queue: queue.Queue = queue.Queue(maxsize=max(1, int(queue_depth)))
        self._thread = threading.Thread(
            target=self._run, name="overlay-saver", daemon=True)
        self._error: Optional[BaseException] = None
        self._thread.start()

    def submit(self, frame: int, result, calib) -> None:
        self._queue.put((frame, result, calib))

    def close(self) -> None:
        self._queue.put(None)
        self._thread.join()

    def _run(self) -> None:
        while True:
            job = self._queue.get()
            if job is None:
                return
            if self._error is not None:
                continue  # 已失败：继续排空，避免 submit/close 卡死
            frame, result, calib = job
            try:
                cv2.imwrite(str(self._out / f"overlay_{frame:05d}.png"),
                            draw_objects(result.rectified_left, result.objects, calib))
                cv2.imwrite(str(self._out / f"source_{frame:05d}.png"),
                            source_map(result.fused))
            except BaseException as exc:  # 保存失败只报错，不拖垮 live
                self._error = exc
                print(f"[live] 保存 overlay 失败: {exc}", file=sys.stderr, flush=True)


def _pump(feed, pool, handle, limit: int, on_first=None) -> None:
    """主线程取帧并提交，独立线程按完成顺序处理结果。

    旧主循环阻塞在 'for item in feed' 取下一帧，期间已完成的结果只能等下一
    帧到达才被 handle，输入抖动会直接抬高 age_ms。这里把结果消费放到独立线
    程：pipeline 一出结果就立刻 handle，主线程继续取帧/提交。在飞帧数仍用
    信号量限制在 limit（旧值 max(2, workers)），输出顺序仍按 pool 完成顺序，
    和旧实现一致。
    """
    limit = max(1, int(limit))
    sem = threading.Semaphore(limit)
    stop = threading.Event()
    error: list[Optional[BaseException]] = [None]

    def consume() -> None:
        while not stop.is_set():
            try:
                outcome = pool.get(timeout_s=0.02)
            except BaseException as exc:
                error[0] = exc
                sem.release()
                return
            if outcome is None:
                continue
            if stop.is_set():
                return
            try:
                handle(outcome)
            except BaseException as exc:
                error[0] = exc
                sem.release()
                return
            sem.release()

    consumer = threading.Thread(target=consume, name="live-handler", daemon=True)
    consumer.start()
    first = True
    normal_end = False
    try:
        iterator = iter(feed)
        while True:
            # 先等到空位再从 feed 取下一帧（与旧主循环取帧时机一致）。若先取帧
            # 再等空位，这帧会被攥在手里，期间输入线程继续解码并丢旧帧，等到的
            # 反而是更旧的帧，age 明显变差（实测 p50 多 400 ms 以上）。
            sem.acquire()
            if error[0] is not None:
                sem.release()
                break
            try:
                item = next(iterator)
            except StopIteration:
                sem.release()
                normal_end = True
                break
            except BaseException:
                sem.release()
                raise
            if first and on_first is not None:
                on_first(item)
            first = False
            pool.submit(item)
        if normal_end:
            # feed 正常结束：拿满 limit 个许可即所有在飞结果都已 handle。
            for _ in range(limit):
                sem.acquire()
                if error[0] is not None:
                    break
    finally:
        stop.set()
        consumer.join(timeout=10.0)
    if error[0] is not None:
        raise error[0]


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="PC 端在线/回放实时双目 3D 感知")
    ap.add_argument("--endpoint", default="tcp://10.42.0.1:5555")
    ap.add_argument("--replay-root", default=None)
    ap.add_argument("--calib", default="data/calib/stereo_calib_640.npz")
    ap.add_argument("--config", default="configs/pc640_live.yaml")
    ap.add_argument("--out", default="runs/live")
    ap.add_argument("--max-pairs", type=int, default=None)
    ap.add_argument("--idle-timeout", type=float, default=15.0)
    ap.add_argument("--save-every", type=int, default=30, help="每 N 对存一次可视化，0 关闭")
    ap.add_argument("--save-cloud-every", type=int, default=0,
                    help="每 N 对存一次体素降采样点云 PLY，0 关闭")
    ap.add_argument("--cloud-every", type=int, default=3,
                    help="每 N 对生成一次预览点云；默认 3，给 30 fps 留出余量")
    ap.add_argument("--preview-port", type=int, default=None,
                    help="浏览器预览端口；默认在线 8080，回放 0（关闭）")
    ap.add_argument("--preview-host", default="0.0.0.0")
    ap.add_argument("--preview-scale", type=float, default=0.5,
                    help="预览图缩放（默认 0.5，页面再按比例放大到窗口；省一半带宽和合成时间）")
    ap.add_argument("--preview-depth-range", type=float, nargs=2, metavar=("MIN", "MAX"),
                    help="固定预览色标范围（米，0 < MIN < MAX）；默认逐帧 2–98 分位，不影响测距")
    ap.add_argument("--preview-quality", type=int, default=65)
    ap.add_argument("--preview-cloud", action=argparse.BooleanOptionalAction, default=True,
                    help="预览第三格显示点云场景；默认开，--no-preview-cloud 关闭")
    ap.add_argument("--preview-every", type=int, default=1,
                    help="每 N 对更新一次预览；默认逐帧，尽量跟相机帧率")
    ap.add_argument("--preview-raw", action=argparse.BooleanOptionalAction, default=True,
                    help="预览显示 raw 左/右、校正左/右、深度、掩膜和整幅点云；默认开")
    ap.add_argument("--prefetch", type=int, default=2,
                    help="接收/解码线程预取队列长度；默认 2")
    ap.add_argument("--workers", type=int, default=0,
                    help="并行 pipeline 数；0=按帧率自动（30 fps 用 3 路）")
    ap.add_argument("--opencv-threads", type=int, default=0,
                    help="每路 OpenCV 线程数；0=3 路及以下 2、4 路 1")
    args = ap.parse_args(argv)
    try:
        depth_range = validate_depth_range(args.preview_depth_range)
    except ValueError as exc:
        ap.error(f"--preview-depth-range: {exc}")

    cfg = load_config(args.config)
    calib = CalibrationResult.load(args.calib)
    workers = max(1, int(args.workers)) if args.workers > 0 else auto_workers(cfg.camera.fps)
    opencv_threads = args.opencv_threads if args.opencv_threads > 0 else (1 if workers >= 4 else 2)
    cv2.setNumThreads(opencv_threads)

    pipelines = [build_pipeline(cfg, calib) for _ in range(workers)]
    for pipeline in pipelines:
        # 每个 worker 看到的是每隔 N 对的一帧；让时域滤波允许这个间隔，
        # 否则每帧都会被 max_gap 判成断流，等于没开。
        if pipeline.temporal is not None:
            pipeline.temporal.max_gap = max(pipeline.temporal.max_gap, workers)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    objects_path = out / "objects.jsonl"
    objects_path.write_text("", encoding="utf-8")
    objects_fh = objects_path.open("a", encoding="utf-8")

    feed = PairFeed(
        endpoint=args.endpoint,
        replay_root=args.replay_root,
        max_pairs=args.max_pairs,
        idle_timeout_s=args.idle_timeout,
        prefetch=args.prefetch,
    )
    preview_port = args.preview_port
    if preview_port is None:
        preview_port = 0 if args.replay_root else 8080
    preview = None
    if preview_port:
        preview = PreviewServer(
            host=args.preview_host, port=preview_port,
            quality=args.preview_quality,
        ).start()
        print("[preview] 浏览器打开 {}（Ctrl-C 结束）".format(preview.url), flush=True)
    preview_worker = PreviewWorker(preview).start() if preview is not None else None

    want_cloud = bool((preview_port and args.preview_cloud) or args.save_cloud_every)
    cloud_worker = None
    if want_cloud:
        cloud_worker = CloudWorker(
            lambda result: cloud_from_result(
                result, calib,
                stride=cfg.pointcloud.stride,
                max_depth_m=cfg.pointcloud.max_depth_m,
                voxel_size_m=cfg.pointcloud.voxel_size_m,
            ),
            queue_depth=2,
        ).start()
    pool = PipelinePool(pipelines, queue_depth=1).start()
    overlay_saver = _OverlaySaver(out) if args.save_every else None

    frames = 0
    low_light_frames = 0
    timings = []
    frame_times: list[float] = []
    recent = collections.deque(maxlen=120)
    monitor = ResourceMonitor()
    t_start: Optional[float] = None

    def handle(outcome) -> None:
        nonlocal frames, low_light_frames
        result = outcome.result
        item = outcome.pair
        result.meta["pair_id"] = item.pair_id
        left_mean = float(np.asarray(result.rectified_left).mean())
        low_light = left_mean < LOW_LIGHT_MEAN
        result.meta["left_mean"] = left_mean
        result.meta["low_light"] = low_light
        if low_light:
            low_light_frames += 1
        if getattr(item, "recv_ns", 0):
            result.meta["age_ms"] = (time.time_ns() - int(item.recv_ns)) / 1e6
        cloud_submitted = False
        if cloud_worker is not None and frames % max(args.cloud_every, 1) == 0:
            cloud_worker.submit(item.pair_id, result)
            cloud_submitted = True
        cloud_points = None
        if args.save_cloud_every and (frames + 1) % args.save_cloud_every == 0:
            cloud = (
                cloud_worker.get(item.pair_id, timeout_s=2.0)
                if cloud_worker is not None and cloud_submitted else None
            )
            if cloud is None:
                cloud = cloud_from_result(
                    result, calib,
                    stride=cfg.pointcloud.stride,
                    max_depth_m=cfg.pointcloud.max_depth_m,
                    voxel_size_m=cfg.pointcloud.voxel_size_m,
                )
            pts, cols = cloud
            write_ply(out / f"cloud_{frames + 1:05d}.ply", pts, cols)
            cloud_points = len(pts)

        record = {
            "pair_id": item.pair_id,
            "worker": outcome.worker,
            "skew_ms": item.skew_ns / 1e6,
            "wall_ns": time.time_ns(),
            "objects": [o.to_dict() for o in result.objects],
            "timings_ms": {k: round(v, 3) for k, v in result.timings_ms.items()},
            "coverage": float(result.fused.coverage),
            "cloud_points": cloud_points,
            "age_ms": result.meta.get("age_ms"),
            "detections_cached": bool(result.meta.get("detections_cached", False)),
            "left_mean": left_mean,
            "low_light": low_light,
        }
        if result.motion is not None:
            record["motion"] = result.motion.to_dict()
        if result.temporal is not None:
            record["temporal"] = result.temporal.to_dict()
        objects_fh.write(json.dumps(record, ensure_ascii=False) + "\n")

        timings.append(result.timings_ms["total"])
        frames += 1
        now = time.time()
        frame_times.append(now)
        recent.append(now)
        if preview_worker is not None and (frames % max(args.preview_every, 1) == 0):
            now = recent[-1]
            span = now - recent[0] if len(recent) > 1 else 0.0
            fps_now = (len(recent) - 1) / span if span > 1e-6 else 0.0
            cloud = None
            if cloud_worker is not None:
                latest = cloud_worker.latest()
                cloud = latest[1] if latest is not None else None
            if cloud is None:
                cloud = (np.empty((0, 3), np.float32),
                         np.empty((0, 3), np.uint8))
            preview_worker.submit(
                result=result, calib=calib, scale=args.preview_scale,
                depth_range_m=depth_range,
                include_cloud=args.preview_cloud,
                cloud_stride=cfg.pointcloud.stride,
                cloud_voxel_m=cfg.pointcloud.voxel_size_m,
                cloud=cloud, raw_left=item.left, raw_right=item.right,
                show_raw=args.preview_raw,
                stats={
                    "pair_id": item.pair_id,
                    "fps": fps_now,
                    "coverage_pct": float(result.fused.coverage) * 100.0,
                    "total_ms": float(result.timings_ms["total"]),
                    "age_ms": result.meta.get("age_ms"),
                    "objects": len(result.objects),
                    "left_mean": left_mean,
                    "low_light": low_light,
                },
            )
        if overlay_saver is not None and frames % args.save_every == 0:
            overlay_saver.submit(frames, result, calib)
        if frames % 30 == 0:
            print(
                f"[live] pair={item.pair_id} worker={outcome.worker} "
                f"objects={len(result.objects)} total={result.timings_ms['total']:.0f}ms",
                flush=True,
            )

    def mark_first(_item) -> None:
        nonlocal t_start
        if t_start is None:
            t_start = time.time()

    try:
        _pump(feed, pool, handle, max(2, workers), on_first=mark_first)
    except KeyboardInterrupt:
        print("\n[live] 中断", flush=True)
    finally:
        pool.close()
        if cloud_worker is not None:
            cloud_worker.close()
        if overlay_saver is not None:
            overlay_saver.close()
        objects_fh.close()
        if preview_worker is not None:
            preview_worker.close()
        if preview is not None:
            preview.close()
        if feed.stats is not None:
            print(json.dumps({"pairing": feed.stats.as_dict()}, ensure_ascii=False))

    elapsed = max(time.time() - (t_start or time.time()), 1e-6)
    active_span = max(frame_times[-1] - frame_times[0], 1e-6) if len(frame_times) > 1 else 0.0
    steady_fps = (frames - 1) / active_span if active_span > 0 else 0.0
    summary = {
        "pairs": frames,
        "elapsed_s": elapsed,
        "fps": steady_fps,
        "fps_wall": frames / elapsed,
        "workers": workers,
        "opencv_threads": opencv_threads,
        "timings_ms": summarize(timings),
        "low_light_frames": low_light_frames,
        "calib": calib.summary(),
        "detector": pipelines[0].detector.name,
        "learned": pipelines[0].learned.name if pipelines[0].learned is not None else None,
        "pointcloud": {
            "voxel_size_m": cfg.pointcloud.voxel_size_m,
            "stride": cfg.pointcloud.stride,
            "max_depth_m": cfg.pointcloud.max_depth_m,
        },
        "prefetch": {"queue": args.prefetch, "dropped": feed.prefetch_dropped},
        "cloud": {
            "workers": 1 if cloud_worker is not None else 0,
            "dropped": cloud_worker.dropped if cloud_worker is not None else 0,
        },
        "preview": {
            "worker": 1 if preview_worker is not None else 0,
            "dropped": preview_worker.dropped if preview_worker is not None else 0,
        },
        "resources": monitor.snapshot().as_dict(),
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if frames else 2


if __name__ == "__main__":
    sys.exit(main())
