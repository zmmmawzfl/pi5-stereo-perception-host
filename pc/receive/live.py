"""PC 端在线处理：订阅 Pi 推流（或回放录制目录）→ 实时双目 3D 感知输出。

默认就是 640×480 / 30 fps：不需要参数，直接运行
    python -m pc.receive.live

需要回放、换标定或换端点时再传对应参数。
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import queue
import sys
import threading
import time
from pathlib import Path
from typing import Optional, Tuple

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
# 保存点云帧等待 CloudWorker 结果的上限（Pi 上 5mm/stride1 约 35–80 ms，留足负载余量）。
CLOUD_SAVE_TIMEOUT_S = 2.0


def _cloud_schedule(frames: int, cloud_every: int, save_cloud_every: int) -> Tuple[bool, bool]:
    """返回 (submit_cloud, save_cloud)，统一按 1-based 帧号对齐。

    frames 是当前帧之前的 0-based 计数（即当前帧 1-based 帧号 = frames + 1）：
    - 预览云：frames % cloud_every == 0（第 1, 1+N, ... 帧），保持原节奏；
    - 保存云：帧号为 save_cloud_every 的倍数（第 N, 2N, ... 帧）；
    - 保存帧若不在预览云节奏上，额外提交同一 pair_id，保证 get() 命中的就是本帧云，
      不再等待超时后同步重算。
    """
    cloud_every = max(1, int(cloud_every))
    save_cloud_every = int(save_cloud_every)
    save_cloud = bool(save_cloud_every > 0 and (frames + 1) % save_cloud_every == 0)
    submit_cloud = (frames % cloud_every == 0) or save_cloud
    return submit_cloud, save_cloud


class _OverlaySaver:
    """每 N 帧的 overlay/source PNG 落盘放到独立线程。

    draw_objects + source_map + 两次 PNG 编码在 Pi 上约 25 ms，留在结果消费
    线程里会每 30 帧抖一次 age；这里用深度 2 的队列异步写，队列满时阻塞提交
    方以保持落盘顺序、不丢文件。关闭时排空队列；单帧失败只报错并计数，不熔断
    后续帧，也不拖垮 live。
    """

    def __init__(self, out: Path, queue_depth: int = 2) -> None:
        self._out = Path(out)
        self._queue: queue.Queue = queue.Queue(maxsize=max(1, int(queue_depth)))
        self._closed = False
        self._saved = 0
        self._failed = 0
        self._error: Optional[str] = None
        self._thread = threading.Thread(
            target=self._run, name="overlay-saver", daemon=True)
        self._thread.start()

    @property
    def saved(self) -> int:
        return self._saved

    @property
    def failed(self) -> int:
        return self._failed

    @property
    def error(self) -> Optional[str]:
        return self._error

    def submit(self, frame: int, result, calib) -> bool:
        """入队；队列满时短超时等待（保持落盘顺序）；已关闭返回 False。"""
        if self._closed:
            return False
        while not self._closed:
            try:
                self._queue.put((frame, result, calib), timeout=0.05)
                return True
            except queue.Full:
                continue
        return False

    def close(self, timeout_s: float = 2.0) -> bool:
        """请求排空并等待线程退出；返回线程是否已退出（超时返回 False）。"""
        self._closed = True
        while self._thread.is_alive():
            try:
                self._queue.put(None, timeout=0.05)
                break
            except queue.Full:
                continue
        self._thread.join(timeout=timeout_s)
        if self._thread.is_alive():
            print(f"[live] overlay 保存线程未在 {timeout_s:.1f}s 内退出",
                  file=sys.stderr, flush=True)
            return False
        return True

    def _write(self, path: Path, image) -> bool:
        try:
            ok = cv2.imwrite(str(path), image)
        except BaseException as exc:  # 保存失败只报错，不熔断后续帧
            self._failed += 1
            self._error = f"{path.name}: {exc}"
            print(f"[live] 保存 overlay 失败: {path.name}: {exc}",
                  file=sys.stderr, flush=True)
            return False
        if ok is False:
            self._failed += 1
            self._error = f"{path.name}: imwrite 返回 False"
            print(f"[live] 保存 overlay 失败: {path.name}: imwrite 返回 False",
                  file=sys.stderr, flush=True)
            return False
        return True

    def _run(self) -> None:
        while True:
            job = self._queue.get()
            if job is None:
                return
            frame, result, calib = job
            ok_o = False
            ok_s = False
            try:
                overlay = draw_objects(result.rectified_left, result.objects, calib)
                ok_o = self._write(self._out / f"overlay_{frame:05d}.png", overlay)
            except BaseException as exc:
                self._failed += 1
                self._error = str(exc)
                print(f"[live] 保存 overlay 失败: {exc}", file=sys.stderr, flush=True)
            try:
                source = source_map(result.fused)
                ok_s = self._write(self._out / f"source_{frame:05d}.png", source)
            except BaseException as exc:
                self._failed += 1
                self._error = str(exc)
                print(f"[live] 保存 overlay 失败: {exc}", file=sys.stderr, flush=True)
            if ok_o and ok_s:
                self._saved += 1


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


def _validate_live_args(ap: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """校验 live CLI 数值边界，避免 0/负/NaN 进入运行路径导致挂起或静默降级。"""
    if args.max_pairs is not None and args.max_pairs < 0:
        ap.error("--max-pairs 必须 >= 0（0 表示不限）")
    if args.idle_timeout is not None and (
            not math.isfinite(args.idle_timeout) or args.idle_timeout <= 0):
        ap.error("--idle-timeout 必须为正数")
    if args.save_every < 0:
        ap.error("--save-every 必须 >= 0（0 关闭）")
    if args.save_cloud_every < 0:
        ap.error("--save-cloud-every 必须 >= 0（0 关闭）")
    if args.cloud_every < 1:
        ap.error("--cloud-every 必须 >= 1")
    if args.preview_every < 1:
        ap.error("--preview-every 必须 >= 1")
    if args.preview_port is not None and not (0 <= args.preview_port <= 65535):
        ap.error("--preview-port 必须在 0..65535")
    if not math.isfinite(args.preview_scale) or args.preview_scale <= 0:
        ap.error("--preview-scale 必须为正数")
    if not (1 <= args.preview_quality <= 100):
        ap.error("--preview-quality 必须在 1..100")
    if args.prefetch < 0:
        ap.error("--prefetch 必须 >= 0")
    if args.workers < 0:
        ap.error("--workers 必须 >= 0（0=按帧率自动）")
    if args.opencv_threads < 0:
        ap.error("--opencv-threads 必须 >= 0（0=自动）")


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
    ap.add_argument("--no-drain-latest", action="store_true",
                    help="关闭 ZMQ 接收端清空积压并只取最新完整对（默认开启；录制无损时用）")
    ap.add_argument("--workers", type=int, default=0,
                    help="并行 pipeline 数；0=按帧率自动（30 fps 用 3 路）")
    ap.add_argument("--opencv-threads", type=int, default=0,
                    help="每路 OpenCV 线程数；0=3 路及以下 2、4 路 1")
    args = ap.parse_args(argv)
    try:
        depth_range = validate_depth_range(args.preview_depth_range)
    except ValueError as exc:
        ap.error(f"--preview-depth-range: {exc}")
    _validate_live_args(ap, args)
    cloud_every = int(args.cloud_every)
    save_cloud_every = int(args.save_cloud_every)
    save_every = int(args.save_every)
    preview_every = int(args.preview_every)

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

    preview_port = args.preview_port
    if preview_port is None:
        preview_port = 0 if args.replay_root else 8080
    preview = None
    if preview_port:
        try:
            preview = PreviewServer(
                host=args.preview_host, port=preview_port,
                quality=args.preview_quality,
            ).start()
        except OSError as exc:
            # 失败策略与 ROS 节点一致：预览端口绑定失败即明确报错退出，不静默降级。
            print(f"[preview] 启动失败（{args.preview_host}:{preview_port}）: {exc}",
                  file=sys.stderr, flush=True)
            return 2
        print("[preview] 浏览器打开 {}（Ctrl-C 结束）".format(preview.url), flush=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    # 清理上一次运行遗留的同类产物，避免新旧运行混在同一目录造成误读。
    for pattern in ("overlay_*.png", "source_*.png", "cloud_*.ply"):
        for stale in out.glob(pattern):
            try:
                stale.unlink()
            except OSError:
                pass
    objects_path = out / "objects.jsonl"
    objects_path.write_text("", encoding="utf-8")
    objects_fh = objects_path.open("a", encoding="utf-8")

    feed = PairFeed(
        endpoint=args.endpoint,
        replay_root=args.replay_root,
        max_pairs=args.max_pairs,
        idle_timeout_s=args.idle_timeout,
        prefetch=args.prefetch,
        drain_latest=not bool(getattr(args, "no_drain_latest", False)),
    )
    preview_worker = PreviewWorker(preview).start() if preview is not None else None

    want_cloud = bool((preview_port and args.preview_cloud) or save_cloud_every)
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

    cloud_save_failed = 0
    cloud_error_reported = False
    preview_error_reported = False

    def handle(outcome) -> None:
        nonlocal frames, low_light_frames, cloud_save_failed, cloud_error_reported, preview_error_reported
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
        # 云帧统一按 1-based 帧号对齐：预览按 cloud_every（帧 1, 1+N, ...），
        # 保存帧（save_cloud_every 的倍数）额外提交并等待同一个 pair_id，
        # 不再出现“保存帧不在 cloud_every 节奏上 → 等待超时 → 同步重算”。
        if cloud_worker is not None and cloud_worker.error is not None and not cloud_error_reported:
            cloud_error_reported = True
            print(f"[live] 云线程错误: {cloud_worker.error}", file=sys.stderr, flush=True)
        submit_cloud, save_cloud = _cloud_schedule(frames, cloud_every, save_cloud_every)
        cloud_submitted = False
        if cloud_worker is not None and submit_cloud:
            cloud_submitted = bool(cloud_worker.submit(item.pair_id, result))
        cloud_points = None
        if save_cloud:
            cloud = None
            reason: Optional[str] = None
            if cloud_worker is None:
                reason = "云线程未启用"
            elif not cloud_submitted:
                reason = "云帧未提交（云线程不可用）"
            else:
                try:
                    cloud = cloud_worker.get(item.pair_id, timeout_s=CLOUD_SAVE_TIMEOUT_S)
                    if cloud is None:
                        reason = f"等待超时（{CLOUD_SAVE_TIMEOUT_S:.1f}s）"
                except BaseException as exc:
                    cloud = None
                    reason = f"云线程错误: {exc}"
            if cloud is None:
                cloud_save_failed += 1
                print(f"[live] 保存点云失败: pair={item.pair_id} {reason}",
                      file=sys.stderr, flush=True)
            else:
                try:
                    pts, cols = cloud
                    write_ply(out / f"cloud_{frames + 1:05d}.ply", pts, cols)
                    cloud_points = len(pts)
                except BaseException as exc:
                    cloud_save_failed += 1
                    print(f"[live] 保存点云失败: pair={item.pair_id} {exc}",
                          file=sys.stderr, flush=True)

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
        if (preview_worker is not None
                and getattr(preview_worker, "error", None) is not None
                and not preview_error_reported):
            preview_error_reported = True
            print(f"[live] 预览线程错误: {preview_worker.error}", file=sys.stderr, flush=True)
        if preview_worker is not None and frames % preview_every == 0:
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
        if overlay_saver is not None and frames % save_every == 0:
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

    t_end: Optional[float] = None
    try:
        _pump(feed, pool, handle, max(2, workers), on_first=mark_first)
    except KeyboardInterrupt:
        print("\n[live] 中断", flush=True)
    finally:
        t_end = time.time()
        feed.close()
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

    # elapsed 只统计处理阶段（不含 finally 关停/join 等待），避免 fps_wall 被收尾稀释。
    end_wall = t_end if t_end is not None else time.time()
    start_wall = t_start if t_start is not None else end_wall
    elapsed = max(end_wall - start_wall, 1e-6)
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
        "prefetch": {"queue": feed.prefetch, "dropped": feed.prefetch_dropped,
                     "drain_latest": bool(getattr(feed, "drain_latest", False))},
        "cloud": {
            "workers": 1 if cloud_worker is not None else 0,
            "dropped": cloud_worker.dropped if cloud_worker is not None else 0,
            "save_failed": cloud_save_failed,
            "error": str(cloud_worker.error) if cloud_worker is not None and cloud_worker.error is not None else None,
        },
        "overlay": (
            {"saved": overlay_saver.saved, "failed": overlay_saver.failed,
             "error": overlay_saver.error}
            if overlay_saver is not None else {"workers": 0}
        ),
        "preview": {
            "worker": 1 if preview_worker is not None else 0,
            "dropped": preview_worker.dropped if preview_worker is not None else 0,
            "error": (str(getattr(preview_worker, "error", None))
                      if preview_worker is not None and getattr(preview_worker, "error", None) is not None
                      else None),
        },
        "resources": monitor.snapshot().as_dict(),
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if frames else 2


if __name__ == "__main__":
    sys.exit(main())
