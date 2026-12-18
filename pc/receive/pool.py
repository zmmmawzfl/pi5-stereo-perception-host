"""帧级并行处理池：每路独立 StereoPipeline + 独立输入队列。

单路 SGBM 在 640×480 上约 50 ms，30 fps 需要约 33 ms/对，所以靠多路管线
提高吞吐，而不是继续加 OpenCV 内部线程。每个 pipeline 只被一个线程调用，
时域/运动状态不会串线；代价是单帧延迟随并行数上升。

点云生成比一帧的 SGBM 还慢（5 mm 体素约 16–20 ms），不能再塞进每个 pipeline
worker；这里另起一个 CloudWorker，按自己的节奏算，预览只取最新结果。
"""
from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Optional, Sequence, Tuple

from pc.receive.sources import PairFrame


def auto_workers(fps: float) -> int:
    """按输入帧率给一个保守的默认并行数。

    15 fps 单路就够；30 fps 用 3 路、40 fps 用 4 路。3 路每路 2 个 OpenCV
    线程，实测和 4 路单线程同为 30 fps，但单帧 p50 低约 30 ms。
    """
    fps = float(fps)
    if fps >= 40.0:
        return 4
    if fps >= 25.0:
        return 3
    return 1


@dataclass
class PoolItem:
    pair: PairFrame
    result: Any
    worker: int = 0


class PipelinePool:
    """固定 worker 数的线程池，每个 worker 独占一个 pipeline。

    所有 worker 从同一个输入队列取任务，而不是按 round-robin 往每个 worker
    的私有队列塞。旧实现每个 worker 一个深度 1 的队列：主线程拿到的结果可能
    不是队首 worker 的，下一次 submit 却仍按 round-robin 塞给一个还在忙的
    worker，主线程因此被队首阻塞，其他 worker 空闲。共享队列让先空下来的
    worker 直接取下一帧；每个 pipeline 仍然只被一个线程调用，时域状态不串线。

    输出按完成顺序返回；调用方负责按需重排或直接消费。关闭时丢弃尚未开始
    的输入，已在处理的帧会跑完。
    """

    def __init__(
        self,
        pipelines: Sequence[Any],
        queue_depth: int = 1,
        name: str = "stereo",
    ) -> None:
        if not pipelines:
            raise ValueError("PipelinePool 至少需要一个 pipeline")
        self._pipelines = list(pipelines)
        depth = max(1, int(queue_depth))
        # 旧语义是每个 worker 一个 depth 队列，总容量 workers*depth；共享队列
        # 保留同样的总容量，避免改变调用方的背压预期。
        self._inputs: queue.Queue = queue.Queue(maxsize=depth * len(self._pipelines))
        self._output: queue.Queue = queue.Queue()
        self._name = name
        self._threads: list[threading.Thread] = []
        self._closed = False

    def start(self) -> "PipelinePool":
        if self._threads:
            return self
        for index, pipeline in enumerate(self._pipelines):
            thread = threading.Thread(
                target=self._worker,
                args=(index, pipeline),
                name=f"{self._name}-worker-{index}",
                daemon=True,
            )
            thread.start()
            self._threads.append(thread)
        return self

    def submit(self, pair: PairFrame) -> None:
        if self._closed:
            raise RuntimeError("PipelinePool 已关闭")
        self._inputs.put(pair)

    def get(self, timeout_s: Optional[float] = None) -> Optional[PoolItem]:
        """取一个结果；timeout_s 给定时超时返回 None（默认阻塞）。

        超时接口给独立结果消费线程用：它需要周期性醒来检查停止标志，
        而阻塞取结果在有帧到达时会立即被唤醒，不增加帧延迟。
        """
        if timeout_s is None:
            item = self._output.get()
        else:
            try:
                item = self._output.get(timeout=max(0.0, float(timeout_s)))
            except queue.Empty:
                return None
        if isinstance(item, BaseException):
            raise item
        return item

    def pending(self) -> int:
        return self._output.qsize()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        while True:
            try:
                self._inputs.get_nowait()
            except queue.Empty:
                break
        for _ in self._pipelines:
            try:
                self._inputs.put_nowait(None)
            except queue.Full:  # pragma: no cover - 正常已在上面清空
                pass
        for thread in self._threads:
            thread.join(timeout=2.0)
        self._threads.clear()

    def _worker(self, index: int, pipeline: Any) -> None:
        while True:
            pair = self._inputs.get()
            if pair is None:
                return
            try:
                result = pipeline.process(pair.left, pair.right, pair_id=pair.pair_id)
                self._output.put(PoolItem(pair=pair, result=result, worker=index))
            except BaseException as exc:  # 交给主线程，别静默死掉
                self._output.put(exc)
                return


class CloudWorker:
    """单线程点云生成器：只保留最近几帧，预览取最新，保存时按 pair 等。"""

    def __init__(self, fn: Callable[[Any], Tuple[Any, Any]], queue_depth: int = 2) -> None:
        self._fn = fn
        self._input: queue.Queue = queue.Queue(maxsize=max(1, int(queue_depth)))
        self._cond = threading.Condition()
        self._ready: dict[int, Tuple[Any, Any]] = {}
        self._latest: Optional[Tuple[int, Tuple[Any, Any]]] = None
        self._thread: Optional[threading.Thread] = None
        self._closed = False
        self._dropped = 0
        self._error: Optional[BaseException] = None

    @property
    def dropped(self) -> int:
        return self._dropped

    def start(self) -> "CloudWorker":
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="cloud-worker", daemon=True)
            self._thread.start()
        return self

    def submit(self, key: int, result: Any) -> None:
        if self._closed:
            return
        # 不阻塞调用方（live 的结果消费线程）：队列满时立即丢最旧的待算帧。
        # 旧实现在满队列上 put(timeout=0.05) 最多会卡住提交方 50 ms，云慢时
        # 直接把结果消费拖住；丢旧留新与 PreviewWorker 的策略一致。
        try:
            self._input.put_nowait((key, result))
            return
        except queue.Full:
            pass
        try:
            self._input.get_nowait()
            self._dropped += 1
        except queue.Empty:
            pass
        try:
            self._input.put_nowait((key, result))
        except queue.Full:  # pragma: no cover - 单消费者下几乎不会发生
            self._dropped += 1

    def get(self, key: int, timeout_s: float = 0.0) -> Optional[Tuple[Any, Any]]:
        deadline = time.monotonic() + max(0.0, timeout_s)
        with self._cond:
            while key not in self._ready and self._error is None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                self._cond.wait(remaining)
            if self._error is not None:
                raise self._error
            return self._ready.get(key)

    def latest(self) -> Optional[Tuple[int, Tuple[Any, Any]]]:
        with self._cond:
            return self._latest

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        while True:
            try:
                self._input.get_nowait()
            except queue.Empty:
                break
        try:
            self._input.put_nowait(None)
        except queue.Full:
            pass
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def _run(self) -> None:
        while True:
            item = self._input.get()
            if item is None:
                return
            key, result = item
            try:
                cloud = self._fn(result)
            except BaseException as exc:
                with self._cond:
                    self._error = exc
                    self._cond.notify_all()
                return
            with self._cond:
                self._ready[key] = cloud
                self._latest = (key, cloud)
                while len(self._ready) > 8:
                    self._ready.pop(next(iter(self._ready)))
                self._cond.notify_all()
