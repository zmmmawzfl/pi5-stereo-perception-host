"""帧级 pipeline 池与异步点云 worker（线程/队列边界）。"""
from __future__ import annotations

import queue
import sys
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Optional

from pc.receive.sources import PairFrame


def auto_workers(fps: float) -> int:
    """按采集帧率选择并行 pipeline 数量（每个 pipeline 占 2 个 OpenCV 线程）。"""
    if fps >= 40:
        return 4
    if fps >= 25:
        return 3
    return 1


@dataclass
class PoolItem:
    pair: PairFrame
    result: Any
    worker: int = 0


class PipelinePool:
    """N 个 pipeline 实例共享一个有界输入队列 + 无界输出队列。

    - ``submit`` 在池关闭或工作线程已失败时抛出 ``RuntimeError``（不会永久阻塞）；
    - ``close()`` 幂等：保留线程引用，join 超时后可再次调用继续等待；
    - 工作线程异常会把原始异常放入输出队列供 ``get()`` 抛出，并置错误标志。
    """

    def __init__(self, pipelines: list, queue_depth: int = 1, name: str = "stereo") -> None:
        if not pipelines:
            raise ValueError("pipelines 不能为空")
        self._pipelines = list(pipelines)
        self._workers = len(self._pipelines)
        self._depth = max(1, int(queue_depth))
        self._name = name
        self._inputs: queue.Queue = queue.Queue(maxsize=self._depth * self._workers)
        self._output: queue.Queue = queue.Queue()
        self._threads: list[threading.Thread] = []
        self._closed = False
        self._error: Optional[BaseException] = None

    @property
    def error(self) -> Optional[BaseException]:
        return self._error

    def start(self) -> "PipelinePool":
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
        """提交一帧；池关闭/已失败时抛 RuntimeError，队列满时短超时重试便于感知关闭。"""
        while True:
            if self._closed:
                raise RuntimeError("PipelinePool 已关闭")
            if self._error is not None:
                raise RuntimeError(f"PipelinePool 工作线程已失败: {self._error}") from self._error
            try:
                self._inputs.put(pair, timeout=0.05)
                return
            except queue.Full:
                continue

    def get(self, timeout_s: Optional[float] = None) -> Optional[PoolItem]:
        """取一个结果；超时返回 None；pipeline 异常原样抛出。"""
        if timeout_s is None:
            item = self._output.get()
        else:
            if timeout_s <= 0:
                try:
                    item = self._output.get_nowait()
                except queue.Empty:
                    return None
            else:
                try:
                    item = self._output.get(timeout=timeout_s)
                except queue.Empty:
                    return None
        if isinstance(item, BaseException):
            raise item
        return item

    def pending(self) -> int:
        """当前已完成、尚未被取走的结果数。"""
        return self._output.qsize()

    def close(self, timeout_s: float = 2.0) -> None:
        """停止池：丢弃未开始的输入、尽量发 sentinel、等待工作线程退出。

        幂等；join 超时的线程引用会保留，再次调用 close() 会继续等待，不会丢线程。
        """
        first = not self._closed
        self._closed = True
        if first:
            while True:
                try:
                    self._inputs.get_nowait()
                except queue.Empty:
                    break
            for _ in range(self._workers):
                while True:
                    if not any(t.is_alive() for t in self._threads):
                        break
                    try:
                        self._inputs.put(None, timeout=0.05)
                        break
                    except queue.Full:
                        continue
        for thread in list(self._threads):
            if thread.is_alive():
                thread.join(timeout=timeout_s)

    def threads_alive(self) -> int:
        return sum(1 for t in self._threads if t.is_alive())

    def _worker(self, index: int, pipeline: Any) -> None:
        while True:
            pair = self._inputs.get()
            if pair is None:
                return
            try:
                result = pipeline.process(pair.left, pair.right, pair_id=pair.pair_id)
            except BaseException as exc:  # noqa: BLE001 - 交给调用方
                if self._error is None:
                    self._error = exc
                self._output.put(exc)
                return
            self._output.put(PoolItem(pair, result, index))


class CloudWorker:
    """后台点云线程：只保留最新待算帧 + 最近若干结果 + latest。

    - ``submit`` 永不阻塞；已关闭/已失败时返回 False 并拒绝入队；
    - 失败时记录 ``error``、打印 stderr、清空 latest 并唤醒等待者；
    - ``get`` 在有错误时抛出（不返回旧结果）；``latest`` 在错误后返回 None。
    """

    def __init__(self, fn: Callable[[Any], Any], queue_depth: int = 2) -> None:
        self._fn = fn
        self._input: queue.Queue = queue.Queue(maxsize=max(1, int(queue_depth)))
        self._cond = threading.Condition()
        self._ready: dict[Any, Any] = {}
        self._latest: Optional[tuple[Any, Any]] = None
        self._thread: Optional[threading.Thread] = None
        self._closed = False
        self._dropped = 0
        self._error: Optional[BaseException] = None

    @property
    def dropped(self) -> int:
        return self._dropped

    @property
    def error(self) -> Optional[BaseException]:
        return self._error

    def start(self) -> "CloudWorker":
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="cloud-worker", daemon=True)
            self._thread.start()
        return self

    def submit(self, key: Any, result: Any) -> bool:
        """非阻塞提交；队列满丢最旧；已关闭/已失败返回 False。"""
        if self._closed or self._error is not None:
            return False
        try:
            self._input.put_nowait((key, result))
        except queue.Full:
            try:
                self._input.get_nowait()
            except queue.Empty:
                pass
            self._dropped += 1
            try:
                self._input.put_nowait((key, result))
            except queue.Full:
                self._dropped += 1
                return False
        return True

    def get(self, key: Any, timeout_s: float = 0.0) -> Any:
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        with self._cond:
            while key not in self._ready and self._error is None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                self._cond.wait(remaining)
            if self._error is not None:
                raise self._error
            return self._ready.get(key)

    def latest(self) -> Optional[tuple[Any, Any]]:
        with self._cond:
            if self._error is not None:
                return None
            return self._latest

    def close(self, timeout_s: float = 2.0) -> bool:
        """停止点云线程并等待退出；返回线程是否已退出（超时返回 False，可再次 close 重试）。"""
        first = not self._closed
        self._closed = True
        if first:
            while True:
                try:
                    self._input.get_nowait()
                except queue.Empty:
                    break
            try:
                self._input.put_nowait(None)
            except queue.Full:
                pass
        thread = self._thread
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=timeout_s)
        if thread is not None and not thread.is_alive():
            self._thread = None
        return thread is None or not thread.is_alive()

    def _run(self) -> None:
        while True:
            item = self._input.get()
            if item is None:
                return
            key, result = item
            try:
                cloud = self._fn(result)
            except BaseException as exc:  # noqa: BLE001 - 暴露给 get()/latest()
                print(f"[cloud] 点云线程失败: {exc!r}", file=sys.stderr)
                with self._cond:
                    self._error = exc
                    self._latest = None
                    self._cond.notify_all()
                return
            with self._cond:
                self._ready[key] = cloud
                self._latest = (key, cloud)
                while len(self._ready) > 8:
                    self._ready.pop(next(iter(self._ready)))
                self._cond.notify_all()