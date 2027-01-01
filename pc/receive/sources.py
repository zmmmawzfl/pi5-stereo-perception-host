"""统一的帧对来源：在线 ZMQ 或录制目录回放。

`live.py` 与 `ros2/pointcloud_node.py` 之前各自实现了一遍“ZMQ / 回放 →
(pair_id, skew, left, right)”，细节逐渐分叉。这里收敛成一个 `PairFeed`：
消费者只关心 ``PairFrame``，不需要知道数据来自网络还是磁盘。

预取语义（``prefetch>0``）：
- 生产者只保留队列中最新的一批帧，满队列时丢最旧帧并计入 ``prefetch_dropped``；
- 源结束时不在满队列中挤入 sentinel（旧实现会误丢一个真实待消费帧），
  而是通过 done 标志让消费者排空队列后自然结束；
- 消费方提前退出或调用 ``close()`` 时，通过停止事件让 ZMQ poll 分片尽快返回，
  并在 join 后保留源侧 ``stats``。

ZMQ 接收默认开启 ``drain_latest``：一次唤醒先清空已到达的全部消息，只保留
最新完整帧对，较老的积压帧计入 ``PairingStats.discarded``。慢消费（例如 Mac
同时跑 Nav2/预览）时避免延迟随积压线性增长；离线无损录制可显式关闭。
"""
from __future__ import annotations

import math
import queue
import threading
import time
from dataclasses import dataclass
from typing import Iterator, Optional

import numpy as np

from pc.receive.subscriber import ZmqPairSource
from shared.messages import PairingStats
from shared.recording import PairReplay


@dataclass(frozen=True)
class PairFrame:
    """一对待处理图像 + 最小元数据。图像由调用方拥有，不做拷贝。"""

    pair_id: int
    skew_ns: int
    left: np.ndarray
    right: np.ndarray
    recv_ns: int = 0
    decode_left_ms: float = 0.0
    decode_right_ms: float = 0.0
    t_poll_done_ns: int = 0
    t_decode_start_ns: int = 0
    t_decode_end_ns: int = 0


class PairFeed:
    """把 ZMQ 订阅或录制回放包装成同一个可迭代对象。

    - ``replay_root`` 非空时只读磁盘，不建立 ZMQ 连接；
    - ``max_pairs`` 同时约束两种来源：``None/0`` 表示不限，正数表示最多 N 对；
    - ZMQ 结束后（包括提前 ``close()``）可通过 ``stats`` 取得 PairAssembler 的配对计数；
    - 帧源为一次性消费；``close()`` 可被提前调用以停止生产者/接收。
    """

    def __init__(
        self,
        endpoint: str = "tcp://127.0.0.1:5555",
        replay_root: Optional[str] = None,
        max_pairs: Optional[int] = None,
        idle_timeout_s: float = 15.0,
        stale_s: float = 1.0,
        prefetch: int = 0,
        drain_latest: bool = True,
        capture_timing: bool = False,
    ) -> None:
        self.endpoint = endpoint
        self.replay_root = replay_root
        if max_pairs is not None:
            max_pairs = int(max_pairs)
            if max_pairs < 0:
                raise ValueError("max_pairs 必须 >= 0（0 或 None 表示不限）")
            if max_pairs == 0:
                max_pairs = None
        self.max_pairs = max_pairs
        idle = float(idle_timeout_s)
        if not math.isfinite(idle) or idle <= 0:
            raise ValueError("idle_timeout_s 必须为正数")
        self.idle_timeout_s = idle
        stale = float(stale_s)
        if not math.isfinite(stale) or stale < 0:
            raise ValueError("stale_s 必须为非负数")
        self.stale_s = stale
        self.prefetch = max(0, int(prefetch))
        if not isinstance(drain_latest, bool):
            raise ValueError("drain_latest 必须是 bool")
        self.drain_latest = drain_latest
        # Opt-in: live pair timing is filled only for an explicit trace run.
        self.capture_timing = bool(capture_timing)
        self._stats: Optional[PairingStats] = None
        self._prefetch_dropped = 0
        self._prefetch_error: Optional[BaseException] = None
        self._close_event = threading.Event()
        self._prefetch_worker: Optional[threading.Thread] = None

    @property
    def stats(self) -> Optional[PairingStats]:
        return self._stats

    @property
    def prefetch_dropped(self) -> int:
        """接收线程因队列满而丢弃的旧帧数（0 表示没有启用预取）。"""
        return self._prefetch_dropped

    @property
    def closed(self) -> bool:
        return self._close_event.is_set()

    def close(self) -> None:
        """请求停止并等待预取生产者退出（幂等；不阻塞等待外部消费线程）。"""
        self._close_event.set()
        worker = self._prefetch_worker
        if worker is not None and worker.is_alive() and worker is not threading.current_thread():
            worker.join(timeout=2.0)

    def __iter__(self) -> Iterator[PairFrame]:
        if self._close_event.is_set():
            return
        source = self._iter_replay() if self.replay_root else self._iter_zmq()
        if self.prefetch <= 0:
            yield from source
            return
        yield from self._iter_prefetch(source)

    def _iter_prefetch(self, source: Iterator[PairFrame]) -> Iterator[PairFrame]:
        items: queue.Queue = queue.Queue(maxsize=self.prefetch)
        done = threading.Event()
        errors: list[BaseException] = []
        stop = self._close_event

        def produce() -> None:
            try:
                for item in source:
                    if stop.is_set():
                        break
                    while not stop.is_set():
                        try:
                            items.put(item, timeout=0.05)
                            break
                        except queue.Full:
                            try:
                                items.get_nowait()
                                self._prefetch_dropped += 1
                            except queue.Empty:
                                pass
            except BaseException as exc:  # noqa: BLE001 - 交回消费线程重新抛出
                errors.append(exc)
                self._prefetch_error = exc
            finally:
                done.set()

        worker = threading.Thread(target=produce, name="pair-prefetch", daemon=True)
        self._prefetch_worker = worker
        worker.start()
        try:
            while True:
                if stop.is_set():
                    break
                try:
                    item = items.get(timeout=0.05)
                except queue.Empty:
                    if done.is_set() and items.empty():
                        break
                    continue
                yield item
            if errors and not stop.is_set():
                raise errors[0]
        finally:
            stop.set()
            worker.join(timeout=2.0)
            if self._prefetch_worker is worker:
                self._prefetch_worker = None

    def _iter_replay(self) -> Iterator[PairFrame]:
        for i, (rec, left, right) in enumerate(PairReplay(self.replay_root)):
            if self._close_event.is_set():
                return
            yield PairFrame(pair_id=rec.pair_id, skew_ns=rec.ts_diff_ns, left=left, right=right,
                            recv_ns=time.time_ns())
            if self.max_pairs is not None and i + 1 >= self.max_pairs:
                break

    def _iter_zmq(self) -> Iterator[PairFrame]:
        src = ZmqPairSource(
            self.endpoint, stale_s=self.stale_s, drain_latest=self.drain_latest
        )
        try:
            for rp in src.pairs(max_pairs=self.max_pairs, idle_timeout_s=self.idle_timeout_s,
                                stop_event=self._close_event,
                                measure_decode=self.capture_timing):
                timing = ({}
                          if not self.capture_timing else {
                              "decode_left_ms": rp.decode_left_ms,
                              "decode_right_ms": rp.decode_right_ms,
                              "t_poll_done_ns": rp.t_poll_done_ns,
                              "t_decode_start_ns": rp.t_decode_start_ns,
                              "t_decode_end_ns": rp.t_decode_end_ns,
                          })
                yield PairFrame(
                    pair_id=rp.pair_id,
                    skew_ns=rp.ts_diff_ns,
                    left=rp.left,
                    right=rp.right,
                    recv_ns=time.time_ns(),
                    **timing,
                )
        finally:
            self._stats = src.stats
