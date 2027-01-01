"""PC 端接收：ZMQ 订阅 + 按 pair_id 重组 + 解码。

配对完全由 PairAssembler 负责：乱序、丢帧、重复都被显式计数，不靠
"先左后右"的到达顺序。
"""
from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass
from typing import Dict, Iterator, List, Optional, Set, Tuple

import cv2
import numpy as np

from shared.messages import FramePacket, PairAssembler, PairingStats, StereoPair


def decode_packet(packet: FramePacket) -> np.ndarray:
    if packet.encoding == "jpeg":
        img = cv2.imdecode(np.frombuffer(packet.payload, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"JPEG 解码失败 pair={packet.pair_id} side={packet.side}")
        return img
    if packet.encoding == "raw_bgr8":
        expected = packet.width * packet.height * 3
        if len(packet.payload) != expected:
            raise ValueError(
                f"raw 载荷长度不符: {len(packet.payload)} != {expected} (pair={packet.pair_id})"
            )
        return np.frombuffer(packet.payload, np.uint8).reshape(packet.height, packet.width, 3).copy()
    raise ValueError(f"未知编码: {packet.encoding}")


@dataclass
class ReceivedPair:
    pair: StereoPair
    left: np.ndarray
    right: np.ndarray
    # Opt-in per-pair timing; all zero unless pairs(measure_decode=True).
    decode_left_ms: float = 0.0
    decode_right_ms: float = 0.0
    t_poll_done_ns: int = 0
    t_decode_start_ns: int = 0
    t_decode_end_ns: int = 0

    @property
    def pair_id(self) -> int:
        return self.pair.pair_id

    @property
    def ts_diff_ns(self) -> int:
        return self.pair.ts_diff_ns


def select_latest_complete_packets(
    packets: List[FramePacket],
) -> Tuple[List[FramePacket], List[FramePacket]]:
    """从一批已到达的帧包中选出最新完整帧对，返回 (keep, dropped)。

    接收端一次唤醒可能读到多帧积压（左右帧是两条独立 multipart 消息）。
    只要这批里出现完整帧对，较老的帧对和更晚但还不完整的零散边都直接丢弃，
    只把最新完整帧对交给 PairAssembler；这样慢消费时不会在 ZMQ/TCP 队列里
    越积越旧。若这批里没有任何完整帧对（例如正常 30 fps 下只先到左帧），
    原样全部保留，交给 PairAssembler 等另一侧到达。
    """
    if not packets:
        return [], []
    sides: Dict[int, Set[str]] = {}
    for packet in packets:
        sides.setdefault(packet.pair_id, set()).add(packet.side)
    complete = [pid for pid, seen in sides.items() if "left" in seen and "right" in seen]
    if not complete:
        return list(packets), []
    latest = max(complete)
    keep = [p for p in packets if p.pair_id == latest]
    dropped = [p for p in packets if p.pair_id != latest]
    return keep, dropped


class ZmqPairSource:
    def __init__(
        self,
        endpoint: str,
        stale_s: float = 1.0,
        poll_ms: int = 100,
        drain_latest: bool = False,
        max_drain: int = 4096,
    ) -> None:
        try:
            import zmq
        except ImportError as exc:
            raise RuntimeError("缺少 pyzmq：pip install pyzmq（或 python3-zmq）") from exc
        if not isinstance(drain_latest, bool):
            raise ValueError("drain_latest 必须是 bool")
        if isinstance(max_drain, bool) or not isinstance(max_drain, int) or max_drain < 1:
            raise ValueError("max_drain 必须是 >=1 的整数")
        self.zmq = zmq
        self.ctx = zmq.Context.instance()
        self.sock = self.ctx.socket(zmq.SUB)
        self.sock.setsockopt(zmq.SUBSCRIBE, b"")
        self.sock.setsockopt(zmq.RCVHWM, 8)
        self.sock.connect(endpoint)
        self.poller = zmq.Poller()
        self.poller.register(self.sock, zmq.POLLIN)
        self.assembler = PairAssembler(stale_s=stale_s)
        self.poll_ms = max(1, int(poll_ms))
        self.endpoint = endpoint
        self.drain_latest = drain_latest
        self.max_drain = max_drain

    @property
    def stats(self) -> PairingStats:
        return self.assembler.stats

    def _recv_batch(self) -> List[FramePacket]:
        """非阻塞读完当前已经到达的所有消息，最多 max_drain 条。"""
        packets: List[FramePacket] = []
        while len(packets) < self.max_drain:
            sock = self.sock
            if sock is None:
                break
            try:
                parts = sock.recv_multipart(flags=self.zmq.NOBLOCK)
            except self.zmq.Again:
                break
            packets.append(FramePacket.from_parts(parts))
        return packets

    def pairs(
        self,
        max_pairs: Optional[int] = None,
        idle_timeout_s: Optional[float] = None,
        stop_event: Optional[threading.Event] = None,
        measure_decode: bool = False,
    ) -> Iterator[ReceivedPair]:
        """按到达顺序产出完整帧对；stop_event 置位后在最多一个 poll 周期内退出。

        measure_decode=True 时只额外记录解码/near-decode 的单调时钟（供 opt-in
        timeline 用）；默认 False 不调用时钟也不填计时字段。
        """
        if max_pairs is not None:
            max_pairs = int(max_pairs)
            if max_pairs < 0:
                raise ValueError("max_pairs 必须 >= 0（0 或 None 表示不限）")
            if max_pairs == 0:
                max_pairs = None
        if idle_timeout_s is not None:
            idle_timeout_s = float(idle_timeout_s)
            if not math.isfinite(idle_timeout_s) or idle_timeout_s <= 0:
                raise ValueError("idle_timeout_s 必须为正数或 None")
        emitted = 0
        t_poll_done = 0

        deadline = None if idle_timeout_s is None else time.monotonic() + idle_timeout_s
        try:
            while max_pairs is None or emitted < max_pairs:
                if stop_event is not None and stop_event.is_set():
                    break
                events = dict(self.poller.poll(self.poll_ms))
                if stop_event is not None and stop_event.is_set():
                    break
                if self.sock in events:
                    if measure_decode:
                        t_poll_done = time.perf_counter_ns()
                    if self.drain_latest:
                        packets = self._recv_batch()
                        keep, dropped = select_latest_complete_packets(packets)
                        if dropped:
                            stats = self.assembler.stats
                            stats.received += len(dropped)
                            stats.discarded += len(dropped)
                    else:
                        parts = self.sock.recv_multipart()
                        keep = [FramePacket.from_parts(parts)]
                    pairs = []
                    for packet in keep:
                        pairs.extend(self.assembler.add(packet))
                    for pair in pairs:
                        if stop_event is not None and stop_event.is_set():
                            break
                        if measure_decode:
                            t_decode_start = time.perf_counter_ns()
                            left = decode_packet(pair.left)
                            t_decode_split = time.perf_counter_ns()
                            right = decode_packet(pair.right)
                            t_decode_end = time.perf_counter_ns()
                            yield ReceivedPair(
                                pair, left, right,
                                decode_left_ms=(t_decode_split - t_decode_start) / 1e6,
                                decode_right_ms=(t_decode_end - t_decode_split) / 1e6,
                                t_poll_done_ns=t_poll_done,
                                t_decode_start_ns=t_decode_start,
                                t_decode_end_ns=t_decode_end,
                            )
                        else:
                            yield ReceivedPair(pair, decode_packet(pair.left), decode_packet(pair.right))
                        emitted += 1
                        if max_pairs is not None and emitted >= max_pairs:
                            break
                        deadline = (
                            None if idle_timeout_s is None else time.monotonic() + idle_timeout_s
                        )
                self.assembler.flush_stale()
                if deadline is not None and time.monotonic() > deadline:
                    break
                time.sleep(0)  # 让出 GIL，避免空转占满核心
        finally:
            self.close()

    def close(self) -> None:
        sock = getattr(self, "sock", None)
        if sock is not None:
            self.sock = None
            sock.close(0)


def recording_pair_summary(stats: PairingStats) -> dict:
    out = stats.as_dict()
    out["open_pairs"] = None
    return out
