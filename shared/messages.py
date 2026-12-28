"""跨 Pi / PC 的帧消息格式与配对逻辑。

设计要点（阶段一前必须定死）：
  * 每帧自带 ``pair_id``：配对只认 id，绝不依赖"先收到左再收到右"。
  * 每帧自带 ``sensor_ts_ns``（Pi 端 SensorTimestamp，单调、同源）与
    ``capture_wall_ns``（墙钟，仅用于跨机诊断）。
  * 传输通道与配对逻辑解耦：ZMQ 多段消息、文件、内存队列共用同一 header。

线格式（bytes / ZMQ 多段）::

    MAGIC(4) | header_len(uint32 LE) | header(JSON utf-8) | payload

ZMQ 优先使用多段 ``[header_json, payload]``，避免一次大拷贝。
"""
from __future__ import annotations

import json
import struct
import time
from dataclasses import dataclass, field, replace
from typing import Any, Dict, Iterable, List, Optional, Tuple

MAGIC = b"SDP1"
PROTOCOL_VERSION = 1
HEADER_PREFIX = struct.Struct("<4sI")

# 编码标识：raw_bgr8 为无损原始帧，jpeg / h264 为压缩通道
ENCODINGS = ("raw_bgr8", "jpeg", "h264")


class ProtocolError(ValueError):
    """线格式非法。"""


def _header_int(header: Dict[str, Any], key: str, *, minimum: int | None = None) -> int:
    """读取 header 整数字段：拒绝缺失、bool、float/字符串等宽松转换。"""
    if key not in header:
        raise ProtocolError(f"header 缺少字段 {key!r}")
    value = header[key]
    if isinstance(value, bool) or not isinstance(value, int):
        raise ProtocolError(f"header.{key} 必须是整数，收到 {value!r}")
    if minimum is not None and value < minimum:
        raise ProtocolError(f"header.{key} 必须 >= {minimum}，收到 {value}")
    return value


def _header_str(header: Dict[str, Any], key: str) -> str:
    if key not in header:
        raise ProtocolError(f"header 缺少字段 {key!r}")
    value = header[key]
    if not isinstance(value, str):
        raise ProtocolError(f"header.{key} 必须是字符串，收到 {value!r}")
    return value


@dataclass(frozen=True)
class FramePacket:
    """单目一帧 + 其元数据。"""

    pair_id: int
    seq: int
    side: str  # "left" | "right"
    sensor_ts_ns: int
    capture_wall_ns: int
    width: int
    height: int
    encoding: str
    payload: bytes
    version: int = PROTOCOL_VERSION

    def __post_init__(self) -> None:
        if isinstance(self.version, bool) or not isinstance(self.version, int) \
                or self.version != PROTOCOL_VERSION:
            raise ProtocolError(f"协议版本不支持: {self.version!r}")
        if isinstance(self.pair_id, bool) or not isinstance(self.pair_id, int) \
                or self.pair_id < 0:
            raise ProtocolError(f"pair_id 必须是非负整数，收到 {self.pair_id!r}")
        if isinstance(self.seq, bool) or not isinstance(self.seq, int):
            raise ProtocolError(f"seq 必须是整数，收到 {self.seq!r}")
        for name in ("sensor_ts_ns", "capture_wall_ns"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ProtocolError(f"{name} 必须是非负整数，收到 {value!r}")
        if self.side not in ("left", "right"):
            raise ProtocolError(f"side 必须是 left/right，收到 {self.side!r}")
        if self.encoding not in ENCODINGS:
            raise ProtocolError(f"未知编码 {self.encoding!r}")
        for name in ("width", "height"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ProtocolError(f"{name} 必须是正整数，收到 {value!r}")
        if not isinstance(self.payload, (bytes, bytearray)):
            raise ProtocolError(f"payload 必须是 bytes，收到 {type(self.payload).__name__}")
        if not self.payload:
            raise ProtocolError("payload 为空")

    # ---- 头部 ----
    def header(self) -> Dict[str, Any]:
        return {
            "v": self.version,
            "pair_id": int(self.pair_id),
            "seq": int(self.seq),
            "side": self.side,
            "sensor_ts_ns": int(self.sensor_ts_ns),
            "capture_wall_ns": int(self.capture_wall_ns),
            "w": int(self.width),
            "h": int(self.height),
            "enc": self.encoding,
            "bytes": len(self.payload),
        }

    def header_json(self) -> bytes:
        return json.dumps(self.header(), separators=(",", ":"), ensure_ascii=True).encode()

    @classmethod
    def from_header(cls, header: Dict[str, Any], payload: bytes) -> "FramePacket":
        if not isinstance(header, dict):
            raise ProtocolError(f"header 必须是 JSON 对象，收到 {type(header).__name__}")
        if not isinstance(payload, (bytes, bytearray, memoryview)):
            raise ProtocolError(f"payload 必须是 bytes，收到 {type(payload).__name__}")
        payload = bytes(payload)
        version = _header_int(header, "v")
        if version != PROTOCOL_VERSION:
            raise ProtocolError(f"协议版本不支持: {version!r}")
        declared = _header_int(header, "bytes", minimum=0)
        if declared != len(payload):
            raise ProtocolError(
                f"payload 长度不符: header={declared} actual={len(payload)}"
            )
        return cls(
            pair_id=_header_int(header, "pair_id", minimum=0),
            seq=_header_int(header, "seq"),
            side=_header_str(header, "side"),
            sensor_ts_ns=_header_int(header, "sensor_ts_ns", minimum=0),
            capture_wall_ns=_header_int(header, "capture_wall_ns", minimum=0),
            width=_header_int(header, "w", minimum=1),
            height=_header_int(header, "h", minimum=1),
            encoding=_header_str(header, "enc"),
            payload=payload,
        )

    # ---- 编解码 ----
    def encode(self) -> bytes:
        header = self.header_json()
        return HEADER_PREFIX.pack(MAGIC, len(header)) + header + self.payload

    @classmethod
    def decode(cls, blob: bytes) -> "FramePacket":
        if not isinstance(blob, (bytes, bytearray, memoryview)):
            raise ProtocolError(f"帧数据必须是 bytes，收到 {type(blob).__name__}")
        blob = bytes(blob)
        if len(blob) < HEADER_PREFIX.size:
            raise ProtocolError("数据短于帧头")
        magic, hlen = HEADER_PREFIX.unpack_from(blob, 0)
        if magic != MAGIC:
            raise ProtocolError(f"magic 不匹配: {magic!r}")
        start = HEADER_PREFIX.size
        end = start + hlen
        if end > len(blob):
            raise ProtocolError("header 长度越界")
        try:
            header = json.loads(blob[start:end].decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise ProtocolError(f"header 解析失败: {exc}") from exc
        return cls.from_header(header, blob[end:])

    def to_parts(self) -> List[bytes]:
        """ZMQ 多段：[header, payload]。"""
        return [self.header_json(), self.payload]

    @classmethod
    def from_parts(cls, parts: Iterable[bytes]) -> "FramePacket":
        try:
            parts = list(parts)
        except TypeError as exc:
            raise ProtocolError("消息段必须是可迭代的 bytes 列表") from exc
        if len(parts) != 2:
            raise ProtocolError(f"需要 2 段消息，收到 {len(parts)} 段")
        if not isinstance(parts[0], (bytes, bytearray, memoryview)) \
                or not isinstance(parts[1], (bytes, bytearray, memoryview)):
            raise ProtocolError("消息段必须是 bytes")
        try:
            header = json.loads(bytes(parts[0]).decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise ProtocolError(f"header 解析失败: {exc}") from exc
        return cls.from_header(header, parts[1])

    # ---- 便捷 ----
    @property
    def ts_ms(self) -> float:
        return self.sensor_ts_ns / 1e6


@dataclass(frozen=True)
class StereoPair:
    """一对已配好的左右帧。"""

    pair_id: int
    seq: int
    left: FramePacket
    right: FramePacket

    def __post_init__(self) -> None:
        for name in ("pair_id", "seq"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ProtocolError(f"{name} 必须是非负整数，收到 {value!r}")
        if self.left.pair_id != self.pair_id or self.right.pair_id != self.pair_id:
            raise ProtocolError("pair_id 不一致")
        if self.left.side != "left" or self.right.side != "right":
            raise ProtocolError("左右帧顺序错误")
        if self.left.seq != self.right.seq:
            raise ProtocolError(
                f"左右帧 seq 不一致: left={self.left.seq} right={self.right.seq}"
            )
        if self.seq != self.left.seq:
            raise ProtocolError(
                f"pair.seq 与帧 seq 不一致: pair={self.seq} frame={self.left.seq}"
            )

    @property
    def ts_diff_ns(self) -> int:
        """右 - 左。中位数应接近 0；若设备存在固定偏移，由服务端补偿。"""
        return self.right.sensor_ts_ns - self.left.sensor_ts_ns

    @property
    def avg_wall_ns(self) -> int:
        return (self.left.capture_wall_ns + self.right.capture_wall_ns) // 2


@dataclass
class PairingStats:
    """配对质量计数器。"""

    received: int = 0
    emitted: int = 0
    duplicates: int = 0
    orphans: int = 0
    out_of_order: int = 0
    discarded: int = 0
    ts_diff_ms: List[float] = field(default_factory=list)

    def as_dict(self) -> Dict[str, Any]:
        from .stats import summarize

        return {
            "received": self.received,
            "emitted": self.emitted,
            "duplicates": self.duplicates,
            "orphans": self.orphans,
            "out_of_order": self.out_of_order,
            "discarded": self.discarded,
            "ts_diff_ms": summarize(self.ts_diff_ms),
        }


class PairAssembler:
    """按 pair_id 重组左右帧，与传输方式无关。

    - 乱序到达：只要 pair_id 相同即可配；
    - 重复到达：计数并丢弃，不覆盖已收集的一侧；
    - 单边丢失：超时后计入 orphan 并淘汰，绝不跨 pair 拼接。

    跨 pair 顺序假设：pair_id 单调（同一发送端顺序递增）。已经发出更大 pair 后
    才到达的旧 pair 帧计入 out_of_order 并丢弃，不做跨 pair 重排；因此乱序
    保证只针对同一 pair 的左右帧，而不是任意 pair 之间的重排。
    """

    def __init__(self, stale_s: float = 1.0, max_open: int = 64) -> None:
        self.stale_s = float(stale_s)
        if isinstance(stale_s, bool) or not (self.stale_s >= 0.0) \
                or self.stale_s == float("inf"):
            raise ValueError(f"stale_s 必须是有限非负数，收到 {stale_s!r}")
        if isinstance(max_open, bool) or not isinstance(max_open, int) or max_open < 1:
            raise ValueError(f"max_open 必须是 >=1 的整数，收到 {max_open!r}")
        self.max_open = max_open
        self._open: Dict[int, Dict[str, FramePacket]] = {}
        self._first_seen: Dict[int, float] = {}
        self._last_emitted = -1
        self.stats = PairingStats()

    @property
    def open_pairs(self) -> int:
        return len(self._open)

    def add(self, packet: FramePacket, now_ns: Optional[int] = None) -> List[StereoPair]:
        """送入一帧，返回本次凑齐的所有 StereoPair（通常 0 或 1 个）。"""
        if not isinstance(packet, FramePacket):
            raise TypeError(f"packet 必须是 FramePacket，收到 {type(packet).__name__}")
        if now_ns is None:
            now = time.monotonic_ns()
        else:
            if isinstance(now_ns, bool) or not isinstance(now_ns, int) or now_ns < 0:
                raise ValueError(f"now_ns 必须是非负整数，收到 {now_ns!r}")
            now = now_ns
        self.stats.received += 1

        if packet.pair_id < self._last_emitted:
            # 已经越过这个 pair：迟到帧直接丢弃，但单独计数（不是重复）
            self.stats.out_of_order += 1
            return []
        if packet.pair_id == self._last_emitted:
            self.stats.duplicates += 1
            return []

        slot = self._open.setdefault(packet.pair_id, {})
        self._first_seen.setdefault(packet.pair_id, now)

        if packet.side in slot:
            self.stats.duplicates += 1
            return []

        slot[packet.side] = packet
        self._evict_overflow(now)

        out: List[StereoPair] = []
        if "left" in slot and "right" in slot:
            left_pkt = slot["left"]
            right_pkt = slot["right"]
            if left_pkt.seq != right_pkt.seq:
                raise ProtocolError(
                    f"pair {packet.pair_id} 左右帧 seq 不一致: "
                    f"left={left_pkt.seq} right={right_pkt.seq}"
                )
            pair = StereoPair(
                pair_id=packet.pair_id,
                seq=left_pkt.seq,
                left=left_pkt,
                right=right_pkt,
            )
            del self._open[packet.pair_id]
            self._first_seen.pop(packet.pair_id, None)

            self._last_emitted = max(self._last_emitted, packet.pair_id)

            self.stats.emitted += 1
            self.stats.ts_diff_ms.append(pair.ts_diff_ns / 1e6)
            out.append(pair)
        return out

    def flush_stale(self, now_ns: Optional[int] = None, force: bool = False) -> List[int]:
        """淘汰超时或强制的未配对槽位，返回被淘汰的 pair_id 列表。"""
        if now_ns is None:
            now = time.monotonic_ns()
        else:
            if isinstance(now_ns, bool) or not isinstance(now_ns, int) or now_ns < 0:
                raise ValueError(f"now_ns 必须是非负整数，收到 {now_ns!r}")
            now = now_ns
        cutoff = self.stale_s * 1e9
        dead = [
            pid
            for pid, ts in self._first_seen.items()
            if force or (now - ts) > cutoff
        ]
        for pid in dead:
            self._open.pop(pid, None)
            self._first_seen.pop(pid, None)
            self.stats.orphans += 1
        return dead

    def _evict_overflow(self, now_ns: int) -> None:
        if len(self._open) <= self.max_open:
            return
        # 淘汰最老的槽位，防止内存无界增长
        oldest = sorted(self._first_seen.items(), key=lambda kv: kv[1])
        for pid, _ in oldest[: len(self._open) - self.max_open]:
            self._open.pop(pid, None)
            self._first_seen.pop(pid, None)
            self.stats.orphans += 1


def make_packet(
    pair_id: int,
    seq: int,
    side: str,
    sensor_ts_ns: int,
    width: int,
    height: int,
    encoding: str,
    payload: bytes,
    capture_wall_ns: Optional[int] = None,
) -> FramePacket:
    """构造 FramePacket；墙钟默认取当前时间。"""
    return FramePacket(
        pair_id=int(pair_id),
        seq=int(seq),
        side=side,
        sensor_ts_ns=int(sensor_ts_ns),
        capture_wall_ns=int(capture_wall_ns if capture_wall_ns is not None else time.time_ns()),
        width=int(width),
        height=int(height),
        encoding=encoding,
        payload=payload,
    )


def with_payload(packet: FramePacket, payload: bytes, encoding: Optional[str] = None) -> FramePacket:
    """替换载荷（例如编码后重新打包）。"""
    return replace(
        packet,
        payload=payload,
        encoding=encoding or packet.encoding,
        capture_wall_ns=packet.capture_wall_ns,
    )
