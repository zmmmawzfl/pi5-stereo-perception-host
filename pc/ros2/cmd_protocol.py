"""Host→Pi 控制回传的线上格式：纯 Python，便于两端单测。"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from typing import Union

PROTOCOL_VERSION = 1


def _strict_number(value: object, name: str) -> float:
    """只接受 int/float（拒绝 bool、字符串等宽松转换），且必须是有限数。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} 必须是数值，收到 {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} 必须是有限数，收到 {value!r}")
    return number


def _strict_seq(value: object, name: str = "seq") -> int:
    """seq 必须是非负整数（bool 不算整数）。"""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} 必须是非负整数，收到 {value!r}")
    return value


@dataclass(frozen=True)
class Cmd:
    linear: float
    angular: float
    stamp: float
    seq: int = 0


def encode_cmd(linear: float, angular: float, stamp: float | None = None,
               seq: int = 0) -> bytes:
    lin = _strict_number(linear, "lin")
    ang = _strict_number(angular, "ang")
    st = _strict_number(time.monotonic() if stamp is None else stamp, "stamp")
    sq = _strict_seq(seq)
    payload = {
        "v": PROTOCOL_VERSION,
        "lin": lin,
        "ang": ang,
        # stamp 只用于发送端排序；两端 monotonic 时钟不同源，不能相减当网络延迟。
        "stamp": st,
        "seq": sq,
    }
    return json.dumps(payload, separators=(",", ":"), allow_nan=False).encode("utf-8")


def decode_cmd(payload: Union[bytes, bytearray, str]) -> Cmd:
    if isinstance(payload, (bytes, bytearray)):
        try:
            payload = payload.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(f"不是 UTF-8 文本: {exc}") from exc
    try:
        data = json.loads(payload)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"不是合法 JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"协议消息必须是 JSON 对象: {data!r}")
    version = data.get("v")
    if isinstance(version, bool) or not isinstance(version, int) or version != PROTOCOL_VERSION:
        raise ValueError(f"协议版本不匹配: {data!r}")
    try:
        linear = _strict_number(data["lin"], "lin")
        angular = _strict_number(data["ang"], "ang")
        stamp = _strict_number(data["stamp"], "stamp")
        seq = _strict_seq(data.get("seq", 0))
    except KeyError as exc:
        raise ValueError(f"控制字段缺失或类型错误: {data!r}") from exc
    except ValueError as exc:
        raise ValueError(f"控制字段缺失或类型错误: {data!r}（{exc}）") from exc
    return Cmd(linear, angular, stamp, seq)
