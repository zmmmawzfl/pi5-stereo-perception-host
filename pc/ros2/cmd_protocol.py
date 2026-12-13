"""Host→Pi 控制回传的线上格式：纯 Python，便于两端单测。"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from typing import Union

PROTOCOL_VERSION = 1


@dataclass(frozen=True)
class Cmd:
    linear: float
    angular: float
    stamp: float
    seq: int = 0


def encode_cmd(linear: float, angular: float, stamp: float | None = None,
               seq: int = 0) -> bytes:
    payload = {
        "v": PROTOCOL_VERSION,
        "lin": float(linear),
        "ang": float(angular),
        # stamp 只用于发送端排序；两端 monotonic 时钟不同源，不能相减当网络延迟。
        "stamp": float(time.monotonic() if stamp is None else stamp),
        "seq": int(seq),
    }
    return json.dumps(payload, separators=(",", ":"), allow_nan=False).encode("utf-8")


def decode_cmd(payload: Union[bytes, bytearray, str]) -> Cmd:
    if isinstance(payload, (bytes, bytearray)):
        payload = payload.decode("utf-8")
    try:
        data = json.loads(payload)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"不是合法 JSON: {exc}") from exc
    if not isinstance(data, dict) or data.get("v") != PROTOCOL_VERSION:
        raise ValueError(f"协议版本不匹配: {data!r}")
    try:
        linear = float(data["lin"])
        angular = float(data["ang"])
        stamp = float(data["stamp"])
        seq = int(data.get("seq", 0))
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"控制字段缺失或类型错误: {data!r}") from exc
    if not (math.isfinite(linear) and math.isfinite(angular) and math.isfinite(stamp)):
        raise ValueError(f"控制字段必须是有限数: {data!r}")
    return Cmd(linear, angular, stamp, seq)
