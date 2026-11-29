"""本机旧版 Foxglove Studio → 已授权 SDK 桥：仅只读 /stereo/points。

在本机已有合法 SSH 隧道监听 127.0.0.1:18765 时，从仓库根运行：
  python3 -m tools.foxglove_readonly_relay --listen-port 18766 --upstream-port 18765
Studio 自己连接 ws://127.0.0.1:18766；按 Ctrl-C 结束。需要可选依赖
websockets 15.x，不需要 ROS。不会创建隧道、透传请求头或处理远端凭据。
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import socket
import struct
import sys

HOST = "127.0.0.1"
TOPIC = "/stereo/points"
LEGACY = "foxglove.websocket.v1"
SDK = "foxglove.sdk.v1"
MAX_STUDIO = 16 * 1024
MAX_BRIDGE = 16 * 1024 * 1024
MAX_BRIDGE_TEXT = 2 * 1024 * 1024
LOCAL_ORIGIN = re.compile(r"https?://(?:127[.]0[.]0[.]1|localhost)(?::[0-9]{1,5})?")

# Wire references (verified subset only):
# https://github.com/foxglove/ws-protocol/blob/main/docs/spec.md
# https://github.com/foxglove/foxglove-sdk/tree/f46c02ea8ab27a1c1473a7fc09dfdedbd8727b20/rust/foxglove/src/protocol/v1
# Both v1 server MessageData frames: opcode 1, u32 LE subscription id, u64 LE ns, raw data.


class ProtocolError(ValueError):
    """继续转发可能混淆已订阅的话题时，断开而不是猜测。"""


def _json_object(frame, limit):
    if not isinstance(frame, str) or len(frame) > limit:
        return None

    def unique(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("duplicate JSON fields")
        return obj

    try:
        obj = json.loads(frame, object_pairs_hook=unique)
    except (ValueError, RecursionError):
        return None
    return obj if isinstance(obj, dict) and isinstance(obj.get("op"), str) else None


def _id(value, maximum):
    return type(value) is int and 0 <= value <= maximum  # Do not accept JSON true as 1.


def _points_channel(channel):
    if not (isinstance(channel, dict) and _id(channel.get("id"), (1 << 53) - 1)
            and channel.get("topic") == TOPIC and channel.get("encoding") == "cdr"
            and channel.get("schemaName") in ("sensor_msgs/msg/PointCloud2", "sensor_msgs/PointCloud2")
            and isinstance(channel.get("schema"), str) and channel["schema"]):
        return None
    result = {key: channel[key] for key in ("id", "topic", "encoding", "schemaName", "schema")}
    if "schemaEncoding" in channel:
        if channel["schemaEncoding"] not in ("ros2msg", "ros2idl"):
            return None
        result["schemaEncoding"] = channel["schemaEncoding"]
    return result


class PointCloudSession:
    """每个合法握手单独跟踪一个已广告点云、最多一个订阅，不共享状态。"""

    def __init__(self):
        self.ready = False
        self.time = False
        self.channel = None
        self.subscription = None

    def from_studio(self, frame):
        msg = _json_object(frame, MAX_STUDIO)
        if msg is None or self.channel is None:
            return None
        if msg["op"] == "subscribe" and set(msg) == {"op", "subscriptions"}:
            subs = msg["subscriptions"]
            if self.subscription is not None or not isinstance(subs, list) or len(subs) != 1:
                return None
            sub = subs[0]
            if not (isinstance(sub, dict) and set(sub) == {"id", "channelId"}
                    and _id(sub["id"], 0xFFFFFFFF) and type(sub["channelId"]) is int
                    and sub["channelId"] == self.channel["id"]):
                return None
            self.subscription = sub["id"]
            return {"op": "subscribe", "subscriptions": [{"id": self.subscription, "channelId": self.channel["id"]}]}
        if msg["op"] == "unsubscribe" and set(msg) == {"op", "subscriptionIds"}:
            ids = msg["subscriptionIds"]
            if not (isinstance(ids, list) and len(ids) == 1 and _id(ids[0], 0xFFFFFFFF)
                    and ids[0] == self.subscription):
                return None
            self.subscription = None
            return {"op": "unsubscribe", "subscriptionIds": [ids[0]]}
        return None  # No client binary messages, publish, parameters, services, assets, etc.

    def from_bridge(self, frame):
        if isinstance(frame, bytes):
            if not self.ready or not frame or len(frame) > MAX_BRIDGE:
                return None
            if frame[0] == 1 and len(frame) >= 13 and struct.unpack_from("<I", frame, 1)[0] == self.subscription:
                return frame  # Preserve the original frame, timestamp and CDR payload.
            if self.time and frame[0] == 2 and len(frame) == 9:
                return frame
            return None

        msg = _json_object(frame, MAX_BRIDGE_TEXT)
        if msg is None:
            raise ProtocolError("invalid bridge control message")
        op = msg["op"]
        if op == "serverInfo":
            caps = msg.get("capabilities")
            if self.ready or not isinstance(msg.get("name"), str) or not isinstance(caps, list):
                raise ProtocolError("invalid serverInfo")
            self.ready = True
            self.time = "time" in caps
            info = {"op": op, "name": msg["name"], "capabilities": ["time"] if self.time else []}
            if isinstance(msg.get("sessionId"), str):
                info["sessionId"] = msg["sessionId"]
            return info
        if not self.ready:
            raise ProtocolError("missing serverInfo")
        if op == "advertise":
            channels = msg.get("channels")
            if not isinstance(channels, list):
                raise ProtocolError("invalid advertisement")
            seen = set()
            added = []
            for ch in channels:
                if not isinstance(ch, dict) or not _id(ch.get("id"), (1 << 64) - 1) or ch["id"] in seen:
                    raise ProtocolError("invalid or duplicate advertised channel id")
                seen.add(ch["id"])
                allowed = _points_channel(ch)
                if self.channel is not None and ch["id"] == self.channel["id"] and allowed != self.channel:
                    raise ProtocolError("advertised point-cloud channel changed")
                if allowed is not None and self.channel is None:
                    self.channel = allowed
                    added.append(allowed)
            return {"op": op, "channels": added}  # Never advertise a different upstream topic.
        if op == "unadvertise":
            ids = msg.get("channelIds")
            if not isinstance(ids, list) or not all(_id(i, (1 << 64) - 1) for i in ids):
                raise ProtocolError("invalid channel withdrawal")
            if self.channel is not None and self.channel["id"] in ids:
                old = self.channel["id"]
                self.channel = self.subscription = None
                return {"op": op, "channelIds": [old]}
        return None


def _wire(msg):
    return msg if isinstance(msg, bytes) else json.dumps(msg, separators=(",", ":"))


async def _copy_session(studio, bridge):
    state = PointCloudSession()
    subscriptions = frames = payload_bytes = 0

    async def to_bridge():
        nonlocal subscriptions
        async for raw in studio:
            msg = state.from_studio(raw)
            if msg is not None:
                await bridge.send(_wire(msg))
                if msg["op"] == "subscribe":
                    subscriptions += 1
                    sid = msg["subscriptions"][0]["id"]
                    print(f"SUBSCRIBED topic={TOPIC} subscriptions={subscriptions} id={sid}", flush=True)

    async def to_studio():
        nonlocal frames, payload_bytes
        async for raw in bridge:
            msg = state.from_bridge(raw)
            if msg is not None:
                await studio.send(_wire(msg))
                if isinstance(msg, bytes) and msg[0] == 1:
                    frames += 1
                    payload_bytes += len(msg) - 13
                    if frames == 1 or frames % 100 == 0:
                        print(f"FORWARDED topic={TOPIC} frames={frames} payload_bytes={payload_bytes}", flush=True)

    pumps = [asyncio.create_task(to_bridge()), asyncio.create_task(to_studio())]
    try:
        done, _ = await asyncio.wait(pumps, return_when=asyncio.FIRST_COMPLETED)
        for task in done:
            task.result()
    finally:
        for task in pumps:
            task.cancel()
        await asyncio.gather(*pumps, return_exceptions=True)
        print(f"CLOSED topic={TOPIC} subscriptions={subscriptions} frames={frames} payload_bytes={payload_bytes}", flush=True)


async def start_relay(listen_port, upstream_port):
    """返回可关闭的本机 WebSocket 服务；测试可用 listen_port=0 取得临时端口。"""
    try:
        import websockets
        from websockets.asyncio.client import connect
        from websockets.asyncio.server import serve
        from websockets.exceptions import ConnectionClosed, WebSocketException
    except ImportError as exc:
        raise RuntimeError("requires optional Python package websockets 15.x") from exc
    if websockets.__version__.split(".")[0] != "15":
        raise RuntimeError("requires optional Python package websockets 15.x")
    if not (0 <= listen_port <= 65535 and 1 <= upstream_port <= 65535 and listen_port != upstream_port):
        raise ValueError("invalid or identical local ports")

    async def handle(studio):
        if studio.request.path != "/" or studio.subprotocol != LEGACY:
            await studio.close(1008, "only the local legacy Studio root endpoint is supported")
            return
        try:
            # A preconnected loopback socket fixes the destination and prevents HTTP redirects.
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as tcp:
                tcp.setblocking(False)
                await asyncio.wait_for(asyncio.get_running_loop().sock_connect(tcp, (HOST, upstream_port)), 5)
                async with connect(f"ws://{HOST}:{upstream_port}", sock=tcp, proxy=None, subprotocols=[SDK],
                                   compression=None, max_size=MAX_BRIDGE, max_queue=4,
                                   open_timeout=5, close_timeout=2) as bridge:
                    if bridge.subprotocol != SDK:
                        raise ProtocolError("upstream did not negotiate SDK v1")
                    await _copy_session(studio, bridge)
        except ConnectionClosed:
            pass
        except (OSError, asyncio.TimeoutError, ValueError, WebSocketException) as exc:
            print(f"RELAY_ERROR {type(exc).__name__}: local bridge unavailable or unsupported", file=sys.stderr, flush=True)
            await studio.close(1011, "local bridge unavailable or unsupported")

    return await serve(handle, HOST, listen_port, subprotocols=[LEGACY], origins=[None, LOCAL_ORIGIN],
                       compression=None, max_size=MAX_STUDIO, max_queue=4, open_timeout=5, close_timeout=2)


async def _run(listen_port, upstream_port):
    async with await start_relay(listen_port, upstream_port) as service:
        port = service.sockets[0].getsockname()[1]
        print(f"READY ws://{HOST}:{port} -> ws://{HOST}:{upstream_port} topic={TOPIC}", flush=True)
        # Cancellation must reach the WebSocket context, which closes active clients too.
        await asyncio.get_running_loop().create_future()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--listen-port", type=int, default=18766, help="本机旧 Studio 只读入口（默认 18766）")
    parser.add_argument("--upstream-port", type=int, default=18765, help="已授权本机回环隧道端口（默认 18765）")
    args = parser.parse_args()
    if not all(1 <= p <= 65535 for p in (args.listen_port, args.upstream_port)) or args.listen_port == args.upstream_port:
        parser.error("请指定两个不同的 1..65535 本机端口")
    try:
        asyncio.run(_run(args.listen_port, args.upstream_port))
    except KeyboardInterrupt:
        pass
    except (OSError, RuntimeError) as exc:
        parser.exit(1, f"relay: {exc}\n")


if __name__ == "__main__":
    main()
