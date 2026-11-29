"""仅用本地回环验证只读兼容，不启动 ROS、相机或浏览器。"""
import asyncio
import contextlib
import io
import json
import struct
import unittest
from functools import wraps
from unittest.mock import patch

from tools import foxglove_readonly_relay as relay

try:
    import websockets
    from websockets.asyncio.client import connect
    from websockets.asyncio.server import serve
    from websockets.exceptions import ConnectionClosed, InvalidStatus
    HAS_WEBSOCKETS_15 = websockets.__version__.split(".")[0] == "15"
except ImportError:
    HAS_WEBSOCKETS_15 = False


CHANNEL = {"id": 4, "topic": relay.TOPIC, "encoding": "cdr", "schemaName": "sensor_msgs/msg/PointCloud2",
           "schemaEncoding": "ros2msg", "schema": "std_msgs/Header header\nuint32 height\n"}
HIDDEN = dict(CHANNEL, id=6, topic="/other")
INFO = {"op": "serverInfo", "name": "test bridge", "capabilities": ["services", "clientPublish", "time", "assets"],
        "sessionId": "test-session", "supportedEncodings": ["cdr"], "metadata": {"test": "not forwarded"}}
SAFE_INFO = {"op": "serverInfo", "name": "test bridge", "capabilities": ["time"], "sessionId": "test-session"}
SUB = {"op": "subscribe", "subscriptions": [{"id": 0, "channelId": CHANNEL["id"]}]}
UNSUB = {"op": "unsubscribe", "subscriptionIds": [0]}
TIME = struct.pack("<BQ", 2, 2**63 + 1)
DATA = struct.pack("<BIQ", 1, 0, 2**63 + 17) + b"\x00\x01\x00\x00" + bytes(range(256))
OTHER_DATA = struct.pack("<BIQ", 1, 1, 0) + b"other"


def advertise(*channels):
    return {"op": "advertise", "channels": list(channels)}


class TestPointCloudPolicy(unittest.TestCase):
    def setUp(self):
        self.state = relay.PointCloudSession()
        self.assertEqual(self.state.from_bridge(json.dumps(INFO)), SAFE_INFO)
        self.assertEqual(self.state.from_bridge(json.dumps(advertise(HIDDEN, dict(CHANNEL, metadata={"x": "y"})))),
                         advertise(CHANNEL))

    def test_only_single_advertised_points_subscription_and_time(self):
        state = self.state
        for raw in (DATA, OTHER_DATA, b"", b"\x01" * 12, b"\x03" + TIME, TIME + b"x"):
            self.assertIsNone(state.from_bridge(raw))
        self.assertIs(state.from_bridge(TIME), TIME)
        self.assertEqual(state.from_studio(json.dumps(SUB)), SUB)
        self.assertIsNone(state.from_studio(json.dumps(SUB)))
        self.assertIs(state.from_bridge(DATA), DATA)  # Exact same frame, not decoded/re-encoded.
        self.assertIsNone(state.from_bridge(OTHER_DATA))
        with patch.object(relay, "MAX_BRIDGE", len(DATA) - 1):
            self.assertIsNone(state.from_bridge(DATA))
        self.assertEqual(state.from_studio(json.dumps(UNSUB)), UNSUB)
        self.assertIsNone(state.from_bridge(DATA))
        self.assertIsNone(state.from_studio(json.dumps(UNSUB)))
        other = relay.PointCloudSession()
        other.from_bridge(json.dumps(dict(INFO, capabilities=[])))
        self.assertIsNone(other.from_bridge(TIME))
        self.assertIsNone(other.from_studio(json.dumps(SUB)))

    def test_client_operations_cannot_escape_allowlist(self):
        for op in ("advertise", "unadvertise", "publish", "setParameters", "getParameters", "subscribeParameterUpdates",
                   "callService", "fetchAsset", "subscribeConnectionGraph", "serverInfo", "time", "unknown"):
            with self.subTest(op=op):
                self.assertIsNone(self.state.from_studio(json.dumps(dict(SUB, op=op))))
        invalid = [b"\x01" + DATA, b"\x02" + DATA, "{}", "null", "[{}]", "[" * 3000, '{"op":1}',
                   json.dumps(SUB) + " " * relay.MAX_STUDIO, '{"op":"subscribe","op":"subscribe","subscriptions":[]}',
                   json.dumps(dict(SUB, extra=1)), json.dumps(dict(SUB, subscriptions=SUB["subscriptions"] * 2))]
        for sid, cid in ((False, 4), (0.0, 4), (-1, 4), (2**32, 4), (0, True), (0, 4.0), (0, 6), (0, [])):
            invalid.append(json.dumps({"op": "subscribe", "subscriptions": [{"id": sid, "channelId": cid}]}))
        invalid.append(json.dumps({"op": "subscribe", "subscriptions": [dict(SUB["subscriptions"][0], extra=1)]}))
        for index, raw in enumerate(invalid):
            with self.subTest(index=index):
                self.assertIsNone(self.state.from_studio(raw))
                self.assertIsNone(self.state.subscription)
        self.state.from_studio(json.dumps(SUB))
        for ids in ([False], [0.0], [1], [0, 1], [], None):
            self.assertIsNone(self.state.from_studio(json.dumps(dict(UNSUB, subscriptionIds=ids))))
            self.assertIs(self.state.from_bridge(DATA), DATA)

    def test_withdrawal_and_invalid_or_incompatible_advertisements(self):
        state = self.state
        self.assertEqual(state.from_studio(json.dumps(SUB)), SUB)
        self.assertIsNone(state.from_bridge(json.dumps({"op": "unadvertise", "channelIds": [6]})))
        self.assertEqual(state.from_bridge(json.dumps({"op": "unadvertise", "channelIds": [4, 6]})),
                         {"op": "unadvertise", "channelIds": [4]})
        self.assertIsNone(state.from_studio(json.dumps(SUB)))
        self.assertIsNone(state.from_bridge(DATA))
        for bad in (dict(CHANNEL, topic=relay.TOPIC + "2"), dict(CHANNEL, schemaName="other"),
                    dict(CHANNEL, encoding="json"), dict(CHANNEL, schemaEncoding="protobuf"), dict(CHANNEL, schema="")):
            self.assertEqual(state.from_bridge(json.dumps(advertise(bad))), advertise())
        self.assertEqual(state.from_bridge(json.dumps(advertise(CHANNEL))), advertise(CHANNEL))
        self.assertIsNone(state.from_bridge(DATA))  # A fresh subscription is required.
        for arbitrary in ("status", "parameterValues", "advertiseServices", "connectionGraphUpdate", "fetchAssetResponse"):
            self.assertIsNone(state.from_bridge(json.dumps({"op": arbitrary, "unexpected": "not forwarded"})))
        for control in (dict(INFO), advertise(CHANNEL, CHANNEL), advertise(dict(CHANNEL, topic="/redefined")),
                        advertise(dict(CHANNEL, id=True)), {"op": "unadvertise", "channelIds": [True]}):
            with self.subTest(control=control["op"]), self.assertRaises(relay.ProtocolError):
                state.from_bridge(json.dumps(control))
        for invalid in ("not JSON", "[" * 3000, json.dumps(advertise()) + " " * relay.MAX_BRIDGE_TEXT):
            with self.assertRaises(relay.ProtocolError):
                relay.PointCloudSession().from_bridge(invalid)
        with self.assertRaises(relay.ProtocolError):
            relay.PointCloudSession().from_bridge(json.dumps(advertise(CHANNEL)))


def _bounded(test):
    """Bound the entire socket scenario, including handshakes, on Python 3.10+."""
    @wraps(test)
    async def run(self):
        return await asyncio.wait_for(test(self), timeout=5)
    return run


@unittest.skipUnless(HAS_WEBSOCKETS_15, "local socket tests require optional websockets 15.x")
class TestLoopbackRelay(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.received = []
        self.handshakes = []
        self.bridge_closed = asyncio.Event()

    async def server(self, handler, **kwargs):
        server = await serve(handler, relay.HOST, 0, **kwargs)
        self.addAsyncCleanup(server.wait_closed)
        self.addCleanup(server.close)
        return server.sockets[0].getsockname()[1]

    async def proxy(self, up_port):
        service = await relay.start_relay(0, up_port)
        self.addAsyncCleanup(service.wait_closed)
        self.addCleanup(service.close)
        host, port = service.sockets[0].getsockname()[:2]
        self.assertEqual(host, "127.0.0.1")
        return f"ws://{host}:{port}"

    async def bridge(self, ws):
        self.handshakes.append((ws.subprotocol, ws.request.headers.get("Sec-WebSocket-Protocol"),
                                ws.request.path, ws.request.headers.get("Authorization"),
                                ws.request.headers.get("Cookie"), ws.request.headers.get("Origin")))
        try:
            await ws.send(json.dumps(INFO))
            await ws.send(json.dumps(advertise(HIDDEN, CHANNEL)))
            async for raw in ws:
                self.received.append(json.loads(raw) if isinstance(raw, str) else raw)
                if self.received[-1] == SUB:
                    for msg in (OTHER_DATA, b"\x03ignored", DATA, TIME):
                        await ws.send(msg)
                elif self.received[-1] == UNSUB:
                    await ws.send(DATA)  # In flight after unsubscribe; must not reach Studio.
                    await ws.send(TIME)
        except ConnectionClosed:
            pass
        finally:
            self.bridge_closed.set()

    @_bounded
    async def test_two_handshakes_controls_exact_data_and_downstream_close(self):
        uri = await self.proxy(await self.server(self.bridge, subprotocols=[relay.SDK]))
        lines = io.StringIO()
        with contextlib.redirect_stdout(lines):
            async with connect(uri, subprotocols=[relay.LEGACY], origin="http://127.0.0.1:34923", proxy=None,
                               additional_headers={"Authorization": "synthetic", "Cookie": "synthetic=1"}) as studio:
                self.assertEqual(studio.subprotocol, relay.LEGACY)
                self.assertEqual(json.loads(await studio.recv()), SAFE_INFO)
                self.assertEqual(json.loads(await studio.recv()), advertise(CHANNEL))
                for bad in (json.dumps(advertise(CHANNEL)), b"\x01client data", json.dumps({"op": "getParameters"}),
                            json.dumps({"op": "subscribe", "subscriptions": [{"id": 7, "channelId": 6}]})):
                    await studio.send(bad)
                await studio.send(json.dumps(SUB))
                self.assertEqual(await studio.recv(), DATA)
                self.assertEqual(await studio.recv(), TIME)
                await studio.send(json.dumps(UNSUB))
                self.assertEqual(await studio.recv(), TIME)
            await self.bridge_closed.wait()
        self.assertEqual(self.handshakes, [(relay.SDK, relay.SDK, "/", None, None, None)])
        self.assertEqual(self.received, [SUB, UNSUB])
        self.assertIn("SUBSCRIBED topic=/stereo/points subscriptions=1 id=0", lines.getvalue())
        self.assertIn(f"CLOSED topic=/stereo/points subscriptions=1 frames=1 payload_bytes={len(DATA)-13}", lines.getvalue())

    @_bounded
    async def test_unapproved_origin_protocol_and_path_do_not_open_upstream(self):
        up = await self.server(self.bridge, subprotocols=[relay.SDK])
        # Keep expected handshake-rejection logs captured until handlers have exited.
        with self.assertLogs("websockets.server", level="ERROR"):
            async with await relay.start_relay(0, up) as service:
                uri = f"ws://127.0.0.1:{service.sockets[0].getsockname()[1]}"
                for protocol, origin, status in ((relay.LEGACY, "http://example.invalid", 403),
                                                 ("other.protocol", "http://127.0.0.1:42", 400)):
                    with self.assertRaises(InvalidStatus) as err:
                        async with connect(uri, subprotocols=[protocol], origin=origin, proxy=None):
                            self.fail("unexpected open")
                    self.assertEqual(err.exception.response.status_code, status)
                async with connect(uri + "/unknown", subprotocols=[relay.LEGACY], proxy=None) as studio:
                    await studio.wait_closed()
                    self.assertEqual(studio.close_code, 1008)
        self.assertEqual(self.handshakes, [])

    @_bounded
    async def test_upstream_end_closes_studio(self):
        async def finish(ws):
            await ws.send(json.dumps(INFO))
            await ws.close()

        uri = await self.proxy(await self.server(finish, subprotocols=[relay.SDK]))
        with contextlib.redirect_stdout(io.StringIO()):
            async with connect(uri, subprotocols=[relay.LEGACY], proxy=None) as studio:
                self.assertEqual(json.loads(await studio.recv()), SAFE_INFO)
                await studio.wait_closed()

    @_bounded
    async def test_cancel_cli_closes_active_studio_and_bridge(self):
        up = await self.server(self.bridge, subprotocols=[relay.SDK])
        service = await relay.start_relay(0, up)
        self.addAsyncCleanup(service.wait_closed)
        self.addCleanup(service.close)
        uri = f"ws://127.0.0.1:{service.sockets[0].getsockname()[1]}"
        output = io.StringIO()
        with patch.object(relay, "start_relay", return_value=service), contextlib.redirect_stdout(output):
            driver = asyncio.create_task(relay._run(0, up))
            try:
                async with connect(uri, subprotocols=[relay.LEGACY], proxy=None) as studio:
                    self.assertEqual(json.loads(await studio.recv()), SAFE_INFO)
                    driver.cancel()  # The same cancellation path as Ctrl-C.
                    with self.assertRaises(asyncio.CancelledError):
                        await driver
                    await studio.wait_closed()
                    self.assertEqual(studio.close_code, 1001)
                    await self.bridge_closed.wait()
            finally:
                driver.cancel()
                await asyncio.gather(driver, return_exceptions=True)
        self.assertIn(f"READY {uri} -> ws://127.0.0.1:{up} topic=/stereo/points", output.getvalue())

    @_bounded
    async def test_bridge_must_negotiate_sdk_even_if_it_sends_valid_messages(self):
        uri = await self.proxy(await self.server(self.bridge))  # No subprotocol selected upstream.
        with contextlib.redirect_stderr(io.StringIO()):
            async with connect(uri, subprotocols=[relay.LEGACY], proxy=None) as studio:
                with self.assertRaises(ConnectionClosed):
                    await studio.recv()
                self.assertEqual(studio.close_code, 1011)

    @_bounded
    async def test_bridge_refusal_or_redirect_is_not_followed(self):
        target = await self.server(self.bridge, subprotocols=[relay.SDK])
        for code in (401, 307):
            def refuse(ws, request):
                response = ws.respond(code, "no access")
                if code == 307:
                    response.headers["Location"] = f"ws://127.0.0.1:{target}/"
                return response

            up = await self.server(self.bridge, subprotocols=[relay.SDK], process_request=refuse)
            uri = await self.proxy(up)
            with self.subTest(status=code), contextlib.redirect_stderr(io.StringIO()):
                async with connect(uri, subprotocols=[relay.LEGACY], proxy=None) as studio:
                    await studio.wait_closed()
                    self.assertEqual(studio.close_code, 1011)
        self.assertEqual(self.handshakes, [])

    @_bounded
    async def test_oversize_client_message_closes_without_forwarding(self):
        uri = await self.proxy(await self.server(self.bridge, subprotocols=[relay.SDK]))
        with contextlib.redirect_stdout(io.StringIO()):
            async with connect(uri, subprotocols=[relay.LEGACY], proxy=None) as studio:
                await studio.recv()
                await studio.recv()
                await studio.send(" " * (relay.MAX_STUDIO + 1))
                await studio.wait_closed()
                self.assertEqual(studio.close_code, 1009)
            await self.bridge_closed.wait()
        self.assertEqual(self.received, [])


if __name__ == "__main__":
    unittest.main()
