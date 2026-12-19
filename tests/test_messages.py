import unittest

import numpy as np

from shared.messages import (
    HEADER_PREFIX,
    MAGIC,
    FramePacket,
    PairAssembler,
    ProtocolError,
    StereoPair,
    make_packet,
)


def pkt(pair_id, side, seq=0, ts=None, payload=b"abc"):
    return make_packet(
        pair_id=pair_id, seq=seq, side=side,
        sensor_ts_ns=ts if ts is not None else 1_000_000_000 + pair_id * 33_333_333,
        width=4, height=3, encoding="jpeg", payload=payload, capture_wall_ns=123,
    )


class TestWireFormat(unittest.TestCase):
    def test_bytes_roundtrip(self):
        p = pkt(7, "left", payload=b"\x00\x01\x02")
        q = FramePacket.decode(p.encode())
        self.assertEqual(q.pair_id, 7)
        self.assertEqual(q.side, "left")
        self.assertEqual(q.payload, b"\x00\x01\x02")
        self.assertEqual(q.header()["bytes"], 3)

    def test_parts_roundtrip(self):
        p = pkt(9, "right")
        q = FramePacket.from_parts(p.to_parts())
        self.assertEqual(q.pair_id, 9)

    def test_bad_magic(self):
        blob = bytearray(pkt(1, "left").encode())
        blob[0:4] = b"XXXX"
        with self.assertRaises(ProtocolError):
            FramePacket.decode(bytes(blob))

    def test_truncated(self):
        with self.assertRaises(ProtocolError):
            FramePacket.decode(b"SDP1")

    def test_payload_length_mismatch(self):
        p = pkt(1, "left")
        parts = p.to_parts()
        parts[1] = b"short"
        with self.assertRaises(ProtocolError):
            FramePacket.from_parts(parts)

    def test_empty_payload_rejected(self):
        with self.assertRaises(ProtocolError):
            pkt(1, "left", payload=b"")

    def test_bad_side(self):
        with self.assertRaises(ProtocolError):
            pkt(1, "middle")

    def test_direct_constructor_validation(self):
        base = dict(
            version=1, pair_id=1, seq=0, side="left", sensor_ts_ns=1,
            capture_wall_ns=2, width=4, height=3, encoding="jpeg", payload=b"x",
        )
        bad = [
            {"version": True}, {"version": 2}, {"version": 1.0},
            {"pair_id": True}, {"pair_id": -1}, {"pair_id": 1.5},
            {"seq": True}, {"seq": 1.5},
            {"sensor_ts_ns": -1}, {"sensor_ts_ns": True},
            {"capture_wall_ns": -1},
            {"side": "middle"}, {"encoding": "bmp"},
            {"width": 0}, {"height": -1}, {"payload": b""}, {"payload": "abc"},
        ]
        for override in bad:
            with self.subTest(override=override):
                with self.assertRaises(ProtocolError):
                    FramePacket(**{**base, **override})

    @staticmethod
    def _raw(header, payload=b"abc", magic=MAGIC):
        import json

        raw = header if isinstance(header, bytes) else json.dumps(header).encode("utf-8")
        return HEADER_PREFIX.pack(magic, len(raw)) + raw + payload

    def test_malformed_header_json_is_protocol_error(self):
        for raw in (b"{not json", b"", b"\xff\xfe"):
            with self.subTest(raw=raw):
                with self.assertRaises(ProtocolError):
                    FramePacket.decode(self._raw(raw))

    def test_header_non_object_is_protocol_error(self):
        for header in ([1, 2], "text", 3, None):
            with self.subTest(header=header):
                with self.assertRaises(ProtocolError):
                    FramePacket.decode(self._raw(header))

    def test_missing_or_wrong_typed_header_fields(self):
        good = pkt(7, "left").header()
        cases = [
            {k: v for k, v in good.items() if k != "enc"},
            {**good, "v": True}, {**good, "v": 2},
            {**good, "pair_id": True}, {**good, "pair_id": -1}, {**good, "pair_id": 1.0},
            {**good, "seq": True}, {**good, "seq": 1.5},
            {**good, "side": 1}, {**good, "side": "center"},
            {**good, "sensor_ts_ns": -1}, {**good, "capture_wall_ns": True},
            {**good, "w": 0}, {**good, "h": -2}, {**good, "w": 3.0},
            {**good, "enc": "bmp"}, {**good, "enc": None},
            {**good, "bytes": -1}, {**good, "bytes": 2}, {**good, "bytes": True},
        ]
        for header in cases:
            with self.subTest(header=header):
                with self.assertRaises(ProtocolError):
                    FramePacket.decode(self._raw(header))

    def test_header_length_overflow_and_truncated_payload(self):
        blob = HEADER_PREFIX.pack(MAGIC, 9999) + b"{}" + b"abc"
        with self.assertRaises(ProtocolError):
            FramePacket.decode(blob)
        good = pkt(1, "left")
        with self.assertRaises(ProtocolError):
            FramePacket.decode(good.encode()[:-1])

    def test_decode_rejects_non_bytes_blob(self):
        for blob in (None, "SDP1", 123, [1, 2]):
            with self.subTest(blob=blob):
                with self.assertRaises(ProtocolError):
                    FramePacket.decode(blob)

    def test_from_parts_rejects_bad_shapes_and_types(self):
        good = pkt(1, "left")
        parts = good.to_parts()
        cases = [None, [], [parts[0]], [parts[0], parts[1], b"x"], [parts[0], "abc"], ["not-bytes", parts[1]]]
        for bad in cases:
            with self.subTest(bad=bad):
                with self.assertRaises(ProtocolError):
                    FramePacket.from_parts(bad)
        with self.assertRaises(ProtocolError):
            FramePacket.from_parts([b"{bad", parts[1]])

    def test_header_json_is_injective(self):
        h = pkt(1, "left").header()
        self.assertEqual(FramePacket.decode(self._raw(h, b"abc")).pair_id, 1)


class TestPairAssembler(unittest.TestCase):
    def test_out_of_order_arrival_pairs_by_id(self):
        a = PairAssembler()
        a.add(pkt(3, "right"), now_ns=0)
        out = a.add(pkt(3, "left"), now_ns=0)
        self.assertEqual(len(out), 1)
        self.assertIsInstance(out[0], StereoPair)
        self.assertEqual(out[0].pair_id, 3)
        self.assertEqual(out[0].ts_diff_ns, 0)

    def test_never_pairs_across_ids(self):
        a = PairAssembler()
        a.add(pkt(1, "left"), now_ns=0)
        self.assertEqual(a.add(pkt(2, "right"), now_ns=0), [])
        self.assertEqual(a.open_pairs, 2)
        a.flush_stale(now_ns=int(2e9))
        self.assertEqual(a.stats.orphans, 2)

    def test_duplicate_side_ignored(self):
        a = PairAssembler()
        a.add(pkt(1, "left"), now_ns=0)
        a.add(pkt(1, "left"), now_ns=0)
        self.assertEqual(a.stats.duplicates, 1)
        out = a.add(pkt(1, "right"), now_ns=0)
        self.assertEqual(len(out), 1)

    def test_late_pair_dropped_and_counted(self):
        a = PairAssembler()
        a.add(pkt(5, "left"), now_ns=0)
        a.add(pkt(5, "right"), now_ns=0)
        a.add(pkt(3, "left"), now_ns=0)
        a.add(pkt(3, "right"), now_ns=0)
        self.assertEqual(a.stats.out_of_order, 2)
        self.assertEqual(a.stats.emitted, 1)

    def test_stale_orphan_evicted(self):
        a = PairAssembler(stale_s=1.0)
        a.add(pkt(1, "left"), now_ns=0)
        dead = a.flush_stale(now_ns=int(1.5e9))
        self.assertEqual(dead, [1])
        self.assertEqual(a.stats.orphans, 1)
        self.assertEqual(a.open_pairs, 0)

    def test_ts_diff_stats_recorded(self):
        a = PairAssembler()
        left = pkt(1, "left", ts=1_000_000_000)
        right = pkt(1, "right", ts=1_002_000_000)
        a.add(left, now_ns=0)
        a.add(right, now_ns=0)
        self.assertAlmostEqual(a.stats.ts_diff_ms[0], 2.0, places=6)

    def test_max_open_evicts(self):
        a = PairAssembler(max_open=3)
        for i in range(6):
            a.add(pkt(i, "left"), now_ns=i * 1000)
        self.assertLessEqual(a.open_pairs, 3)
        self.assertGreater(a.stats.orphans, 0)

    def test_max_open_evicts_oldest_only(self):
        a = PairAssembler(max_open=2)
        for i in range(1, 4):
            a.add(pkt(i, "left"), now_ns=i * 1000)
        self.assertEqual(a.open_pairs, 2)
        self.assertEqual(a.stats.orphans, 1)
        out = a.add(pkt(2, "right"), now_ns=4000)
        self.assertEqual([p.pair_id for p in out], [2])
        self.assertEqual(a.add(pkt(1, "right"), now_ns=5000), [])
        self.assertEqual(a.stats.out_of_order, 1)

    def test_force_flush_evicts_fresh_orphans(self):
        a = PairAssembler(stale_s=10.0)
        a.add(pkt(1, "left"), now_ns=0)
        self.assertEqual(a.flush_stale(now_ns=100, force=True), [1])
        self.assertEqual(a.stats.orphans, 1)
        self.assertEqual(a.open_pairs, 0)

    def test_assembler_rejects_bad_constructors_and_inputs(self):
        for stale in (-0.1, float("nan"), float("inf"), True):
            with self.subTest(stale=stale):
                with self.assertRaises(ValueError):
                    PairAssembler(stale_s=stale)
        for max_open in (0, -1, True, 1.5):
            with self.subTest(max_open=max_open):
                with self.assertRaises(ValueError):
                    PairAssembler(max_open=max_open)
        a = PairAssembler()
        with self.assertRaises(TypeError):
            a.add({"pair_id": 1}, now_ns=0)
        for bad_now in (-1, True, 1.5):
            with self.subTest(bad_now=bad_now):
                with self.assertRaises(ValueError):
                    a.add(pkt(1, "left"), now_ns=bad_now)
                with self.assertRaises(ValueError):
                    a.flush_stale(now_ns=bad_now)

    def test_left_right_seq_mismatch_is_protocol_error(self):
        a = PairAssembler()
        a.add(pkt(1, "left", seq=4), now_ns=0)
        with self.assertRaises(ProtocolError):
            a.add(pkt(1, "right", seq=5), now_ns=0)

    def test_emitted_pair_keeps_seq_and_stats(self):
        a = PairAssembler()
        out = a.add(pkt(1, "left", seq=9), now_ns=0) + a.add(pkt(1, "right", seq=9), now_ns=0)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0].seq, 9)
        self.assertEqual(out[0].left.seq, 9)
        self.assertEqual(out[0].right.seq, 9)
        self.assertEqual(a.stats.received, 2)
        self.assertEqual(a.stats.emitted, 1)
        self.assertEqual(a.open_pairs, 0)

    def test_stereo_pair_validates_seq_and_pair_id(self):
        left = pkt(1, "left", seq=3)
        right = pkt(1, "right", seq=4)
        with self.assertRaises(ProtocolError):
            StereoPair(1, 3, left, right)
        other = pkt(2, "right", seq=3)
        with self.assertRaises(ProtocolError):
            StereoPair(1, 3, left, other)
        with self.assertRaises(ProtocolError):
            StereoPair(1, 3, pkt(1, "right", seq=3), pkt(1, "left", seq=3))
        with self.assertRaises(ProtocolError):
            StereoPair(2, 3, left, pkt(1, "right", seq=3))
        with self.assertRaises(ProtocolError):
            StereoPair(1, 4, left, pkt(1, "right", seq=3))


if __name__ == "__main__":
    unittest.main()
