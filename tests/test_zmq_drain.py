"""ZMQ 接收端 drain_latest：只保留最新完整帧对，丢弃积压旧帧。"""
import time
import unittest

from shared.messages import FramePacket, PairAssembler, PairingStats, make_packet
from pc.receive.sources import PairFeed
from pc.receive.subscriber import ZmqPairSource, select_latest_complete_packets


def _pkt(pair_id, side, *, encoding="raw_bgr8", payload=None, width=4, height=3):
    if payload is None:
        payload = bytes(width * height * 3) if encoding == "raw_bgr8" else b"abc"
    return make_packet(
        pair_id=pair_id, seq=0, side=side,
        sensor_ts_ns=1_000_000_000 + pair_id * 33_333_333,
        width=width, height=height, encoding=encoding, payload=payload,
        capture_wall_ns=123,
    )


class SelectLatestPacketsTest(unittest.TestCase):
    def test_empty_batch(self):
        self.assertEqual(select_latest_complete_packets([]), ([], []))

    def test_single_incomplete_packet_is_kept_for_next_batch(self):
        left = _pkt(1, "left")
        keep, dropped = select_latest_complete_packets([left])
        self.assertEqual(keep, [left])
        self.assertEqual(dropped, [])

    def test_latest_complete_pair_wins_and_older_frames_are_dropped(self):
        packets = [_pkt(1, "left"), _pkt(1, "right"),
                   _pkt(2, "left"), _pkt(2, "right")]
        keep, dropped = select_latest_complete_packets(packets)
        self.assertEqual([(p.pair_id, p.side) for p in keep],
                         [(2, "left"), (2, "right")])
        self.assertEqual([(p.pair_id, p.side) for p in dropped],
                         [(1, "left"), (1, "right")])

    def test_right_before_left_still_forms_a_complete_pair(self):
        packets = [_pkt(4, "right"), _pkt(4, "left")]
        keep, dropped = select_latest_complete_packets(packets)
        self.assertEqual(keep, packets)
        self.assertEqual(dropped, [])

    def test_trailing_incomplete_newer_frame_is_dropped_with_backlog(self):
        packets = [_pkt(1, "left"), _pkt(1, "right"), _pkt(2, "left")]
        keep, dropped = select_latest_complete_packets(packets)
        self.assertEqual([(p.pair_id, p.side) for p in keep],
                         [(1, "left"), (1, "right")])
        self.assertEqual([(p.pair_id, p.side) for p in dropped], [(2, "left")])

    def test_multiple_incomplete_pairs_are_all_kept(self):
        packets = [_pkt(1, "left"), _pkt(2, "right")]
        keep, dropped = select_latest_complete_packets(packets)
        self.assertEqual(keep, packets)
        self.assertEqual(dropped, [])


class PairingStatsDiscardedTest(unittest.TestCase):
    def test_as_dict_defaults_and_increment(self):
        stats = PairingStats()
        self.assertEqual(stats.as_dict()["discarded"], 0)
        stats.discarded = 7
        self.assertEqual(stats.as_dict()["discarded"], 7)
        a = PairAssembler()
        a.add(_pkt(1, "left"))
        self.assertEqual(a.stats.as_dict()["discarded"], 0)


class PairFeedDrainOptionTest(unittest.TestCase):
    def test_default_enabled_and_validated(self):
        self.assertTrue(PairFeed(replay_root="x").drain_latest)
        self.assertFalse(PairFeed(replay_root="x", drain_latest=False).drain_latest)
        with self.assertRaises(ValueError):
            PairFeed(replay_root="x", drain_latest="yes")


class ZmqDrainLoopbackTest(unittest.TestCase):
    def _start_pub(self):
        import zmq
        ctx = zmq.Context()
        pub = ctx.socket(zmq.PUB)
        pub.bind("tcp://127.0.0.1:*")
        endpoint = pub.getsockopt_string(zmq.LAST_ENDPOINT)
        self.addCleanup(lambda: (pub.close(0), ctx.term()))
        return pub, endpoint

    def _send_pairs(self, pub, start, stop):
        for pid in range(start, stop):
            pub.send_multipart(_pkt(pid, "left").to_parts())
            pub.send_multipart(_pkt(pid, "right").to_parts())

    def test_drain_emits_latest_pair_and_counts_discarded(self):
        import zmq
        pub, endpoint = self._start_pub()
        src = ZmqPairSource(endpoint, poll_ms=50, drain_latest=True)
        time.sleep(0.5)  # 等 PUB/SUB 慢连接建立订阅
        self._send_pairs(pub, 0, 10)
        gen = src.pairs(max_pairs=1, idle_timeout_s=2.0)
        try:
            got = next(gen)
            self.assertEqual(got.pair_id, 9)
            self.assertEqual(got.left.shape, (3, 4, 3))
            stats = src.stats
            self.assertEqual(stats.emitted, 1)
            self.assertEqual(stats.discarded, 18)
            self.assertEqual(stats.received, 20)
            self.assertEqual(stats.out_of_order, 0)
            self.assertEqual(stats.orphans, 0)
        finally:
            gen.close()

    def test_drain_disabled_keeps_fifo_behavior(self):
        pub, endpoint = self._start_pub()
        src = ZmqPairSource(endpoint, poll_ms=50, drain_latest=False)
        time.sleep(0.5)
        self._send_pairs(pub, 20, 23)
        gen = src.pairs(max_pairs=2, idle_timeout_s=2.0)
        try:
            ids = [next(gen).pair_id for _ in range(2)]
            self.assertEqual(ids, [20, 21])
            self.assertEqual(src.stats.emitted, 2)
            self.assertEqual(src.stats.discarded, 0)
        finally:
            gen.close()


if __name__ == "__main__":
    unittest.main()
