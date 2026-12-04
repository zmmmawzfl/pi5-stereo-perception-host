"""接收预取线程测试：不连 ZMQ，用内存帧源验证丢旧帧/顺序/统计。"""
from __future__ import annotations

import time
import unittest

import numpy as np

from pc.receive.sources import PairFeed, PairFrame


class FakeFeed(PairFeed):
    def __init__(self, prefetch: int, count: int = 60) -> None:
        super().__init__(replay_root="fake", prefetch=prefetch)
        self.count = count

    def _iter_replay(self):
        for i in range(self.count):
            img = np.zeros((2, 2, 3), np.uint8)
            yield PairFrame(pair_id=i, skew_ns=0, left=img, right=img)


class PrefetchFeedTest(unittest.TestCase):
    def test_zero_prefetch_is_synchronous(self):
        feed = FakeFeed(prefetch=0, count=5)
        ids = [f.pair_id for f in feed]
        self.assertEqual(ids, list(range(5)))
        self.assertEqual(feed.prefetch_dropped, 0)

    def test_prefetch_drops_old_frames_and_keeps_latest(self):
        feed = FakeFeed(prefetch=2, count=80)
        it = iter(feed)
        first = next(it)
        time.sleep(0.1)  # 让生产者跑满 2 格队列并丢弃旧帧
        rest = list(it)
        ids = [first.pair_id] + [f.pair_id for f in rest]
        self.assertEqual(ids[-1], 79)
        self.assertGreater(feed.prefetch_dropped, 0)
        self.assertEqual(ids, sorted(ids))
