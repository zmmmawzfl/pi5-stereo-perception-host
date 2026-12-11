"""帧级 pipeline 池和点云线程的单元测试（不需要相机）。"""
from __future__ import annotations

import threading
import time
import unittest

from pc.receive.pool import CloudWorker, PipelinePool, auto_workers
from pc.receive.sources import PairFrame


class FakePipeline:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.active = 0
        self.max_active = 0
        self.ids = []

    def process(self, left, right, pair_id=None):
        with self.lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
            self.ids.append(pair_id)
        time.sleep(0.01)
        with self.lock:
            self.active -= 1
        return {"pair_id": pair_id}


def pair(i: int) -> PairFrame:
    return PairFrame(pair_id=i, skew_ns=0, left=i, right=i)


class PipelinePoolTest(unittest.TestCase):
    def test_auto_workers(self):
        self.assertEqual(auto_workers(15), 1)
        self.assertEqual(auto_workers(30), 3)
        self.assertEqual(auto_workers(40), 4)

    def test_parallel_runs_all_pairs(self):
        pipelines = [FakePipeline(), FakePipeline(), FakePipeline()]
        pool = PipelinePool(pipelines, queue_depth=1).start()
        for i in range(9):
            pool.submit(pair(i))
        out = [pool.get() for _ in range(9)]
        pool.close()

        self.assertEqual(sorted(item.pair.pair_id for item in out), list(range(9)))
        self.assertEqual(sum(len(p.ids) for p in pipelines), 9)
        self.assertGreaterEqual(sum(p.max_active for p in pipelines), 2)

    def test_single_worker_keeps_order(self):
        pipeline = FakePipeline()
        pool = PipelinePool([pipeline], queue_depth=2).start()
        for i in range(4):
            pool.submit(pair(i))
        out = [pool.get() for _ in range(4)]
        pool.close()
        self.assertEqual([item.pair.pair_id for item in out], [0, 1, 2, 3])

    def test_error_reaches_caller(self):
        class Broken:
            def process(self, *args, **kwargs):
                raise RuntimeError("boom")

        pool = PipelinePool([Broken()]).start()
        pool.submit(pair(1))
        with self.assertRaises(RuntimeError):
            pool.get()
        pool.close()


class CloudWorkerTest(unittest.TestCase):
    def test_ready_and_latest(self):
        worker = CloudWorker(lambda result: (result, result)).start()
        worker.submit(7, "cloud7")
        self.assertEqual(worker.get(7, timeout_s=1.0), ("cloud7", "cloud7"))
        self.assertEqual(worker.latest()[0], 7)
        worker.close()

    def test_missing_key_does_not_block(self):
        worker = CloudWorker(lambda result: result).start()
        self.assertIsNone(worker.get(1))
        worker.close()


if __name__ == "__main__":
    unittest.main()
