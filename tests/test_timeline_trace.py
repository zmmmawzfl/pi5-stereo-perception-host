"""Opt-in live timeline tracing: default-off compatibility and observer behavior."""
import json
import threading
import time
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from pc.receive import preview as preview_mod
from pc.receive import sources
from pc.receive.sources import PairFeed
from pc.receive.subscriber import ReceivedPair
from pc.ros2.timeline import TimelineRecorder
from tools.analyze_timeline import analyze


class TestTimelineRecorder(unittest.TestCase):
    def test_records_events_atomically_and_is_idempotent(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "sub" / "trace.json"
            rec = TimelineRecorder(path)
            rec.add("frame", pair_id=7, value=2.5)
            rec("preview", {"pair_id": 7, "compose_ms": 3.25})
            self.assertFalse(path.exists())
            rec.close()
            rec.close()
            data = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(data["schema"], 1)
            self.assertIn("perf_counter_ns", data["clock"])
            self.assertEqual(len(data["events"]), 2)
            ev = data["events"][0]
            self.assertEqual((ev["kind"], ev["pair_id"], ev["value"]), ("frame", 7, 2.5))
            self.assertTrue(ev["thread"])
            self.assertEqual(data["events"][1]["compose_ms"], 3.25)
            self.assertFalse(path.with_name(path.name + ".tmp").exists())

    def test_late_events_after_close_are_ignored(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "trace.json"
            rec = TimelineRecorder(path)
            rec.close()
            rec.add("late", pair_id=1)
            self.assertTrue(json.loads(path.read_text())["events"] == [])


class _FakeServer:
    def __init__(self):
        self.updated = []
        self.done = threading.Event()

    def update(self, view, stats):
        self.updated.append((view, stats))
        self.done.set()


class TestPreviewObserver(unittest.TestCase):
    def test_observer_receives_preview_worker_thread_event(self):
        with tempfile.TemporaryDirectory() as td:
            rec = TimelineRecorder(Path(td) / "trace.json")
            server = _FakeServer()
            worker = preview_mod.PreviewWorker(server, observer=rec).start()
            try:
                with patch.object(preview_mod, "composite", return_value="view"):
                    worker.submit(result=None, calib=None, stats={"pair_id": 9})
                    self.assertTrue(server.done.wait(3.0))
            finally:
                self.assertTrue(worker.close())
                rec.close()
            event = [e for e in json.loads(Path(td, "trace.json").read_text())["events"]
                     if e["kind"] == "preview"][0]
            self.assertEqual(event["pair_id"], 9)
            self.assertEqual(event["thread"], "preview-worker")
            self.assertIn("compose_ms", event)
            self.assertGreaterEqual(event["total_ms"], event["compose_ms"])

    def test_observer_failure_never_breaks_preview(self):
        server = _FakeServer()
        def bad(kind, fields):
            raise RuntimeError("boom")
        worker = preview_mod.PreviewWorker(server, observer=bad).start()
        try:
            with patch.object(preview_mod, "composite", return_value="view"):
                worker.submit(result=None, calib=None, stats={"pair_id": 3})
                self.assertTrue(server.done.wait(3.0))
            self.assertIsNone(worker.error)
        finally:
            self.assertTrue(worker.close())


class TestPairFeedCaptureTiming(unittest.TestCase):
    def _frames(self, capture):
        calls = []
        class FakeSource:
            def __init__(self, *args, **kwargs):
                pass
            @property
            def stats(self):
                return SimpleNamespace(as_dict=lambda: {})
            def pairs(self, *, max_pairs=None, idle_timeout_s=None, stop_event=None,
                      measure_decode=False):
                calls.append(measure_decode)
                p = SimpleNamespace(pair_id=11, ts_diff_ns=22)
                yield ReceivedPair(
                    p, np.zeros((1, 1), np.uint8), np.zeros((1, 1), np.uint8),
                    decode_left_ms=1.25, decode_right_ms=2.5, t_poll_done_ns=100,
                    t_decode_start_ns=110, t_decode_end_ns=190,
                )
            def close(self):
                pass
        with patch.object(sources, "ZmqPairSource", FakeSource):
            feed = PairFeed(endpoint="inproc://test", capture_timing=capture)
            frames = list(feed)
        return frames, calls

    def test_timing_fields_are_copied_only_when_enabled(self):
        frames, calls = self._frames(True)
        self.assertEqual(calls, [True])
        f = frames[0]
        self.assertEqual((f.decode_left_ms, f.decode_right_ms), (1.25, 2.5))
        self.assertEqual((f.t_poll_done_ns, f.t_decode_start_ns, f.t_decode_end_ns),
                         (100, 110, 190))
        frames, calls = self._frames(False)
        self.assertEqual(calls, [False])
        f = frames[0]
        self.assertEqual((f.decode_left_ms, f.decode_right_ms), (0.0, 0.0))
        self.assertEqual(f.t_decode_end_ns, 0)

    def test_pointcloud_parser_accepts_opt_in_timeline_out(self):
        from pc.ros2 import pointcloud_node
        with patch.object(pointcloud_node, "run", return_value=0) as run:
            self.assertEqual(pointcloud_node.main(["--calib", "x"]), 0)
            self.assertIsNone(run.call_args.args[0].timeline_out)
        with patch.object(pointcloud_node, "run", return_value=0) as run:
            self.assertEqual(pointcloud_node.main(["--calib", "x", "--timeline-out", "/tmp/t.json"]), 0)
            self.assertEqual(run.call_args.args[0].timeline_out, "/tmp/t.json")


class TestTimelineAnalysis(unittest.TestCase):
    def test_blocking_breakdown_and_async_exclusion(self):
        events = [
            {"kind": "frame", "thread": "stereo-receive", "pair_id": 1, "t_poll_done_ns": 0 * 1_000_000,
             "t_decode_start_ns": 100 * 1_000_000, "t_decode_end_ns": 300 * 1_000_000,
             "t_process_start_ns": 400 * 1_000_000, "t_process_end_ns": 1000 * 1_000_000,
             "decode_left_ms": 120.0, "decode_right_ms": 80.0,
             "process_timed_ms": 500.0, "process_wall_ms": 600.0},
            {"kind": "frame", "thread": "stereo-receive", "pair_id": 2, "t_poll_done_ns": 1150 * 1_000_000,
             "t_decode_start_ns": 1200 * 1_000_000, "t_decode_end_ns": 1400 * 1_000_000,
             "t_process_start_ns": 1450 * 1_000_000, "t_process_end_ns": 2000 * 1_000_000,
             "decode_left_ms": 120.0, "decode_right_ms": 80.0,
             "process_timed_ms": 480.0, "process_wall_ms": 550.0},
            {"kind": "preview", "thread": "preview-worker", "pair_id": 1,
             "t_start_ns": 1100 * 1_000_000, "t_end_ns": 1125 * 1_000_000, "compose_ms": 20.0, "total_ms": 25.0},
            {"kind": "publish", "thread": "stereo-ros-publish", "pair_id": 1,
             "t_start_ns": 1050 * 1_000_000, "t_end_ns": 1150 * 1_000_000},
            {"kind": "summary", "thread": "MainThread", "preview_dropped": 2},
        ]
        out = analyze({"events": events})
        f = out["fields"]
        self.assertEqual(f["decode_ms"]["p50"], 200.0)
        self.assertEqual(f["receive_select_ms"]["p50"], 75.0)
        self.assertEqual(f["queue_wait_ms"]["p50"], 75.0)
        self.assertEqual(f["process_wall_ms"]["p50"], 575.0)
        self.assertEqual(f["process_other_ms"]["p50"], 85.0)
        self.assertEqual(f["hard_e2e_ms"]["p50"], 925.0)
        self.assertEqual(f["outside_total_ms"]["p50"], 435.0)
        self.assertEqual(f["unclassified_path_ms"]["p95"], 0.0)
        self.assertEqual(f["interframe_ms"]["n"], 1)
        self.assertEqual(f["interframe_ms"]["p50"], 1100.0)
        self.assertEqual(out["preview"]["compose_ms"]["p50"], 20.0)
        self.assertEqual(out["preview"]["lag_from_process_end_ms"]["p50"], 100.0)
        self.assertEqual(out["publish"]["publish_ms"]["p50"], 100.0)
        self.assertEqual(out["publish"]["lag_from_process_end_ms"]["p50"], 50.0)
        self.assertEqual(out["threads_observed"]["preview"], ["preview-worker"])
        self.assertEqual(out["run_summary"]["preview_dropped"], 2)


if __name__ == "__main__":
    unittest.main()
