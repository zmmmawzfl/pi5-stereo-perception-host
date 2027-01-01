"""Summarize an opt-in pointcloud timeline (tools/analyze_timeline.py).

Definitions (all per-frame, monotonic clock in the same process):
  receive_select_ms = decode_start - poll_done (recv batch + latest-pair select + assembler)
  decode_ms         = decode_end - decode_start (left + right imdecode)
  queue_wait_ms     = process_start - decode_end (prefetch=0; handoff, no real queue)
  process_wall_ms   = process_end - process_start (actual pipeline.process call)
  process_timed_ms  = result.timings_ms["total"] (sum of instrumented stages only)
  process_other_ms  = process_wall_ms - process_timed_ms (validation/stage gaps etc.)
  hard_e2e_ms       = process_end - poll_done (blocking path only)
  outside_total_ms  = hard_e2e_ms - process_timed_ms
Async/droppable preview and ROS publish are reported separately and never added.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterable, Optional

import numpy as np


def stats(values: Iterable[Optional[float]]) -> dict[str, Any]:
    a = np.asarray([float(v) for v in values if v is not None and np.isfinite(float(v))], dtype=float)
    if a.size == 0:
        return {"n": 0, "p50": None, "p95": None, "p99": None, "mean": None, "min": None, "max": None}
    q = np.percentile(a, [50, 95, 99])
    return {"n": int(a.size), "p50": round(float(q[0]), 4), "p95": round(float(q[1]), 4),
            "p99": round(float(q[2]), 4), "mean": round(float(a.mean()), 4),
            "min": round(float(a.min()), 4), "max": round(float(a.max()), 4)}


def _event_threads(events: Iterable[dict[str, Any]]) -> dict[str, list[str]]:
    out: dict[str, set[str]] = {}
    for e in events:
        out.setdefault(str(e.get("kind")), set()).add(str(e.get("thread")))
    return {k: sorted(v) for k, v in sorted(out.items())}


def analyze(data: dict[str, Any]) -> dict[str, Any]:
    events = list(data.get("events", []))
    frames = sorted((e for e in events if e.get("kind") == "frame"),
                    key=lambda e: int(e["t_decode_start_ns"]))
    if not frames:
        raise ValueError("trace contains no frame events")
    rows = []
    for i, e in enumerate(frames):
        t_poll = int(e["t_poll_done_ns"])
        t_ds = int(e["t_decode_start_ns"])
        t_de = int(e["t_decode_end_ns"])
        t_ps = int(e["t_process_start_ns"])
        t_pe = int(e["t_process_end_ns"])
        process_wall = (t_pe - t_ps) / 1e6
        timed = float(e["process_timed_ms"])
        decode_left = float(e["decode_left_ms"])
        decode_right = float(e["decode_right_ms"])
        decode = decode_left + decode_right
        recv_select = (t_ds - t_poll) / 1e6
        queue_wait = (t_ps - t_de) / 1e6
        hard_e2e = (t_pe - t_poll) / 1e6
        outside = hard_e2e - timed
        other = hard_e2e - recv_select - decode - queue_wait - process_wall
        row = {"pair_id": int(e["pair_id"]), "decode_left_ms": decode_left,
               "decode_right_ms": decode_right, "decode_ms": decode,
               "receive_select_ms": recv_select, "queue_wait_ms": queue_wait,
               "process_wall_ms": process_wall, "process_timed_ms": timed,
               "process_other_ms": process_wall - timed, "hard_e2e_ms": hard_e2e,
               "outside_total_ms": outside, "unclassified_path_ms": other}
        if i:
            row["interframe_ms"] = (t_ds - int(frames[i - 1]["t_decode_start_ns"])) / 1e6
        rows.append(row)

    frame_by_id = {int(e["pair_id"]): e for e in frames}
    previews = [e for e in events if e.get("kind") == "preview"]
    publishes = [e for e in events if e.get("kind") == "publish"]
    for e in previews:
        f = frame_by_id.get(int(e.get("pair_id", -1)))
        e["_lag_from_process_end_ms"] = ((int(e["t_start_ns"]) - int(f["t_process_end_ns"])) / 1e6
                                           if f is not None else None)
    for e in publishes:
        f = frame_by_id.get(int(e.get("pair_id", -1)))
        e["_lag_from_process_end_ms"] = ((int(e["t_start_ns"]) - int(f["t_process_end_ns"])) / 1e6
                                           if f is not None else None)

    numeric_keys = [k for k in rows[0] if k not in ("pair_id",)] + ["interframe_ms"]
    summary: dict[str, Any] = {"n_frames": len(rows), "fields": {k: stats([r.get(k) for r in rows]) for k in numeric_keys}}
    summary["threads_observed"] = _event_threads(events)
    summary["preview"] = {"count": len(previews),
                         "compose_ms": stats(e.get("compose_ms") for e in previews),
                         "total_ms": stats(e.get("total_ms") for e in previews),
                         "lag_from_process_end_ms": stats(e.get("_lag_from_process_end_ms") for e in previews)}
    summary["publish"] = {"count": len(publishes),
                         "publish_ms": stats((int(e["t_end_ns"]) - int(e["t_start_ns"])) / 1e6 for e in publishes),
                         "lag_from_process_end_ms": stats(e.get("_lag_from_process_end_ms") for e in publishes)}
    for e in events:
        if e.get("kind") == "summary":
            summary["run_summary"] = e
    summary["interpretation"] = {
        "blocking_segments": ["receive_select_ms", "decode_ms", "queue_wait_ms", "process_wall_ms"],
        "blocking_e2e": "hard_e2e_ms (poll_done -> process_end)",
        "async_excluded": ["preview", "publish"],
        "process_other_ms": "process_wall_ms - process_timed_ms (~ _validate_pair + inter-stage untimed)",
        "unclassified_path_ms": "hard_e2e_ms - named blocking segments (should be ~0)",
        "outside_total_ms": "hard_e2e_ms - process_timed_ms (compare quoted 14.6 ms only with same-round caveat)",
    }
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    data = json.loads(args.input.read_text(encoding="utf-8"))
    summary = analyze(data)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for k in ("receive_select_ms", "decode_ms", "queue_wait_ms", "process_wall_ms",
              "process_timed_ms", "process_other_ms", "hard_e2e_ms", "outside_total_ms",
              "unclassified_path_ms", "interframe_ms"):
        st = summary["fields"][k]
        print(f"{k:24s} n={st['n']:<5d} p50={st['p50']} p95={st['p95']}")
    for k in ("preview", "publish"):
        print(k, json.dumps(summary[k], ensure_ascii=False))
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
