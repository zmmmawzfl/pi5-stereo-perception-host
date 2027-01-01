"""Opt-in live timing trace for the pointcloud path (default off).

No production code records unless pointcloud_node runs with an explicit
--timeline-out. The trace is diagnostic data: it does not feed back into
processing and is written only when the run is closed.
"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional

SCHEMA = 1
CLOCK = "time.perf_counter_ns (monotonic, same process)"


class TimelineRecorder:
    """Thread-safe in-memory event list, saved atomically on close."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._events: list[Dict[str, Any]] = []
        self._lock = threading.Lock()
        self._closed = False

    def add(self, kind: str, **fields: Any) -> None:
        event = {"kind": str(kind), "thread": threading.current_thread().name}
        event.update(fields)
        with self._lock:
            if not self._closed:
                self._events.append(event)

    def __call__(self, kind: str, payload: Optional[Dict[str, Any]] = None, **fields: Any) -> None:
        """Observer interface for PreviewWorker."""
        merged = dict(payload or {})
        merged.update(fields)
        self.add(kind, **merged)

    @property
    def event_count(self) -> int:
        with self._lock:
            return len(self._events)

    def close(self) -> None:
        """Save schema/clock/events; idempotent."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            events = self._events
            self._events = []
        data = {"schema": SCHEMA, "clock": CLOCK, "recorded_unix_ns": time.time_ns(),
                "events": events}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n",
                       encoding="utf-8")
        tmp.replace(self.path)
