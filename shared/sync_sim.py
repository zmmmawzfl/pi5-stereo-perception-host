"""离线同步仿真：只用于 PC 端 demo 报告，不依赖 Pi 仓库的 `pi` 包。

真机同步环在 Pi 仓库 `pi/sync/p_controller.py`；这里保留同一套前馈式 P 环公式，
用于在无相机时展示“52.8 ms 相位差为什么可以压到亚毫秒”，不参与任何实机控制。
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Optional

import numpy as np

from shared.stats import summarize


def _finite(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} 必须是有限数值，收到 {value!r}")
    return float(value)


def _integral(value: object, name: str, *, minimum: Optional[int] = None) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} 必须是整数，收到 {value!r}")
    if float(value) != int(value):
        raise ValueError(f"{name} 必须是整数，收到 {value!r}")
    result = int(value)
    if minimum is not None and result < minimum:
        raise ValueError(f"{name} 必须 >= {minimum}，收到 {value!r}")
    return result


@dataclass
class PhaseLockState:
    period_us: float
    last_error_us: Optional[float] = None
    steps: int = 0


class PhaseLockController:
    def __init__(
        self,
        kp: float = 0.05,
        target_offset_ns: int = 0,
        min_frame_us: int = 30_000,
        max_frame_us: int = 40_000,
        max_step_us: int = 300,
        base_period_us: Optional[float] = None,
    ) -> None:
        kp_value = _finite(kp, "kp")
        if not (0.0 < kp_value < 1.0):
            raise ValueError("kp 必须在 (0,1)，推荐从 0.05 起")
        min_us = _integral(min_frame_us, "min_frame_us", minimum=1)
        max_us = _integral(max_frame_us, "max_frame_us", minimum=1)
        if min_us >= max_us:
            raise ValueError("min_frame_us 必须小于 max_frame_us")
        self.kp = kp_value
        self.target_offset_ns = _integral(target_offset_ns, "target_offset_ns")
        self.min_frame_us = min_us
        self.max_frame_us = max_us
        self.max_step_us = _integral(max_step_us, "max_step_us", minimum=0)
        base = (min_us + max_us) / 2.0 if base_period_us is None else _finite(
            base_period_us, "base_period_us"
        )
        if base <= 0.0:
            raise ValueError(f"base_period_us 必须为正数，收到 {base_period_us!r}")
        self.base_period_us = base
        self.state = PhaseLockState(period_us=self.base_period_us)

    def update(self, ts_master_ns: int, ts_slave_ns: int) -> int:
        error_us = ((int(ts_slave_ns) - int(ts_master_ns)) - self.target_offset_ns) / 1000.0
        step = float(np.clip(-self.kp * error_us, -self.max_step_us, self.max_step_us))
        period = float(
            np.clip(self.base_period_us + step, self.min_frame_us, self.max_frame_us)
        )
        self.state.period_us = period
        self.state.last_error_us = error_us
        self.state.steps += 1
        return int(round(period))

    @property
    def period_us(self) -> float:
        return self.state.period_us


@dataclass
class SyncSimulationResult:
    before_offset_ms: List[float]
    after_offset_ms: List[float]
    periods_us: List[float]
    stats: Dict[str, object]


def simulate_sync(
    n_frames: int = 300,
    kp: float = 0.05,
    master_period_us: float = 33333.0,
    slave_period_us: float = 33600.0,
    jitter_us: float = 0.10,
    initial_offset_ms: float = 6.0,
    control_from: int = 50,
    settle_frac: float = 0.25,
    seed: int = 0,
    *,
    target_offset_ns: int = 0,
    min_frame_us: int = 30_000,
    max_frame_us: int = 40_000,
    max_step_us: int = 300,
) -> SyncSimulationResult:
    """按 P 环公式仿真左右帧相位差；默认参数与 PC demo 的 30fps 场景一致。"""
    n = _integral(n_frames, "n_frames", minimum=0)
    kp_v = _finite(kp, "kp")
    master = _finite(master_period_us, "master_period_us")
    slave = _finite(slave_period_us, "slave_period_us")
    jitter = _finite(jitter_us, "jitter_us")
    offset_ms = _finite(initial_offset_ms, "initial_offset_ms")
    control = _integral(control_from, "control_from", minimum=0)
    settle = _finite(settle_frac, "settle_frac")
    if master <= 0.0 or slave <= 0.0:
        raise ValueError("master_period_us/slave_period_us 必须为正数")
    if jitter < 0.0:
        raise ValueError(f"jitter_us 不能为负，收到 {jitter_us!r}")
    if not (0.0 <= settle <= 1.0):
        raise ValueError(f"settle_frac 必须在 [0,1]，收到 {settle_frac!r}")
    seed_v = _integral(seed, "seed")
    if seed_v < 0:
        raise ValueError(f"seed 必须是非负整数，收到 {seed!r}")
    rng = np.random.default_rng(seed)
    ctl = PhaseLockController(
        kp=kp_v,
        target_offset_ns=target_offset_ns,
        min_frame_us=min_frame_us,
        max_frame_us=max_frame_us,
        max_step_us=max_step_us,
        base_period_us=master,
    )
    ctl.state.period_us = slave
    t_master = 1_000_000_000.0
    t_slave = t_master + offset_ms * 1e6
    offsets: List[float] = []
    periods: List[float] = []
    before: List[float] = []
    after: List[float] = []
    for i in range(n):
        t_master += master * 1000.0 + rng.normal(0, jitter * 1000.0)
        t_slave += ctl.period_us * 1000.0 + rng.normal(0, jitter * 1000.0)
        diff_ms = (t_slave - t_master) / 1e6
        offsets.append(diff_ms)
        periods.append(ctl.period_us)
        if i < control:
            before.append(diff_ms)
        elif i >= max(control, int(n * (1.0 - settle))):
            after.append(diff_ms)
        if i >= control:
            ctl.update(int(t_master), int(t_slave))
    before_stats = summarize(before)
    after_stats = summarize(after)
    return SyncSimulationResult(
        before_offset_ms=before,
        after_offset_ms=after,
        periods_us=periods,
        stats={
            "before": before_stats,
            "after": after_stats,
            "before_iqr_ms": before_stats["p75"] - before_stats["p25"] if before_stats["n"] else None,
            "after_iqr_ms": after_stats["p75"] - after_stats["p25"] if after_stats["n"] else None,
            "final_period_us": ctl.period_us,
            "kp": kp_v,
        },
    )
