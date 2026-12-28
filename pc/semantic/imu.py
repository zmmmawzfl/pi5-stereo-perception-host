"""IMU 陀螺偏航积分与静止零偏估计辅助（纯 Python，可独立测试）。"""
from __future__ import annotations

import math
from typing import Any, Sequence

from .types import finite_float

AXIS_INDEX = {"x": 0, "y": 1, "z": 2}


def gyro_axis_value(gyro: Sequence[float], axis: str = "z", sign: float = 1.0) -> float:
    """取指定轴的角速度并乘符号；校验长度/有限性。"""
    if axis not in AXIS_INDEX:
        raise ValueError("imu_axis 必须是 x/y/z")
    if isinstance(gyro, (str, bytes, bytearray)) or not isinstance(gyro, Sequence) or len(gyro) != 3:
        raise ValueError("gyro 必须是长度 3 的数值序列")
    sign_f = finite_float(sign, "imu_sign")
    if sign_f == 0.0:
        raise ValueError("imu_sign 不能为 0")
    return finite_float(gyro[AXIS_INDEX[axis]], f"gyro[{axis}]") * sign_f


def update_bias_ema(bias: float, rate: float, dt_s: float, tau_s: float,
                    static_rate: float) -> float:
    """静止时用一阶 EMA 更新零偏估计。

    仅当 ``|rate| < static_rate`` 且 ``dt_s > 0`` 时更新；等效时间常数 ``tau_s``：
    ``bias += (1 - exp(-dt/tau)) * (rate - bias)``。
    """
    bias = finite_float(bias, "bias")
    rate = finite_float(rate, "rate")
    dt_s = finite_float(dt_s, "dt_s")
    tau_s = finite_float(tau_s, "tau_s")
    static_rate = finite_float(static_rate, "static_rate")
    if dt_s <= 0.0 or abs(rate) >= static_rate:
        return bias
    if tau_s <= 0.0:
        return rate
    alpha = 1.0 - math.exp(-dt_s / tau_s)
    return bias + alpha * (rate - bias)


class ImuYawIntegrator:
    """按时间戳积分选定轴的陀螺角速度（减去在线零偏估计）。

    典型用法：每个 ``on_imu`` 调 ``update(gyro, stamp)``；每两个 odom 之间调用
    ``consume_yaw()`` 取回该区间累计的偏航增量与是否有效。
    ``update`` 接受乱序/重复时间戳：``dt <= 0`` 时不计积分，但样本仍计入 ``sample_count``。
    """

    def __init__(self, *, axis: str = "z", sign: float = 1.0, bias_auto: bool = True,
                 static_rate: float = 0.02, bias_tau_s: float = 5.0,
                 max_dt_s: float = 0.5, bias_init: float = 0.0) -> None:
        if axis not in AXIS_INDEX:
            raise ValueError("imu_axis 必须是 x/y/z")
        self.axis = axis
        self.sign = finite_float(sign, "imu_sign")
        if self.sign == 0.0:
            raise ValueError("imu_sign 不能为 0")
        self.bias_auto = bool(bias_auto)
        self.static_rate = finite_float(static_rate, "imu_static_rate")
        self.bias_tau_s = finite_float(bias_tau_s, "imu_bias_tau_s")
        self.max_dt_s = finite_float(max_dt_s, "max_dt_s")
        if self.max_dt_s <= 0.0:
            raise ValueError("max_dt_s 必须 > 0")
        self._bias_init = finite_float(bias_init, "bias_init")
        self.reset()

    def reset(self) -> None:
        self._bias = self._bias_init
        self._prev_stamp: float | None = None
        self._pending_yaw = 0.0
        self._pending_dt = 0.0
        self._has_integration = False
        self._samples = 0

    @property
    def bias_axis(self) -> float:
        """选定轴（含 imu_sign 变换后）的零偏估计，单位 rad/s。"""
        return self._bias

    @property
    def bias_vector(self) -> tuple[float, float, float]:
        """传感器原始坐标系三轴零偏估计（rad/s）。"""
        vec = [0.0, 0.0, 0.0]
        vec[AXIS_INDEX[self.axis]] = self._bias * self.sign
        return (vec[0], vec[1], vec[2])

    @property
    def sample_count(self) -> int:
        return self._samples

    @property
    def pending_dt(self) -> float:
        return self._pending_dt

    @property
    def pending_yaw(self) -> float:
        return self._pending_yaw

    def update(self, gyro: Sequence[float], stamp_s: float) -> dict[str, Any]:
        """输入一帧 gyro 与时间戳，返回本帧积分信息（不抛非有限值以外的异常）。"""
        raw = gyro_axis_value(gyro, self.axis, self.sign)
        stamp = finite_float(stamp_s, "stamp_s")
        dt: float | None = None
        if self._prev_stamp is not None:
            raw_dt = stamp - self._prev_stamp
            if raw_dt > 0.0:
                dt = min(raw_dt, self.max_dt_s)
            else:
                dt = 0.0
        self._prev_stamp = stamp
        bias_updated = False
        integrated = 0.0
        if dt is not None and dt > 0.0:
            if self.bias_auto:
                new_bias = update_bias_ema(
                    self._bias, raw, dt, self.bias_tau_s, self.static_rate)
                bias_updated = new_bias != self._bias
                self._bias = new_bias
            rate = raw - self._bias
            integrated = rate * dt
            self._pending_yaw += integrated
            self._pending_dt += dt
            self._has_integration = True
        self._samples += 1
        return {
            "dt_s": dt,
            "rate_rad_s": raw,
            "bias_rad_s": self._bias,
            "integrated_rad": integrated,
            "bias_updated": bias_updated,
            "pending_yaw_rad": self._pending_yaw,
            "pending_dt_s": self._pending_dt,
        }

    def consume_yaw(self) -> tuple[float, bool, float]:
        """取回自上次 consume 以来的累计偏航增量 ``(dyaw, valid, dt_s)`` 并清零。"""
        out = (self._pending_yaw, self._has_integration, self._pending_dt)
        self._pending_yaw = 0.0
        self._pending_dt = 0.0
        self._has_integration = False
        return out


__all__ = [
    "AXIS_INDEX",
    "gyro_axis_value",
    "update_bias_ema",
    "ImuYawIntegrator",
]
