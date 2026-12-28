"""Synthetic accuracy check for pc.imu.attitude (no ROS / Pi needed).

Usage (from the macos-pc repo root):
    PYTHONPATH=$PWD python tools/imu_attitude_check.py

Prints roll/pitch/yaw RMS and peak tracking error on a smooth 3-axis synthetic
trajectory at 200 Hz, the startup-calibrated gyro bias, the yaw drift when bias
is NOT calibrated, and the per-update cost.  Exit code 1 if the calibrated case
exceeds the coarse thresholds.
"""
from __future__ import annotations

import argparse
import math
import time

import numpy as np

from pc.imu.attitude import AttitudeEstimator, gravity_direction_body, rpy_to_quaternion

G = 9.80665


def wrap(angle):
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def true_rpy(t):
    """roll=0.22 sin(0.8t), pitch=0.16 sin(0.6t), yaw=0.2t (rad, rad/s)."""
    roll = 0.22 * math.sin(0.8 * t)
    pitch = 0.16 * math.sin(0.6 * t)
    yaw = 0.2 * t
    return (roll, pitch, yaw,
            0.22 * 0.8 * math.cos(0.8 * t),
            0.16 * 0.6 * math.cos(0.6 * t),
            0.2)


def accel_for(roll, pitch, yaw):
    q = rpy_to_quaternion(roll, pitch, yaw)
    return tuple(G * np.array(gravity_direction_body(q)))


def body_rates(roll, pitch, rd, pd, yd):
    sr, cr = math.sin(roll), math.cos(roll)
    sp, cp = math.sin(pitch), math.cos(pitch)
    return (rd - yd * sp, pd * cr + yd * sr * cp, -pd * sr + yd * cr * cp)


def run_case(*, steps, dt, gain, bias, calibrate_s, bias_tau_s):
    est = AttitudeEstimator(gain=gain, calibrate_s=calibrate_s, bias_tau_s=bias_tau_s)
    if calibrate_s > 0:
        est.update((0.0, 0.0, G), bias, 0.0)
        for _ in range(int(math.ceil(calibrate_s / dt))):
            est.update((0.0, 0.0, G), bias, dt)
    errors = []
    for i in range(steps):
        roll, pitch, yaw, rd, pd, yd = true_rpy(i * dt)
        gyro = tuple(v + b for v, b in zip(body_rates(roll, pitch, rd, pd, yd), bias))
        e = est.update(accel_for(roll, pitch, yaw), gyro, dt)
        errors.append((abs(wrap(e.roll - roll)),
                       abs(wrap(e.pitch - pitch)),
                       abs(wrap(e.yaw - yaw))))
    arr = np.array(errors)
    rms = np.sqrt((arr * arr).mean(axis=0))
    return rms, arr.max(axis=0), est.gyro_bias


def main(argv=None):
    ap = argparse.ArgumentParser(description="Synthetic trajectory check for pc.imu.attitude")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--dt", type=float, default=0.005)
    ap.add_argument("--gain", type=float, default=0.5)
    ap.add_argument("--bias", default="0.03,-0.02,0.04", help="gyro bias x,y,z rad/s")
    ap.add_argument("--calibrate-s", type=float, default=0.5)
    ap.add_argument("--bias-tau-s", type=float, default=5.0)
    args = ap.parse_args(argv)
    try:
        bias = tuple(float(v) for v in args.bias.split(","))
    except ValueError:
        print("[check] --bias 需要 x,y,z 三个数字", flush=True)
        return 2
    if len(bias) != 3:
        print("[check] --bias 需要 x,y,z 三个数字", flush=True)
        return 2
    duration = args.steps * args.dt
    print(f"[check] 合成轨迹 {duration:.1f}s @ {1.0 / args.dt:.0f} Hz, gain={args.gain:g}, "
          f"bias={bias}, calibrate_s={args.calibrate_s:g}, bias_tau_s={args.bias_tau_s:g}")
    ideal = run_case(steps=args.steps, dt=args.dt, gain=args.gain,
                     bias=(0.0, 0.0, 0.0), calibrate_s=0.0, bias_tau_s=0.0)
    calibrated = run_case(steps=args.steps, dt=args.dt, gain=args.gain,
                          bias=bias, calibrate_s=args.calibrate_s,
                          bias_tau_s=args.bias_tau_s)
    uncalibrated = run_case(steps=args.steps, dt=args.dt, gain=args.gain,
                            bias=bias, calibrate_s=0.0, bias_tau_s=0.0)
    for label, (rms, peak, est_bias) in (("ideal/no-bias", ideal),
                                         ("calibrated", calibrated),
                                         ("uncalibrated", uncalibrated)):
        print(f"[check] {label:12s} rms(roll,pitch,yaw)=({rms[0]:.6f}, {rms[1]:.6f}, {rms[2]:.6f}) rad  "
              f"max=({peak[0]:.6f}, {peak[1]:.6f}, {peak[2]:.6f}) rad  "
              f"bias_est=({est_bias[0]:.5f}, {est_bias[1]:.5f}, {est_bias[2]:.5f})")
    est = AttitudeEstimator(gain=args.gain, bias_tau_s=args.bias_tau_s)
    accel = accel_for(0.1, 0.1, 0.0)
    started = time.perf_counter()
    for _ in range(2000):
        est.update(accel, (0.01, -0.02, 0.03), 0.005)
    per_update_us = (time.perf_counter() - started) / 2000.0 * 1e6
    print(f"[check] 单次 update 平均 {per_update_us:.1f} us（200 Hz 预算 5000 us）")
    rms_cal, _, _ = calibrated
    ok = rms_cal[0] < 0.01 and rms_cal[1] < 0.01 and rms_cal[2] < 0.01
    print("[check] PASS" if ok else "[check] FAIL: 校准后 rms 超过 0.01 rad")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
