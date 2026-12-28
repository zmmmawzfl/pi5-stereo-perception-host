"""Pure-math tests for pc.imu.attitude (no ROS, no Pi, deterministic)."""
from __future__ import annotations

import math
import time
import unittest

import numpy as np

from pc.imu import attitude as att

G = att.DEFAULT_GRAVITY


def wrap(angle):
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def attitude_accel(roll, pitch, yaw=0.0):
    """Accelerometer reading at rest for the given body->world attitude."""
    q = att.rpy_to_quaternion(roll, pitch, yaw)
    return tuple(G * np.array(att.gravity_direction_body(q)))


def body_rates_from_rpy(roll, pitch, roll_rate, pitch_rate, yaw_rate):
    """Body-frame angular velocity for ZYX Euler rates."""
    sr, cr = math.sin(roll), math.cos(roll)
    sp, cp = math.sin(pitch), math.cos(pitch)
    return (
        roll_rate - yaw_rate * sp,
        pitch_rate * cr + yaw_rate * sr * cp,
        -pitch_rate * sr + yaw_rate * cr * cp,
    )


def add3(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def true_rpy(t):
    """Smooth synthetic trajectory: roll/pitch oscillation + constant yaw rate."""
    roll = 0.22 * math.sin(0.8 * t)
    pitch = 0.16 * math.sin(0.6 * t)
    yaw = 0.2 * t
    roll_rate = 0.22 * 0.8 * math.cos(0.8 * t)
    pitch_rate = 0.16 * 0.6 * math.cos(0.6 * t)
    yaw_rate = 0.2
    return roll, pitch, yaw, roll_rate, pitch_rate, yaw_rate


def to_raw(body_vec, axis_map, signs):
    raw = [0.0, 0.0, 0.0]
    for i in range(3):
        raw[axis_map[i]] = signs[i] * body_vec[i]
    return tuple(raw)


class QuaternionMathTest(unittest.TestCase):
    def test_normalize_and_reject_invalid(self):
        q = att.quat_normalize((0.0, 0.0, 0.0, 2.0))
        self.assertEqual(q, (0.0, 0.0, 0.0, 1.0))
        q = att.quat_normalize((1.0, 1.0, 1.0, 1.0))
        self.assertAlmostEqual(sum(v * v for v in q), 1.0, places=12)
        for bad in ((0, 0, 0, 0), (1, 2, 3), None, (float("nan"), 0, 0, 1), "q"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    att.quat_normalize(bad)

    def test_rpy_quaternion_roundtrip(self):
        cases = [(0.0, 0.0, 0.0), (0.2, 0.0, 0.0), (0.0, -0.3, 0.0),
                 (0.0, 0.0, 1.1), (0.25, -0.2, 0.7), (-0.6, 0.4, -1.2)]
        for roll, pitch, yaw in cases:
            with self.subTest(rpy=(roll, pitch, yaw)):
                q = att.rpy_to_quaternion(roll, pitch, yaw)
                self.assertAlmostEqual(sum(v * v for v in q), 1.0, places=12)
                got = att.quaternion_to_rpy(q)
                self.assertAlmostEqual(got[0], roll, places=10)
                self.assertAlmostEqual(got[1], pitch, places=10)
                self.assertAlmostEqual(got[2], yaw, places=10)
                neg = tuple(-v for v in q)
                self.assertEqual(att.euler_from_quat(neg), got)
                self.assertEqual(att.quat_from_euler(roll, pitch, yaw), q)
        with self.assertRaises(ValueError):
            att.rpy_to_quaternion(0.0, float("inf"), 0.0)

    def test_quaternion_rotate_convention(self):
        # Yaw +90 deg maps body x to world y; roll +90 maps body y to world z;
        # pitch +90 maps body x to world -z.
        q_yaw = att.rpy_to_quaternion(0.0, 0.0, math.pi / 2)
        got = att.quat_rotate(q_yaw, (1.0, 0.0, 0.0))
        self.assertAlmostEqual(got[0], 0.0, places=9)
        self.assertAlmostEqual(got[1], 1.0, places=9)
        q_roll = att.rpy_to_quaternion(math.pi / 2, 0.0, 0.0)
        got = att.quat_rotate(q_roll, (0.0, 1.0, 0.0))
        self.assertAlmostEqual(got[2], 1.0, places=9)
        q_pitch = att.rpy_to_quaternion(0.0, math.pi / 2, 0.0)
        got = att.quat_rotate(q_pitch, (1.0, 0.0, 0.0))
        self.assertAlmostEqual(got[2], -1.0, places=9)
        # Gravity in body frame matches the inverse rotation of world +z.
        for rpy in [(0.2, -0.1, 0.3), (1.0, 0.5, -0.7)]:
            q = att.rpy_to_quaternion(*rpy)
            q_inv = (-q[0], -q[1], -q[2], q[3])
            rot = att.quat_rotate(q_inv, (0.0, 0.0, 1.0))
            grav = att.gravity_direction_body(q)
            for got_v, exp_v in zip(grav, rot):
                self.assertAlmostEqual(got_v, exp_v, places=10)

    def test_quat_multiply_identity_and_composition(self):
        identity = (0.0, 0.0, 0.0, 1.0)
        q = att.rpy_to_quaternion(0.3, -0.2, 0.5)
        for res in (att.quat_multiply(identity, q), att.quat_multiply(q, identity)):
            for a, b in zip(res, q):
                self.assertAlmostEqual(a, b, places=12)
        roll, pitch, yaw = 0.25, -0.15, 0.6
        q_zyx = att.quat_multiply(
            att.quat_multiply(att.rpy_to_quaternion(0.0, 0.0, yaw),
                              att.rpy_to_quaternion(0.0, pitch, 0.0)),
            att.rpy_to_quaternion(roll, 0.0, 0.0),
        )
        for a, b in zip(q_zyx, att.rpy_to_quaternion(roll, pitch, yaw)):
            self.assertAlmostEqual(a, b, places=12)

    def test_accel_to_roll_pitch_convention(self):
        roll = 0.3
        r, p = att.accel_to_roll_pitch((0.0, G * math.sin(roll), G * math.cos(roll)))
        self.assertAlmostEqual(r, roll, places=10)
        self.assertAlmostEqual(p, 0.0, places=10)
        pitch = -0.25
        r, p = att.accel_to_roll_pitch((-G * math.sin(pitch), 0.0, G * math.cos(pitch)))
        self.assertAlmostEqual(r, 0.0, places=10)
        self.assertAlmostEqual(p, pitch, places=10)
        for bad in ((0.0, 0.0, 0.0), (1.0, 2.0), None, (float("nan"), 0.0, 1.0), "abc"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    att.accel_to_roll_pitch(bad)


class TiltTest(unittest.TestCase):
    def test_level_accel_gives_identity_attitude(self):
        est = att.AttitudeEstimator(gain=0.5, bias_tau_s=0.0)
        e = est.update((0.0, 0.0, G), (0.0, 0.0, 0.0), 0.01)
        self.assertTrue(e.initialized)
        self.assertAlmostEqual(e.roll, 0.0, places=10)
        self.assertAlmostEqual(e.pitch, 0.0, places=10)
        self.assertAlmostEqual(e.yaw, 0.0, places=10)
        self.assertEqual(e.quaternion, (0.0, 0.0, 0.0, 1.0))

    def test_small_tilt_accel_recovers_roll_pitch(self):
        for roll, pitch in [(0.2, 0.0), (0.0, -0.15), (0.12, 0.09), (-0.1, 0.2)]:
            with self.subTest(roll=roll, pitch=pitch):
                accel = attitude_accel(roll, pitch)
                est = att.AttitudeEstimator(gain=0.5, bias_tau_s=0.0)
                e = est.update(accel, (0.0, 0.0, 0.0), 0.01)
                self.assertAlmostEqual(e.roll, roll, places=9)
                self.assertAlmostEqual(e.pitch, pitch, places=9)
                self.assertAlmostEqual(e.yaw, 0.0, places=9)
                # Subsequent static samples keep the same tilt, no drift.
                for _ in range(50):
                    e = est.update(accel, (0.0, 0.0, 0.0), 0.01)
                self.assertAlmostEqual(e.roll, roll, places=8)
                self.assertAlmostEqual(e.pitch, pitch, places=8)

    def test_large_tilt_and_inverted_accel(self):
        for roll, pitch in [(1.0, 0.5), (-0.8, -0.4), (2.5, 0.2), (0.0, 1.2)]:
            with self.subTest(roll=roll, pitch=pitch):
                accel = attitude_accel(roll, pitch)
                est = att.AttitudeEstimator(gain=0.5, bias_tau_s=0.0)
                e = est.update(accel, (0.0, 0.0, 0.0), 0.01)
                self.assertAlmostEqual(e.roll, wrap(roll), places=8)
                self.assertAlmostEqual(e.pitch, pitch, places=8)

    def test_initial_alignment_recovers_tilt_for_any_true_yaw(self):
        # Gravity cannot observe yaw, so the first sample defines yaw = 0.
        roll, pitch, true_yaw = 0.25, -0.2, 1.3
        accel = attitude_accel(roll, pitch, true_yaw)
        est = att.AttitudeEstimator(gain=0.5, bias_tau_s=0.0)
        e = est.update(accel, (0.0, 0.0, 0.0), 0.01)
        self.assertAlmostEqual(e.roll, roll, places=9)
        self.assertAlmostEqual(e.pitch, pitch, places=9)
        self.assertAlmostEqual(e.yaw, 0.0, places=9)


class YawTest(unittest.TestCase):
    def test_gyro_integrates_relative_yaw(self):
        est = att.AttitudeEstimator(gain=0.5, bias_tau_s=0.0)
        e = est.update((0.0, 0.0, G), (0.0, 0.0, 0.5), 0.005)
        for _ in range(199):
            e = est.update((0.0, 0.0, G), (0.0, 0.0, 0.5), 0.005)
        self.assertAlmostEqual(e.yaw, 0.5, places=4)
        self.assertAlmostEqual(sum(v * v for v in e.quaternion), 1.0, places=12)
        # Negative rate over half a second.
        est = att.AttitudeEstimator(gain=0.5, bias_tau_s=0.0)
        for _ in range(100):
            e = est.update((0.0, 0.0, G), (0.0, 0.0, -0.3), 0.005)
        self.assertAlmostEqual(e.yaw, -0.15, places=4)

    def test_yaw_starts_at_zero_regardless_of_static_tilt(self):
        accel = attitude_accel(0.3, -0.2)
        est = att.AttitudeEstimator(gain=0.5, bias_tau_s=0.0)
        for _ in range(50):
            e = est.update(accel, (0.0, 0.0, 0.0), 0.01)
        self.assertAlmostEqual(e.yaw, 0.0, places=9)
        self.assertAlmostEqual(e.roll, 0.3, places=8)
        self.assertAlmostEqual(e.pitch, -0.2, places=8)

    def test_yaw_is_relative_to_first_sample_and_resets(self):
        est = att.AttitudeEstimator(gain=0.5, bias_tau_s=0.0)
        first = est.update((0.0, 0.0, G), (0.0, 0.0, 0.4), 0.01)
        self.assertAlmostEqual(first.yaw, 0.004, places=6)
        for _ in range(49):
            e = est.update((0.0, 0.0, G), (0.0, 0.0, 0.4), 0.01)
        self.assertAlmostEqual(e.yaw, 0.2, places=4)
        # A second run that only observes later samples reports the same delta.
        est2 = att.AttitudeEstimator(gain=0.5, bias_tau_s=0.0)
        for _ in range(50):
            e2 = est2.update((0.0, 0.0, G), (0.0, 0.0, 0.4), 0.01)
        self.assertAlmostEqual(e2.yaw, 0.2, places=4)
        # reset() restarts the relative heading at zero.
        est2.reset()
        e3 = est2.update((0.0, 0.0, G), (0.0, 0.0, 0.0), 0.01)
        self.assertAlmostEqual(e3.yaw, 0.0, places=9)


class BiasTest(unittest.TestCase):
    def test_startup_calibration_estimates_bias_and_debiases_rate(self):
        bias = (0.05, -0.03, 0.02)
        est = att.AttitudeEstimator(gain=0.5, calibrate_s=0.5, bias_tau_s=0.0)
        self.assertTrue(est.calibrating)
        e = est.update((0.0, 0.0, G), bias, 0.0)
        for _ in range(49):
            e = est.update((0.0, 0.0, G), bias, 0.005)
        self.assertTrue(e.calibrating)
        for got, exp in zip(e.gyro_bias, bias):
            self.assertAlmostEqual(got, exp, places=9)
        for _ in range(51):
            e = est.update((0.0, 0.0, G), bias, 0.005)
        self.assertFalse(e.calibrating)
        for got, exp in zip(e.gyro_bias, bias):
            self.assertAlmostEqual(got, exp, places=9)
        for got in e.angular_velocity:
            self.assertAlmostEqual(got, 0.0, places=9)
        self.assertAlmostEqual(e.yaw, 0.0, places=9)
        # A bias-estimate alias property exposes the same values.
        self.assertAlmostEqual(est.gyro_bias[0], bias[0], places=9)
        self.assertFalse(est.calibrating)

    def test_yaw_drifts_without_bias_calibration(self):
        bias = (0.0, 0.0, 0.02)
        est = att.AttitudeEstimator(gain=0.5, calibrate_s=0.0, bias_tau_s=0.0)
        for _ in range(200):
            e = est.update((0.0, 0.0, G), bias, 0.005)
        self.assertAlmostEqual(e.yaw, 0.02, places=3)
        self.assertAlmostEqual(e.gyro_bias[2], 0.0, places=12)

    def test_calibration_ignores_moving_samples(self):
        bias = (0.08, -0.04, 0.02)
        est = att.AttitudeEstimator(gain=0.5, calibrate_s=0.5, bias_tau_s=0.0)
        # 20 clearly moving samples: must not enter the bias average.
        for _ in range(20):
            est.update((0.0, 0.0, G), (1.5, 0.0, 0.0), 0.005)
        self.assertEqual(est.gyro_bias, (0.0, 0.0, 0.0))
        # 80 static samples complete the 0.5 s window.
        e = None
        for _ in range(80):
            e = est.update((0.0, 0.0, G), bias, 0.005)
        self.assertFalse(e.calibrating)
        for got, exp in zip(e.gyro_bias, bias):
            self.assertAlmostEqual(got, exp, places=9)

    def test_calibration_falls_back_to_zero_without_static_samples(self):
        est = att.AttitudeEstimator(gain=0.5, calibrate_s=0.1, bias_tau_s=0.0)
        e = None
        for _ in range(30):
            e = est.update((0.0, 0.0, G), (2.0, 0.0, 0.0), 0.005)
        self.assertFalse(e.calibrating)
        self.assertEqual(e.gyro_bias, (0.0, 0.0, 0.0))

    def test_runtime_bias_adaptation_on_tilt_axes(self):
        bias = (0.05, -0.03, 0.0)
        est = att.AttitudeEstimator(gain=0.5, bias_tau_s=0.5)
        for _ in range(4000):
            e = est.update((0.0, 0.0, G), bias, 0.005)
        self.assertAlmostEqual(e.gyro_bias[0], 0.05, delta=0.003)
        self.assertAlmostEqual(e.gyro_bias[1], -0.03, delta=0.003)
        # Yaw bias is not observable from gravity; adaptation leaves it alone.
        self.assertEqual(e.gyro_bias[2], 0.0)
        self.assertLess(abs(e.roll), 0.005)
        self.assertLess(abs(e.pitch), 0.005)

    def test_bias_tau_zero_disables_runtime_adaptation(self):
        est = att.AttitudeEstimator(gain=0.5, bias_tau_s=0.0)
        for _ in range(2000):
            e = est.update((0.0, 0.0, G), (0.02, -0.01, 0.0), 0.005)
        self.assertEqual(e.gyro_bias, (0.0, 0.0, 0.0))

    def test_gain_zero_is_pure_gyro_after_calibration(self):
        bias = (0.02, -0.01, 0.03)
        est = att.AttitudeEstimator(gain=0.0, calibrate_s=0.3, bias_tau_s=0.0)
        est.update((0.0, 0.0, G), bias, 0.0)
        for _ in range(60):
            est.update((0.0, 0.0, G), bias, 0.005)
        # A large tilt must NOT be corrected when gain = 0.
        tilted = attitude_accel(0.5, 0.0)
        e = None
        for _ in range(200):
            e = est.update(tilted, bias, 0.005)
        self.assertAlmostEqual(e.roll, 0.0, places=5)
        self.assertAlmostEqual(e.pitch, 0.0, places=5)
        self.assertAlmostEqual(e.yaw, 0.0, places=5)
        for got in e.angular_velocity:
            self.assertAlmostEqual(got, 0.0, places=9)


class AxisMapTest(unittest.TestCase):
    def test_axis_map_and_signs_match_identity(self):
        axis_map = (1, 0, 2)
        signs = (1, -1, 1)
        roll, pitch, yaw = 0.28, -0.17, 0.4
        body_accel = attitude_accel(roll, pitch, yaw)
        raw_accel = to_raw(body_accel, axis_map, signs)
        q_body = att.rpy_to_quaternion(roll, pitch, yaw)
        raw_gyro = to_raw(body_rates_from_rpy(roll, pitch, 0.0, 0.0, 0.5), axis_map, signs)
        est = att.AttitudeEstimator(gain=0.5, bias_tau_s=0.0,
                                    axis_map=axis_map, signs=signs)
        e = est.update(raw_accel, raw_gyro, 0.01)
        self.assertAlmostEqual(e.roll, att.quaternion_to_rpy(q_body)[0], places=7)
        self.assertAlmostEqual(e.pitch, att.quaternion_to_rpy(q_body)[1], places=7)
        # apply_axis_map agrees with the constructor mapping.
        self.assertEqual(att.apply_axis_map(raw_accel, axis_map, signs), body_accel)
        self.assertEqual(att.apply_axis_map((1.0, 2.0, 3.0)), (1.0, 2.0, 3.0))
        with self.assertRaises(ValueError):
            att.apply_axis_map((1.0, 2.0), axis_map, signs)

    def test_axis_mapping_applies_to_bias_and_debiased_rate(self):
        axis_map = (0, 2, 1)
        signs = (-1, 1, -1)
        bias_body = (0.04, -0.02, 0.03)
        rate_body = (0.1, -0.2, 0.3)
        raw_bias = to_raw(bias_body, axis_map, signs)
        raw_rate = to_raw(add3(rate_body, bias_body), axis_map, signs)
        est = att.AttitudeEstimator(gain=0.5, calibrate_s=0.25, bias_tau_s=0.0,
                                    axis_map=axis_map, signs=signs)
        est.update((0.0, 0.0, G), raw_bias, 0.0)
        for _ in range(51):
            est.update((0.0, 0.0, G), raw_bias, 0.005)
        e = est.update((0.0, 0.0, G), raw_rate, 0.005)
        self.assertFalse(e.calibrating)
        for got, exp in zip(e.gyro_bias, bias_body):
            self.assertAlmostEqual(got, exp, places=8)
        for got, exp in zip(e.angular_velocity, rate_body):
            self.assertAlmostEqual(got, exp, places=7)

    def test_invalid_axis_config_rejected(self):
        for kwargs in ({"axis_map": (0, 0, 1)}, {"axis_map": (0, 1)},
                       {"axis_map": (0, 1, 3)}, {"signs": (1, 0, 1)},
                       {"signs": (1, -2, 1)}):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    att.AttitudeEstimator(**kwargs)


class RobustnessTest(unittest.TestCase):
    def test_malformed_inputs_are_ignored(self):
        est = att.AttitudeEstimator(gain=0.5, bias_tau_s=0.0)
        bad_accels = [None, (), (1.0, 2.0), (1.0, 2.0, 3.0, 4.0),
                      (float("nan"), 0.0, 0.0), (float("inf"), 0.0, 0.0),
                      ("1", 0.0, 0.0), (True, 0.0, 0.0), (0.0, 0.0, 0.0),
                      (1e-18, 0.0, 0.0), 123]
        for bad in bad_accels:
            with self.subTest(accel=bad):
                e = est.update(bad, (0.0, 0.0, 0.0), 0.01)
                self.assertFalse(e.initialized)
                self.assertAlmostEqual(sum(v * v for v in e.quaternion), 1.0, places=12)
                for value in (e.roll, e.pitch, e.yaw, *e.angular_velocity, *e.gyro_bias):
                    self.assertTrue(math.isfinite(value))
        # A valid sample afterwards still initializes the filter.
        e = est.update((0.0, 0.0, G), (0.0, 0.0, 0.0), 0.01)
        self.assertTrue(e.initialized)
        self.assertAlmostEqual(e.roll, 0.0, places=9)
        # Malformed gyro: accel alignment still happens, rate becomes zero.
        est2 = att.AttitudeEstimator(gain=0.5, bias_tau_s=0.0)
        e = est2.update(attitude_accel(0.2, 0.1), None, 0.01)
        self.assertTrue(e.initialized)
        self.assertAlmostEqual(e.roll, 0.2, places=8)
        self.assertEqual(e.angular_velocity, (0.0, 0.0, 0.0))
        e = est2.update(attitude_accel(0.2, 0.1), (float("nan"), 0.0, 0.0), 0.01)
        self.assertEqual(e.angular_velocity, (0.0, 0.0, 0.0))

    def test_nonfinite_or_zero_accel_keeps_gyro_integration(self):
        est = att.AttitudeEstimator(gain=0.5, bias_tau_s=0.0)
        est.update((0.0, 0.0, G), (0.0, 0.0, 0.0), 0.01)
        for bad in ((0.0, 0.0, 0.0), (float("nan"), 0.0, 0.0), None):
            e = est.update(bad, (0.0, 0.0, 0.5), 0.1)
        self.assertAlmostEqual(e.yaw, 0.15, places=4)
        self.assertAlmostEqual(e.roll, 0.0, places=6)
        self.assertAlmostEqual(e.pitch, 0.0, places=6)

    def test_dt_robustness_and_clamping(self):
        est = att.AttitudeEstimator(gain=0.5, bias_tau_s=0.0)
        est.update((0.0, 0.0, G), (0.0, 0.0, 0.5), 0.0)
        e = est.update((0.0, 0.0, G), (0.0, 0.0, 0.5), float("nan"))
        self.assertAlmostEqual(e.yaw, 0.0, places=9)
        e = est.update((0.0, 0.0, G), (0.0, 0.0, 0.5), -1.0)
        self.assertAlmostEqual(e.yaw, 0.0, places=9)
        self.assertAlmostEqual(est.elapsed_s, 0.0, places=9)
        e = est.update((0.0, 0.0, G), (0.0, 0.0, 0.5), 1e9)
        self.assertAlmostEqual(e.yaw, 0.5, delta=1e-3)
        self.assertAlmostEqual(est.elapsed_s, 1.0, places=9)
        e = est.update((0.0, 0.0, G), (0.0, 0.0, 0.5), True)
        self.assertAlmostEqual(e.yaw, 0.5, delta=1e-3)

    def test_quaternion_stays_unit_under_random_motion(self):
        est = att.AttitudeEstimator(gain=0.5, bias_tau_s=1.0)
        state = 12345
        for i in range(1000):
            state = (state * 1103515245 + 12345) & 0x7FFFFFFF
            u = (state / 0x7FFFFFFF) * 2.0 - 1.0
            state = (state * 1103515245 + 12345) & 0x7FFFFFFF
            v = (state / 0x7FFFFFFF) * 2.0 - 1.0
            state = (state * 1103515245 + 12345) & 0x7FFFFFFF
            w = (state / 0x7FFFFFFF) * 2.0 - 1.0
            accel = (0.4 * u * G, 0.3 * v * G, (0.9 + 0.1 * w) * G)
            gyro = (0.8 * u, 0.8 * v, 0.8 * w)
            e = est.update(accel, gyro, 0.005)
            norm = sum(c * c for c in e.quaternion)
            self.assertAlmostEqual(norm, 1.0, places=12)
            self.assertTrue(all(math.isfinite(x) for x in (e.roll, e.pitch, e.yaw)))
        self.assertAlmostEqual(sum(c * c for c in est.quaternion), 1.0, places=12)

    def test_determinism_and_reset(self):
        def run(est):
            out = []
            state = 777
            for _ in range(200):
                state = (state * 1103515245 + 12345) & 0x7FFFFFFF
                u = state / 0x7FFFFFFF
                e = est.update((0.2 * u * G, -0.1 * u * G, G),
                               (0.1 * u, -0.05 * u, 0.2), 0.005)
                out.append(e)
            return out
        a = run(att.AttitudeEstimator(gain=0.4, calibrate_s=0.1, bias_tau_s=2.0))
        est = att.AttitudeEstimator(gain=0.4, calibrate_s=0.1, bias_tau_s=2.0)
        b = run(est)
        self.assertEqual(a, b)
        est.reset()
        c = run(est)
        self.assertEqual(a, c)

    def test_invalid_config_rejected(self):
        bad = [{"gain": -0.1}, {"gain": float("nan")}, {"calibrate_s": -1.0},
               {"bias_tau_s": -1.0}, {"bias_tau_s": float("inf")},
               {"gravity": 0.0}, {"gravity": -9.8}, {"accel_std": -1.0},
               {"gyro_std": float("nan")}, {"gain": True}]
        for kwargs in bad:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    att.AttitudeEstimator(**kwargs)
        # Zero gain / zero bias_tau / zero calibrate are all valid.
        att.AttitudeEstimator(gain=0.0, bias_tau_s=0.0, calibrate_s=0.0)


class CovarianceTest(unittest.TestCase):
    def test_orientation_covariance_sane_and_grows(self):
        est = att.AttitudeEstimator(gain=0.5, accel_std=0.1, gyro_std=0.01)
        cov = est.orientation_covariance()
        self.assertEqual(len(cov), 9)
        self.assertNotEqual(cov[0], -1.0)
        for i in (0, 4, 8):
            self.assertGreater(cov[i], 0.0)
        for i in (1, 2, 3, 5, 6, 7):
            self.assertEqual(cov[i], 0.0)
        self.assertAlmostEqual(cov[0], cov[4], places=15)
        for _ in range(1000):
            est.update((0.0, 0.0, G), (0.0, 0.0, 0.0), 0.005)
        cov2 = est.orientation_covariance()
        self.assertGreater(cov2[8], cov[8])
        self.assertAlmostEqual(cov2[0], cov[0], places=15)
        self.assertLess(cov2[8], math.pi * math.pi)
        # More gyro noise => larger yaw variance; zero accel_std uses a floor.
        noisy = att.AttitudeEstimator(gain=0.5, accel_std=0.0, gyro_std=0.1)
        quiet = att.AttitudeEstimator(gain=0.5, accel_std=0.0, gyro_std=0.01)
        self.assertAlmostEqual(noisy.orientation_covariance()[0], 0.01 ** 2, places=12)
        for _ in range(1000):
            noisy.update((0.0, 0.0, G), (0.0, 0.0, 0.0), 0.005)
            quiet.update((0.0, 0.0, G), (0.0, 0.0, 0.0), 0.005)
        self.assertGreater(noisy.orientation_covariance()[8], quiet.orientation_covariance()[8])


class TrajectoryAndPerformanceTest(unittest.TestCase):
    def test_synthetic_trajectory_tracking_error_with_calibrated_bias(self):
        bias = (0.03, -0.02, 0.04)
        est = att.AttitudeEstimator(gain=0.5, calibrate_s=0.5, bias_tau_s=5.0)
        dt = 0.005
        for i in range(101):  # 0.5 s static startup calibration
            est.update((0.0, 0.0, G), bias, 0.0 if i == 0 else dt)
        self.assertFalse(est.calibrating)
        errors = []
        for i in range(3000):  # 15 s smooth 3-axis motion at 200 Hz
            t = i * dt
            roll, pitch, yaw, rd, pd, yd = true_rpy(t)
            accel = attitude_accel(roll, pitch, yaw)
            gyro = add3(body_rates_from_rpy(roll, pitch, rd, pd, yd), bias)
            e = est.update(accel, gyro, dt)
            errors.append((abs(wrap(e.roll - roll)), abs(wrap(e.pitch - pitch)),
                           abs(wrap(e.yaw - yaw))))
        arr = np.array(errors)
        rms = np.sqrt((arr * arr).mean(axis=0))
        peak = arr.max(axis=0)
        # Measured with these inputs: rms ~ (4.9e-4, 2.5e-4, 8.6e-4) rad.
        self.assertLess(rms[0], 0.002)
        self.assertLess(rms[1], 0.002)
        self.assertLess(rms[2], 0.005)
        self.assertLess(peak[0], 0.005)
        self.assertLess(peak[1], 0.005)
        self.assertLess(peak[2], 0.01)
        for got, exp in zip(est.gyro_bias, bias):
            self.assertAlmostEqual(got, exp, delta=0.002)

    def test_performance_200hz_budget(self):
        est = att.AttitudeEstimator(gain=0.5, bias_tau_s=5.0)
        accel = attitude_accel(0.1, 0.1)
        gyro = (0.01, -0.02, 0.03)
        started = time.perf_counter()
        for _ in range(2000):
            est.update(accel, gyro, 0.005)
        elapsed = time.perf_counter() - started
        # 10 s of 200 Hz data must process well below real time.
        self.assertLess(elapsed, 2.0)


if __name__ == "__main__":
    unittest.main()
