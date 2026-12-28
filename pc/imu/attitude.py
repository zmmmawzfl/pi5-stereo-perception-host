"""Pure-Python IMU attitude estimation (numpy only, no ROS dependency).

Conventions
-----------
* Body frame follows REP-103 (x forward, y left, z up); world frame is ENU.
* Quaternions are ``(x, y, z, w)`` and rotate vectors from the body frame to
  the world frame, the same convention as ``sensor_msgs/Imu`` and tf2.
* The accelerometer measures specific force; at rest it reads
  ``R(q)^T * [0, 0, g]`` in the body frame.
* Yaw is relative only: it is integrated from the gyro (no magnetometer), so
  the first sample defines yaw = 0 and the reported value is a relative
  heading.  It must not be interpreted as an absolute compass heading.
* Roll/pitch are pulled toward the accelerometer gravity direction with a
  Mahony-style proportional feedback (``gain``).  Gyro bias is estimated by a
  startup static calibration window (``calibrate_s``) plus a slow integral
  adaptation (``bias_tau_s``); the integral term only observes the two tilt
  axes, so yaw bias relies on the startup calibration.

The estimator is deterministic and only performs small float64 numpy ops.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

DEFAULT_GAIN = 0.1
DEFAULT_BIAS_TAU_S = 10.0
DEFAULT_CALIBRATE_BIAS_S = 0.0
DEFAULT_GRAVITY = 9.80665
DEFAULT_ACCEL_STD = 0.1
DEFAULT_GYRO_STD = 0.01
DEFAULT_STATIC_GYRO_THRESHOLD = 0.15
DEFAULT_STATIC_ACCEL_TOLERANCE = 0.25
DEFAULT_MAX_DT_S = 1.0
MIN_ACCEL_NORM = 1e-9


def _as_vec(value: Any, size: int):
    """Return a finite float64 vector of ``size`` elements or None."""
    if value is None:
        return None
    if size == 3 and all(hasattr(value, axis) for axis in ("x", "y", "z")):
        items = (value.x, value.y, value.z)
    else:
        try:
            items = tuple(value)
        except TypeError:
            return None
        if len(items) != size:
            return None
    out = []
    for item in items:
        if isinstance(item, (bool, np.bool_, str, bytes, bytearray)):
            return None
        try:
            number = float(item)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(number):
            return None
        out.append(number)
    return np.array(out, dtype=np.float64)


def _check_nonneg(name: str, value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite non-negative number") from exc
    if isinstance(value, (bool, np.bool_)) or not math.isfinite(number) or number < 0.0:
        raise ValueError(f"{name} must be a finite non-negative number")
    return number


def _check_positive(name: str, value: Any) -> float:
    number = _check_nonneg(name, value)
    if number <= 0.0:
        raise ValueError(f"{name} must be a finite positive number")
    return number


def _normalize_axis_config(axis_map: Sequence[int], signs: Sequence[int]):
    try:
        axes = tuple(int(v) for v in axis_map)
        sgn = tuple(int(v) for v in signs)
    except (TypeError, ValueError) as exc:
        raise ValueError("axis_map/signs must be three integers") from exc
    if len(axes) != 3 or sorted(axes) != [0, 1, 2]:
        raise ValueError("axis_map must be a permutation of (0, 1, 2)")
    if len(sgn) != 3 or any(v not in (-1, 1) for v in sgn):
        raise ValueError("signs must contain only +1/-1")
    return axes, sgn


def apply_axis_map(value: Any, axis_map: Sequence[int] = (0, 1, 2),
                   signs: Sequence[int] = (1, 1, 1)) -> tuple:
    """Map a raw sensor vector into the body frame.

    ``body[i] = signs[i] * raw[axis_map[i]]``.  Defaults are the identity, so
    callers only need this for mounting extrinsics.
    """
    vec = _as_vec(value, 3)
    if vec is None:
        raise ValueError("vector must be three finite numbers")
    axes, sgn = _normalize_axis_config(axis_map, signs)
    return tuple(float(sgn[i] * vec[axes[i]]) for i in range(3))


def quat_normalize(q: Any) -> tuple:
    """Normalize a quaternion ``(x, y, z, w)``; rejects zero norm."""
    v = _as_vec(q, 4)
    if v is None:
        raise ValueError("quaternion must be four finite numbers")
    norm = float(np.linalg.norm(v))
    if norm < 1e-12:
        raise ValueError("zero-norm quaternion")
    v = v / norm
    return (float(v[0]), float(v[1]), float(v[2]), float(v[3]))


def quat_multiply(a: Any, b: Any) -> tuple:
    """Hamilton product ``a (*) b`` for ``(x, y, z, w)`` quaternions."""
    av = _as_vec(a, 4)
    bv = _as_vec(b, 4)
    if av is None or bv is None:
        raise ValueError("quaternions must be four finite numbers")
    ax, ay, az, aw = (float(v) for v in av)
    bx, by, bz, bw = (float(v) for v in bv)
    return (
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    )


def rpy_to_quaternion(roll: float, pitch: float, yaw: float) -> tuple:
    """Quaternion ``(x, y, z, w)`` for body->world R = Rz(yaw)Ry(pitch)Rx(roll)."""
    roll, pitch, yaw = float(roll), float(pitch), float(yaw)
    if not all(math.isfinite(v) for v in (roll, pitch, yaw)):
        raise ValueError("roll/pitch/yaw must be finite")
    cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
    return (
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
        cr * cp * cy + sr * sp * sy,
    )


quat_from_euler = rpy_to_quaternion


def quaternion_to_rpy(q: Any) -> tuple:
    """Extract ``(roll, pitch, yaw)`` from a body->world quaternion."""
    x, y, z, w = quat_normalize(q)
    roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    sin_pitch = 2.0 * (w * y - z * x)
    pitch = math.asin(max(-1.0, min(1.0, sin_pitch)))
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return roll, pitch, yaw


euler_from_quat = quaternion_to_rpy


def quat_rotate(q: Any, v: Any) -> tuple:
    """Rotate vector ``v`` from body frame to world frame with quaternion q."""
    x, y, z, w = quat_normalize(q)
    vec = _as_vec(v, 3)
    if vec is None:
        raise ValueError("vector must be three finite numbers")
    vx, vy, vz = float(vec[0]), float(vec[1]), float(vec[2])
    return (
        (1.0 - 2.0 * (y * y + z * z)) * vx + 2.0 * (x * y - z * w) * vy + 2.0 * (x * z + y * w) * vz,
        2.0 * (x * y + z * w) * vx + (1.0 - 2.0 * (x * x + z * z)) * vy + 2.0 * (y * z - x * w) * vz,
        2.0 * (x * z - y * w) * vx + 2.0 * (y * z + x * w) * vy + (1.0 - 2.0 * (x * x + y * y)) * vz,
    )


def _gravity_body_np(q: np.ndarray) -> np.ndarray:
    x, y, z, w = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return np.array([
        2.0 * (x * z - y * w),
        2.0 * (y * z + x * w),
        1.0 - 2.0 * (x * x + y * y),
    ], dtype=np.float64)


def gravity_direction_body(q: Any) -> tuple:
    """Unit direction of world +z (gravity) expressed in the body frame."""
    x, y, z, w = quat_normalize(q)
    return (
        2.0 * (x * z - y * w),
        2.0 * (y * z + x * w),
        1.0 - 2.0 * (x * x + y * y),
    )


def accel_to_roll_pitch(accel: Any) -> tuple:
    """Roll/pitch (rad) that align body +z with the measured gravity direction."""
    a = _as_vec(accel, 3)
    if a is None:
        raise ValueError("accel must be three finite numbers")
    norm = float(np.linalg.norm(a))
    if norm < MIN_ACCEL_NORM:
        raise ValueError("zero-norm accel")
    ax, ay, az = (float(v) for v in (a / norm))
    roll = math.atan2(ay, az)
    pitch = math.atan2(-ax, math.hypot(ay, az))
    return roll, pitch


@dataclass(frozen=True)
class AttitudeEstimate:
    """One attitude estimate snapshot.

    ``quaternion`` is ``(x, y, z, w)`` body->world and unit length.
    ``yaw`` is relative to the first valid sample (no magnetometer).
    ``angular_velocity`` is the debiased body-frame rate (rad/s, after axis
    mapping); ``gyro_bias`` is the estimated bias in the same body frame.
    """

    quaternion: tuple
    roll: float
    pitch: float
    yaw: float
    angular_velocity: tuple
    gyro_bias: tuple
    initialized: bool
    calibrating: bool

    @property
    def orientation(self) -> tuple:
        return self.quaternion


def _integrate_quat(q: np.ndarray, omega: np.ndarray, dt: float) -> np.ndarray:
    """Integrate q <- q (*) exp(omega*dt/2) and renormalize.

    Large steps are split into <= 10 ms Euler substeps so a clamped or irregular
    dt (up to ``DEFAULT_MAX_DT_S``) still tracks a constant rate accurately.
    """
    wx, wy, wz = float(omega[0]), float(omega[1]), float(omega[2])
    substeps = max(1, int(math.ceil(dt / 0.01)))
    h = dt / float(substeps)
    x, y, z, w = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    for _ in range(substeps):
        dx = 0.5 * (w * wx + y * wz - z * wy)
        dy = 0.5 * (w * wy - x * wz + z * wx)
        dz = 0.5 * (w * wz + x * wy - y * wx)
        dw = 0.5 * (-x * wx - y * wy - z * wz)
        nx, ny, nz, nw = x + h * dx, y + h * dy, z + h * dz, w + h * dw
        norm = math.sqrt(nx * nx + ny * ny + nz * nz + nw * nw)
        if norm < 1e-12:
            break
        x, y, z, w = nx / norm, ny / norm, nz / norm, nw / norm
    return np.array([x, y, z, w], dtype=np.float64)


class AttitudeEstimator:
    """Complementary (Mahony-style) attitude filter with gyro bias estimation.

    Parameters
    ----------
    gain:
        Proportional gravity-correction gain (1/s), >= 0.  0 disables the
        accelerometer correction (pure gyro integration + bias calibration).
    calibrate_s:
        Startup static calibration window in seconds; 0 disables it.  During
        the window samples that look static (accel norm near ``gravity`` and
        gyro norm below ``static_gyro_threshold``) are averaged into the gyro
        bias.  If no static sample is seen, bias stays at zero.
    bias_tau_s:
        Time constant of the slow runtime bias integral adaptation; 0 disables
        runtime adaptation.  Only the tilt axes are observable from gravity.
    gravity:
        Expected accelerometer magnitude at rest, in the units of the input
        (m/s^2 by default).
    accel_std, gyro_std:
        Noise estimates used only to derive ``orientation_covariance``.
    axis_map, signs:
        Optional mounting extrinsic mapping raw sensor vectors to the body
        frame: ``body[i] = signs[i] * raw[axis_map[i]]``.  Default identity.
    """

    def __init__(
        self,
        *,
        gain: float = DEFAULT_GAIN,
        calibrate_s: float = DEFAULT_CALIBRATE_BIAS_S,
        bias_tau_s: float = DEFAULT_BIAS_TAU_S,
        gravity: float = DEFAULT_GRAVITY,
        accel_std: float = DEFAULT_ACCEL_STD,
        gyro_std: float = DEFAULT_GYRO_STD,
        axis_map: Sequence[int] = (0, 1, 2),
        signs: Sequence[int] = (1, 1, 1),
        static_gyro_threshold: float = DEFAULT_STATIC_GYRO_THRESHOLD,
        static_accel_tolerance: float = DEFAULT_STATIC_ACCEL_TOLERANCE,
    ) -> None:
        self.gain = _check_nonneg("gain", gain)
        self.calibrate_s = _check_nonneg("calibrate_s", calibrate_s)
        self.bias_tau_s = _check_nonneg("bias_tau_s", bias_tau_s)
        self.gravity = _check_positive("gravity", gravity)
        self.accel_std = _check_nonneg("accel_std", accel_std)
        self.gyro_std = _check_nonneg("gyro_std", gyro_std)
        self.axis_map, self.signs = _normalize_axis_config(axis_map, signs)
        self.static_gyro_threshold = _check_nonneg("static_gyro_threshold", static_gyro_threshold)
        self.static_accel_tolerance = _check_nonneg("static_accel_tolerance", static_accel_tolerance)
        self.reset()

    def reset(self) -> None:
        """Reset the filter state and restart the calibration window."""
        self._q = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
        self._initialized = False
        self._calibrating = self.calibrate_s > 0.0
        self._calib_elapsed = 0.0
        self._calib_sum = np.zeros(3, dtype=np.float64)
        self._calib_count = 0
        self._elapsed = 0.0
        self._bias = np.zeros(3, dtype=np.float64)
        self._last_angular_velocity = np.zeros(3, dtype=np.float64)
        self._samples = 0

    @property
    def quaternion(self) -> tuple:
        return (float(self._q[0]), float(self._q[1]), float(self._q[2]), float(self._q[3]))

    @property
    def gyro_bias(self) -> tuple:
        return (float(self._bias[0]), float(self._bias[1]), float(self._bias[2]))

    @property
    def elapsed_s(self) -> float:
        return float(self._elapsed)

    @property
    def calibrating(self) -> bool:
        return bool(self._calibrating)

    @property
    def initialized(self) -> bool:
        return bool(self._initialized)

    def _apply_axes(self, v: np.ndarray) -> np.ndarray:
        return np.array([
            self.signs[0] * v[self.axis_map[0]],
            self.signs[1] * v[self.axis_map[1]],
            self.signs[2] * v[self.axis_map[2]],
        ], dtype=np.float64)

    def _is_static(self, accel_norm: float, gyro_body: np.ndarray) -> bool:
        if abs(accel_norm - self.gravity) > self.static_accel_tolerance * self.gravity:
            return False
        return float(np.linalg.norm(gyro_body)) <= self.static_gyro_threshold

    def update(self, accel: Any, gyro: Any, dt: float) -> AttitudeEstimate:
        """Process one sample (accel in m/s^2, gyro in rad/s, dt in seconds)."""
        a_raw = _as_vec(accel, 3)
        g_raw = _as_vec(gyro, 3)

        accel_valid = a_raw is not None
        a_norm = 0.0
        a_unit = None
        if accel_valid:
            a_body = self._apply_axes(a_raw)
            a_norm = float(np.linalg.norm(a_body))
            if a_norm < MIN_ACCEL_NORM:
                accel_valid = False
            else:
                a_unit = a_body / a_norm

        gyro_valid = g_raw is not None
        g_body = self._apply_axes(g_raw) if gyro_valid else None

        try:
            step = float(dt)
        except (TypeError, ValueError):
            step = 0.0
        if isinstance(dt, (bool, np.bool_)) or not math.isfinite(step) or step < 0.0:
            step = 0.0
        elif step > DEFAULT_MAX_DT_S:
            step = DEFAULT_MAX_DT_S

        self._elapsed += step
        self._samples += 1

        # Startup static calibration: average raw gyro while the device looks still.
        if self._calibrating:
            self._calib_elapsed += step
            if accel_valid and gyro_valid and self._is_static(a_norm, g_body):
                self._calib_sum += g_body
                self._calib_count += 1
                # Running mean: the provisional bias is already used while the
                # window is open so the attitude does not drift during startup.
                self._bias = self._calib_sum / float(self._calib_count)
            if self._calib_elapsed >= self.calibrate_s:
                self._calibrating = False

        # First valid accelerometer sample: align roll/pitch, keep current yaw.
        if accel_valid and not self._initialized:
            roll, pitch = accel_to_roll_pitch(a_unit)
            _, _, yaw = quaternion_to_rpy(self._q)
            self._q = np.array(rpy_to_quaternion(roll, pitch, yaw), dtype=np.float64)
            self._initialized = True

        if gyro_valid:
            omega = g_body - self._bias
            if self._initialized and accel_valid and step > 0.0:
                v = _gravity_body_np(self._q)
                err = np.cross(a_unit, v)
                omega_corr = omega + self.gain * err
                if not self._calibrating and self.bias_tau_s > 0.0:
                    self._bias = self._bias - (step / self.bias_tau_s) * err
            else:
                omega_corr = omega
            if step > 0.0:
                self._q = _integrate_quat(self._q, omega_corr, step)
            self._last_angular_velocity = g_body - self._bias
        else:
            self._last_angular_velocity = np.zeros(3, dtype=np.float64)

        return self.estimate()

    def estimate(self) -> AttitudeEstimate:
        """Return the current estimate without consuming a sample."""
        qx, qy, qz, qw = self.quaternion
        roll, pitch, yaw = quaternion_to_rpy((qx, qy, qz, qw))
        av = self._last_angular_velocity
        bias = self._bias
        return AttitudeEstimate(
            quaternion=(qx, qy, qz, qw),
            roll=roll,
            pitch=pitch,
            yaw=yaw,
            angular_velocity=(float(av[0]), float(av[1]), float(av[2])),
            gyro_bias=(float(bias[0]), float(bias[1]), float(bias[2])),
            initialized=bool(self._initialized),
            calibrating=bool(self._calibrating),
        )

    def orientation_uncertainty_rad(self) -> tuple:
        """Heuristic 1-sigma orientation uncertainty (roll, pitch, yaw) in rad."""
        sigma_tilt = max(math.atan2(self.accel_std, self.gravity), 0.01)
        elapsed = max(self._elapsed, 0.0)
        # Without a magnetometer yaw uncertainty grows with gyro noise and a
        # small residual-bias allowance; cap at pi so the covariance stays sane.
        sigma_yaw = max(sigma_tilt, 0.05) + self.gyro_std * math.sqrt(elapsed) + 0.005 * elapsed
        sigma_yaw = min(sigma_yaw, math.pi)
        return (sigma_tilt, sigma_tilt, sigma_yaw)

    def orientation_covariance(self) -> list:
        """Row-major 3x3 orientation covariance (roll, pitch, yaw variances)."""
        sigma_roll, sigma_pitch, sigma_yaw = self.orientation_uncertainty_rad()
        return [
            sigma_roll * sigma_roll, 0.0, 0.0,
            0.0, sigma_pitch * sigma_pitch, 0.0,
            0.0, 0.0, sigma_yaw * sigma_yaw,
        ]
