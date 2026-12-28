"""ROS 2 IMU bridge: Pi ZMQ JSON stream -> sensor_msgs/Imu (/imu/data).

Wire protocol v1 (Pi pi.tools.imu_stream, ZMQ PUB, single-part UTF-8 JSON):
{"v":1,"type":"imu","seq":int,"t_ns":int,"sensor_ts":int|null,
 "accel":[ax,ay,az],"gyro":[gx,gy,gz],"temp_c":float|null,
 "source":"icm45686","odr_hz":float}

t_ns is the Pi CLOCK_BOOTTIME timestamp. Host/Mac clocks are not synchronized,
so header.stamp defaults to the Host receive time (--stamp-source receive);
--stamp-source pi is only for same-clock/offline validation.

Usage (needs ROS 2 + rclpy + pyzmq):
    source /opt/ros/humble/setup.bash
    python3 -m pc.ros2.imu_node --endpoint tcp://10.42.0.1:5561

Optional attitude estimation (all off by default; default output is unchanged):
    --estimate-orientation   fill orientation + orientation_covariance from a
                             Mahony-style AttitudeEstimator; raw accel/gyro stay raw
    --remove-gyro-bias       subtract the estimated gyro bias from published
                             angular_velocity (usable alone; enables the estimator)
    --calibrate-bias-s N     startup static gyro bias calibration window (0=off)
    --attitude-gain G        accelerometer gravity-correction gain (default 0.1)
    --bias-tau-s T           runtime bias adaptation time constant (0=off, default 10)
"""
from __future__ import annotations

import argparse
import json
import math
import signal
import sys
import threading
import time
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Mapping, Optional

DEFAULT_ENDPOINT = "tcp://10.42.0.1:5561"
DEFAULT_TOPIC = "/imu/data"
DEFAULT_FRAME_ID = "imu_link"
DEFAULT_ACCEL_STD = 0.1
DEFAULT_GYRO_STD = 0.01
DEFAULT_STATS_EVERY_S = 5.0
DEFAULT_DURATION_S = 0.0

DEFAULT_ATTITUDE_GAIN = 0.1
DEFAULT_BIAS_TAU_S = 10.0
DEFAULT_CALIBRATE_BIAS_S = 0.0


@dataclass(frozen=True)
class ImuSampleData:
    seq: int
    t_ns: int
    sensor_ts: Optional[int]
    accel: tuple[float, float, float]
    gyro: tuple[float, float, float]
    temp_c: Optional[float]
    source: str
    odr_hz: float


def _is_bool(value: Any) -> bool:
    return isinstance(value, bool)


def _require_int(value: Any, name: str, minimum: Optional[int] = None) -> int:
    if _is_bool(value) or not isinstance(value, int):
        raise ValueError(f"{name} 必须是整数：{value!r}")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} 必须 >= {minimum}：{value!r}")
    return int(value)


def _require_number(value: Any, name: str, *, positive: bool = False,
                    non_negative: bool = False) -> float:
    if _is_bool(value) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} 必须是数值：{value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} 必须是有限数值：{value!r}")
    if positive and out <= 0.0:
        raise ValueError(f"{name} 必须 > 0：{value!r}")
    if non_negative and out < 0.0:
        raise ValueError(f"{name} 必须 >= 0：{value!r}")
    return out


def _parse_vec3(value: Any, name: str) -> tuple[float, float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError(f"{name} 必须是长度 3 的数组：{value!r}")
    return (
        _require_number(value[0], f"{name}[0]"),
        _require_number(value[1], f"{name}[1]"),
        _require_number(value[2], f"{name}[2]"),
    )


def parse_imu_message(payload: Any) -> ImuSampleData:
    """Parse and validate one protocol-v1 JSON message (bytes/str/dict)."""
    if isinstance(payload, Mapping):
        data = payload
    else:
        if isinstance(payload, (bytes, bytearray, memoryview)):
            try:
                text = bytes(payload).decode("utf-8")
            except UnicodeDecodeError as exc:
                raise ValueError(f"IMU 消息不是合法 UTF-8: {exc}") from exc
        elif isinstance(payload, str):
            text = payload
        else:
            raise ValueError(f"IMU 消息类型不支持: {type(payload).__name__}")
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"IMU 消息不是合法 JSON: {exc}") from exc
    if not isinstance(data, Mapping):
        raise ValueError("IMU 消息必须是 JSON object")
    version = _require_int(data.get("v"), "v")
    if version != 1:
        raise ValueError(f"不支持的 IMU 协议版本 v={version}（只支持 1）")
    if data.get("type") != "imu":
        raise ValueError(f"type 必须是 'imu'：{data.get('type')!r}")
    seq = _require_int(data.get("seq"), "seq", minimum=0)
    t_ns = _require_int(data.get("t_ns"), "t_ns", minimum=1)
    sensor_ts_raw = data.get("sensor_ts")
    sensor_ts: Optional[int]
    if sensor_ts_raw is None:
        sensor_ts = None
    else:
        sensor_ts = _require_int(sensor_ts_raw, "sensor_ts", minimum=0)
        if sensor_ts > 0xFFFF:
            raise ValueError(f"sensor_ts 超出 16 位范围：{sensor_ts}")
    temp_raw = data.get("temp_c")
    temp_c: Optional[float]
    if temp_raw is None:
        temp_c = None
    else:
        temp_c = _require_number(temp_raw, "temp_c")
    source = data.get("source")
    if not isinstance(source, str) or not source.strip():
        raise ValueError(f"source 必须是非空字符串：{source!r}")
    odr_hz = _require_number(data.get("odr_hz"), "odr_hz", positive=True)
    accel = _parse_vec3(data.get("accel"), "accel")
    gyro = _parse_vec3(data.get("gyro"), "gyro")
    return ImuSampleData(
        seq=seq,
        t_ns=t_ns,
        sensor_ts=sensor_ts,
        accel=accel,
        gyro=gyro,
        temp_c=temp_c,
        source=source.strip(),
        odr_hz=odr_hz,
    )


def stamp_ns_for(sample: ImuSampleData, stamp_source: str, receive_ns: int) -> int:
    """Choose header.stamp nanoseconds: Host receive time or Pi t_ns."""
    if stamp_source == "receive":
        return _require_int(receive_ns, "receive_ns", minimum=0)
    if stamp_source == "pi":
        return _require_int(sample.t_ns, "t_ns", minimum=1)
    raise ValueError(f"stamp_source 必须是 'receive' 或 'pi'：{stamp_source!r}")


def covariance_from_std(std: float) -> list[float]:
    """Diagonal 3x3 covariance from a per-axis standard deviation."""
    value = _require_number(std, "std", non_negative=True)
    var = value * value
    return [var, 0.0, 0.0, 0.0, var, 0.0, 0.0, 0.0, var]


def _split_ns(ns: int) -> tuple[int, int]:
    value = _require_int(ns, "stamp_ns", minimum=0)
    return divmod(value, 1_000_000_000)


def build_imu_msg(sample: ImuSampleData, *, frame_id: str, stamp_ns: int,
                  accel_std: float, gyro_std: float,
                  imu_cls: Any = None, time_cls: Any = None,
                  orientation: Optional[tuple[float, float, float, float]] = None,
                  orientation_covariance: Optional[list[float]] = None,
                  angular_velocity: Optional[tuple[float, float, float]] = None) -> Any:
    """Build sensor_msgs/Imu.

    Defaults keep the original contract: orientation is marked unavailable
    (REP-145: orientation_covariance[0] = -1, orientation = (0, 0, 0, 1)) and
    angular_velocity/linear_acceleration are the raw readings.  Passing
    orientation + orientation_covariance publishes an estimated attitude;
    passing angular_velocity publishes a debiased rate.  Linear acceleration is
    always the raw accelerometer reading.
    """
    if not isinstance(frame_id, str) or not frame_id.strip():
        raise ValueError(f"frame_id 必须是非空字符串：{frame_id!r}")
    if imu_cls is None:
        from sensor_msgs.msg import Imu as imu_cls  # type: ignore
    if time_cls is None:
        from builtin_interfaces.msg import Time as time_cls  # type: ignore
    sec, nanosec = _split_ns(stamp_ns)
    msg = imu_cls()
    msg.header.frame_id = frame_id.strip()
    msg.header.stamp = time_cls(sec=sec, nanosec=nanosec)
    if orientation is None:
        # Raw 6-axis IMU has no orientation estimate.
        ori = (0.0, 0.0, 0.0, 1.0)
        orientation_cov = [0.0] * 9
        orientation_cov[0] = -1.0
    else:
        if orientation_covariance is None:
            raise ValueError("发布估计姿态时必须提供 orientation_covariance")
        try:
            ori_raw = tuple(float(v) for v in orientation)
        except (TypeError, ValueError) as exc:
            raise ValueError("orientation 必须是 4 个有限数值") from exc
        if len(ori_raw) != 4 or not all(math.isfinite(v) for v in ori_raw):
            raise ValueError("orientation 必须是 4 个有限数值")
        norm = math.sqrt(sum(v * v for v in ori_raw))
        if norm < 1e-9:
            raise ValueError("orientation 不能是零模长四元数")
        ori = tuple(v / norm for v in ori_raw)
        try:
            cov_raw = tuple(float(v) for v in orientation_covariance)
        except (TypeError, ValueError) as exc:
            raise ValueError("orientation_covariance 必须是 9 个有限数值") from exc
        if len(cov_raw) != 9 or not all(math.isfinite(v) for v in cov_raw):
            raise ValueError("orientation_covariance 必须是 9 个有限数值")
        orientation_cov = list(cov_raw)
    msg.orientation.x = ori[0]
    msg.orientation.y = ori[1]
    msg.orientation.z = ori[2]
    msg.orientation.w = ori[3]
    msg.orientation_covariance = orientation_cov
    msg.linear_acceleration.x = float(sample.accel[0])
    msg.linear_acceleration.y = float(sample.accel[1])
    msg.linear_acceleration.z = float(sample.accel[2])
    if angular_velocity is None:
        gyro = sample.gyro
    else:
        try:
            gyro_raw = tuple(float(v) for v in angular_velocity)
        except (TypeError, ValueError) as exc:
            raise ValueError("angular_velocity 必须是 3 个有限数值") from exc
        if len(gyro_raw) != 3 or not all(math.isfinite(v) for v in gyro_raw):
            raise ValueError("angular_velocity 必须是 3 个有限数值")
        gyro = gyro_raw
    msg.angular_velocity.x = float(gyro[0])
    msg.angular_velocity.y = float(gyro[1])
    msg.angular_velocity.z = float(gyro[2])
    msg.linear_acceleration_covariance = covariance_from_std(accel_std)
    msg.angular_velocity_covariance = covariance_from_std(gyro_std)
    return msg


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Host ZMQ IMU JSON -> ROS 2 /imu/data")
    ap.add_argument("--endpoint", default=DEFAULT_ENDPOINT,
                    help="Pi IMU ZMQ PUB endpoint, e.g. tcp://10.42.0.1:5561")
    ap.add_argument("--topic", default=DEFAULT_TOPIC)
    ap.add_argument("--frame-id", default=DEFAULT_FRAME_ID)
    ap.add_argument("--accel-std", type=float, default=DEFAULT_ACCEL_STD,
                    help="per-axis accel std for covariance (m/s^2)")
    ap.add_argument("--gyro-std", type=float, default=DEFAULT_GYRO_STD,
                    help="per-axis gyro std for covariance (rad/s)")
    ap.add_argument("--stamp-source", choices=("receive", "pi"), default="receive",
                    help="receive=Host arrival time (default; Pi/Mac clocks unsynced); pi=Pi t_ns (same clock only)")
    ap.add_argument("--stats-every", type=float, default=DEFAULT_STATS_EVERY_S,
                    help="seconds between stats logs; 0 disables periodic logs")
    ap.add_argument("--duration-s", type=float, default=DEFAULT_DURATION_S,
                    help="stop after N seconds; 0 = run until SIGINT/SIGTERM")
    ap.add_argument("--estimate-orientation", action="store_true", default=False,
                    help="publish AttitudeEstimator orientation + covariance; raw accel/gyro stay raw")
    ap.add_argument("--remove-gyro-bias", action="store_true", default=False,
                    help="subtract estimated gyro bias from published angular_velocity (enables estimator)")
    ap.add_argument("--calibrate-bias-s", type=float, default=DEFAULT_CALIBRATE_BIAS_S,
                    help="startup static gyro bias calibration window in seconds; 0 disables")
    ap.add_argument("--attitude-gain", type=float, default=DEFAULT_ATTITUDE_GAIN,
                    help="accelerometer gravity correction gain for AttitudeEstimator (>=0)")
    ap.add_argument("--bias-tau-s", type=float, default=DEFAULT_BIAS_TAU_S,
                    help="runtime gyro bias adaptation time constant in seconds; 0 disables")
    return ap.parse_args(argv)


def validate_args(args: argparse.Namespace) -> None:
    if not isinstance(args.endpoint, str) or not args.endpoint.strip():
        raise ValueError("--endpoint 不能为空")
    if not isinstance(args.topic, str) or not args.topic.strip():
        raise ValueError("--topic 不能为空")
    if not isinstance(args.frame_id, str) or not args.frame_id.strip():
        raise ValueError("--frame-id 不能为空")
    _require_number(args.accel_std, "--accel-std", non_negative=True)
    _require_number(args.gyro_std, "--gyro-std", non_negative=True)
    _require_number(args.stats_every, "--stats-every", non_negative=True)
    _require_number(args.duration_s, "--duration-s", non_negative=True)
    if args.stamp_source not in ("receive", "pi"):
        raise ValueError("--stamp-source 必须是 receive 或 pi")
    _require_number(getattr(args, "calibrate_bias_s", DEFAULT_CALIBRATE_BIAS_S),
                    "--calibrate-bias-s", non_negative=True)
    _require_number(getattr(args, "attitude_gain", DEFAULT_ATTITUDE_GAIN),
                    "--attitude-gain", non_negative=True)
    _require_number(getattr(args, "bias_tau_s", DEFAULT_BIAS_TAU_S),
                    "--bias-tau-s", non_negative=True)
    estimate_orientation = bool(getattr(args, "estimate_orientation", False))
    remove_gyro_bias = bool(getattr(args, "remove_gyro_bias", False))
    calibrate_bias_s = getattr(args, "calibrate_bias_s", DEFAULT_CALIBRATE_BIAS_S)
    if calibrate_bias_s > 0 and not (estimate_orientation or remove_gyro_bias):
        raise ValueError(
            "--calibrate-bias-s 需要同时启用 --estimate-orientation 或 --remove-gyro-bias"
        )


def _load_ros() -> SimpleNamespace:
    import rclpy  # type: ignore
    from builtin_interfaces.msg import Time  # type: ignore
    from rclpy.node import Node  # type: ignore
    from rclpy.qos import qos_profile_sensor_data  # type: ignore
    from sensor_msgs.msg import Imu  # type: ignore
    return SimpleNamespace(
        rclpy=rclpy, Imu=Imu, Time=Time, Node=Node,
        qos_profile_sensor_data=qos_profile_sensor_data,
    )


def _stats_snapshot(stats: dict[str, Any]) -> dict[str, Any]:
    snap = {
        "received": stats["received"],
        "published": stats["published"],
        "invalid": stats["invalid"],
        "first_seq": stats["first_seq"],
        "last_seq": stats["last_seq"],
        "rx_hz": round(stats["rx_hz"], 3),
        "pub_hz": round(stats["pub_hz"], 3),
        "elapsed_s": round(stats["elapsed_s"], 3),
    }
    bias = stats.get("gyro_bias")
    if bias is not None:
        # Only present when attitude estimation is enabled, so the default
        # stats/final JSON stays identical to the original fields.
        snap["estimating"] = bool(stats.get("estimating", False))
        snap["calibrating"] = bool(stats.get("calibrating", False))
        snap["gyro_bias"] = [round(float(v), 6) for v in bias]
    return snap


def run(args: argparse.Namespace, *, ros: Any = None,
        stop_event: Optional[threading.Event] = None) -> int:
    """Subscribe to the Pi IMU stream and publish ROS 2 sensor_msgs/Imu."""
    try:
        import zmq  # type: ignore
    except ImportError as exc:
        print(f"[imu_node] 需要 pyzmq: {exc}", file=sys.stderr)
        return 2
    if ros is None:
        try:
            ros = _load_ros()
        except ImportError as exc:
            print(f"[imu_node] 需要 ROS 2/rclpy: {exc}", file=sys.stderr)
            return 2
    estimator = None
    estimate_orientation = bool(getattr(args, "estimate_orientation", False))
    remove_gyro_bias = bool(getattr(args, "remove_gyro_bias", False))
    if estimate_orientation or remove_gyro_bias:
        try:
            from pc.imu.attitude import AttitudeEstimator
            estimator = AttitudeEstimator(
                gain=getattr(args, "attitude_gain", DEFAULT_ATTITUDE_GAIN),
                calibrate_s=getattr(args, "calibrate_bias_s", DEFAULT_CALIBRATE_BIAS_S),
                bias_tau_s=getattr(args, "bias_tau_s", DEFAULT_BIAS_TAU_S),
                accel_std=getattr(args, "accel_std", DEFAULT_ACCEL_STD),
                gyro_std=getattr(args, "gyro_std", DEFAULT_GYRO_STD),
            )
        except (ImportError, ValueError) as exc:
            print(f"[imu_node] 无法启用姿态估计: {exc}", file=sys.stderr)
            return 2
    rclpy = ros.rclpy
    stop = stop_event if stop_event is not None else threading.Event()
    old_handlers: dict[int, Any] = {}

    def _handle_signal(signum, frame):
        stop.set()

    if threading.current_thread() is threading.main_thread():
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                old_handlers[sig] = signal.getsignal(sig)
                signal.signal(sig, _handle_signal)
            except (ValueError, OSError):
                pass

    node = None
    publisher = None
    sock = None
    ctx = None
    error_message: Optional[str] = None
    stats = {
        "received": 0, "published": 0, "invalid": 0,
        "first_seq": None, "last_seq": None,
        "rx_hz": 0.0, "pub_hz": 0.0, "elapsed_s": 0.0,
    }
    if estimator is not None:
        stats["gyro_bias"] = [0.0, 0.0, 0.0]
        stats["estimating"] = True
        stats["calibrating"] = estimator.calibrating
    prev_sample_t_ns: Optional[int] = None
    prev_stamp_ns: Optional[int] = None
    started = time.monotonic()
    next_stats = (started + args.stats_every) if args.stats_every > 0 else 0.0
    rclpy_initialized = False
    try:
        if not args.endpoint.strip():
            raise ValueError("--endpoint 不能为空")
        rclpy.init(args=None)
        rclpy_initialized = True
        node = ros.Node("imu_node")
        qos = getattr(ros, "qos_profile_sensor_data", 10)
        publisher = node.create_publisher(ros.Imu, args.topic, qos)
        ctx = zmq.Context()
        sock = ctx.socket(zmq.SUB)
        sock.setsockopt(zmq.RCVHWM, 1000)
        sock.setsockopt(zmq.LINGER, 0)
        sock.setsockopt(zmq.RCVTIMEO, 100)
        sock.setsockopt(zmq.SUBSCRIBE, b"")
        sock.connect(args.endpoint)
        attitude_info = ""
        if estimator is not None:
            modes = []
            if estimate_orientation:
                modes.append("orientation")
            if remove_gyro_bias:
                modes.append("remove-gyro-bias")
            attitude_info = (
                f" attitude={'+'.join(modes)} gain={estimator.gain:g}"
                f" calibrate_s={estimator.calibrate_s:g} bias_tau_s={estimator.bias_tau_s:g}"
            )
        print(
            f"[imu_node] endpoint={args.endpoint} topic={args.topic} "
            f"frame_id={args.frame_id} stamp={args.stamp_source}{attitude_info}",
            file=sys.stderr, flush=True,
        )
        while not stop.is_set():
            now_mono = time.monotonic()
            elapsed = now_mono - started
            if args.duration_s > 0 and elapsed >= args.duration_s:
                break
            if not rclpy.ok():
                break
            try:
                if not sock.poll(100):
                    pass
                else:
                    payload = sock.recv()
                    now_ns = time.time_ns()
                    stats["received"] += 1
                    try:
                        sample = parse_imu_message(payload)
                    except ValueError as exc:
                        stats["invalid"] += 1
                        if stats["invalid"] <= 3 or stats["invalid"] % 100 == 0:
                            print(f"[imu_node] 丢弃坏消息 #{stats['invalid']}: {exc}",
                                  file=sys.stderr, flush=True)
                    else:
                        if stats["first_seq"] is None:
                            stats["first_seq"] = sample.seq
                        stats["last_seq"] = sample.seq
                        stamp_ns = stamp_ns_for(sample, args.stamp_source, now_ns)
                        orientation = None
                        orientation_covariance = None
                        angular_velocity = None
                        if estimator is not None:
                            dt_s = 0.0
                            if prev_sample_t_ns is not None:
                                delta_ns = sample.t_ns - prev_sample_t_ns
                                if delta_ns > 0:
                                    dt_s = delta_ns * 1e-9
                                elif prev_stamp_ns is not None and stamp_ns > prev_stamp_ns:
                                    dt_s = (stamp_ns - prev_stamp_ns) * 1e-9
                            prev_sample_t_ns = sample.t_ns
                            prev_stamp_ns = stamp_ns
                            estimate = estimator.update(sample.accel, sample.gyro, dt_s)
                            stats["gyro_bias"] = list(estimate.gyro_bias)
                            stats["calibrating"] = estimate.calibrating
                            if estimate_orientation:
                                orientation = estimate.quaternion
                                orientation_covariance = estimator.orientation_covariance()
                            if remove_gyro_bias:
                                angular_velocity = estimate.angular_velocity
                        msg = build_imu_msg(
                            sample,
                            frame_id=args.frame_id,
                            stamp_ns=stamp_ns,
                            accel_std=args.accel_std,
                            gyro_std=args.gyro_std,
                            imu_cls=ros.Imu,
                            time_cls=ros.Time,
                            orientation=orientation,
                            orientation_covariance=orientation_covariance,
                            angular_velocity=angular_velocity,
                        )
                        publisher.publish(msg)
                        stats["published"] += 1
            except zmq.Again:
                pass
            except zmq.ZMQError as exc:
                error_message = f"ZMQ 错误: {exc}"
                break
            now_mono = time.monotonic()
            elapsed = max(1e-9, now_mono - started)
            stats["elapsed_s"] = elapsed
            stats["rx_hz"] = stats["received"] / elapsed
            stats["pub_hz"] = stats["published"] / elapsed
            if args.stats_every > 0 and now_mono >= next_stats:
                snap = _stats_snapshot(stats)
                print(f"[imu_node] stats {json.dumps(snap, ensure_ascii=False)}",
                      file=sys.stderr, flush=True)
                next_stats = now_mono + args.stats_every
    except KeyboardInterrupt:
        stop.set()
    except ValueError as exc:
        error_message = str(exc)
    except Exception as exc:  # ROS/ZMQ runtime failure: still report stats and clean up
        error_message = f"{type(exc).__name__}: {exc}"
    finally:
        if sock is not None:
            try:
                sock.close(linger=0)
            except Exception:
                pass
        if ctx is not None:
            try:
                ctx.term()
            except Exception:
                pass
        if node is not None:
            try:
                node.destroy_node()
            except Exception:
                pass
        if rclpy_initialized:
            try:
                rclpy.shutdown()
            except Exception:
                pass
        for sig, handler in old_handlers.items():
            try:
                signal.signal(sig, handler)
            except (ValueError, OSError):
                pass
        stats["elapsed_s"] = max(0.0, time.monotonic() - started)
        if stats["elapsed_s"] > 0:
            stats["rx_hz"] = stats["received"] / stats["elapsed_s"]
            stats["pub_hz"] = stats["published"] / stats["elapsed_s"]
        snap = _stats_snapshot(stats)
        print(f"[imu_node] final {json.dumps(snap, ensure_ascii=False)}",
              file=sys.stderr, flush=True)
        if stats["received"] == 0 and error_message is None:
            print("[imu_node] 未收到任何 IMU 消息（检查 Pi imu_stream 与 endpoint/网络）",
                  file=sys.stderr, flush=True)
    if error_message is not None:
        print(f"[imu_node] 失败: {error_message}", file=sys.stderr, flush=True)
        return 2
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    try:
        validate_args(args)
    except ValueError as exc:
        print(f"[imu_node] 参数错误: {exc}", file=sys.stderr)
        return 2
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
