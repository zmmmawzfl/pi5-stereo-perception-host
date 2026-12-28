"""可选语义 SLAM 节点：/stereo/objects + /odom + /imu/data -> /semantic/*。

独立节点，默认不随感知主链路启动，不修改 pointcloud_node / pipeline 的输出与延迟。
纯逻辑（解析 / 消息构造 / 状态摘要）可脱离 ROS 测试；run() 支持注入假 ROS。

用法（Mac / RoboStack 示例，先启动 pointcloud_node、fake_base/odom、可选 imu_node）：

    source ~/micromamba/envs/ros/setup.bash
    ROS_LOCALHOST_ONLY=1 PYTHONPATH=$PWD python3 -m pc.ros2.semantic_slam_node \
        --objects-topic /stereo/objects --odom-topic /odom --imu-topic /imu/data \
        --rate-hz 5 --publish-map-to-odom

订阅：
  /stereo/objects  std_msgs/String  JSON（取 objects 列表，schema 同 pointcloud_node）
  /odom            nav_msgs/Odometry
  /imu/data        sensor_msgs/Imu（可选；无消息时自动退回纯 odom）

发布：
  /semantic/landmarks  std_msgs/String  JSON（SemanticSlam.snapshot()）
  /semantic/grid       nav_msgs/OccupancyGrid（-1 未知 / 0 空闲 / 100 占据）
  /semantic/state      std_msgs/String  JSON（pose/map_to_odom/landmark 计数/stats）
  /tf                  map->odom（仅 --publish-map-to-odom 开启时；若 Nav2 bench 自己发布
                       map->odom，必须让 nav2_bench 使用 map_to_odom:=false 避免双发布）

约定与限制：
- 相机外参由 --camera-x/y/z/yaw/pitch/roll 指定（默认全零，与 stereo_perception.launch 的
  静态 TF 约定一致：base_link -> camera_left）；当前不从 /tf 动态读取，标定后把数值填进来。
- 时间戳：odom / imu 使用消息 header.stamp（缺失或全零时退回节点时钟）；observe 用节点
  时钟到达时刻（/stereo/objects 是 String，没有 header）。
- 无磁力计，IMU 的 yaw 是相对启动时刻的相对量；SLAM 中与 odom 偏航增量按权重融合。
- SemanticSlam 非线程安全；节点在单线程 executor 中访问它。
"""
from __future__ import annotations

import argparse
import json
import math
import signal
import sys
import threading
import time
from types import SimpleNamespace
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from pc.semantic import Pose2D, SlamConfig, SemanticSlam

DEFAULT_OBJECTS_TOPIC = "/stereo/objects"
DEFAULT_ODOM_TOPIC = "/odom"
DEFAULT_IMU_TOPIC = "/imu/data"
DEFAULT_LANDMARKS_TOPIC = "/semantic/landmarks"
DEFAULT_GRID_TOPIC = "/semantic/grid"
DEFAULT_STATE_TOPIC = "/semantic/state"


# ---------------------------------------------------------------------------
# 参数
# ---------------------------------------------------------------------------
def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        prog="semantic_slam_node",
        description="可选语义 SLAM 节点：订阅 /stereo/objects + /odom + /imu/data，发布 /semantic/*",
    )
    ap.add_argument("--objects-topic", default=DEFAULT_OBJECTS_TOPIC, help="对象 JSON 话题（std_msgs/String）")
    ap.add_argument("--odom-topic", default=DEFAULT_ODOM_TOPIC, help="里程计话题（nav_msgs/Odometry）")
    ap.add_argument("--imu-topic", default=DEFAULT_IMU_TOPIC, help="IMU 话题（sensor_msgs/Imu）")
    ap.add_argument("--landmarks-topic", default=DEFAULT_LANDMARKS_TOPIC, help="路标快照话题（std_msgs/String）")
    ap.add_argument("--grid-topic", default=DEFAULT_GRID_TOPIC, help="语义栅格话题（nav_msgs/OccupancyGrid）")
    ap.add_argument("--state-topic", default=DEFAULT_STATE_TOPIC, help="轻量状态话题（std_msgs/String）")
    ap.add_argument("--map-frame", default="map", help="地图/栅格坐标系名")
    ap.add_argument("--odom-frame", default="odom", help="odom 坐标系名（map->odom TF 子帧）")
    ap.add_argument("--rate-hz", type=float, default=5.0, help="observe 限频（Hz），默认 5")
    ap.add_argument("--use-imu", dest="use_imu", action="store_true", default=True,
                    help="订阅 /imu/data 并融合偏航（默认开；无消息时自动退回 odom）")
    ap.add_argument("--no-imu", "--no-use-imu", dest="use_imu", action="store_false",
                    help="不订阅 /imu/data，仅用 odom")
    ap.add_argument("--publish-map-to-odom", action="store_true",
                    help="发布 map->odom TF（默认关；与 nav2_bench 自带的 map->odom 二选一）")
    ap.add_argument("--duration-s", type=float, default=0.0, help="运行时长上限（秒）；0=一直运行")
    ap.add_argument("--stats-every", type=float, default=5.0, help="统计日志间隔（秒）；0=关闭")

    # 相机外参（base_link -> camera_left，机体系；弧度，与 stereo_perception.launch 同约定）
    ap.add_argument("--camera-x", type=float, default=0.0, help="相机在 base_link 的 x（米，前）")
    ap.add_argument("--camera-y", type=float, default=0.0, help="相机在 base_link 的 y（米，左）")
    ap.add_argument("--camera-z", type=float, default=0.0, help="相机在 base_link 的 z（米，上）")
    ap.add_argument("--camera-yaw", type=float, default=0.0, help="相机绕 z 旋转（弧度）")
    ap.add_argument("--camera-pitch", type=float, default=0.0, help="相机绕 y 旋转（弧度）")
    ap.add_argument("--camera-roll", type=float, default=0.0, help="相机绕 x 旋转（弧度）")

    # IMU 偏航融合与关联/动态阈值（与 SlamConfig 同名字段）
    ap.add_argument("--imu-axis", choices=("x", "y", "z"), default="z",
                    help="用于偏航积分的 IMU 角速度轴（默认 z）")
    ap.add_argument("--imu-sign", type=float, default=1.0, help="IMU 偏航轴符号（+1/-1，默认 1）")
    ap.add_argument("--imu-yaw-weight", type=float, default=0.7,
                    help="IMU 偏航在预测中的权重 [0,1]（默认 0.7）")
    ap.add_argument("--imu-yaw-std", type=float, default=0.002,
                    help="IMU 偏航增量标准差（弧度，默认 0.002）")
    ap.add_argument("--dynamic-residual-m", type=float, default=0.25,
                    help="动态判定最小残差阈值（米，默认 0.25）")
    ap.add_argument("--dynamic-confirm", type=int, default=2,
                    help="连续大残差多少次标为 dynamic（默认 2）")
    ap.add_argument("--gate-chi2", type=float, default=9.21, help="马氏关联门限（默认 9.21）")
    ap.add_argument("--max-assoc-dist-m", type=float, default=0.8,
                    help="欧氏关联最大距离（米，默认 0.8）")

    # 观测 / 地图参数（与 SlamConfig 同名语义）
    ap.add_argument("--max-range-m", type=float, default=6.0, help="最远观测距离（米）")
    ap.add_argument("--only-reliable", action=argparse.BooleanOptionalAction, default=True,
                    help="只使用 reliable=True 的检测（默认开）")
    ap.add_argument("--landmark-radius-m", type=float, default=0.15, help="栅格路标半径（米）")
    ap.add_argument("--grid-resolution-m", type=float, default=0.05, help="语义栅格分辨率（米）")
    ap.add_argument("--max-landmarks", type=int, default=256, help="最大路标数")
    return ap.parse_args(argv)


def validate_args(args: argparse.Namespace) -> None:
    for name in ("objects_topic", "odom_topic", "imu_topic", "landmarks_topic", "grid_topic",
                 "state_topic", "map_frame", "odom_frame"):
        value = getattr(args, name)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"--{name.replace('_', '-')} 不能为空")
    _require_finite(args.rate_hz, "--rate-hz", positive=True)
    _require_finite(args.duration_s, "--duration-s", positive=False)
    _require_finite(args.stats_every, "--stats-every", positive=False)
    for name in ("camera_x", "camera_y", "camera_z", "camera_yaw", "camera_pitch", "camera_roll"):
        _require_finite(getattr(args, name), "--" + name.replace("_", "-"), positive=False,
                        nonnegative=False)
    _require_finite(args.max_range_m, "--max-range-m", positive=True)
    _require_finite(args.landmark_radius_m, "--landmark-radius-m", positive=True)
    _require_finite(args.grid_resolution_m, "--grid-resolution-m", positive=True)
    if args.imu_axis not in ("x", "y", "z"):
        raise ValueError("--imu-axis 必须是 x/y/z")
    _require_finite(args.imu_sign, "--imu-sign", positive=False, nonnegative=False)
    if float(args.imu_sign) == 0.0:
        raise ValueError("--imu-sign 不能为 0")
    _require_finite(args.imu_yaw_weight, "--imu-yaw-weight", positive=False)
    if float(args.imu_yaw_weight) > 1.0:
        raise ValueError("--imu-yaw-weight 必须在 [0, 1] 内")
    _require_finite(args.imu_yaw_std, "--imu-yaw-std", positive=True)
    _require_finite(args.dynamic_residual_m, "--dynamic-residual-m", positive=True)
    if (isinstance(args.dynamic_confirm, bool) or not isinstance(args.dynamic_confirm, int)
            or args.dynamic_confirm < 1):
        raise ValueError("--dynamic-confirm 必须是 >= 1 的整数")
    _require_finite(args.gate_chi2, "--gate-chi2", positive=True)
    _require_finite(args.max_assoc_dist_m, "--max-assoc-dist-m", positive=True)
    if isinstance(args.max_landmarks, bool) or not isinstance(args.max_landmarks, int) or args.max_landmarks < 1:
        raise ValueError("--max-landmarks 必须是 >= 1 的整数")
    if not (isinstance(args.use_imu, bool) and isinstance(args.publish_map_to_odom, bool)):
        raise ValueError("--use-imu / --publish-map-to-odom 必须是布尔值")


def _require_finite(value: Any, name: str, *, positive: bool, nonnegative: bool = True) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} 必须是数值")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} 必须是有限数值")
    if positive and value <= 0.0:
        raise ValueError(f"{name} 必须 > 0")
    if not positive and nonnegative and value < 0.0:
        raise ValueError(f"{name} 必须 >= 0")


def build_slam_config(args: argparse.Namespace) -> SlamConfig:
    """把 CLI 参数转换为 SlamConfig（未暴露字段沿用 SlamConfig 默认值）。"""
    return SlamConfig(
        camera_x=float(args.camera_x),
        camera_y=float(args.camera_y),
        camera_z=float(args.camera_z),
        camera_yaw=float(args.camera_yaw),
        camera_pitch=float(args.camera_pitch),
        camera_roll=float(args.camera_roll),
        imu_axis=str(args.imu_axis),
        imu_sign=float(args.imu_sign),
        imu_yaw_weight=float(args.imu_yaw_weight),
        imu_yaw_std=float(args.imu_yaw_std),
        dynamic_residual_m=float(args.dynamic_residual_m),
        dynamic_confirm=int(args.dynamic_confirm),
        gate_chi2=float(args.gate_chi2),
        max_assoc_dist_m=float(args.max_assoc_dist_m),
        use_imu=bool(args.use_imu),
        only_reliable=bool(args.only_reliable),
        max_range_m=float(args.max_range_m),
        landmark_radius_m=float(args.landmark_radius_m),
        grid_resolution_m=float(args.grid_resolution_m),
        max_landmarks=int(args.max_landmarks),
    )


# ---------------------------------------------------------------------------
# 解析辅助（纯函数）
# ---------------------------------------------------------------------------
def _finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} 必须是数值")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} 必须是有限数值")
    return out


def _split_ns(stamp_ns: int) -> tuple[int, int]:
    if isinstance(stamp_ns, bool) or not isinstance(stamp_ns, int):
        raise ValueError("stamp_ns 必须是整数")
    if stamp_ns < 0:
        raise ValueError("stamp_ns 不能为负")
    return stamp_ns // 1_000_000_000, stamp_ns % 1_000_000_000


def stamp_to_s(stamp: Any) -> Optional[float]:
    """把 ROS Time（sec/nanosec）转成秒；缺失或全零返回 None（由调用方退回节点时钟）。"""
    if stamp is None:
        return None
    try:
        sec = int(stamp.sec)
        nanosec = int(stamp.nanosec)
    except (AttributeError, TypeError, ValueError):
        return None
    if sec < 0 or nanosec < 0:
        raise ValueError("时间戳不能为负")
    if sec == 0 and nanosec == 0:
        return None
    return sec + nanosec * 1e-9


def yaw_from_quaternion(x: float, y: float, z: float, w: float) -> float:
    """从四元数提取偏航角（弧度）。要求非零有限四元数，内部归一化。"""
    q = [_finite_float(v, "quaternion") for v in (x, y, z, w)]
    norm = math.sqrt(sum(v * v for v in q))
    if norm < 1e-9:
        raise ValueError("四元数模长为 0")
    x, y, z, w = (v / norm for v in q)
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    if not math.isfinite(yaw):
        raise ValueError("偏航角非有限")
    return yaw


def parse_odom(msg: Any) -> tuple[Pose2D, Optional[float]]:
    """解析 nav_msgs/Odometry -> (Pose2D, stamp_s 或 None)。"""
    try:
        pose = msg.pose.pose
        pos = pose.position
        ori = pose.orientation
    except AttributeError as exc:
        raise ValueError(f"Odometry 消息缺少 pose/orientation: {exc}") from exc
    x = _finite_float(pos.x, "odom.x")
    y = _finite_float(pos.y, "odom.y")
    yaw = yaw_from_quaternion(ori.x, ori.y, ori.z, ori.w)
    header = getattr(msg, "header", None)
    stamp = stamp_to_s(getattr(header, "stamp", None)) if header is not None else None
    return Pose2D(x, y, yaw), stamp


def parse_imu(msg: Any) -> tuple[tuple[float, float, float], tuple[float, float, float], Optional[float]]:
    """解析 sensor_msgs/Imu -> ((gx,gy,gz), (ax,ay,az), stamp_s 或 None)。"""
    try:
        g = msg.angular_velocity
        a = msg.linear_acceleration
    except AttributeError as exc:
        raise ValueError(f"Imu 消息缺少 angular_velocity/linear_acceleration: {exc}") from exc
    gyro = (_finite_float(g.x, "gyro.x"), _finite_float(g.y, "gyro.y"), _finite_float(g.z, "gyro.z"))
    accel = (_finite_float(a.x, "accel.x"), _finite_float(a.y, "accel.y"), _finite_float(a.z, "accel.z"))
    header = getattr(msg, "header", None)
    stamp = stamp_to_s(getattr(header, "stamp", None)) if header is not None else None
    return gyro, accel, stamp


def parse_objects_payload(payload: Any) -> list[Mapping[str, Any]]:
    """解析 /stereo/objects 的 JSON（bytes/str/dict），返回 objects 列表中的映射项。

    非映射项被忽略（节点计数为 invalid 由调用方处理）；缺少 objects 列表或 JSON 非法抛 ValueError。
    """
    if isinstance(payload, (bytes, bytearray)):
        try:
            payload = payload.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(f"对象 JSON 不是 UTF-8: {exc}") from exc
    if isinstance(payload, str):
        text = payload.strip()
        if not text:
            raise ValueError("对象 JSON 为空")
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"对象 JSON 解析失败: {exc}") from exc
    elif isinstance(payload, Mapping):
        data = payload
    else:
        raise ValueError("对象 JSON 根必须是对象或字符串")
    if not isinstance(data, Mapping):
        raise ValueError("对象 JSON 根必须是对象")
    objects = data.get("objects")
    if not isinstance(objects, list):
        raise ValueError("对象 JSON 缺少 objects 列表")
    return [item for item in objects if isinstance(item, Mapping)]


# ---------------------------------------------------------------------------
# ROS 消息构造（避免依赖 rclpy 类型，便于 FakeRos 测试）
# ---------------------------------------------------------------------------
def _stamp_into(stamp: Any, stamp_ns: int) -> None:
    sec, nanosec = _split_ns(stamp_ns)
    stamp.sec = sec
    stamp.nanosec = nanosec


def build_grid_message(grid: Any, *, frame_id: str, stamp_ns: int, msg_cls: Any,
                       occupancy: Optional[np.ndarray] = None) -> Any:
    """由 SemanticGrid 构造 nav_msgs/OccupancyGrid（-1/0/100）。"""
    if not isinstance(frame_id, str) or not frame_id.strip():
        raise ValueError("frame_id 不能为空")
    occ = np.asarray(grid.occupancy() if occupancy is None else occupancy)
    width = int(grid.width)
    height = int(grid.height)
    if occ.shape != (height, width):
        raise ValueError(f"occupancy 形状 {occ.shape} 与栅格 ({height}, {width}) 不一致")
    occ_int = occ.astype(np.int8, copy=False)
    if np.any((occ_int != -1) & (occ_int != 0) & (occ_int != 100)):
        raise ValueError("occupancy 只允许 -1/0/100")
    msg = msg_cls()
    msg.header.frame_id = frame_id
    _stamp_into(msg.header.stamp, stamp_ns)
    info = msg.info
    info.resolution = float(grid.resolution)
    info.width = width
    info.height = height
    origin = info.origin
    origin.position.x = float(grid.origin_x)
    origin.position.y = float(grid.origin_y)
    origin.position.z = 0.0
    origin.orientation.x = 0.0
    origin.orientation.y = 0.0
    origin.orientation.z = 0.0
    origin.orientation.w = 1.0
    msg.data = [int(v) for v in occ_int.reshape(-1).tolist()]
    return msg


def build_tf_message(pose: Pose2D, *, parent_frame: str, child_frame: str, stamp_ns: int,
                     msg_cls: Any) -> Any:
    """构造 map->odom 的 TransformStamped（2D 位姿，z=0，roll=pitch=0）。"""
    if not parent_frame.strip() or not child_frame.strip():
        raise ValueError("TF 帧名不能为空")
    x = _finite_float(pose.x, "map_to_odom.x")
    y = _finite_float(pose.y, "map_to_odom.y")
    yaw = _finite_float(pose.yaw, "map_to_odom.yaw")
    msg = msg_cls()
    msg.header.frame_id = parent_frame
    _stamp_into(msg.header.stamp, stamp_ns)
    msg.child_frame_id = child_frame
    t = msg.transform.translation
    t.x = x
    t.y = y
    t.z = 0.0
    q = msg.transform.rotation
    q.x = 0.0
    q.y = 0.0
    q.z = math.sin(0.5 * yaw)
    q.w = math.cos(0.5 * yaw)
    return msg


def build_state(snapshot: Mapping[str, Any], *, stamp_s: float, observe_count: int,
                skipped: int, invalid: int, errors: int,
                last_observe: Optional[Mapping[str, Any]],
                grid_info: Optional[Mapping[str, Any]] = None) -> dict[str, Any]:
    """构造 /semantic/state 的轻量 JSON 摘要。"""
    landmarks = snapshot.get("landmarks", []) or []
    counts = {"total": len(landmarks), "static": 0, "tentative": 0, "dynamic": 0}
    for item in landmarks:
        status = str(item.get("status", "")) if isinstance(item, Mapping) else ""
        if status in ("static", "tentative", "dynamic"):
            counts[status] += 1
    state: dict[str, Any] = {
        "stamp_s": round(float(stamp_s), 6),
        "pose": snapshot.get("pose"),
        "odom_pose": snapshot.get("odom_pose"),
        "map_to_odom": snapshot.get("map_to_odom"),
        "landmarks": counts,
        "stats": snapshot.get("stats"),
        "observe_count": int(observe_count),
        "skipped": int(skipped),
        "invalid": int(invalid),
        "errors": int(errors),
        "last_observe": dict(last_observe) if isinstance(last_observe, Mapping) else None,
    }
    if grid_info is not None:
        state["grid"] = dict(grid_info)
    return state


def _result_dict(result: Any) -> dict[str, Any]:
    correction = getattr(result, "pose_correction", (0.0, 0.0, 0.0))
    try:
        corr = [round(float(v), 6) for v in correction]
    except TypeError:
        corr = []
    return {
        "matched": int(getattr(result, "matched", 0)),
        "created": int(getattr(result, "created", 0)),
        "dynamic": int(getattr(result, "dynamic", 0)),
        "rejected": int(getattr(result, "rejected", 0)),
        "pose_correction": corr,
    }


def _grid_info(grid: Any, occ: np.ndarray) -> dict[str, Any]:
    return {
        "resolution": float(grid.resolution),
        "width": int(grid.width),
        "height": int(grid.height),
        "free": int(np.count_nonzero(occ == 0)),
        "occupied": int(np.count_nonzero(occ == 100)),
        "unknown": int(np.count_nonzero(occ == -1)),
    }


def _json_dumps(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


# ---------------------------------------------------------------------------
# ROS 节点
# ---------------------------------------------------------------------------
def _load_ros(need_tf: bool) -> SimpleNamespace:
    import rclpy  # type: ignore
    from nav_msgs.msg import OccupancyGrid, Odometry  # type: ignore
    from rclpy.node import Node  # type: ignore
    from rclpy.qos import qos_profile_sensor_data  # type: ignore
    from sensor_msgs.msg import Imu  # type: ignore
    from std_msgs.msg import String  # type: ignore

    ns = SimpleNamespace(
        rclpy=rclpy, Node=Node, Odometry=Odometry, Imu=Imu, String=String,
        OccupancyGrid=OccupancyGrid, qos_profile_sensor_data=qos_profile_sensor_data,
    )
    if need_tf:
        import tf2_ros  # type: ignore
        from geometry_msgs.msg import TransformStamped  # type: ignore
        ns.tf2_ros = tf2_ros
        ns.TransformStamped = TransformStamped
    return ns


def run(args: argparse.Namespace, *, ros: Any = None,
        stop_event: Optional[threading.Event] = None) -> int:
    """运行语义 SLAM 节点；ros 可注入 FakeRos，便于无 ROS 环境单测。"""
    if ros is None:
        try:
            ros = _load_ros(bool(getattr(args, "publish_map_to_odom", False)))
        except ImportError as exc:
            print(f"[semantic_slam_node] 需要 ROS 2/rclpy: {exc}", file=sys.stderr)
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
    rclpy_initialized = False
    tf_broadcaster = None
    error_message: Optional[str] = None
    counters = {
        "odom": 0, "imu": 0, "objects": 0, "observes": 0,
        "skipped": 0, "invalid": 0, "errors": 0,
    }
    last_observe_s: Optional[float] = None
    last_observe: Optional[dict[str, Any]] = None
    period = 1.0 / float(args.rate_hz)
    started = time.monotonic()
    next_stats = (started + args.stats_every) if args.stats_every > 0 else 0.0
    warn_counts = {"odom": 0, "imu": 0, "objects": 0, "observe": 0}

    def _warn(kind: str, message: str) -> None:
        warn_counts[kind] += 1
        if warn_counts[kind] <= 3 or warn_counts[kind] % 100 == 0:
            print(f"[semantic_slam_node] {kind} 警告 #{warn_counts[kind]}: {message}",
                  file=sys.stderr, flush=True)

    def _now_ns() -> int:
        return int(node.get_clock().now().nanoseconds)

    def _now_s() -> float:
        return _now_ns() * 1e-9

    try:
        if not isinstance(args.rate_hz, (int, float)) or not math.isfinite(args.rate_hz) or args.rate_hz <= 0:
            raise ValueError("--rate-hz 必须是有限正数")
        rclpy.init(args=None)
        rclpy_initialized = True
        node = ros.Node("semantic_slam_node")
        qos = getattr(ros, "qos_profile_sensor_data", 10)
        landmarks_pub = node.create_publisher(ros.String, args.landmarks_topic, qos)
        grid_pub = node.create_publisher(ros.OccupancyGrid, args.grid_topic, qos)
        state_pub = node.create_publisher(ros.String, args.state_topic, qos)
        if bool(getattr(args, "publish_map_to_odom", False)):
            try:
                tf_broadcaster = ros.tf2_ros.TransformBroadcaster(node)
            except AttributeError as exc:
                raise ValueError(f"--publish-map-to-odom 需要 tf2_ros/geometry_msgs: {exc}") from exc

        slam = SemanticSlam(build_slam_config(args))

        def on_odom(msg: Any) -> None:
            try:
                pose, stamp = parse_odom(msg)
                if stamp is None:
                    stamp = _now_s()
                slam.on_odom(pose, stamp)
                counters["odom"] += 1
            except Exception as exc:  # 单条坏消息不拖垮节点
                counters["invalid"] += 1
                _warn("odom", str(exc))

        def on_imu(msg: Any) -> None:
            try:
                gyro, accel, stamp = parse_imu(msg)
                if stamp is None:
                    stamp = _now_s()
                slam.on_imu(gyro, stamp, accel=accel)
                counters["imu"] += 1
            except Exception as exc:
                counters["invalid"] += 1
                _warn("imu", str(exc))

        def on_objects(msg: Any) -> None:
            nonlocal last_observe_s, last_observe
            now_s = _now_s()
            if last_observe_s is not None:
                elapsed = now_s - last_observe_s
                if 0.0 <= elapsed < period - 1e-12:
                    counters["skipped"] += 1
                    return
            try:
                raw_objects = parse_objects_payload(getattr(msg, "data", None))
            except Exception as exc:
                counters["invalid"] += 1
                _warn("objects", str(exc))
                return
            try:
                result = slam.observe(raw_objects, now_s)
                snapshot = slam.snapshot()
                grid = slam.grid()
                occ = np.asarray(grid.occupancy())
                stamp_ns = _now_ns()
                grid_msg = build_grid_message(
                    grid, frame_id=args.map_frame, stamp_ns=stamp_ns,
                    msg_cls=ros.OccupancyGrid, occupancy=occ,
                )
                grid_info = _grid_info(grid, occ)
                landmarks_msg = ros.String()
                landmarks_msg.data = _json_dumps(snapshot)
                state_msg = ros.String()
                last_observe = _result_dict(result)
                state = build_state(
                    snapshot, stamp_s=stamp_ns * 1e-9,
                    observe_count=counters["observes"] + 1,
                    skipped=counters["skipped"], invalid=counters["invalid"],
                    errors=counters["errors"], last_observe=last_observe,
                    grid_info=grid_info,
                )
                state_msg.data = _json_dumps(state)
                landmarks_pub.publish(landmarks_msg)
                grid_pub.publish(grid_msg)
                state_pub.publish(state_msg)
                if tf_broadcaster is not None:
                    tf_msg = build_tf_message(
                        slam.map_to_odom, parent_frame=args.map_frame,
                        child_frame=args.odom_frame, stamp_ns=stamp_ns,
                        msg_cls=ros.TransformStamped,
                    )
                    tf_broadcaster.sendTransform(tf_msg)
            except Exception as exc:
                counters["errors"] += 1
                _warn("observe", f"{type(exc).__name__}: {exc}")
                return
            counters["objects"] += 1
            counters["observes"] += 1
            last_observe_s = now_s

        node.create_subscription(ros.Odometry, args.odom_topic, on_odom, qos)
        if bool(args.use_imu):
            node.create_subscription(ros.Imu, args.imu_topic, on_imu, qos)
        node.create_subscription(ros.String, args.objects_topic, on_objects, qos)

        if rclpy.ok():
            node.get_logger().info(
                f"semantic_slam: objects={args.objects_topic} odom={args.odom_topic} "
                f"imu={args.imu_topic if args.use_imu else 'off'} rate={args.rate_hz}Hz "
                f"-> {args.landmarks_topic}, {args.grid_topic}, {args.state_topic} "
                f"map_to_odom_tf={'on' if tf_broadcaster is not None else 'off'}"
            )

        while not stop.is_set() and rclpy.ok():
            if args.duration_s > 0 and (time.monotonic() - started) >= args.duration_s:
                break
            try:
                rclpy.spin_once(node, timeout_sec=0.1)
            except KeyboardInterrupt:
                stop.set()
                break
            except Exception as exc:
                if not rclpy.ok():
                    break
                external = getattr(ros, "ExternalShutdownException", None)
                if external is not None and isinstance(exc, external):
                    break
                raise
            now_mono = time.monotonic()
            if args.stats_every > 0 and now_mono >= next_stats:
                snap = {
                    **counters,
                    "landmarks": len(slam.landmarks),
                    "elapsed_s": round(now_mono - started, 3),
                }
                print(f"[semantic_slam_node] stats {json.dumps(snap, ensure_ascii=False)}",
                      file=sys.stderr, flush=True)
                next_stats = now_mono + args.stats_every
    except KeyboardInterrupt:
        stop.set()
    except ValueError as exc:
        error_message = str(exc)
    except Exception as exc:
        error_message = f"{type(exc).__name__}: {exc}"
    finally:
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
        final = {**counters, "elapsed_s": round(time.monotonic() - started, 3)}
        print(f"[semantic_slam_node] final {json.dumps(final, ensure_ascii=False)}",
              file=sys.stderr, flush=True)
    if error_message is not None:
        print(f"[semantic_slam_node] 失败: {error_message}", file=sys.stderr, flush=True)
        return 2
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    try:
        validate_args(args)
    except ValueError as exc:
        print(f"[semantic_slam_node] 参数错误: {exc}", file=sys.stderr)
        return 2
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
