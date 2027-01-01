"""ROS 2 发布节点：ZMQ/回放 → 校正+SGBM → 点云/深度/对象。

主线的最后一公里：把 PC 端管线结果变成机器人/可视化能消费的 ROS 2 话题。

发布：
  /stereo/points          sensor_msgs/PointCloud2  彩色点云（已体素降采样）
  /stereo/obstacle_points sensor_msgs/PointCloud2  可选；去掉不可靠物体框内的点，给 Nav2
  /stereo/object_clouds   sensor_msgs/PointCloud2  可选；可靠框内局部点云，带 object_id
  /stereo/left/image_rect sensor_msgs/Image        bgr8 校正左图
  /stereo/depth           sensor_msgs/Image        16UC1，单位 mm，0=无效
  /stereo/motion_mask     sensor_msgs/Image        mono8，0/255；仅 motion.enabled=1 时发布
  /stereo/objects         std_msgs/String          JSON：2D 框、3D 中心、来源

默认 QoS 为 sensor data（best effort）。点云默认使用独立 r/g/b uint8 字段；
Foxglove 3D 的 RGB 模式可用 --cloud-colors packed-rgb。两种格式均为 16 字节/点。

用法（需先安装 ROS 2 + rclpy）：
    source /opt/ros/humble/setup.bash
    python -m pc.ros2.pointcloud_node --calib data/calib/stereo_calib.npz \
        --endpoint tcp://192.168.1.10:5555
    # 无相机回放：
    python -m pc.ros2.pointcloud_node --calib ... --replay-root data/recordings/day1
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import threading
import time
from array import array
from collections import deque
from contextlib import ExitStack
from typing import Optional

import cv2
import numpy as np

from pc.calib.calibrate import CalibrationResult
from pc.depth.pointcloud import cloud_from_result, exclude_points_in_boxes, points_in_bbox
from pc.pipeline import build_pipeline
from pc.receive import preview as web_preview
from pc.receive.sources import PairFeed
from shared.config import load_config
from pc.ros2 import qos as thread_qos
from pc.ros2.timeline import TimelineRecorder


def _ros_byte_array(data: np.ndarray) -> array:
    """从 C 连续数据复制一次；ROS 的公开 data setter 可直接接收自有的 array('B')。"""
    payload = array("B")
    if data.size:  # 空的多维视图不能总是 cast
        payload.frombytes(memoryview(data).cast("B"))
    return payload


def _has_subscribers(publisher) -> bool:
    """没有订阅者时不打包/发布大消息；真实 publisher 有计数接口，测试假对象默认按有订阅处理。"""
    if publisher is None:
        return False
    getter = getattr(publisher, "get_subscription_count", None)
    if getter is None:
        return True
    try:
        return int(getter()) > 0
    except Exception:
        return True


def _coerce_cloud_inputs(points, colors):
    """校验并规范化 (N,3) 点/颜色；空输入允许 []/空数组，形状不符明确报错。"""
    pts_in = np.asarray(points)
    if pts_in.size == 0:
        pts = np.empty((0, 3), np.float32)
    else:
        if pts_in.ndim != 2 or pts_in.shape[1] != 3:
            raise ValueError(f"点云形状必须为 (N, 3)，实际 {pts_in.shape}")
        pts = np.ascontiguousarray(pts_in, dtype=np.float32)
    cols_in = np.asarray(colors)
    if cols_in.size == 0:
        cols = np.empty((0, 3), np.uint8)
    else:
        if cols_in.ndim != 2 or cols_in.shape[1] != 3:
            raise ValueError(f"颜色形状必须为 (N, 3)，实际 {cols_in.shape}")
        cols = np.ascontiguousarray(cols_in, dtype=np.uint8)
    if len(pts) != len(cols):
        raise ValueError(f"点数与颜色数不一致: {len(pts)} vs {len(cols)}")
    return pts, cols


def _pack_pointcloud2(PointCloud2, PointField, points: np.ndarray, colors: np.ndarray,
                      frame_id: str, stamp, cloud_colors: str = "separate") -> object:
    """把 (N,3) float32 点 + (N,3) BGR uint8 打包成 PointCloud2。

    16 字节记录 x/y/z + 4 字节颜色/填充：直接按 (N,16) 字节缓冲写入，x/y/z
    用 uint32 视图整块复制、颜色拼成一个 uint32，少 6 遍结构化字段的跨步
    赋值；小端主机上与旧 <f4 布局逐字节一致（测试覆盖大端输入/NaN payload）。
    is_dense 按实际有限性计算（含 NaN/Inf 时为 False）。
    """
    pts, cols = _coerce_cloud_inputs(points, colors)
    n = len(pts)
    msg = PointCloud2()
    msg.header.stamp = stamp
    msg.header.frame_id = frame_id
    msg.height = 1
    msg.width = n
    fields = [
        PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
        PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
        PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
    ]
    if cloud_colors == "separate":
        fields.extend([
            PointField(name="r", offset=12, datatype=PointField.UINT8, count=1),
            PointField(name="g", offset=13, datatype=PointField.UINT8, count=1),
            PointField(name="b", offset=14, datatype=PointField.UINT8, count=1),
        ])
    elif cloud_colors == "packed-rgb":
        # 小端 uint32 0x00RRGGBB：记录中的四个字节为 B、G、R、0。
        fields.append(PointField(name="rgb", offset=12, datatype=PointField.UINT32, count=1))
    else:
        raise ValueError(f"不支持的点云颜色格式 {cloud_colors!r}")
    msg.fields = fields
    msg.is_bigendian = False
    msg.point_step = 16
    msg.row_step = msg.point_step * n
    msg.is_dense = bool(np.isfinite(pts).all())
    if n:
        # 直接在自己的 array('B') 缓冲上按记录写字节：省掉 numpy 临时缓冲 +
        # frombytes 的整块拷贝。xyz 显式按小端 <f4 写（小端主机上 astype 零拷贝，
        # 大端主机也保证与旧 <f4 布局逐字节一致），颜色写入记录第 12..14 字节、
        # 第 15 字节保持 0：
        #   separate  → bytes[12:15] = r,g,b（输入 BGR 反转）
        #   packed-rgb→ bytes[12:15] = B,G,R（小端 u32 0x00RRGGBB）
        payload = array("B", [0]) * (n * 16)
        raw = np.frombuffer(payload, dtype=np.uint8).reshape(n, 16)
        raw[:, :12] = pts.astype("<f4", copy=False).view(np.uint8).reshape(n, 12)
        if cloud_colors == "separate":
            raw[:, 12:15] = cols[:, ::-1]
        else:
            raw[:, 12:15] = cols
        msg.data = payload
    else:
        msg.data = array("B")
    return msg


def _clone_pointcloud2(PointCloud2, src) -> object:
    """复制已打包的 PointCloud2（data 独立拷贝），用于避障点云复用全景点云。"""
    msg = PointCloud2()
    msg.header.stamp = src.header.stamp
    msg.header.frame_id = src.header.frame_id
    msg.height = src.height
    msg.width = src.width
    msg.fields = list(src.fields)
    msg.is_bigendian = src.is_bigendian
    msg.point_step = src.point_step
    msg.row_step = src.row_step
    msg.is_dense = src.is_dense
    msg.data = src.data[:]
    return msg


def _pack_object_cloud2(PointCloud2, PointField, points: np.ndarray, colors: np.ndarray,
                        object_ids: np.ndarray, frame_id: str, stamp,
                        cloud_colors: str = "separate") -> object:
    """把多个框的局部点云拼成一条 PointCloud2，额外带 uint16 object_id。"""
    pts, cols = _coerce_cloud_inputs(points, colors)
    n = len(pts)
    ids_in = np.asarray(object_ids)
    if ids_in.size == 0:
        ids = np.empty(0, np.uint16)
    else:
        if not np.issubdtype(ids_in.dtype, np.integer):
            raise ValueError(f"object_ids 必须为整数类型，实际 {ids_in.dtype}")
        ids = ids_in.reshape(-1)
        if len(ids) and (int(ids.min()) < 0 or int(ids.max()) > 65535):
            raise ValueError("object_ids 越界（需 0..65535）")
        ids = ids.astype(np.uint16, copy=False)
    if len(ids) != n:
        raise ValueError(f"点数/颜色/object_id 不一致: {n}/{len(cols)}/{len(ids)}")
    msg = PointCloud2()
    msg.header.stamp = stamp
    msg.header.frame_id = frame_id
    msg.height = 1
    msg.width = n
    fields = [
        PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
        PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
        PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
    ]
    if cloud_colors == "separate":
        fields.extend([
            PointField(name="r", offset=12, datatype=PointField.UINT8, count=1),
            PointField(name="g", offset=13, datatype=PointField.UINT8, count=1),
            PointField(name="b", offset=14, datatype=PointField.UINT8, count=1),
        ])
        dtype = np.dtype({
            "names": ["x", "y", "z", "r", "g", "b", "object_id", "pad"],
            "formats": ["<f4", "<f4", "<f4", "u1", "u1", "u1", "<u2", "u2"],
            "offsets": [0, 4, 8, 12, 13, 14, 16, 18],
            "itemsize": 20,
        })
    elif cloud_colors == "packed-rgb":
        fields.append(PointField(name="rgb", offset=12, datatype=PointField.UINT32, count=1))
        dtype = np.dtype({
            "names": ["x", "y", "z", "rgb", "object_id", "pad"],
            "formats": ["<f4", "<f4", "<f4", "<u4", "<u2", "u2"],
            "offsets": [0, 4, 8, 12, 16, 18],
            "itemsize": 20,
        })
    else:
        raise ValueError(f"不支持的点云颜色格式 {cloud_colors!r}")
    fields.append(PointField(name="object_id", offset=16,
                             datatype=PointField.UINT16, count=1))
    msg.fields = fields
    msg.is_bigendian = False
    msg.point_step = 20
    msg.row_step = msg.point_step * n
    msg.is_dense = bool(np.isfinite(pts).all())
    if n:
        data = np.zeros(n, dtype=dtype)
        data["x"], data["y"], data["z"] = pts[:, 0], pts[:, 1], pts[:, 2]
        if cloud_colors == "separate":
            data["r"], data["g"], data["b"] = cols[:, 2], cols[:, 1], cols[:, 0]
        else:
            data["rgb"] = (cols[:, 2].astype(np.uint32) << 16) | \
                          (cols[:, 1].astype(np.uint32) << 8) | cols[:, 0].astype(np.uint32)
        data["object_id"] = ids
        msg.data = _ros_byte_array(data)
    else:
        msg.data = array("B")
    return msg


def _pack_image(Image, img: np.ndarray, encoding: str, frame_id: str, stamp) -> object:
    img = np.asarray(img)
    msg = Image()
    msg.header.stamp = stamp
    msg.header.frame_id = frame_id
    if encoding == "bgr8":
        if img.ndim != 3 or img.shape[2] != 3:
            raise ValueError(f"bgr8 需要 (H, W, 3) 图像，收到 {img.shape}")
        msg.height, msg.width = img.shape[:2]
        msg.encoding = "bgr8"
        msg.step = int(img.shape[1] * 3)
        msg.data = _ros_byte_array(np.ascontiguousarray(img, dtype=np.uint8))
    elif encoding == "16UC1":
        if img.ndim != 2:
            raise ValueError(f"16UC1 需要二维图像，收到 {img.shape}")
        msg.height, msg.width = img.shape[:2]
        msg.encoding = "16UC1"
        msg.step = int(img.shape[1] * 2)
        if (img.dtype == np.float32 and img.size
                and img.flags["C_CONTIGUOUS"]):
            # 常见路径（depth 为本机 float32 连续数组）：直接写进自己的
            # array('B') 的 uint16 视图，省掉 u16 临时数组与一次整块拷贝；
            # 截断/裁剪/NaN 语义与原 nan_to_num→clip→astype 逐字节一致。
            payload = array("B", [0]) * (img.size * 2)
            view = np.frombuffer(payload, dtype=np.uint16).reshape(img.shape)
            mm = img.copy()
            np.nan_to_num(mm, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
            mm *= 1000.0
            np.clip(mm, 0.0, 65535.0, out=mm)
            np.copyto(view, mm, casting="unsafe")
            msg.data = payload
        else:
            mm = np.nan_to_num(img, nan=0.0, posinf=0.0, neginf=0.0)
            mm = np.clip(mm * 1000.0, 0, 65535).astype(np.uint16)
            msg.data = _ros_byte_array(np.ascontiguousarray(mm))
    elif encoding == "mono8":
        if img.ndim != 2:
            raise ValueError(f"mono8 需要二维图像，收到 {img.shape}")
        if img.dtype != np.uint8:
            raise ValueError(f"mono8 需要 uint8 图像，收到 {img.dtype}")
        msg.height, msg.width = img.shape[:2]
        msg.encoding = "mono8"
        msg.step = int(img.shape[1])
        msg.data = _ros_byte_array(np.ascontiguousarray(img))
    else:  # pragma: no cover
        raise ValueError(f"不支持的图像编码 {encoding}")
    msg.is_bigendian = 0
    return msg


def _pack_camera_info(CameraInfo, calib: CalibrationResult, frame_id: str, stamp) -> object:
    """校正后左目的 CameraInfo：D 置零，K/P 用校正内参，供 RTAB-Map/ROS 2 使用。"""
    msg = CameraInfo()
    msg.header.stamp = stamp
    msg.header.frame_id = frame_id
    msg.width, msg.height = int(calib.image_size[0]), int(calib.image_size[1])
    msg.distortion_model = "plumb_bob"
    msg.d = [0.0, 0.0, 0.0, 0.0, 0.0]
    # 校正后图像的内参应与 P1 的 3x3 一致（D=0）；用 K1 会与 P1 不一致
    msg.k = [float(v) for v in np.asarray(calib.P1, dtype=float)[:3, :3].ravel()]
    msg.r = [float(v) for v in np.eye(3, dtype=float).ravel()]
    msg.p = [float(v) for v in np.asarray(calib.P1, dtype=float).ravel()]
    return msg


class _LatestForRos:
    """ROS 发布节拍器：仅保留一个未发布结果，按 period 取最新；慢发布不反压预览。

    - offer 只在 pending 为空时通知发布线程；发布线程按 next_at 节拍取走最新帧，
      新帧覆盖旧 pending（丢旧，不补发）；
    - EOF（finish(discard=False)）时 pending 立即到期：既不为低频发布（period 很大）
      白等一个周期，也不静默丢掉最后一帧；take 取走最后一帧后返回 None
      （finish 不读取时钟，避免与测试/虚拟时钟耦合）；
    - finish(discard=True) 用于中断/关闭，直接丢弃 pending。
    """

    def __init__(self, period: float) -> None:
        self.period = max(1e-6, float(period))
        self.ready = threading.Condition()
        self._pending: Optional[tuple] = None
        self._finished = False
        self._next_at = -math.inf

    def offer(self, item, result) -> None:
        with self.ready:
            if self._finished:
                return
            if self._pending is None:
                self.ready.notify()
            self._pending = (item, result)

    def finish(self, discard: bool = False) -> None:
        with self.ready:
            self._finished = True
            if discard:
                self._pending = None
            self.ready.notify_all()

    def take(self):
        """等待并返回下一个待发布 (item, result)；EOF 且已无 pending 时返回 None。"""
        with self.ready:
            while True:
                if self._finished:
                    if self._pending is None:
                        return None
                    # EOF：pending 立即到期；既不丢最后一帧，也不为低频发布白等一个周期。
                    entry, self._pending = self._pending, None
                    return entry
                now = time.monotonic()
                delay = self._next_at - now
                if self._pending is not None and delay <= 0:
                    entry, self._pending = self._pending, None
                    self._next_at = now + self.period
                    return entry
                if self._pending is not None and delay > 0:
                    self.ready.wait(min(delay, threading.TIMEOUT_MAX))
                else:
                    self.ready.wait(None)


def _validate_pipeline_config(cfg, voxel, stride) -> Optional[str]:
    """校验点云/体素/对象点云参数；返回错误信息或 None（避免 0/负/NaN 进入运行路径）。"""
    try:
        voxel_f = float(voxel)
        stride_i = int(stride)
    except (TypeError, ValueError):
        return f"无效的点云参数: voxel={voxel!r} stride={stride!r}"
    if not math.isfinite(voxel_f) or voxel_f < 0:
        return f"voxel_size_m 必须为有限非负数: {voxel!r}"
    if stride_i < 1:
        return f"stride 必须 >= 1: {stride!r}"
    pc = cfg.pointcloud
    try:
        max_depth = float(pc.max_depth_m)
        obj_stride = int(pc.object_cloud_stride)
        margin = float(pc.obstacle_box_margin_px)
    except (TypeError, ValueError, AttributeError):
        return "点云配置字段非法（max_depth_m/object_cloud_stride/obstacle_box_margin_px）"
    if not math.isfinite(max_depth) or max_depth <= 0:
        return f"max_depth_m 必须为有限正数: {pc.max_depth_m!r}"
    if obj_stride < 1:
        return f"object_cloud_stride 必须 >= 1: {pc.object_cloud_stride!r}"
    if not math.isfinite(margin) or margin < 0:
        return f"obstacle_box_margin_px 必须为有限非负数: {pc.obstacle_box_margin_px!r}"
    return None


def run(args: argparse.Namespace) -> int:
    try:
        import rclpy
        from rclpy.executors import ExternalShutdownException
        from rclpy.node import Node
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import CameraInfo, Image, PointCloud2, PointField
        from std_msgs.msg import String
    except ImportError as exc:  # pragma: no cover - 取决于部署环境
        print(
            f"需要 ROS 2 Python 环境（rclpy/sensor_msgs）：{exc}\n"
            "请先 source /opt/ros/<distro>/setup.bash，或在有 ROS 2 的机器上运行。",
            file=sys.stderr,
        )
        return 2

    qos_class = getattr(args, "qos_class", "inherit")
    qos_receive_class = getattr(args, "qos_receive_class", "inherit")
    if qos_class != "inherit":
        try:
            qos_info = thread_qos.set_thread_qos(qos_class)
        except (OSError, ValueError) as exc:
            print(f"设置主线程 QoS 失败: {exc}", file=sys.stderr)
            return 2
        print(
            f"[qos] main: {thread_qos.qos_class_name(qos_info['before'])} -> "
            f"{thread_qos.qos_class_name(qos_info['after'])} (request {qos_class})",
            flush=True,
        )
    cfg = load_config(args.config)
    opencv_threads = getattr(args, "opencv_threads", 2)
    if opencv_threads is not None and int(opencv_threads) < 1:
        print("--opencv-threads 必须 >= 1", file=sys.stderr)
        return 2
    if opencv_threads is not None:
        cv2.setNumThreads(int(opencv_threads))
    calib = CalibrationResult.load(args.calib)
    pipeline = build_pipeline(cfg, calib)
    frame_id = args.frame_id or cfg.pointcloud.frame_id
    cloud_colors = getattr(args, "cloud_colors", "separate")
    voxel = args.voxel_size if args.voxel_size is not None else cfg.pointcloud.voxel_size_m
    stride = args.stride if args.stride is not None else cfg.pointcloud.stride
    rate_hz = args.publish_hz if args.publish_hz is not None else cfg.pointcloud.publish_rate_hz

    if not math.isfinite(rate_hz) or rate_hz <= 0:
        print("ROS 发布频率必须是有限正数", file=sys.stderr)
        return 2
    period = 1.0 / rate_hz

    problem = _validate_pipeline_config(cfg, voxel, stride)
    if problem is not None:
        print(f"配置错误: {problem}", file=sys.stderr)
        return 2

    timeline = TimelineRecorder(args.timeline_out) if getattr(args, "timeline_out", None) else None
    preview = None
    preview_worker = None
    preview_cloud_state = {"pair_id": None, "cloud": None}
    preview_cloud_lock = threading.Lock()
    if getattr(args, "preview_port", 0):
        preview = web_preview.PreviewServer(
            host=args.preview_host, port=args.preview_port, quality=args.preview_quality,
        )

    rclpy.init()
    node = Node("stereo_perception")
    qos = qos_profile_sensor_data
    cloud_pub = node.create_publisher(PointCloud2, cfg.pointcloud.cloud_topic, qos)
    obstacle_pub = None
    if cfg.pointcloud.publish_obstacle_cloud:
        obstacle_pub = node.create_publisher(
            PointCloud2, cfg.pointcloud.obstacle_cloud_topic, qos
        )
    object_cloud_pub = None
    if cfg.pointcloud.publish_object_clouds:
        object_cloud_pub = node.create_publisher(
            PointCloud2, cfg.pointcloud.object_cloud_topic, qos
        )
    image_pub = node.create_publisher(Image, cfg.pointcloud.left_image_topic, qos)
    depth_pub = node.create_publisher(Image, cfg.pointcloud.depth_topic, qos)
    info_pub = node.create_publisher(CameraInfo, cfg.pointcloud.camera_info_topic, qos)
    obj_pub = node.create_publisher(String, cfg.pointcloud.objects_topic, qos)
    motion_pub = None
    if cfg.motion.enabled:
        motion_pub = node.create_publisher(Image, cfg.pointcloud.motion_mask_topic, qos)
    if rclpy.ok():
        extra = f" motion={cfg.pointcloud.motion_mask_topic}" if motion_pub is not None else ""
        if obstacle_pub is not None:
            extra += f" obstacle={cfg.pointcloud.obstacle_cloud_topic}"
        if object_cloud_pub is not None:
            extra += f" object_clouds={cfg.pointcloud.object_cloud_topic}"
        node.get_logger().info(
            f"publishing cloud={cfg.pointcloud.cloud_topic} depth={cfg.pointcloud.depth_topic} "
            f"objects={cfg.pointcloud.objects_topic} voxel={voxel}m rate={rate_hz}Hz{extra}"
        )

    stop = threading.Event()
    ros_progress = (0, None)  # 最近完成的 (发布次数, 来源 pair_id)，一次替换整份快照
    latest = _LatestForRos(period)
    feed = PairFeed(
        endpoint=args.endpoint,
        replay_root=args.replay_root,
        max_pairs=args.max_pairs,
        idle_timeout_s=args.idle_timeout,
        drain_latest=not bool(getattr(args, "no_drain_latest", False)),
        capture_timing=timeline is not None,
    )

    # PairFeed 可能仍在等网络帧。只在 ROS 发布段持锁，销毁节点无需等到网络超时。
    publishing = threading.Lock()
    worker_failed = threading.Event()

    def publish(item, result) -> None:
        nonlocal ros_progress
        stamp = node.get_clock().now().to_msg()
        need_cloud = _has_subscribers(cloud_pub)
        need_obstacle = obstacle_pub is not None and _has_subscribers(obstacle_pub)
        points = colors = None
        if need_cloud or need_obstacle:
            points, colors = cloud_from_result(
                result, calib, stride=stride,
                max_depth_m=cfg.pointcloud.max_depth_m, voxel_size_m=voxel,
            )
            with preview_cloud_lock:
                preview_cloud_state["pair_id"] = item.pair_id
                preview_cloud_state["cloud"] = (points, colors)
            cloud_msg = None
            if need_cloud:
                cloud_msg = _pack_pointcloud2(
                    PointCloud2, PointField, points, colors, frame_id, stamp,
                    cloud_colors=cloud_colors,
                )
                cloud_pub.publish(cloud_msg)
            if need_obstacle:
                bad_boxes = [o.bbox_2d for o in result.objects if not o.reliable]
                if bad_boxes:
                    obstacle_points, obstacle_colors = exclude_points_in_boxes(
                        points, colors, calib, bad_boxes,
                        cfg.pointcloud.obstacle_box_margin_px,
                    )
                    obstacle_msg = _pack_pointcloud2(
                        PointCloud2, PointField, obstacle_points, obstacle_colors, frame_id, stamp,
                        cloud_colors=cloud_colors,
                    )
                else:
                    # 没有不可靠框时 exclude 不改变点/色，避障云与全景点云逐字节相同：
                    # 直接复制已打包的 payload（约 2 ms），不再重复打包（约 12 ms）；
                    # 只发避障云且无坏框时可直接把同一条消息发给避障话题。
                    if cloud_msg is None:
                        cloud_msg = _pack_pointcloud2(
                            PointCloud2, PointField, points, colors, frame_id, stamp,
                            cloud_colors=cloud_colors,
                        )
                        obstacle_msg = cloud_msg
                    else:
                        obstacle_msg = _clone_pointcloud2(PointCloud2, cloud_msg)
                obstacle_pub.publish(obstacle_msg)
        if object_cloud_pub is not None and _has_subscribers(object_cloud_pub):
            parts, part_colors, part_ids = [], [], []
            for oid, obj in enumerate(result.objects):
                if not obj.reliable:
                    continue
                obj_points, obj_colors = points_in_bbox(
                    result.rectified_left, result.fused, calib, obj.bbox_2d,
                    stride=max(1, int(cfg.pointcloud.object_cloud_stride)),
                    max_depth_m=cfg.pointcloud.max_depth_m,
                )
                if len(obj_points):
                    parts.append(obj_points)
                    part_colors.append(obj_colors)
                    part_ids.append(np.full(len(obj_points), oid, dtype=np.uint16))
            if parts:
                all_points = np.concatenate(parts, axis=0)
                all_colors = np.concatenate(part_colors, axis=0)
                all_ids = np.concatenate(part_ids, axis=0)
            else:
                all_points = np.zeros((0, 3), np.float32)
                all_colors = np.zeros((0, 3), np.uint8)
                all_ids = np.zeros((0,), np.uint16)
            object_cloud_pub.publish(_pack_object_cloud2(
                PointCloud2, PointField, all_points, all_colors, all_ids,
                frame_id, stamp, cloud_colors=cloud_colors,
            ))
        if not args.no_images:
            if _has_subscribers(image_pub):
                image_pub.publish(_pack_image(Image, result.rectified_left, "bgr8", frame_id, stamp))
            if _has_subscribers(depth_pub):
                depth_pub.publish(_pack_image(Image, result.depth, "16UC1", frame_id, stamp))
            motion = getattr(result, "motion", None)
            if motion_pub is not None and motion is not None and _has_subscribers(motion_pub):
                motion_pub.publish(_pack_image(Image, motion.mask, "mono8", frame_id, stamp))
            if _has_subscribers(info_pub):
                info_pub.publish(_pack_camera_info(CameraInfo, calib, frame_id, stamp))
        payload = {
            "pair_id": item.pair_id,
            "skew_ms": item.skew_ns / 1e6,
            "objects": [o.to_dict() for o in result.objects],
            "coverage": float(result.fused.coverage),
            "timings_ms": {k: round(v, 3) for k, v in result.timings_ms.items()},
        }
        motion = getattr(result, "motion", None)
        if motion is not None:
            payload["motion"] = motion.to_dict()
        obj_pub.publish(String(data=json.dumps(payload, ensure_ascii=False)))
        published = ros_progress[0] + 1
        ros_progress = (published, item.pair_id)
        if published % 30 == 0 and rclpy.ok():
            node.get_logger().info(
                f"pairs={published} points={len(points) if points is not None else 0} "
                f"objects={len(result.objects)}"
            )

    def publish_if_running(item, result) -> bool:
        with publishing:
            if stop.is_set() or not rclpy.ok():
                return False
            try:
                if timeline is None:
                    publish(item, result)
                else:
                    t_publish_start_ns = time.perf_counter_ns()
                    publish(item, result)
                    timeline.add(
                        "publish", pair_id=item.pair_id,
                        t_start_ns=t_publish_start_ns, t_end_ns=time.perf_counter_ns(),
                    )
            except RuntimeError:
                # SIGINT 也可能在调用发布器期间关闭 context。
                if not rclpy.ok():
                    return False
                raise
        return True

    def ros_loop() -> None:
        try:
            while not stop.is_set() and rclpy.ok():
                entry = latest.take()
                if entry is None or not publish_if_running(*entry):
                    break
        except Exception as exc:
            worker_failed.set()
            print(f"ROS publish loop 停止: {exc}", file=sys.stderr)
        finally:
            stop.set()

    def loop() -> None:
        recent = deque(maxlen=120)
        if qos_receive_class != "inherit":
            try:
                qos_info = thread_qos.set_thread_qos(qos_receive_class)
            except (OSError, ValueError) as exc:
                raise RuntimeError(f"设置 stereo-receive 线程 QoS 失败: {exc}") from exc
            print(
                f"[qos] stereo-receive: {thread_qos.qos_class_name(qos_info['before'])} -> "
                f"{thread_qos.qos_class_name(qos_info['after'])} (request {qos_receive_class})",
                flush=True,
            )
        try:
            for processed, item in enumerate(feed, 1):
                if stop.is_set() or not rclpy.ok():
                    break
                if timeline is not None:
                    t_process_start_ns = time.perf_counter_ns()
                result = pipeline.process(item.left, item.right, pair_id=item.pair_id)
                if timeline is not None:
                    t_process_end_ns = time.perf_counter_ns()
                    timeline.add(
                        "frame", pair_id=item.pair_id,
                        t_poll_done_ns=int(item.t_poll_done_ns),
                        t_decode_start_ns=int(item.t_decode_start_ns),
                        t_decode_end_ns=int(item.t_decode_end_ns),
                        t_process_start_ns=t_process_start_ns,
                        t_process_end_ns=t_process_end_ns,
                        decode_left_ms=float(item.decode_left_ms),
                        decode_right_ms=float(item.decode_right_ms),
                        process_wall_ms=(t_process_end_ns - t_process_start_ns) / 1e6,
                        process_timed_ms=float(result.timings_ms["total"]),
                        stages_ms=dict(result.timings_ms),
                    )
                if stop.is_set() or not rclpy.ok():
                    break
                latest.offer(item, result)
                if preview_worker is None:
                    continue
                if preview_worker.error is not None:
                    raise preview_worker.error
                now = time.monotonic()
                published, ros_pair_id = ros_progress
                recent.append((now, published))
                span = now - recent[0][0]
                stats = {
                    "pair_id": item.pair_id, "processed_pairs": processed,
                    "ros_pairs": published, "ros_pair_id": ros_pair_id,
                    "fps": (len(recent) - 1) / span if span > 0 else 0.0,
                    "ros_fps": (published - recent[0][1]) / span if span > 0 else 0.0,
                    "coverage_pct": float(result.fused.coverage) * 100.0,
                    "total_ms": float(result.timings_ms["total"]), "objects": len(result.objects),
                }
                recv_ns = int(getattr(item, "recv_ns", 0) or 0)
                if recv_ns:
                    stats["age_ms"] = (time.time_ns() - recv_ns) / 1e6
                cloud = None
                if getattr(args, "preview_cloud", True):
                    with preview_cloud_lock:
                        if preview_cloud_state["pair_id"] == item.pair_id:
                            cloud = preview_cloud_state["cloud"]
                preview_worker.submit(
                    result=result, calib=calib,
                    depth_range_m=args.preview_depth_range,
                    include_cloud=bool(getattr(args, "preview_cloud", True)),
                    cloud_stride=int(cfg.pointcloud.stride),
                    cloud_voxel_m=float(voxel),
                    cloud=cloud,
                    stats=stats,
                )
        except Exception as exc:
            worker_failed.set()
            stop.set()
            print(f"receive loop 停止: {exc}", file=sys.stderr)
        finally:
            latest.finish(discard=stop.is_set())  # 正常 EOF 由发布线程取走最后一帧再退出

    # 无论是否启用预览都走同一套“最新帧队列 + 独立发布线程”：
    # publish_rate_hz 只是发布上限，慢发布/慢消费者不反压接收与预览。
    workers = [
        threading.Thread(target=ros_loop, name="stereo-ros-publish", daemon=True),
        threading.Thread(target=loop, name="stereo-receive", daemon=True),
    ]
    try:
        if preview is not None:
            try:
                preview.start()
            except OSError as exc:
                print(f"启动预览失败: {exc}", file=sys.stderr)
                return 2
            print(f"[preview] 浏览器打开 {preview.url}（Ctrl-C 结束）", flush=True)
            preview_worker = web_preview.PreviewWorker(preview, observer=timeline).start()
        for worker in workers:
            worker.start()
        while not stop.is_set() and rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.1)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except RuntimeError:
        # context 可能在 ok() 检查和执行器建立等待集之间已关闭。
        if rclpy.ok():
            raise
    finally:
        stop.set()
        latest.finish(discard=True)
        feed.close()  # 停止源/预取，让阻塞在 recv/poll 或队列上的接收线程尽快退出
        try:
            for worker in workers:
                if worker.ident is not None:  # 绑定端口失败时线程尚未启动
                    worker.join(timeout=2.0)
        finally:
            try:
                if preview_worker is not None:
                    preview_worker.close()
                    if preview_worker.error is not None:
                        worker_failed.set()
            finally:
                with publishing, ExitStack() as cleanup:
                    cleanup.callback(rclpy.try_shutdown)
                    cleanup.callback(node.destroy_node)
                    if preview is not None:
                        cleanup.callback(preview.close)
                    if rclpy.ok() and feed.stats is not None:
                        node.get_logger().info(f"pairing: {feed.stats.as_dict()}")
                if timeline is not None:
                    timeline.add(
                        "summary",
                        preview_dropped=(preview_worker.dropped if preview_worker is not None else None),
                        feed_stats=(feed.stats.as_dict() if feed.stats is not None else None),
                        worker_failed=worker_failed.is_set(),
                    )
                    timeline.close()
    return int(worker_failed.is_set())


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="ROS 2 双目感知发布节点（PointCloud2/深度/对象）")
    ap.add_argument("--calib", required=True, help="标定 npz")
    ap.add_argument("--config", default=None)
    ap.add_argument("--endpoint", default="tcp://127.0.0.1:5555")
    ap.add_argument("--replay-root", default=None)
    ap.add_argument("--max-pairs", type=int, default=None)
    ap.add_argument("--idle-timeout", type=float, default=15.0)
    ap.add_argument("--no-drain-latest", action="store_true",
                    help="关闭 ZMQ 接收端清空积压并只取最新完整对（默认开启）")
    ap.add_argument("--frame-id", default=None)
    ap.add_argument("--cloud-colors", choices=("separate", "packed-rgb"), default="separate",
                    help="默认使用独立 r/g/b 字段；packed-rgb 为 Foxglove 提供小端 uint32 rgb 字段")
    ap.add_argument("--voxel-size", type=float, default=None, help="体素边长（米）；0=不降采样")
    ap.add_argument("--stride", type=int, default=None)
    ap.add_argument("--publish-hz", type=float, default=None)
    ap.add_argument("--opencv-threads", type=int, default=2,
                    help="OpenCV 线程数（默认 2，与 live 单管线一致）")
    ap.add_argument("--qos-class", choices=("inherit", *thread_qos.QOS_CLASSES), default="inherit",
                    help="macOS 主线程 pthread QoS（默认 inherit 不调用；实验用 user-initiated）")
    ap.add_argument("--qos-receive-class", choices=("inherit", *thread_qos.QOS_CLASSES), default="inherit",
                    help="macOS stereo-receive 线程 QoS（默认 inherit 不调用；实验用 user-initiated）")
    ap.add_argument("--timeline-out", default=None,
                    help="可选：把逐帧 opt-in 时间线事件写到 JSON；默认关，不记录也不写盘")
    ap.add_argument("--no-images", action="store_true", help="只发点云/对象，不发图像")
    ap.add_argument("--preview-port", type=int, default=0,
                    help="共享同一处理结果供浏览器预览；0=关闭（默认）")
    ap.add_argument("--preview-host", default="127.0.0.1", help="预览监听地址，默认仅本机")
    ap.add_argument("--preview-quality", type=int, default=80, help="预览 JPEG 质量（1–100）")
    ap.add_argument("--preview-depth-range", type=float, nargs=2, metavar=("MIN", "MAX"),
                    help="固定预览深度色标范围（米）；默认按帧自适应")
    ap.add_argument("--preview-cloud", action=argparse.BooleanOptionalAction, default=True,
                    help="预览第三格显示 3D 点云（默认开；--no-preview-cloud 关闭）")
    args = ap.parse_args(argv)
    if args.timeline_out == "":
        args.timeline_out = None
    if not 0 <= args.preview_port <= 65535:
        ap.error("--preview-port 必须在 0–65535 之间")
    if not args.preview_host.strip():
        ap.error("--preview-host 不可为空")
    if not 1 <= args.preview_quality <= 100:
        ap.error("--preview-quality 必须在 1–100 之间")
    if args.publish_hz is not None and not (math.isfinite(args.publish_hz) and args.publish_hz > 0):
        ap.error("--publish-hz 必须是有限正数")
    if args.opencv_threads < 1:
        ap.error("--opencv-threads 必须 >= 1")
    if args.max_pairs is not None and args.max_pairs < 0:
        ap.error("--max-pairs 必须 >= 0（0 表示不限）")
    if not (math.isfinite(args.idle_timeout) and args.idle_timeout > 0):
        ap.error("--idle-timeout 必须是有限正数")
    if args.voxel_size is not None and not (math.isfinite(args.voxel_size) and args.voxel_size >= 0):
        ap.error("--voxel-size 必须是有限非负数（0=不降采样）")
    if args.stride is not None and args.stride < 1:
        ap.error("--stride 必须 >= 1")
    if args.preview_depth_range is not None:
        try:
            args.preview_depth_range = web_preview.validate_depth_range(args.preview_depth_range)
        except ValueError as exc:
            ap.error(f"--preview-depth-range: {exc}")
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
