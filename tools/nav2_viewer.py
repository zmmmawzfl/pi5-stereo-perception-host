"""Nav2 bench 浏览器可视化。

订阅 Nav2/感知/可选语义 SLAM 话题并在本地 HTTP 页面展示静态地图、局部代价地图、
真实障碍点云、语义栅格与语义路标、机器人位姿、全局/局部路径、/cmd_vel 和目标状态；
页面可发送 NavigateToPose 目标。
运行环境需要 source ROS 2（rclpy、nav_msgs、nav2_msgs 等），见 docs/ROS2.md。

用法：
    python3 -m tools.nav2_viewer --host 0.0.0.0 --port 8090
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Optional
from urllib.parse import urlparse

import numpy as np

DEFAULT_PORT = 8090
STATUS_TEXT = {
    0: "unknown",
    1: "accepted",
    2: "executing",
    3: "canceling",
    4: "succeeded",
    5: "canceled",
    6: "aborted",
}
_FIELD_FORMATS = {
    1: "i1",
    2: "u1",
    3: "i2",
    4: "u2",
    5: "i4",
    6: "u4",
    7: "f4",
    8: "f8",
}


def quat_to_yaw(x: float, y: float, z: float, w: float) -> float:
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if not math.isfinite(norm) or norm <= 0.0:
        return 0.0
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def grid_to_payload(
    data: Any,
    width: int,
    height: int,
    resolution: float,
    origin_x: float,
    origin_y: float,
    yaw: float,
    frame_id: str,
    version: Optional[float] = None,
) -> dict:
    arr = np.asarray(data, dtype=np.int8).reshape(-1).copy()
    if arr.size != int(width) * int(height):
        raise ValueError(f"地图数据长度不符: {arr.size} != {width}x{height}")
    payload = {
        "width": int(width),
        "height": int(height),
        "resolution": float(resolution),
        "origin_x": float(origin_x),
        "origin_y": float(origin_y),
        "origin_yaw": float(yaw),
        "frame_id": str(frame_id),
        "data": base64.b64encode(arr.tobytes()).decode("ascii"),
    }
    if version is not None:
        payload["version"] = float(version)
    return payload


def grid_counts(arr: Any) -> dict:
    data = np.asarray(arr, dtype=np.int8).reshape(-1)
    return {
        "total": int(data.size),
        "unknown": int(np.count_nonzero(data < 0)),
        "free": int(np.count_nonzero(data == 0)),
        "inflated": int(np.count_nonzero((data > 0) & (data < 100))),
        "lethal": int(np.count_nonzero(data >= 100)),
        "occ_ge_50": int(np.count_nonzero(data >= 50)),
    }


def optical_to_base_points(points: Any) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] < 3:
        raise ValueError("点云必须是 Nx3")
    finite = np.isfinite(pts[:, :3]).all(axis=1)
    pts = pts[finite, :3]
    if len(pts) == 0:
        return np.empty((0, 3), dtype=np.float64)
    return np.column_stack((pts[:, 2], -pts[:, 0], -pts[:, 1]))


def pointcloud2_to_base_xyz(
    msg: Any, max_points: int = 1500
) -> tuple[np.ndarray, int, int]:
    fields = {f.name: f for f in msg.fields}
    missing = [name for name in ("x", "y", "z") if name not in fields]
    if missing:
        raise ValueError("PointCloud2 缺少字段: " + ",".join(missing))
    step = int(msg.point_step)
    n = int(msg.width) * int(msg.height)
    if step <= 0 or n <= 0:
        return np.empty((0, 3), dtype=np.float64), 0, 0
    raw = bytes(msg.data)
    if len(raw) < n * step:
        n = len(raw) // step
    if n <= 0:
        return np.empty((0, 3), dtype=np.float64), 0, 0
    endian = ">" if bool(msg.is_bigendian) else "<"
    names = []
    formats = []
    offsets = []
    for name in ("x", "y", "z"):
        f = fields[name]
        if int(f.datatype) not in _FIELD_FORMATS:
            raise ValueError(f"不支持的 PointCloud2 数据类型: {f.datatype}")
        names.append(name)
        formats.append(endian + _FIELD_FORMATS[int(f.datatype)])
        offsets.append(int(f.offset))
    if max(offsets) >= step:
        raise ValueError("PointCloud2 字段偏移超出 point_step")
    dt = np.dtype(
        {
            "names": names,
            "formats": formats,
            "offsets": offsets,
            "itemsize": step,
        }
    )
    rec = np.frombuffer(raw, dtype=dt, count=n, offset=0)
    xyz = np.column_stack(
        (
            rec["x"].astype(np.float64),
            rec["y"].astype(np.float64),
            rec["z"].astype(np.float64),
        )
    )
    finite = np.isfinite(xyz).all(axis=1)
    xyz = xyz[finite]
    total = int(len(xyz))
    if total == 0:
        return np.empty((0, 3), dtype=np.float64), 0, n
    base = optical_to_base_points(xyz)
    if max_points > 0 and len(base) > max_points:
        idx = np.linspace(0, len(base) - 1, int(max_points), dtype=np.int64)
        base = base[idx]
    return base, total, n


def base_to_world_xy(base: np.ndarray, pose: tuple[float, float, float]) -> list:
    if base is None or len(base) == 0:
        return []
    px, py, yaw = pose
    c = math.cos(yaw)
    s = math.sin(yaw)
    xw = px + c * base[:, 0] - s * base[:, 1]
    yw = py + s * base[:, 0] + c * base[:, 1]
    return np.round(np.column_stack((xw, yw)), 4).tolist()


class Nav2Viewer:
    def __init__(self, node: Any) -> None:
        from geometry_msgs.msg import Twist
        from nav2_msgs.action import NavigateToPose
        from nav_msgs.msg import OccupancyGrid, Odometry, Path
        from rclpy.action import ActionClient
        from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
        from sensor_msgs.msg import PointCloud2
        from std_msgs.msg import String

        self.node = node
        self.lock = threading.Lock()
        self.map_payload: Optional[dict] = None
        self.local_costmap: Optional[dict] = None
        self.costmap_counts: dict = {}
        self.pose: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self.odom_seen = False
        self.cmd: dict = {"linear": 0.0, "angular": 0.0}
        self.global_plan: list = []
        self.local_plan: list = []
        self.cloud_base = np.empty((0, 3), dtype=np.float64)
        self.cloud_total = 0
        self.cloud_raw_count = 0
        self.goal: Optional[dict] = None
        self._goal_handle: Any = None
        self._stamp = time.time()
        self.semantic_grid: Optional[dict] = None
        self.semantic_counts: dict = {}
        self.semantic_state: Optional[dict] = None
        self.semantic_landmarks: list = []

        map_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        dynamic_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
        )
        node.create_subscription(OccupancyGrid, "/map", self._on_map, map_qos)
        node.create_subscription(
            OccupancyGrid, "/local_costmap/costmap", self._on_costmap, dynamic_qos
        )
        node.create_subscription(Path, "/plan", self._on_global_plan, 5)
        node.create_subscription(Path, "/local_plan", self._on_local_plan, 5)
        node.create_subscription(Odometry, "/odom", self._on_odom, 10)
        node.create_subscription(Twist, "/cmd_vel", self._on_cmd, 10)
        node.create_subscription(
            PointCloud2, "/stereo/obstacle_points", self._on_cloud, dynamic_qos
        )
        # 可选语义 SLAM（pc.ros2.semantic_slam_node）：未启动时不产生任何消息。
        node.create_subscription(OccupancyGrid, "/semantic/grid", self._on_semantic_grid, dynamic_qos)
        node.create_subscription(String, "/semantic/state", self._on_semantic_state, dynamic_qos)
        node.create_subscription(String, "/semantic/landmarks", self._on_semantic_landmarks, dynamic_qos)
        self.client = ActionClient(node, NavigateToPose, "navigate_to_pose")
        self._NavigateToPose = NavigateToPose

    @staticmethod
    def _origin(msg: Any) -> tuple[float, float, float, str]:
        info = msg.info
        origin = info.origin
        q = origin.orientation
        yaw = quat_to_yaw(q.x, q.y, q.z, q.w)
        return (
            float(origin.position.x),
            float(origin.position.y),
            yaw,
            str(msg.header.frame_id or ""),
        )

    def _on_map(self, msg: Any) -> None:
        try:
            arr = np.asarray(msg.data, dtype=np.int8).reshape(-1)
            ox, oy, yaw, frame = self._origin(msg)
            payload = grid_to_payload(
                arr,
                int(msg.info.width),
                int(msg.info.height),
                float(msg.info.resolution),
                ox,
                oy,
                yaw,
                frame,
                version=time.time(),
            )
            with self.lock:
                self.map_payload = payload
        except Exception as exc:
            self.node.get_logger().warn(f"map 处理失败: {exc}")

    def _on_costmap(self, msg: Any) -> None:
        try:
            arr = np.asarray(msg.data, dtype=np.int8).reshape(-1)
            ox, oy, yaw, frame = self._origin(msg)
            payload = grid_to_payload(
                arr,
                int(msg.info.width),
                int(msg.info.height),
                float(msg.info.resolution),
                ox,
                oy,
                yaw,
                frame,
            )
            counts = grid_counts(arr)
            with self.lock:
                self.local_costmap = payload
                self.costmap_counts = counts
        except Exception as exc:
            self.node.get_logger().warn(f"costmap 处理失败: {exc}")

    def _on_global_plan(self, msg: Any) -> None:
        pts = [
            [round(float(p.pose.position.x), 3), round(float(p.pose.position.y), 3)]
            for p in msg.poses
        ]
        with self.lock:
            self.global_plan = pts[-600:]

    def _on_local_plan(self, msg: Any) -> None:
        pts = [
            [round(float(p.pose.position.x), 3), round(float(p.pose.position.y), 3)]
            for p in msg.poses
        ]
        with self.lock:
            self.local_plan = pts[-600:]

    def _on_odom(self, msg: Any) -> None:
        p = msg.pose.pose
        q = p.orientation
        yaw = quat_to_yaw(q.x, q.y, q.z, q.w)
        with self.lock:
            self.pose = (float(p.position.x), float(p.position.y), yaw)
            self.odom_seen = True

    def _on_cmd(self, msg: Any) -> None:
        with self.lock:
            self.cmd = {
                "linear": round(float(msg.linear.x), 3),
                "angular": round(float(msg.angular.z), 3),
            }

    def _on_cloud(self, msg: Any) -> None:
        try:
            base, total, raw_count = pointcloud2_to_base_xyz(msg)
            with self.lock:
                self.cloud_base = base
                self.cloud_total = total
                self.cloud_raw_count = raw_count
        except Exception as exc:
            self.node.get_logger().warn(f"点云处理失败: {exc}")

    def _on_semantic_grid(self, msg: Any) -> None:
        try:
            arr = np.asarray(msg.data, dtype=np.int8).reshape(-1)
            ox, oy, yaw, frame = self._origin(msg)
            payload = grid_to_payload(
                arr,
                int(msg.info.width),
                int(msg.info.height),
                float(msg.info.resolution),
                ox,
                oy,
                yaw,
                frame,
            )
            counts = grid_counts(arr)
            summary = {
                "total": counts["total"],
                "unknown": counts["unknown"],
                "free": counts["free"],
                "occupied": counts["lethal"],
            }
            with self.lock:
                self.semantic_grid = payload
                self.semantic_counts = summary
        except Exception as exc:
            self.node.get_logger().warn(f"语义栅格处理失败: {exc}")

    def _on_semantic_state(self, msg: Any) -> None:
        try:
            data = json.loads(getattr(msg, "data", ""))
            if not isinstance(data, dict):
                raise ValueError("state 不是 JSON 对象")
            with self.lock:
                self.semantic_state = data
        except Exception as exc:
            self.node.get_logger().warn(f"语义状态处理失败: {exc}")

    def _on_semantic_landmarks(self, msg: Any) -> None:
        try:
            data = json.loads(getattr(msg, "data", ""))
            raw = data.get("landmarks") if isinstance(data, dict) else None
            if not isinstance(raw, list):
                raise ValueError("landmarks 不是列表")
            landmarks = []
            for item in raw:
                if not isinstance(item, dict):
                    continue
                try:
                    x = float(item.get("x"))
                    y = float(item.get("y"))
                except (TypeError, ValueError):
                    continue
                if not (math.isfinite(x) and math.isfinite(y)):
                    continue
                try:
                    lm_id = int(item.get("id", -1))
                except (TypeError, ValueError):
                    lm_id = -1
                try:
                    obs = int(item.get("observations", 0) or 0)
                except (TypeError, ValueError):
                    obs = 0
                try:
                    conf = float(item.get("confidence", 0.0) or 0.0)
                except (TypeError, ValueError):
                    conf = 0.0
                landmarks.append({
                    "id": lm_id,
                    "class": str(item.get("class", "object")),
                    "x": round(x, 4),
                    "y": round(y, 4),
                    "status": str(item.get("status", "tentative")),
                    "observations": obs,
                    "confidence": round(conf, 4) if math.isfinite(conf) else 0.0,
                })
            with self.lock:
                self.semantic_landmarks = landmarks[:500]
        except Exception as exc:
            self.node.get_logger().warn(f"语义路标处理失败: {exc}")

    def _set_goal(self, **kwargs: Any) -> None:
        with self.lock:
            if self.goal is None:
                self.goal = {}
            self.goal.update(kwargs)

    def request_goal(self, x: float, y: float, yaw: float) -> tuple[bool, str]:
        if not self.client.server_is_ready():
            return False, "Nav2 navigate_to_pose action server 未就绪"
        goal = self._NavigateToPose.Goal()
        goal.pose.header.frame_id = "map"
        goal.pose.header.stamp = self.node.get_clock().now().to_msg()
        goal.pose.pose.position.x = float(x)
        goal.pose.pose.position.y = float(y)
        goal.pose.pose.orientation.z = math.sin(float(yaw) / 2.0)
        goal.pose.pose.orientation.w = math.cos(float(yaw) / 2.0)
        self._set_goal(x=float(x), y=float(y), yaw=float(yaw), status=1,
                       status_text="sending")
        future = self.client.send_goal_async(goal)
        future.add_done_callback(self._on_goal_response)
        return True, "目标已发送"

    def _on_goal_response(self, future: Any) -> None:
        try:
            handle = future.result()
        except Exception as exc:
            self._set_goal(status=-1, status_text="发送失败: " + str(exc))
            return
        if handle is None or not handle.accepted:
            self._set_goal(status=-1, status_text="目标被拒绝")
            return
        with self.lock:
            self._goal_handle = handle
            if self.goal is not None:
                self.goal["status"] = 2
                self.goal["status_text"] = "executing"
        result_future = handle.get_result_async()
        result_future.add_done_callback(self._on_goal_result)

    def _on_goal_result(self, future: Any) -> None:
        try:
            result = future.result()
            code = int(getattr(result, "status", 0))
        except Exception as exc:
            self._set_goal(status=-1, status_text="结果异常: " + str(exc))
            return
        with self.lock:
            self._goal_handle = None
            if self.goal is not None:
                self.goal["status"] = code
                self.goal["status_text"] = STATUS_TEXT.get(code, str(code))

    def cancel_goal(self) -> tuple[bool, str]:
        with self.lock:
            handle = self._goal_handle
            if handle is None:
                return False, "当前没有执行中的目标"
            if self.goal is not None:
                self.goal["status"] = 3
                self.goal["status_text"] = "canceling"
        handle.cancel_goal_async()
        return True, "已请求取消"

    def map_snapshot(self) -> Optional[dict]:
        with self.lock:
            return None if self.map_payload is None else dict(self.map_payload)

    def state_snapshot(self) -> dict:
        with self.lock:
            pose = self.pose
            local = None if self.local_costmap is None else dict(self.local_costmap)
            map_meta = None
            if self.map_payload is not None:
                map_meta = {
                    k: v for k, v in self.map_payload.items() if k != "data"
                }
            cloud_base = self.cloud_base
            cloud_total = self.cloud_total
            cloud_raw = self.cloud_raw_count
            goal = None if self.goal is None else dict(self.goal)
            out = {
                "stamp": time.time(),
                "odom_seen": self.odom_seen,
                "pose": {"x": pose[0], "y": pose[1], "yaw": pose[2]},
                "cmd": dict(self.cmd),
                "goal": goal,
                "plans": {
                    "global": list(self.global_plan),
                    "local": list(self.local_plan),
                },
                "obstacle_count": cloud_total,
                "obstacle_raw_count": cloud_raw,
                "cloud_sampled": int(len(cloud_base)),
                "map": map_meta,
                "costmap": local,
                "costmap_counts": dict(self.costmap_counts),
            }
        out["obstacles"] = base_to_world_xy(cloud_base, pose)
        return out

    def semantic_snapshot(self) -> dict:
        """语义 SLAM 图层快照（/api/semantic）；未启动 semantic_slam_node 时各字段为空。"""
        with self.lock:
            grid = self.semantic_grid
            counts = self.semantic_counts
            state = self.semantic_state
            landmarks = self.semantic_landmarks
            return {
                "stamp": time.time(),
                "grid": None if grid is None else dict(grid),
                "counts": dict(counts or {}),
                "state": None if state is None else dict(state),
                "landmarks": [dict(x) for x in (landmarks or [])],
            }


PAGE = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Nav2 Bench Viewer</title>
<style>
  * { box-sizing: border-box; }
  html, body { margin: 0; height: 100%; background: #0b1020; color: #e6edf7;
    font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", "Microsoft YaHei", sans-serif; }
  #app { display: flex; height: 100%; }
  #stage { flex: 1; position: relative; min-width: 0; }
  canvas { width: 100%; height: 100%; display: block; background: #0b1020; cursor: crosshair; }
  #side { width: 330px; padding: 14px; overflow-y: auto; background: #111a2e;
    border-left: 1px solid #24324f; }
  h1 { font-size: 17px; margin: 0 0 8px; }
  .row { display: flex; gap: 8px; align-items: center; margin: 6px 0; flex-wrap: wrap; }
  .card { background: #17233b; border: 1px solid #24324f; border-radius: 8px;
    padding: 10px; margin: 8px 0; font-size: 12px; line-height: 1.65; }
  .mono { font-family: ui-monospace, Menlo, Consolas, monospace; }
  .label { color: #8ea1c4; }
  button { background: #2c67d8; color: white; border: 0; border-radius: 6px;
    padding: 6px 10px; cursor: pointer; font-size: 12px; }
  button:hover { background: #3d7df0; }
  button.secondary { background: #33415e; }
  button.secondary:hover { background: #42557a; }
  button:disabled { background: #2a3448; color: #8291aa; cursor: default; }
  input { width: 72px; background: #0e1628; color: #e6edf7; border: 1px solid #2c3b59;
    border-radius: 5px; padding: 4px 6px; font-size: 12px; }
  #badge { display: inline-block; padding: 2px 7px; border-radius: 999px;
    background: #33415e; font-size: 11px; }
  .ok { color: #7ee2a8; } .warn { color: #ffd479; } .err { color: #ff8d8d; }
  #hint { position: absolute; left: 12px; bottom: 10px; font-size: 11px; color: #7890b5;
    background: rgba(11,16,32,.75); padding: 5px 8px; border-radius: 6px; }
  a { color: #7fb5ff; }
  @media (max-width: 900px) { #app { flex-direction: column; } #side { width: 100%; max-height: 48%; } }
</style>
</head>
<body>
<div id="app">
  <div id="stage"><canvas id="canvas"></canvas><div id="hint">蓝=全局路径 绿=局部路径 橙/红=局部代价地图 青=真实障碍点云 紫=目标 紫红格=语义栅格 彩点=语义路标</div></div>
  <div id="side">
    <h1>Nav2 Bench Viewer <span id="badge">waiting</span></h1>
    <div class="card">
      <div><span class="label">位姿 (map/odom):</span> <span id="poseText" class="mono">-</span></div>
      <div><span class="label">/cmd_vel:</span> <span id="cmdText" class="mono">-</span></div>
      <div><span class="label">目标:</span> <span id="goalText">-</span></div>
      <div><span class="label">障碍点云:</span> <span id="cloudText" class="mono">-</span></div>
      <div><span class="label">局部 costmap:</span> <span id="costText" class="mono">-</span></div>
      <div><span class="label">语义 SLAM:</span> <span id="semText" class="mono">-</span></div>
      <div><span class="label">map→odom:</span> <span id="semPoseText" class="mono">-</span></div>
      <div><span class="label">更新:</span> <span id="timeText" class="mono">-</span></div>
    </div>
    <div class="card">
      <div class="label">发送目标（map 坐标，米）</div>
      <div class="row">
        <span>x</span><input id="gx" value="1.0">
        <span>y</span><input id="gy" value="0.0">
        <span>yaw</span><input id="gyaw" value="0.0">
      </div>
      <div class="row">
        <button id="sendBtn">发送目标</button>
        <button id="cancelBtn" class="secondary">取消</button>
      </div>
      <div class="row">
        <button class="secondary" data-goal="1,0,0">预设 (1, 0)</button>
        <button class="secondary" data-goal="3,2,0">预设 (3, 2)</button>
      </div>
      <div id="msg" class="label"></div>
    </div>
    <div class="card">
      <div class="row">
        <button class="secondary" id="nearBtn">近景视图</button>
        <button class="secondary" id="mapBtn">全图视图</button>
      </div>
      <div class="label">图例：灰白=静态地图墙；暖色=局部代价地图（通胀/致命）；青色=真实感知障碍点；紫红格=语义栅格占据；彩色圆点=语义路标（实心=静态，半透明=暂定，灰叉=动态）；蓝线=全局规划；绿线=局部规划；紫色=目标；带朝向的圆=机器人位姿。</div>
    </div>
    <div class="card">
      <div><span class="label">静态地图:</span> <span id="mapText">-</span></div>
      <div><span class="label">节点:</span> <span id="netText">连接中...</span></div>
      <div><a href="http://" id="previewLink" target="_blank">打开 8080 实时双目预览</a></div>
      <div class="label">bench 使用 fake_base + 静态地图 + 零外参；不是真实底盘/AMCL/VIO。</div>
    </div>
  </div>
</div>
<script>
const canvas = document.getElementById('canvas');
const ctx = canvas.getContext('2d');
const S = {
  map: null, mapMeta: null, mapVersion: null,
  costmap: null, costmapData: null,
  semMeta: null, semData: null, semCounts: {}, semLandmarks: [], semState: null,
  pose: {x: 0, y: 0, yaw: 0},
  goal: null, plans: {global: [], local: []},
  obstacles: [], cmd: {linear: 0, angular: 0},
  counts: {}, trail: []
};
let viewMode = 'near';
let offMap = null, offMapVer = null;
let offCost = null, offCostVer = null;
let offSem = null, offSemVer = null;
let mapPixelsBuilt = false, costPixelsBuilt = false;
let lastW = 0, lastH = 0;
let pollBusy = false;

function b64ToInt8(s) {
  const bin = atob(s || '');
  const u = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) u[i] = bin.charCodeAt(i);
  return new Int8Array(u.buffer);
}
function quatYaw(q) {
  const x = q.x || 0, y = q.y || 0, z = q.z || 0, w = q.w === undefined ? 1 : q.w;
  return Math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z));
}
function nearBounds() { return {xmin: -1.5, xmax: 4.5, ymin: -2.5, ymax: 3.5}; }
function mapBounds() {
  if (!S.mapMeta) return nearBounds();
  const m = S.mapMeta;
  const w = m.width * m.resolution, h = m.height * m.resolution;
  return {xmin: m.origin_x, xmax: m.origin_x + w, ymin: m.origin_y, ymax: m.origin_y + h};
}
function currentBounds() { return viewMode === 'map' ? mapBounds() : nearBounds(); }
let V = {scale: 100, cx: 1.5, cy: 0.5, W: 800, H: 600};
function computeView() {
  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  const W = Math.max(1, Math.floor(rect.width)), H = Math.max(1, Math.floor(rect.height));
  if (W !== lastW || H !== lastH) {
    canvas.width = Math.floor(W * dpr);
    canvas.height = Math.floor(H * dpr);
    lastW = W; lastH = H;
  }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  const b = currentBounds();
  const scale = Math.min(W / (b.xmax - b.xmin), H / (b.ymax - b.ymin)) * 0.92;
  V = {scale: scale, cx: (b.xmin + b.xmax) / 2, cy: (b.ymin + b.ymax) / 2, W: W, H: H};
}
function wx(x) { return V.W / 2 + (x - V.cx) * V.scale; }
function wy(y) { return V.H / 2 - (y - V.cy) * V.scale; }
function drawMap() {
  if (!S.map || !S.mapMeta) return;
  const m = S.mapMeta;
  const mw = m.width, mh = m.height;
  if (!offMap || offMap.width !== mw || offMap.height !== mh) {
    offMap = document.createElement('canvas'); offMap.width = mw; offMap.height = mh;
    mapPixelsBuilt = false;
  }
  if (!mapPixelsBuilt || offMapVer !== S.mapVersion) {
    const ic = offMap.getContext('2d');
    const img = ic.createImageData(mw, mh);
    const a = img.data;
    for (let r = 0; r < mh; r++) {
      for (let c = 0; c < mw; c++) {
        const v = S.map[r * mw + c];
        let col;
        if (v < 0) col = [38, 47, 66, 140];
        else if (v === 0) col = [22, 38, 36, 150];
        else if (v >= 100) col = [205, 216, 232, 240];
        else col = [110, 125, 150, 180];
        const idx = ((mh - 1 - r) * mw + c) * 4;
        a[idx] = col[0]; a[idx + 1] = col[1]; a[idx + 2] = col[2]; a[idx + 3] = col[3];
      }
    }
    ic.putImageData(img, 0, 0);
    mapPixelsBuilt = true; offMapVer = S.mapVersion;
  }
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(offMap, wx(m.origin_x), wy(m.origin_y + mh * m.resolution),
                mw * m.resolution * V.scale, mh * m.resolution * V.scale);
}
function drawCostmap() {
  const m = S.costmap;
  if (!m || !S.costmapData) return;
  const mw = m.width, mh = m.height;
  if (!offCost || offCost.width !== mw || offCost.height !== mh) {
    offCost = document.createElement('canvas'); offCost.width = mw; offCost.height = mh;
    costPixelsBuilt = false;
  }
  if (!costPixelsBuilt || offCostVer !== m.version) {
    const ic = offCost.getContext('2d');
    const img = ic.createImageData(mw, mh);
    const a = img.data;
    for (let r = 0; r < mh; r++) {
      for (let c = 0; c < mw; c++) {
        const v = S.costmapData[r * mw + c];
        let col = [0, 0, 0, 0];
        if (v < 0) col = [70, 80, 110, 60];
        else if (v === 0) col = [0, 0, 0, 0];
        else if (v >= 100) col = [255, 62, 62, 230];
        else if (v >= 50) col = [255, 150, 40, 210];
        else col = [255, 224, 90, 120];
        const idx = ((mh - 1 - r) * mw + c) * 4;
        a[idx] = col[0]; a[idx + 1] = col[1]; a[idx + 2] = col[2]; a[idx + 3] = col[3];
      }
    }
    ic.putImageData(img, 0, 0);
    costPixelsBuilt = true; offCostVer = S.costmapData;
  }
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(offCost, wx(m.origin_x), wy(m.origin_y + mh * m.resolution),
                mw * m.resolution * V.scale, mh * m.resolution * V.scale);
}
function drawGrid() {
  ctx.strokeStyle = 'rgba(90,110,150,0.22)';
  ctx.lineWidth = 1;
  const b = currentBounds();
  for (let x = Math.ceil(b.xmin); x <= Math.floor(b.xmax); x++) {
    ctx.beginPath(); ctx.moveTo(wx(x), wy(b.ymin)); ctx.lineTo(wx(x), wy(b.ymax)); ctx.stroke();
  }
  for (let y = Math.ceil(b.ymin); y <= Math.floor(b.ymax); y++) {
    ctx.beginPath(); ctx.moveTo(wx(b.xmin), wy(y)); ctx.lineTo(wx(b.xmax), wy(y)); ctx.stroke();
  }
}
function drawPolyline(pts, color, width) {
  if (!pts || pts.length < 2) return;
  ctx.strokeStyle = color; ctx.lineWidth = width; ctx.lineJoin = 'round'; ctx.lineCap = 'round';
  ctx.beginPath();
  ctx.moveTo(wx(pts[0][0]), wy(pts[0][1]));
  for (let i = 1; i < pts.length; i++) ctx.lineTo(wx(pts[i][0]), wy(pts[i][1]));
  ctx.stroke();
}
function drawObstacles() {
  if (!S.obstacles || !S.obstacles.length) return;
  ctx.fillStyle = 'rgba(70, 235, 235, 0.9)';
  for (let i = 0; i < S.obstacles.length; i++) {
    const p = S.obstacles[i];
    ctx.fillRect(wx(p[0]) - 1.4, wy(p[1]) - 1.4, 2.8, 2.8);
  }
}
function drawSemantic() {
  const m = S.semMeta;
  if (!m || !S.semData) return;
  const mw = m.width, mh = m.height;
  if (!offSem || offSem.width !== mw || offSem.height !== mh) {
    offSem = document.createElement('canvas'); offSem.width = mw; offSem.height = mh;
    offSemVer = null;
  }
  if (offSemVer !== S.semData) {
    const ic = offSem.getContext('2d');
    const img = ic.createImageData(mw, mh);
    const a = img.data;
    for (let r = 0; r < mh; r++) {
      for (let c = 0; c < mw; c++) {
        const v = S.semData[r * mw + c];
        let col = [0, 0, 0, 0];
        if (v >= 100) col = [200, 120, 255, 200];
        else if (v === 0) col = [120, 200, 160, 24];
        const idx = ((mh - 1 - r) * mw + c) * 4;
        a[idx] = col[0]; a[idx + 1] = col[1]; a[idx + 2] = col[2]; a[idx + 3] = col[3];
      }
    }
    ic.putImageData(img, 0, 0);
    offSemVer = S.semData;
  }
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(offSem, wx(m.origin_x), wy(m.origin_y + mh * m.resolution),
                mw * m.resolution * V.scale, mh * m.resolution * V.scale);
}
const CLASS_COLORS = ['#ffd479', '#7ee2a8', '#7fb5ff', '#ff9bd2', '#ffa66b', '#b6a0ff', '#8ee6e6'];
function classColor(name) {
  let h = 0;
  for (let i = 0; i < name.length; i++) h = (h * 31 + name.charCodeAt(i)) >>> 0;
  return CLASS_COLORS[h % CLASS_COLORS.length];
}
function drawLandmarks() {
  if (!S.semLandmarks || !S.semLandmarks.length) return;
  ctx.font = '11px ui-monospace, Menlo, monospace';
  for (let i = 0; i < S.semLandmarks.length; i++) {
    const lm = S.semLandmarks[i];
    const px = wx(lm.x), py = wy(lm.y);
    if (lm.status === 'dynamic') {
      ctx.strokeStyle = 'rgba(150,160,180,0.85)'; ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.moveTo(px - 4, py - 4); ctx.lineTo(px + 4, py + 4);
      ctx.moveTo(px + 4, py - 4); ctx.lineTo(px - 4, py + 4); ctx.stroke();
      continue;
    }
    const cname = lm['class'] || 'object';
    const col = classColor(cname);
    ctx.globalAlpha = lm.status === 'static' ? 1.0 : 0.55;
    ctx.fillStyle = col;
    ctx.beginPath(); ctx.arc(px, py, lm.status === 'static' ? 4.5 : 3.0, 0, Math.PI * 2); ctx.fill();
    ctx.strokeStyle = '#0b1020'; ctx.lineWidth = 1; ctx.stroke();
    ctx.fillStyle = col;
    ctx.fillText(cname + '#' + lm.id, px + 7, py - 6);
    ctx.globalAlpha = 1.0;
  }
}
function drawGoal() {
  if (!S.goal) return;
  const g = S.goal;
  const px = wx(g.x), py = wy(g.y);
  ctx.strokeStyle = '#d38cff'; ctx.fillStyle = 'rgba(211,140,255,0.25)';
  ctx.lineWidth = 2;
  ctx.beginPath(); ctx.arc(px, py, 9, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
  ctx.beginPath(); ctx.moveTo(px - 13, py); ctx.lineTo(px + 13, py);
  ctx.moveTo(px, py - 13); ctx.lineTo(px, py + 13); ctx.stroke();
}
function drawTrail() {
  if (S.trail.length < 2) return;
  ctx.strokeStyle = 'rgba(120, 170, 255, 0.45)'; ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.moveTo(wx(S.trail[0][0]), wy(S.trail[0][1]));
  for (let i = 1; i < S.trail.length; i++) ctx.lineTo(wx(S.trail[i][0]), wy(S.trail[i][1]));
  ctx.stroke();
}
function drawRobot() {
  const p = S.pose;
  const px = wx(p.x), py = wy(p.y);
  ctx.strokeStyle = 'rgba(120, 180, 255, 0.55)'; ctx.fillStyle = 'rgba(90, 150, 255, 0.12)';
  ctx.lineWidth = 1.5;
  ctx.beginPath(); ctx.arc(px, py, 0.22 * V.scale, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
  ctx.save();
  ctx.translate(px, py);
  ctx.rotate(-p.yaw);
  ctx.fillStyle = '#6fb1ff';
  ctx.beginPath(); ctx.moveTo(11, 0); ctx.lineTo(-7, 6); ctx.lineTo(-4, 0); ctx.lineTo(-7, -6);
  ctx.closePath(); ctx.fill();
  ctx.restore();
}
function draw() {
  computeView();
  ctx.clearRect(0, 0, V.W, V.H);
  ctx.fillStyle = '#0b1020'; ctx.fillRect(0, 0, V.W, V.H);
  drawGrid();
  drawMap();
  drawSemantic();
  drawCostmap();
  drawTrail();
  drawPolyline(S.plans.global, '#6ad7ff', 3);
  drawPolyline(S.plans.local, '#8cff8c', 2);
  drawObstacles();
  drawLandmarks();
  drawGoal();
  drawRobot();
  const b = currentBounds();
  ctx.fillStyle = '#8ea1c4';
  ctx.font = '12px ui-monospace, Menlo, monospace';
  ctx.fillText('x: ' + b.xmin.toFixed(1) + ' .. ' + b.xmax.toFixed(1) + ' m   y: ' + b.ymin.toFixed(1) + ' .. ' + b.ymax.toFixed(1) + ' m', 12, 20);
}
function setMsg(t, cls) {
  const el = document.getElementById('msg');
  el.textContent = t || '';
  el.className = 'label ' + (cls || '');
}
function applyState(s) {
  if (s.map) {
    S.mapMeta = s.map;
    if (S.mapMeta.version && S.mapMeta.version !== S.mapVersion) S.mapVersion = S.mapMeta.version;
  }
  if (s.costmap) {
    if (!S.costmap || s.costmap.data !== S.costmap.data) {
      S.costmap = s.costmap;
      S.costmapData = b64ToInt8(s.costmap.data);
      costPixelsBuilt = false;
    }
    S.counts = s.costmap_counts || {};
  }
  if (s.pose) {
    const prev = S.pose;
    if (s.odom_seen) {
      if (Math.hypot(s.pose.x - prev.x, s.pose.y - prev.y) > 2.0) S.trail = [];
      S.pose = s.pose;
      if (!S.trail.length || Math.hypot(s.pose.x - S.trail[S.trail.length-1][0], s.pose.y - S.trail[S.trail.length-1][1]) > 0.015) {
        S.trail.push([s.pose.x, s.pose.y]);
        if (S.trail.length > 900) S.trail.shift();
      }
    }
  }
  S.cmd = s.cmd || S.cmd;
  S.goal = s.goal;
  S.plans = s.plans || S.plans;
  S.obstacles = s.obstacles || [];
  document.getElementById('poseText').textContent =
    s.pose.x.toFixed(3) + ', ' + s.pose.y.toFixed(3) + '  yaw ' + (s.pose.yaw * 180 / Math.PI).toFixed(1) + ' deg';
  document.getElementById('cmdText').textContent =
    'v=' + S.cmd.linear.toFixed(2) + ' m/s  w=' + S.cmd.angular.toFixed(2) + ' rad/s';
  if (S.goal) {
    document.getElementById('goalText').textContent =
      '(' + S.goal.x.toFixed(2) + ', ' + S.goal.y.toFixed(2) + ')  ' + S.goal.status_text + ' [' + S.goal.status + ']';
    document.getElementById('goalText').className = S.goal.status === 4 ? 'ok' : (S.goal.status < 0 ? 'err' : 'warn');
  } else {
    document.getElementById('goalText').textContent = 'none';
    document.getElementById('goalText').className = '';
  }
  document.getElementById('cloudText').textContent =
    (s.obstacle_count || 0) + ' pts (display ' + (s.cloud_sampled || 0) + ')';
  const c = s.costmap_counts || {};
  document.getElementById('costText').textContent = s.costmap ?
    ('size ' + s.costmap.width + 'x' + s.costmap.height + '  lethal ' + (c.lethal || 0) +
     '  inflated ' + (c.inflated || 0) + '  free ' + (c.free || 0) + '  unknown ' + (c.unknown || 0)) : '-';
  document.getElementById('timeText').textContent = new Date().toLocaleTimeString();
  if (s.map) {
    document.getElementById('mapText').textContent =
      s.map.width + 'x' + s.map.height + ' @ ' + s.map.resolution + 'm (' + s.map.frame_id + ')';
  }
  const badge = document.getElementById('badge');
  badge.textContent = s.odom_seen ? 'live' : 'no odom';
  badge.className = s.odom_seen ? 'ok' : 'warn';
  draw();
}
async function fetchMap() {
  try {
    const r = await fetch('/api/map', {cache: 'no-store'});
    if (!r.ok) return;
    const m = await r.json();
    if (!m || !m.data) return;
    S.mapMeta = m;
    S.map = b64ToInt8(m.data);
    S.mapVersion = m.version || Date.now();
    mapPixelsBuilt = false;
  } catch (e) { }
}
function applySemantic(sem) {
  if (!sem) return;
  if (sem.grid && sem.grid.data) {
    if (!S.semMeta || sem.grid.data !== S.semMeta.data) {
      S.semMeta = sem.grid;
      S.semData = b64ToInt8(sem.grid.data);
    }
  }
  S.semCounts = sem.counts || {};
  S.semLandmarks = Array.isArray(sem.landmarks) ? sem.landmarks : [];
  S.semState = sem.state || null;
  const st = S.semState || {};
  const lm = st.landmarks || {};
  const c = S.semCounts || {};
  let line = '-';
  if (S.semMeta || S.semState) {
    line = '静态 ' + (lm.static || 0) + ' / 暂定 ' + (lm.tentative || 0) + ' / 动态 ' + (lm.dynamic || 0) +
      ' · 栅格 ' + (S.semMeta ? S.semMeta.width + 'x' + S.semMeta.height : '-') +
      ' 占据 ' + (c.occupied || 0) + ' 空闲 ' + (c.free || 0);
  }
  document.getElementById('semText').textContent = line;
  const m2o = st.map_to_odom;
  document.getElementById('semPoseText').textContent = m2o ?
    ('x ' + Number(m2o.x).toFixed(3) + ' y ' + Number(m2o.y).toFixed(3) +
     ' yaw ' + (Number(m2o.yaw) * 180 / Math.PI).toFixed(1) + ' deg') : '-';
  draw();
}
let semBusy = false;
async function fetchSemantic() {
  if (semBusy) return;
  semBusy = true;
  try {
    const r = await fetch('/api/semantic', {cache: 'no-store'});
    if (r.ok) applySemantic(await r.json());
  } catch (e) { } finally { semBusy = false; }
}
async function poll() {
  if (pollBusy) return;
  pollBusy = true;
  try {
    const r = await fetch('/api/state', {cache: 'no-store'});
    if (!r.ok) throw new Error('http ' + r.status);
    const s = await r.json();
    applyState(s);
    document.getElementById('netText').textContent = 'HTTP 正常';
    document.getElementById('netText').className = 'ok';
  } catch (e) {
    document.getElementById('netText').textContent = '连接断开: ' + e.message;
    document.getElementById('netText').className = 'err';
  } finally {
    pollBusy = false;
  }
}
async function postJson(url, body) {
  const r = await fetch(url, {method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(body || {})});
  const data = await r.json().catch(function(){ return {}; });
  return {ok: r.ok, data: data};
}
async function sendGoal(x, y, yaw) {
  const res = await postJson('/api/goal', {x: x, y: y, yaw: yaw});
  setMsg(res.data.message || (res.ok ? '已发送' : '发送失败'), res.ok ? 'ok' : 'err');
  if (res.ok) poll();
}
document.getElementById('sendBtn').onclick = function() {
  const x = parseFloat(document.getElementById('gx').value);
  const y = parseFloat(document.getElementById('gy').value);
  const yaw = parseFloat(document.getElementById('gyaw').value);
  sendGoal(x, y, yaw);
};
document.getElementById('cancelBtn').onclick = async function() {
  const res = await postJson('/api/cancel', {});
  setMsg(res.data.message || '', res.ok ? 'ok' : 'warn');
};
document.querySelectorAll('[data-goal]').forEach(function(btn) {
  btn.onclick = function() {
    const parts = btn.getAttribute('data-goal').split(',');
    document.getElementById('gx').value = parts[0];
    document.getElementById('gy').value = parts[1];
    document.getElementById('gyaw').value = parts[2];
    sendGoal(parseFloat(parts[0]), parseFloat(parts[1]), parseFloat(parts[2]));
  };
});
document.getElementById('nearBtn').onclick = function() { viewMode = 'near'; draw(); };
document.getElementById('mapBtn').onclick = function() { viewMode = 'map'; draw(); };
document.getElementById('previewLink').href = 'http://' + window.location.hostname + ':8080';
window.addEventListener('resize', draw);
fetchMap();
setInterval(fetchMap, 3000);
fetchSemantic();
setInterval(fetchSemantic, 250);
setInterval(poll, 100);
poll();
</script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    server_version = "Nav2Viewer/1.0"
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args: Any) -> None:
        return

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(body)
        except BrokenPipeError:
            pass

    def _send_json(self, code: int, obj: Any) -> None:
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self._send(code, body, "application/json; charset=utf-8")

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        viewer = self.server.viewer
        if path in ("/", "/index.html"):
            self._send(200, PAGE.encode("utf-8"), "text/html; charset=utf-8")
        elif path == "/api/state":
            self._send_json(200, viewer.state_snapshot())
        elif path == "/api/map":
            payload = viewer.map_snapshot()
            if payload is None:
                self._send_json(503, {"error": "map 尚未收到"})
            else:
                self._send_json(200, payload)
        elif path == "/api/semantic":
            self._send_json(200, viewer.semantic_snapshot())
        else:
            self._send_json(404, {"error": "not found"})

    def _read_json(self) -> Optional[dict]:
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        if length <= 0 or length > 65536:
            return None
        body = self.rfile.read(length)
        try:
            data = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return None
        return data if isinstance(data, dict) else None

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        viewer = self.server.viewer
        if path == "/api/goal":
            data = self._read_json()
            if data is None:
                self._send_json(400, {"ok": False, "message": "JSON 无效"})
                return
            try:
                x = float(data.get("x"))
                y = float(data.get("y", 0.0))
                yaw = float(data.get("yaw", 0.0))
            except (TypeError, ValueError):
                self._send_json(400, {"ok": False, "message": "x/y/yaw 必须是数字"})
                return
            if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(yaw)):
                self._send_json(400, {"ok": False, "message": "x/y/yaw 必须是有限数"})
                return
            ok, msg = viewer.request_goal(x, y, yaw)
            self._send_json(200 if ok else 503, {"ok": ok, "message": msg})
        elif path == "/api/cancel":
            ok, msg = viewer.cancel_goal()
            self._send_json(200 if ok else 400, {"ok": ok, "message": msg})
        else:
            self._send_json(404, {"error": "not found"})


def parse_args(argv: Optional[list] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Nav2 bench 浏览器可视化")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    args = ap.parse_args(argv)
    if not args.host.strip():
        ap.error("--host 不能为空")
    if not (1 <= args.port <= 65535):
        ap.error("--port 必须在 1..65535")
    return args


def main(argv: Optional[list] = None) -> int:
    args = parse_args(argv)
    try:
        import rclpy
        from rclpy.executors import MultiThreadedExecutor
        from rclpy.node import Node
    except ImportError as exc:
        print(f"需要 ROS 2 rclpy: {exc}", file=sys.stderr)
        return 2
    rclpy.init()
    node = None
    executor = None
    server = None
    try:
        node = Node("nav2_viewer")
        viewer = Nav2Viewer(node)
        executor = MultiThreadedExecutor(num_threads=2)
        executor.add_node(node)
        spin_thread = threading.Thread(target=executor.spin, name="ros-spin", daemon=True)
        spin_thread.start()
        server = ThreadingHTTPServer((args.host, args.port), Handler)
        server.daemon_threads = True
        server.viewer = viewer
        display_host = "127.0.0.1" if args.host == "0.0.0.0" else args.host
        print(f"[nav2_viewer] http://{display_host}:{args.port}  (bind {args.host}:{args.port})",
              flush=True)
        server.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        pass
    finally:
        if server is not None:
            server.server_close()
        if executor is not None:
            try:
                executor.shutdown()
            except Exception:
                pass
        if node is not None:
            try:
                node.destroy_node()
            except Exception:
                pass
        try:
            rclpy.try_shutdown()
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
