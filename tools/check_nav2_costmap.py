"""检查真实感知点云是否进入 Nav2 局部代价地图。

bench 验收工具：同时看 /stereo/obstacle_points 与 local_costmap/costmap，
打印点云数量、范围，以及代价地图里 free/unknown/lethal/inscribed/inflated
计数和占用格世界坐标范围。默认只诊断；加 --expect-occupied 时若没有点云
或没有占用格则返回非零。
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from typing import Optional

import numpy as np


def summarize_cloud(msg) -> dict:
    """统计 PointCloud2 原始坐标系下的点数与 x/y/z 范围。"""
    offsets = {f.name: f.offset for f in msg.fields}
    raw = np.frombuffer(bytes(msg.data), dtype=np.uint8)
    out = {
        "frame": msg.header.frame_id,
        "points": 0,
        "fields": [f.name for f in msg.fields],
    }
    if msg.point_step <= 0 or raw.size == 0:
        return out
    for key in ("x", "y", "z"):
        if key not in offsets:
            raise ValueError(f"点云缺少字段 {key}: {sorted(offsets)}")
        if offsets[key] + 4 > msg.point_step:
            raise ValueError(
                f"点云字段 {key} 偏移 {offsets[key]} 超出 point_step={msg.point_step}"
            )
    if raw.size % msg.point_step != 0:
        raise ValueError(
            f"点云数据长度 {raw.size} 不是 point_step={msg.point_step} 的整数倍"
        )
    pts = raw.reshape(-1, msg.point_step)
    # PointCloud2 的 is_bigendian 描述的是数据源字节序；直接 view float32 只在本机
    # 字节序一致时正确，跨端（常见为 little-endian 的 x86/ARM 采集）显式指定 dtype。
    dt = np.dtype(">f4") if getattr(msg, "is_bigendian", False) else np.dtype("<f4")
    x = pts[:, offsets["x"]:offsets["x"] + 4].copy().view(dt).astype(np.float32).ravel()
    y = pts[:, offsets["y"]:offsets["y"] + 4].copy().view(dt).astype(np.float32).ravel()
    z = pts[:, offsets["z"]:offsets["z"] + 4].copy().view(dt).astype(np.float32).ravel()
    finite = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    out["points"] = int(finite.sum())
    if out["points"]:
        out["x"] = (float(x[finite].min()), float(x[finite].max()))
        out["y"] = (float(y[finite].min()), float(y[finite].max()))
        out["z"] = (float(z[finite].min()), float(z[finite].max()))
    return out


def summarize_costmap(msg) -> dict:
    """统计 OccupancyGrid 占用计数与 occ>=50 格子的世界坐标范围。"""
    info = msg.info
    w, h, res = int(info.width), int(info.height), float(info.resolution)
    if w <= 0 or h <= 0:
        raise ValueError(f"代价地图尺寸非法: {w}x{h}")
    if not math.isfinite(res) or res <= 0:
        raise ValueError(f"代价地图分辨率非法: {res!r}")
    if len(msg.data) != w * h:
        raise ValueError(f"代价地图数据长度 {len(msg.data)} != {w}*{h}")
    arr = np.array(msg.data, dtype=np.int16).reshape(h, w)
    out = {
        "frame": msg.header.frame_id,
        "width": w,
        "height": h,
        "resolution": res,
        "origin": (float(info.origin.position.x), float(info.origin.position.y)),
        "yaw": 2.0 * math.atan2(float(info.origin.orientation.z),
                                float(info.origin.orientation.w)),
        "free": int((arr == 0).sum()),
        "unknown": int((arr < 0).sum()),
        "lethal": int((arr == 100).sum()),
        "inscribed": int((arr == 99).sum()),
        "inflated": int(((arr > 0) & (arr < 99)).sum()),
    }
    occ = np.argwhere(arr >= 50)
    out["occupied"] = int(occ.shape[0])
    if occ.size:
        yy, xx = occ[:, 0], occ[:, 1]
        lx = (xx + 0.5) * res
        ly = (yy + 0.5) * res
        yaw = out["yaw"]
        c, s = math.cos(yaw), math.sin(yaw)
        ox, oy = out["origin"]
        wx = ox + c * lx - s * ly
        wy = oy + s * lx + c * ly
        out["x"] = (float(wx.min()), float(wx.max()))
        out["y"] = (float(wy.min()), float(wy.max()))
    return out


def format_report(cloud: Optional[dict], grid: Optional[dict]) -> str:
    lines = []
    if cloud is None:
        lines.append("CLOUD: none")
    elif cloud["points"] == 0:
        lines.append(f"CLOUD frame={cloud['frame']} n=0")
    else:
        lines.append(
            f"CLOUD frame={cloud['frame']} n={cloud['points']} "
            f"x=[{cloud['x'][0]:.2f},{cloud['x'][1]:.2f}] "
            f"y=[{cloud['y'][0]:.2f},{cloud['y'][1]:.2f}] "
            f"z=[{cloud['z'][0]:.2f},{cloud['z'][1]:.2f}]"
        )
    if grid is None:
        lines.append("GRID: none")
    else:
        lines.append(
            f"GRID frame={grid['frame']} {grid['width']}x{grid['height']} "
            f"res={grid['resolution']:.3f} "
            f"origin=({grid['origin'][0]:.2f},{grid['origin'][1]:.2f}) "
            f"yaw={grid['yaw']:.3f}"
        )
        lines.append(
            f"GRID counts free={grid['free']} unknown={grid['unknown']} "
            f"lethal={grid['lethal']} inscribed={grid['inscribed']} "
            f"inflated={grid['inflated']}"
        )
        if grid["occupied"]:
            lines.append(
                f"GRID occ>=50 cells={grid['occupied']} "
                f"x=[{grid['x'][0]:.2f},{grid['x'][1]:.2f}] "
                f"y=[{grid['y'][0]:.2f},{grid['y'][1]:.2f}]"
            )
        else:
            lines.append("GRID occ>=50 cells=0")
    return "\n".join(lines)


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="检查感知点云是否进入 Nav2 局部代价地图")
    ap.add_argument("--cloud-topic", default="/stereo/obstacle_points")
    ap.add_argument("--costmap-topic", default="/local_costmap/costmap")
    ap.add_argument("--duration", type=float, default=8.0, help="采样秒数")
    ap.add_argument("--expect-occupied", action="store_true",
                    help="没有点云或没有 occ>=50 格时返回 5")
    args = ap.parse_args(argv)
    if not math.isfinite(args.duration) or args.duration <= 0:
        ap.error(f"--duration 必须是有限正数，收到 {args.duration!r}")
    if not args.cloud_topic.strip() or not args.costmap_topic.strip():
        ap.error("--cloud-topic/--costmap-topic 不能为空")
    return args


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    try:
        import rclpy
        from nav_msgs.msg import OccupancyGrid
        from rclpy.node import Node
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import PointCloud2
    except ImportError as exc:
        print(f"需要 ROS 2/rclpy: {exc}", file=sys.stderr)
        return 2

    rclpy.init()
    node = None
    cloud_msg = None
    grid_msg = None

    def on_cloud(msg):
        nonlocal cloud_msg
        cloud_msg = msg

    def on_grid(msg):
        nonlocal grid_msg
        grid_msg = msg

    try:
        node = Node("nav2_costmap_check")
        node.create_subscription(PointCloud2, args.cloud_topic, on_cloud,
                                 qos_profile_sensor_data)
        node.create_subscription(OccupancyGrid, args.costmap_topic, on_grid, 1)
        # 用单调时钟计采样时长：ROS 时钟可能是仿真时间（/clock 暂停/跳变时
        # 用节点时钟做 deadline 会挂住或提前结束）。
        deadline = time.monotonic() + args.duration
        while rclpy.ok():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            rclpy.spin_once(node, timeout_sec=min(0.2, remaining))
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        try:
            rclpy.try_shutdown()
        except Exception:
            pass

    try:
        cloud = summarize_cloud(cloud_msg) if cloud_msg is not None else None
        grid = summarize_costmap(grid_msg) if grid_msg is not None else None
    except (KeyError, ValueError, TypeError) as exc:
        print(f"消息解析失败: {exc}", file=sys.stderr)
        return 2
    print(format_report(cloud, grid))
    if args.expect_occupied:
        if cloud is None or cloud["points"] == 0:
            return 5
        if grid is None or grid["occupied"] == 0:
            return 5
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
