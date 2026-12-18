"""把 Nav2 的 /cmd_vel 通过 ZMQ PUSH 发给 Pi 的 PULL 接收端。

Host 端只做发送、限幅和断线保护；Pi 端由 pi.tools.cmd_vel_sink 接收并做看门狗。
没有底盘时和 pc.ros2.fake_base 同时运行，一个负责 bench 运动，一个验证回传链路。
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from typing import Optional

from pc.ros2.base_model import clamp_twist
from pc.ros2.cmd_protocol import encode_cmd


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Host /cmd_vel -> Pi ZMQ")
    ap.add_argument("--topic", default="/cmd_vel")
    ap.add_argument("--endpoint", default="tcp://127.0.0.1:5560",
                    help="Pi 的 PULL 地址，例如 tcp://10.42.0.102:5560")
    ap.add_argument("--max-linear", type=float, default=0.6)
    ap.add_argument("--max-angular", type=float, default=1.5)
    ap.add_argument("--dry-run", action="store_true", help="只打印，不建 ZMQ")
    args = ap.parse_args(argv)
    for name in ("max_linear", "max_angular"):
        value = getattr(args, name)
        if not math.isfinite(value) or value < 0.0:
            ap.error(f"--{name.replace('_', '-')} 必须是有限非负数")
    if not args.dry_run and not args.endpoint.strip():
        ap.error("--endpoint 不能为空")
    return args


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    try:
        import rclpy
        from geometry_msgs.msg import Twist
        from rclpy.executors import ExternalShutdownException
        from rclpy.node import Node
    except ImportError as exc:
        print(f"需要 ROS 2/rclpy: {exc}", file=sys.stderr)
        return 2
    if not args.dry_run:
        try:
            import zmq
        except ImportError as exc:
            print(f"需要 pyzmq: {exc}", file=sys.stderr)
            return 2

    rclpy.init(args=None)
    node = Node("cmd_vel_bridge")
    seq = 0
    sent = 0
    dropped = 0
    last_log = time.monotonic()
    socket = None
    if not args.dry_run:
        context = zmq.Context.instance()
        socket = context.socket(zmq.PUSH)
        socket.setsockopt(zmq.SNDHWM, 1)
        socket.setsockopt(zmq.SNDTIMEO, 10)
        # LINGER 只影响 close：给退出时的零速帧留出发送窗口（发送本身仍是 10ms 超时）。
        socket.setsockopt(zmq.LINGER, 300)
        socket.connect(args.endpoint)

    def on_cmd(msg: Twist) -> None:
        nonlocal seq, sent, dropped, last_log
        linear, angular = clamp_twist(msg.linear.x, msg.angular.z,
                                      args.max_linear, args.max_angular)
        seq += 1
        payload = encode_cmd(linear, angular, seq=seq)
        if args.dry_run:
            sent += 1
        else:
            try:
                socket.send(payload)
                sent += 1
            except zmq.ZMQError:
                dropped += 1
        now = time.monotonic()
        if now - last_log >= 5.0:
            node.get_logger().info(
                f"cmd_vel bridge: sent={sent} dropped={dropped} last=({linear:.2f},{angular:.2f})"
            )
            last_log = now

    node.create_subscription(Twist, args.topic, on_cmd, 10)
    node.get_logger().info(
        f"cmd_vel bridge: {args.topic} -> {args.endpoint}"
        + (" (dry-run)" if args.dry_run else "")
    )
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        stop_sent = False
        if socket is not None:
            try:
                socket.send(encode_cmd(0.0, 0.0, seq=seq + 1), flags=0)
                stop_sent = True
            except Exception:
                pass
            # close() 按 LINGER=300 等待排队消息（含零速帧）发出；不要用 close(0) 丢弃。
            socket.close()
        if not args.dry_run and not stop_sent:
            print(
                "cmd_vel bridge: 退出零速帧发送失败（Pi 不可达或队列满），"
                "请确认 Pi 侧 cmd_vel_sink 看门狗已启用",
                file=sys.stderr,
            )
        node.destroy_node()
        rclpy.try_shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
