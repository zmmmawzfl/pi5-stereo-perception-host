"""bench 用假底盘：订阅 /cmd_vel，发布 /odom 和 odom->base_link TF。

这不是电机驱动；它只让 Nav2 在没有底盘时能完成规划-控制-里程计闭环。
真实底盘接入时替换本节点，保留同样的 /cmd_vel、/odom 和 TF 契约。
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from typing import Optional

from pc.ros2.base_model import Pose2D, clamp_twist, integrate, watchdog_stale, wrap_angle

# 调度卡顿（GC/CPU 抢占）时单次积分最多按该时长计，避免里程计瞬间跳变。
MAX_TICK_DT = 0.1


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="假底盘：/cmd_vel -> /odom + TF")
    ap.add_argument("--cmd-topic", default="/cmd_vel")
    ap.add_argument("--odom-topic", default="/odom")
    ap.add_argument("--odom-frame", default="odom")
    ap.add_argument("--base-frame", default="base_link")
    ap.add_argument("--rate", type=float, default=30.0, help="里程计/TF 发布频率 Hz")
    ap.add_argument("--cmd-timeout", type=float, default=0.6,
                    help="超过该秒数没有 /cmd_vel 就停车；0=关闭看门狗")
    ap.add_argument("--max-linear", type=float, default=0.6)
    ap.add_argument("--max-angular", type=float, default=1.5)
    ap.add_argument("--start-x", type=float, default=0.0)
    ap.add_argument("--start-y", type=float, default=0.0)
    ap.add_argument("--start-yaw", type=float, default=0.0)
    args = ap.parse_args(argv)
    if not math.isfinite(args.rate) or args.rate <= 0.0:
        ap.error("--rate 必须是有限正数")
    if not math.isfinite(args.cmd_timeout) or args.cmd_timeout < 0.0:
        ap.error("--cmd-timeout 必须是有限非负数（0=关闭看门狗）")
    for name in ("max_linear", "max_angular"):
        value = getattr(args, name)
        if not math.isfinite(value) or value < 0.0:
            ap.error(f"--{name.replace('_', '-')} 必须是有限非负数")
    for name in ("start_x", "start_y", "start_yaw"):
        if not math.isfinite(getattr(args, name)):
            ap.error(f"--{name.replace('_', '-')} 必须是有限数")
    return args


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    try:
        import rclpy
        from geometry_msgs.msg import TransformStamped, Twist
        from nav_msgs.msg import Odometry
        from rclpy.executors import ExternalShutdownException
        from rclpy.node import Node
        from tf2_ros import TransformBroadcaster
    except ImportError as exc:
        print(f"需要 ROS 2/rclpy: {exc}", file=sys.stderr)
        return 2

    rclpy.init(args=None)
    node = Node("fake_base")
    pub = node.create_publisher(Odometry, args.odom_topic, 20)
    broadcaster = TransformBroadcaster(node)
    pose = Pose2D(args.start_x, args.start_y, args.start_yaw)
    command = [0.0, 0.0]
    last_cmd: Optional[float] = None
    last_tick = time.monotonic()
    period = 1.0 / args.rate

    def on_cmd(msg: Twist) -> None:
        nonlocal last_cmd
        linear = float(msg.linear.x)
        angular = float(msg.angular.z)
        if not (math.isfinite(linear) and math.isfinite(angular)):
            # NaN/inf 可能来自上游异常或恶意节点：拒绝并立即停车，而不是夹成满速。
            command[0] = command[1] = 0.0
            last_cmd = time.monotonic()
            node.get_logger().warn("收到非有限速度指令，已忽略并停车")
            return
        command[0] = linear
        command[1] = angular
        last_cmd = time.monotonic()

    node.create_subscription(Twist, args.cmd_topic, on_cmd, 10)

    def publish(linear: float, angular: float) -> None:
        stamp = node.get_clock().now().to_msg()
        yaw = wrap_angle(pose.yaw)
        odom = Odometry()
        odom.header.stamp = stamp
        odom.header.frame_id = args.odom_frame
        odom.child_frame_id = args.base_frame
        odom.pose.pose.position.x = pose.x
        odom.pose.pose.position.y = pose.y
        odom.pose.pose.position.z = 0.0
        odom.pose.pose.orientation.z = math.sin(yaw / 2.0)
        odom.pose.pose.orientation.w = math.cos(yaw / 2.0)
        odom.twist.twist.linear.x = linear
        odom.twist.twist.angular.z = angular
        pub.publish(odom)

        tf = TransformStamped()
        tf.header.stamp = stamp
        tf.header.frame_id = args.odom_frame
        tf.child_frame_id = args.base_frame
        tf.transform.translation.x = pose.x
        tf.transform.translation.y = pose.y
        tf.transform.translation.z = 0.0
        tf.transform.rotation.z = math.sin(yaw / 2.0)
        tf.transform.rotation.w = math.cos(yaw / 2.0)
        broadcaster.sendTransform(tf)

    def tick() -> None:
        nonlocal last_tick, pose
        now = time.monotonic()
        dt = now - last_tick
        last_tick = now
        if dt > MAX_TICK_DT:
            dt = MAX_TICK_DT
        linear, angular = command
        if watchdog_stale(now, last_cmd, args.cmd_timeout):
            linear = angular = 0.0
        linear, angular = clamp_twist(linear, angular, args.max_linear, args.max_angular)
        pose = integrate(pose, linear, angular, dt)
        publish(linear, angular)

    node.create_timer(period, tick)
    try:
        use_sim_time = bool(node.get_parameter("use_sim_time").value)
    except Exception:
        use_sim_time = False
    if use_sim_time:
        node.get_logger().warn(
            "use_sim_time=true：fake_base 的积分/看门狗仍用 wall clock，"
            "只有消息时间戳用 ROS 时钟；bench 请保持 use_sim_time=false"
        )
    node.get_logger().info(
        f"fake base: {args.cmd_topic} -> {args.odom_topic}, "
        f"{args.odom_frame}->{args.base_frame}, {args.rate:.0f} Hz"
    )
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        try:
            publish(0.0, 0.0)  # 退出前发布零速快照，避免最后一条 /odom 仍带旧速度
        except Exception:
            pass
        node.destroy_node()
        rclpy.try_shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
