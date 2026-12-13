"""向 Nav2 的 navigate_to_pose 发一个目标，并统计 /cmd_vel、/odom。

用于 bench 闭环验收；没有真实底盘时配合 pc.ros2.fake_base 使用。
"""
from __future__ import annotations

import argparse
import math
import sys
from typing import Optional


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="发送 Nav2 NavigateToPose 目标")
    ap.add_argument("x", type=float)
    ap.add_argument("y", type=float)
    ap.add_argument("--yaw", type=float, default=0.0, help="目标朝向 radians")
    ap.add_argument("--frame", default="map")
    ap.add_argument("--timeout", type=float, default=90.0)
    return ap.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    try:
        import rclpy
        from geometry_msgs.msg import Twist
        from nav2_msgs.action import NavigateToPose
        from nav_msgs.msg import Odometry
        from rclpy.action import ActionClient
        from rclpy.node import Node
    except ImportError as exc:
        print(f"需要 ROS 2/rclpy: {exc}", file=sys.stderr)
        return 2

    rclpy.init()
    node = Node("nav2_goal")
    cmds = []
    odoms = []
    node.create_subscription(Twist, "/cmd_vel",
                             lambda m: cmds.append((float(m.linear.x),
                                                    float(m.angular.z))), 10)
    node.create_subscription(Odometry, "/odom",
                             lambda m: odoms.append((float(m.pose.pose.position.x),
                                                     float(m.pose.pose.position.y))), 10)
    client = ActionClient(node, NavigateToPose, "navigate_to_pose")
    if not client.wait_for_server(timeout_sec=20.0):
        print("NO_ACTION_SERVER")
        return 3
    goal = NavigateToPose.Goal()
    goal.pose.header.frame_id = args.frame
    goal.pose.header.stamp = node.get_clock().now().to_msg()
    goal.pose.pose.position.x = args.x
    goal.pose.pose.position.y = args.y
    goal.pose.pose.orientation.z = math.sin(args.yaw / 2.0)
    goal.pose.pose.orientation.w = math.cos(args.yaw / 2.0)
    send = client.send_goal_async(goal)
    rclpy.spin_until_future_complete(node, send, timeout_sec=10.0)
    handle = send.result()
    accepted = handle is not None and handle.accepted
    print("accepted", accepted)
    if not accepted:
        return 3
    result = handle.get_result_async()
    rclpy.spin_until_future_complete(node, result, timeout_sec=args.timeout)
    future = result.result()
    status = future.status if future is not None else None
    print("cmds", len(cmds), "odoms", len(odoms))
    if odoms:
        print("final_odom", odoms[-1])
    if cmds:
        print("cmd_abs_max", max(abs(v) for v, _ in cmds),
              max(abs(w) for _, w in cmds))
    print("status", status, "(4=SUCCEEDED)")
    return 0 if status == 4 else 4


if __name__ == "__main__":
    raise SystemExit(main())
