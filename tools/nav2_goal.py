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
    args = ap.parse_args(argv)
    if not (math.isfinite(args.x) and math.isfinite(args.y) and math.isfinite(args.yaw)):
        ap.error("目标 x/y/yaw 必须是有限数")
    if not math.isfinite(args.timeout) or args.timeout <= 0.0:
        ap.error("--timeout 必须是有限正数（秒）")
    if not args.frame.strip():
        ap.error("--frame 不能为空")
    return args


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
    node = None
    try:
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
        # rclpy 的 Future.result() 在未完成时会抛 InvalidHandle，必须先判 done()。
        if not send.done():
            print("ACTION_TIMEOUT")
            return 4
        handle = send.result()
        accepted = handle is not None and handle.accepted
        print("accepted", accepted)
        if not accepted:
            return 3
        result = handle.get_result_async()
        rclpy.spin_until_future_complete(node, result, timeout_sec=args.timeout)
        if not result.done():
            print("GOAL_TIMEOUT", f"after {args.timeout:.1f}s")
            return 4
        future = result.result()
        status = getattr(future, "status", None)
        print("cmds", len(cmds), "odoms", len(odoms))
        if odoms:
            print("final_odom", odoms[-1])
        if cmds:
            print("cmd_abs_max", max(abs(v) for v, _ in cmds),
                  max(abs(w) for _, w in cmds))
        print("status", status, "(4=SUCCEEDED)")
        return 0 if status == 4 else 4
    except KeyboardInterrupt:
        print("INTERRUPTED")
        return 130
    finally:
        if node is not None:
            try:
                node.destroy_node()
            except Exception:
                pass
        try:
            rclpy.try_shutdown()
        except Exception:
            pass


if __name__ == "__main__":
    raise SystemExit(main())
