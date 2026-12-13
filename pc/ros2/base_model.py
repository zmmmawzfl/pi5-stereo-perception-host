"""二维差速底盘的纯运动学：可在没有 ROS 的机器上单测。"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass
class Pose2D:
    x: float = 0.0
    y: float = 0.0
    yaw: float = 0.0


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def clamp_twist(linear: float, angular: float, max_linear: float,
                max_angular: float) -> Tuple[float, float]:
    """限幅，避免 bench/底盘收到超速指令。"""
    return (clamp(float(linear), -max_linear, max_linear),
            clamp(float(angular), -max_angular, max_angular))


def wrap_angle(angle: float) -> float:
    """把角度折到 [-pi, pi)，只用于发布，不改变积分。"""
    wrapped = math.fmod(float(angle) + math.pi, 2.0 * math.pi)
    if wrapped < 0.0:
        wrapped += 2.0 * math.pi
    return wrapped - math.pi


def integrate(pose: Pose2D, linear: float, angular: float, dt: float) -> Pose2D:
    """按圆弧精确积分一步；角速度为 0 时退化为直线。"""
    if dt <= 0.0:
        return Pose2D(pose.x, pose.y, pose.yaw)
    if abs(angular) < 1e-9:
        return Pose2D(
            pose.x + linear * math.cos(pose.yaw) * dt,
            pose.y + linear * math.sin(pose.yaw) * dt,
            pose.yaw,
        )
    new_yaw = pose.yaw + angular * dt
    radius = linear / angular
    return Pose2D(
        pose.x + radius * (math.sin(new_yaw) - math.sin(pose.yaw)),
        pose.y - radius * (math.cos(new_yaw) - math.cos(pose.yaw)),
        new_yaw,
    )


def watchdog_stale(now: float, last_cmd: Optional[float], timeout_s: float) -> bool:
    """timeout<=0 表示关闭看门狗；从未收到指令视为超时。"""
    if timeout_s <= 0.0:
        return False
    return last_cmd is None or (now - last_cmd) > timeout_s

