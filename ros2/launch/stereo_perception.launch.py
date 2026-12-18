"""启动 PC 端双目感知节点 + 静态 TF（在 stereo-depth 仓库根目录运行）。

    source /opt/ros/humble/setup.bash
    ros2 launch ros2/launch/stereo_perception.launch.py \
        calib:=data/calib/stereo_calib.npz endpoint:=tcp://192.168.1.10:5555

注意：这是"仓库内脚本"式 launch，不依赖 ament 安装；python 必须能找到
stereo-depth 包（在仓库根目录执行，或设置 PYTHONPATH）。
"""
import os
import sys
from pathlib import Path

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

# ros2 launch 不会自动把仓库根目录放进 sys.path；这里让脚本式 launch 也能导入 pc。
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from pc.ros2.frames import OPTICAL_TO_BODY_QUATERNION


def generate_launch_description():
    # 子进程必须自己能 import pc：把仓库根拼进 PYTHONPATH（ros2 launch 不会传递 sys.path）。
    child_pythonpath = str(ROOT)
    if os.environ.get("PYTHONPATH"):
        child_pythonpath += os.pathsep + os.environ["PYTHONPATH"]
    config = LaunchConfiguration("config")
    calib = LaunchConfiguration("calib")
    endpoint = LaunchConfiguration("endpoint")
    publish_hz = LaunchConfiguration("publish_hz")
    parent = LaunchConfiguration("parent_frame")
    child = LaunchConfiguration("child_frame")
    optical = LaunchConfiguration("optical_frame")
    camera_x = LaunchConfiguration("camera_x")
    camera_y = LaunchConfiguration("camera_y")
    camera_z = LaunchConfiguration("camera_z")
    camera_yaw = LaunchConfiguration("camera_yaw")
    camera_pitch = LaunchConfiguration("camera_pitch")
    camera_roll = LaunchConfiguration("camera_roll")
    return LaunchDescription(
        [
            DeclareLaunchArgument("config", default_value="configs/pc640_live.yaml"),
            DeclareLaunchArgument("calib", default_value="data/calib/stereo_calib_640.npz"),
            DeclareLaunchArgument("endpoint", default_value="tcp://127.0.0.1:5555"),
            DeclareLaunchArgument("publish_hz", default_value="30"),
            # Nav2/robot 侧应提供 odom -> base_link；这里只发 base_link -> camera。
            # 固定相机演示可改成 parent_frame:=world，或直接把 base_link 当根。
            DeclareLaunchArgument("parent_frame", default_value="base_link"),
            DeclareLaunchArgument("child_frame", default_value="camera_left"),
            DeclareLaunchArgument("optical_frame", default_value="camera_left_optical"),
            # 固定相机显示用零外参；Nav2 必须改成真实安装位置和姿态。
            DeclareLaunchArgument("camera_x", default_value="0.0"),
            DeclareLaunchArgument("camera_y", default_value="0.0"),
            DeclareLaunchArgument("camera_z", default_value="0.0"),
            DeclareLaunchArgument("camera_yaw", default_value="0.0"),
            DeclareLaunchArgument("camera_pitch", default_value="0.0"),
            DeclareLaunchArgument("camera_roll", default_value="0.0"),
            Node(
                package="tf2_ros",
                executable="static_transform_publisher",
                # static_transform_publisher 的位置参数顺序：x y z yaw pitch roll。
                arguments=[camera_x, camera_y, camera_z,
                           camera_yaw, camera_pitch, camera_roll, parent, child],
                output="screen",
            ),
            Node(
                package="tf2_ros",
                executable="static_transform_publisher",
                # 机体系 -> 光学系：固定旋转，不能省。
                arguments=["0", "0", "0",
                           *[str(v) for v in OPTICAL_TO_BODY_QUATERNION],
                           child, optical],
                output="screen",
            ),
            ExecuteProcess(
                cmd=[
                    # 用当前 launch 的 Python（避免 venv/系统 python3 不一致），并显式传 PYTHONPATH。
                    "/usr/bin/env", f"PYTHONPATH={child_pythonpath}",
                    sys.executable, "-m", "pc.ros2.pointcloud_node",
                    "--config", config, "--calib", calib, "--endpoint", endpoint,
                    "--publish-hz", publish_hz, "--frame-id", optical,
                ],
                output="screen",
            ),
        ]
    )
