"""启动 Host IMU 节点：Pi ZMQ JSON 流 -> ROS 2 /imu/data（在 macos-pc 仓库根目录运行）。

    source ~/micromamba/envs/ros/setup.bash
    ros2 launch ros2/launch/imu.launch.py endpoint:=tcp://10.42.0.1:5561

Pi 端需先运行：
    cd raspberry-pi && .venv/bin/python -m pi.tools.imu_stream \
        --backend icm45686 --bind tcp://0.0.0.0:5561 --rate-hz 200

注意：这是仓库内脚本式 launch，不依赖 ament 安装；PYTHONPATH 会显式传给子进程。
"""
import os
import sys
from pathlib import Path

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.substitutions import LaunchConfiguration

ROOT = Path(__file__).resolve().parents[2]


def generate_launch_description():
    child_pythonpath = str(ROOT)
    if os.environ.get("PYTHONPATH"):
        child_pythonpath += os.pathsep + os.environ["PYTHONPATH"]
    endpoint = LaunchConfiguration("endpoint")
    topic = LaunchConfiguration("topic")
    frame_id = LaunchConfiguration("frame_id")
    stamp_source = LaunchConfiguration("stamp_source")
    accel_std = LaunchConfiguration("accel_std")
    gyro_std = LaunchConfiguration("gyro_std")
    stats_every = LaunchConfiguration("stats_every")
    duration_s = LaunchConfiguration("duration_s")
    return LaunchDescription(
        [
            DeclareLaunchArgument("endpoint", default_value="tcp://10.42.0.1:5561"),
            DeclareLaunchArgument("topic", default_value="/imu/data"),
            DeclareLaunchArgument("frame_id", default_value="imu_link"),
            # Pi 与 Host 时钟未同步；receive=Host 到达时间。pi 仅同钟/离线验证用。
            DeclareLaunchArgument("stamp_source", default_value="receive"),
            DeclareLaunchArgument("accel_std", default_value="0.1"),
            DeclareLaunchArgument("gyro_std", default_value="0.01"),
            DeclareLaunchArgument("stats_every", default_value="5.0"),
            DeclareLaunchArgument("duration_s", default_value="0.0"),
            ExecuteProcess(
                cmd=[
                    "/usr/bin/env", f"PYTHONPATH={child_pythonpath}",
                    sys.executable, "-m", "pc.ros2.imu_node",
                    "--endpoint", endpoint, "--topic", topic,
                    "--frame-id", frame_id, "--stamp-source", stamp_source,
                    "--accel-std", accel_std, "--gyro-std", gyro_std,
                    "--stats-every", stats_every, "--duration-s", duration_s,
                ],
                output="screen",
            ),
        ]
    )
