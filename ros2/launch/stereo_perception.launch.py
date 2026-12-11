"""启动 PC 端双目感知节点 + 静态 TF（在 stereo-depth 仓库根目录运行）。

    source /opt/ros/humble/setup.bash
    ros2 launch ros2/launch/stereo_perception.launch.py \
        calib:=data/calib/stereo_calib.npz endpoint:=tcp://192.168.1.10:5555

注意：这是"仓库内脚本"式 launch，不依赖 ament 安装；python 必须能找到
stereo-depth 包（在仓库根目录执行，或设置 PYTHONPATH）。
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    config = LaunchConfiguration("config")
    calib = LaunchConfiguration("calib")
    endpoint = LaunchConfiguration("endpoint")
    publish_hz = LaunchConfiguration("publish_hz")
    parent = LaunchConfiguration("parent_frame")
    child = LaunchConfiguration("child_frame")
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
            DeclareLaunchArgument("parent_frame", default_value="world"),
            DeclareLaunchArgument("child_frame", default_value="camera_left"),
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
            ExecuteProcess(
                cmd=[
                    "python3", "-m", "pc.ros2.pointcloud_node",
                    "--config", config, "--calib", calib, "--endpoint", endpoint,
                    "--publish-hz", publish_hz,
                ],
                output="screen",
            ),
        ]
    )
