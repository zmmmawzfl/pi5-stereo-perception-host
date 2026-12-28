"""Nav2 bench 闭环：假底盘 + 静态地图 + Nav2 + 可选 Host->Pi 控制回传。

不依赖 Gazebo：map_server 提供静态地图，pc.ros2.fake_base 提供 odom->base_link
和 /odom，Nav2 的 planner/controller 正常发布 /cmd_vel。没有真实底盘时这是
验证 TF、代价地图、BT、控制器和回传链路的最小闭环。

用法（仓库根目录，已 source ROS 2）：
    ros2 launch ros2/launch/nav2_bench.launch.py
    ros2 launch ros2/launch/nav2_bench.launch.py start_bridge:=true \
        bridge_endpoint:=tcp://10.42.0.102:5560
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription, LogInfo
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory

ROOT = Path(__file__).resolve().parents[2]


def generate_launch_description():
    map_yaml = LaunchConfiguration("map")
    params_file = LaunchConfiguration("params_file")
    use_sim_time = LaunchConfiguration("use_sim_time")
    autostart = LaunchConfiguration("autostart")
    start_base = LaunchConfiguration("start_base")
    start_bridge = LaunchConfiguration("start_bridge")
    map_to_odom = LaunchConfiguration("map_to_odom")
    bridge_endpoint = LaunchConfiguration("bridge_endpoint")
    cmd_topic = LaunchConfiguration("cmd_topic")
    odom_topic = LaunchConfiguration("odom_topic")
    max_linear = LaunchConfiguration("max_linear")
    max_angular = LaunchConfiguration("max_angular")

    nav2_launch = os.path.join(
        get_package_share_directory("nav2_bringup"), "launch", "navigation_launch.py"
    )
    return LaunchDescription([
        DeclareLaunchArgument("map", default_value=str(ROOT / "ros2/maps/bench_map.yaml")),
        DeclareLaunchArgument("params_file",
                              default_value=str(ROOT / "ros2/config/nav2_bench_params.yaml")),
        DeclareLaunchArgument("use_sim_time", default_value="false"),
        DeclareLaunchArgument("autostart", default_value="true"),
        DeclareLaunchArgument("start_base", default_value="true"),
        DeclareLaunchArgument("start_bridge", default_value="false"),
        DeclareLaunchArgument("map_to_odom", default_value="true"),
        DeclareLaunchArgument("bridge_endpoint", default_value="tcp://127.0.0.1:5560"),
        DeclareLaunchArgument("cmd_topic", default_value="/cmd_vel"),
        DeclareLaunchArgument("odom_topic", default_value="/odom"),
        DeclareLaunchArgument("max_linear", default_value="0.6"),
        DeclareLaunchArgument("max_angular", default_value="1.5"),

        # 没有定位时 map->odom 固定；接 semantic_slam_node 的 --publish-map-to-odom
        # 或以后的 AMCL/VIO 时传 map_to_odom:=false，避免两个发布者抢 TF。
        Node(
            package="tf2_ros", executable="static_transform_publisher",
            name="map_to_odom", output="screen",
            arguments=["0", "0", "0", "0", "0", "0", "map", "odom"],
            condition=IfCondition(map_to_odom),
        ),
        Node(
            package="nav2_map_server", executable="map_server",
            name="map_server", output="screen",
            parameters=[{"yaml_filename": map_yaml, "use_sim_time": use_sim_time}],
        ),
        Node(
            package="nav2_lifecycle_manager", executable="lifecycle_manager",
            name="lifecycle_manager_map", output="screen",
            parameters=[{"autostart": autostart, "node_names": ["map_server"],
                         "use_sim_time": use_sim_time}],
        ),
        ExecuteProcess(
            cmd=[sys.executable, "-m", "pc.ros2.fake_base",
                 "--cmd-topic", cmd_topic, "--odom-topic", odom_topic,
                 "--max-linear", max_linear, "--max-angular", max_angular],
            output="screen",
            condition=IfCondition(start_base),
        ),
        LogInfo(
            condition=IfCondition(start_bridge),
            msg=["cmd_vel_bridge 目标: ", bridge_endpoint,
                 "（默认 127.0.0.1 只发到本机；连 Pi 请传 bridge_endpoint:=tcp://<Pi-IP>:5560）"],
        ),
        ExecuteProcess(
            cmd=[sys.executable, "-m", "pc.ros2.cmd_vel_bridge",
                 "--topic", cmd_topic, "--endpoint", bridge_endpoint,
                 "--max-linear", max_linear, "--max-angular", max_angular],
            output="screen",
            condition=IfCondition(start_bridge),
        ),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(nav2_launch),
            launch_arguments={
                "use_sim_time": use_sim_time,
                "params_file": params_file,
                "autostart": autostart,
            }.items(),
        ),
    ])
