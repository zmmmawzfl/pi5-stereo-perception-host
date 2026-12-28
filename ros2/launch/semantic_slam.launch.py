"""启动可选语义 SLAM 节点（在 macos-pc 仓库根目录运行；默认不随其他 launch 启动）。

    source ~/micromamba/envs/ros/setup.bash
    ros2 launch ros2/launch/semantic_slam.launch.py \
        camera_x:=0.05 camera_z:=0.03 rate_hz:=5.0

依赖输入话题：/stereo/objects（stereo_perception）、/odom（fake_base 或真实底盘/里程计）、
/imu/data（imu.launch.py，可选；use_imu:=false 时只用 odom）。

发布：/semantic/landmarks（JSON 快照）、/semantic/grid（OccupancyGrid -1/0/100，
map 坐标系）、/semantic/state（轻量 JSON）；publish_map_to_odom:=true 时额外发布
map->odom TF（此时 nav2_bench 必须设 map_to_odom:=false，避免双发布）。

注意：这是仓库内脚本式 launch，不依赖 ament 安装；PYTHONPATH 会显式传给子进程。
外参未标定时保持默认全零；标定值必须来自实测，不要沿用示例值。
"""
import os
import sys
from pathlib import Path

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction
from launch.substitutions import LaunchConfiguration

ROOT = Path(__file__).resolve().parents[2]

_TRUE_VALUES = ("1", "true", "yes", "on")
_FALSE_VALUES = ("0", "false", "no", "off")


def _as_bool(name: str, value: str) -> bool:
    text = str(value).strip().lower()
    if text in _TRUE_VALUES:
        return True
    if text in _FALSE_VALUES:
        return False
    raise ValueError(f"launch 参数 {name} 必须是 true/false，收到: {value!r}")


def _launch_setup(context, *args, **kwargs):
    def value(name: str) -> str:
        return LaunchConfiguration(name).perform(context)

    objects_topic = value("objects_topic")
    odom_topic = value("odom_topic")
    imu_topic = value("imu_topic")
    rate_hz = value("rate_hz")
    use_imu = _as_bool("use_imu", value("use_imu"))
    publish_map_to_odom = _as_bool("publish_map_to_odom", value("publish_map_to_odom"))
    only_reliable = _as_bool("only_reliable", value("only_reliable"))
    map_frame = value("map_frame")
    odom_frame = value("odom_frame")
    camera_x = value("camera_x")
    camera_y = value("camera_y")
    camera_z = value("camera_z")
    camera_yaw = value("camera_yaw")
    camera_pitch = value("camera_pitch")
    camera_roll = value("camera_roll")
    imu_axis = value("imu_axis")
    imu_sign = value("imu_sign")
    imu_yaw_weight = value("imu_yaw_weight")
    imu_yaw_std = value("imu_yaw_std")
    dynamic_residual_m = value("dynamic_residual_m")
    dynamic_confirm = value("dynamic_confirm")
    gate_chi2 = value("gate_chi2")
    max_assoc_dist_m = value("max_assoc_dist_m")
    max_range_m = value("max_range_m")
    landmark_radius_m = value("landmark_radius_m")
    grid_resolution_m = value("grid_resolution_m")
    max_landmarks = value("max_landmarks")
    stats_every = value("stats_every")
    duration_s = value("duration_s")

    child_pythonpath = str(ROOT)
    if os.environ.get("PYTHONPATH"):
        child_pythonpath += os.pathsep + os.environ["PYTHONPATH"]

    cmd = [
        "/usr/bin/env", f"PYTHONPATH={child_pythonpath}",
        sys.executable, "-m", "pc.ros2.semantic_slam_node",
        "--objects-topic", objects_topic, "--odom-topic", odom_topic,
        "--imu-topic", imu_topic, "--rate-hz", rate_hz,
        "--map-frame", map_frame, "--odom-frame", odom_frame,
        "--camera-x", camera_x, "--camera-y", camera_y, "--camera-z", camera_z,
        "--camera-yaw", camera_yaw, "--camera-pitch", camera_pitch, "--camera-roll", camera_roll,
        "--imu-axis", imu_axis, "--imu-sign", imu_sign,
        "--imu-yaw-weight", imu_yaw_weight, "--imu-yaw-std", imu_yaw_std,
        "--dynamic-residual-m", dynamic_residual_m, "--dynamic-confirm", dynamic_confirm,
        "--gate-chi2", gate_chi2, "--max-assoc-dist-m", max_assoc_dist_m,
        "--max-range-m", max_range_m, "--landmark-radius-m", landmark_radius_m,
        "--grid-resolution-m", grid_resolution_m, "--max-landmarks", max_landmarks,
        "--stats-every", stats_every, "--duration-s", duration_s,
    ]
    if not use_imu:
        cmd.append("--no-imu")
    if publish_map_to_odom:
        cmd.append("--publish-map-to-odom")
    if not only_reliable:
        cmd.append("--no-only-reliable")
    return [ExecuteProcess(cmd=cmd, output="screen")]


def generate_launch_description():
    args = [
        DeclareLaunchArgument("objects_topic", default_value="/stereo/objects"),
        DeclareLaunchArgument("odom_topic", default_value="/odom"),
        DeclareLaunchArgument("imu_topic", default_value="/imu/data"),
        DeclareLaunchArgument("rate_hz", default_value="5.0"),
        DeclareLaunchArgument("use_imu", default_value="true"),
        DeclareLaunchArgument("publish_map_to_odom", default_value="false"),
        DeclareLaunchArgument("only_reliable", default_value="true"),
        DeclareLaunchArgument("map_frame", default_value="map"),
        DeclareLaunchArgument("odom_frame", default_value="odom"),
        # 相机外参 base_link -> camera_left（米 / 弧度），默认全零（未标定）。
        DeclareLaunchArgument("camera_x", default_value="0.0"),
        DeclareLaunchArgument("camera_y", default_value="0.0"),
        DeclareLaunchArgument("camera_z", default_value="0.0"),
        DeclareLaunchArgument("camera_yaw", default_value="0.0"),
        DeclareLaunchArgument("camera_pitch", default_value="0.0"),
        DeclareLaunchArgument("camera_roll", default_value="0.0"),
        DeclareLaunchArgument("imu_axis", default_value="z"),
        DeclareLaunchArgument("imu_sign", default_value="1.0"),
        DeclareLaunchArgument("imu_yaw_weight", default_value="0.7"),
        DeclareLaunchArgument("imu_yaw_std", default_value="0.002"),
        DeclareLaunchArgument("dynamic_residual_m", default_value="0.25"),
        DeclareLaunchArgument("dynamic_confirm", default_value="2"),
        DeclareLaunchArgument("gate_chi2", default_value="9.21"),
        DeclareLaunchArgument("max_assoc_dist_m", default_value="0.8"),
        DeclareLaunchArgument("max_range_m", default_value="6.0"),
        DeclareLaunchArgument("landmark_radius_m", default_value="0.15"),
        DeclareLaunchArgument("grid_resolution_m", default_value="0.05"),
        DeclareLaunchArgument("max_landmarks", default_value="256"),
        DeclareLaunchArgument("stats_every", default_value="5.0"),
        DeclareLaunchArgument("duration_s", default_value="0.0"),
    ]
    return LaunchDescription(args + [OpaqueFunction(function=_launch_setup)])
