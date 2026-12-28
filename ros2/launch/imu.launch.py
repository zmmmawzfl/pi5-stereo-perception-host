"""启动 Host IMU 节点：Pi ZMQ JSON 流 -> ROS 2 /imu/data（在 macos-pc 仓库根目录运行）。

    source ~/micromamba/envs/ros/setup.bash
    ros2 launch ros2/launch/imu.launch.py endpoint:=tcp://10.42.0.1:5561

Pi 端需先运行：
    cd raspberry-pi && .venv/bin/python -m pi.tools.imu_stream \
        --backend icm45686 --bind tcp://0.0.0.0:5561 --rate-hz 200

可选姿态估计（默认全关，默认输出与旧版逐位一致：orientation=(0,0,0,1)，
orientation_covariance[0]=-1，angular_velocity/linear_acceleration 为原始读数）：
    ros2 launch ros2/launch/imu.launch.py estimate_orientation:=true
    ros2 launch ros2/launch/imu.launch.py estimate_orientation:=true \
        remove_gyro_bias:=true calibrate_bias_s:=1.0 attitude_gain:=0.5 bias_tau_s:=10.0
    ros2 launch ros2/launch/imu.launch.py remove_gyro_bias:=true calibrate_bias_s:=1.0

安装外参 TF（默认 publish_tf:=false 不发布，保持旧行为；true 时发布
base_frame -> imu_frame 的静态 TF，平移 x/y/z 与 yaw/pitch/roll 由下面参数给出，
四元数在 launch 内由 yaw/pitch/roll 计算）：
    ros2 launch ros2/launch/imu.launch.py publish_tf:=true \
        imu_x:=0.10 imu_y:=0.0 imu_z:=0.02 imu_yaw:=0.0 imu_pitch:=0.0 imu_roll:=0.0 \
        base_frame:=base_link imu_frame:=imu_link

注意：这是仓库内脚本式 launch，不依赖 ament 安装；PYTHONPATH 会显式传给子进程。
外参未标定时保持 publish_tf:=false；标定后的数值应来自实测，不要沿用示例值。
"""
import math
import os
import sys
from pathlib import Path

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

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


def _as_float(name: str, value: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"launch 参数 {name} 必须是数字，收到: {value!r}") from exc
    if not math.isfinite(number):
        raise ValueError(f"launch 参数 {name} 必须是有限数字，收到: {value!r}")
    return number


def _rpy_to_quaternion(roll: float, pitch: float, yaw: float) -> tuple:
    """Quaternion (x, y, z, w) for R = Rz(yaw) Ry(pitch) Rx(roll).

    与 pc/imu/attitude.py 的 rpy_to_quaternion 同一约定；launch 进程不导入
    numpy，因此这里保留纯 math 版本（由 tests/test_imu_attitude.py 的同一公式覆盖）。
    """
    cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
    return (
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
        cr * cp * cy + sr * sp * sy,
    )


def _launch_setup(context, *args, **kwargs):
    def value(name: str) -> str:
        return LaunchConfiguration(name).perform(context)

    endpoint = value("endpoint")
    topic = value("topic")
    frame_id = value("frame_id")
    stamp_source = value("stamp_source")
    accel_std = value("accel_std")
    gyro_std = value("gyro_std")
    stats_every = value("stats_every")
    duration_s = value("duration_s")
    estimate_orientation = _as_bool("estimate_orientation", value("estimate_orientation"))
    remove_gyro_bias = _as_bool("remove_gyro_bias", value("remove_gyro_bias"))
    calibrate_bias_s = value("calibrate_bias_s")
    attitude_gain = value("attitude_gain")
    bias_tau_s = value("bias_tau_s")
    publish_tf = _as_bool("publish_tf", value("publish_tf"))
    base_frame = value("base_frame")
    imu_frame = value("imu_frame")

    child_pythonpath = str(ROOT)
    if os.environ.get("PYTHONPATH"):
        child_pythonpath += os.pathsep + os.environ["PYTHONPATH"]

    cmd = [
        "/usr/bin/env", f"PYTHONPATH={child_pythonpath}",
        sys.executable, "-m", "pc.ros2.imu_node",
        "--endpoint", endpoint, "--topic", topic,
        "--frame-id", frame_id, "--stamp-source", stamp_source,
        "--accel-std", accel_std, "--gyro-std", gyro_std,
        "--stats-every", stats_every, "--duration-s", duration_s,
        "--calibrate-bias-s", calibrate_bias_s,
        "--attitude-gain", attitude_gain,
        "--bias-tau-s", bias_tau_s,
    ]
    # store_true flags: only append when enabled (defaults keep the old CLI).
    if estimate_orientation:
        cmd.append("--estimate-orientation")
    if remove_gyro_bias:
        cmd.append("--remove-gyro-bias")

    actions = [ExecuteProcess(cmd=cmd, output="screen")]
    if publish_tf:
        if not base_frame.strip() or not imu_frame.strip():
            raise ValueError("publish_tf:=true 时 base_frame/imu_frame 不能为空")
        imu_x = _as_float("imu_x", value("imu_x"))
        imu_y = _as_float("imu_y", value("imu_y"))
        imu_z = _as_float("imu_z", value("imu_z"))
        imu_yaw = _as_float("imu_yaw", value("imu_yaw"))
        imu_pitch = _as_float("imu_pitch", value("imu_pitch"))
        imu_roll = _as_float("imu_roll", value("imu_roll"))
        qx, qy, qz, qw = _rpy_to_quaternion(imu_roll, imu_pitch, imu_yaw)
        # 位置参数顺序与 pc.ros2.frames / docs/ROS2.md 一致：
        # x y z qx qy qz qw parent child。
        actions.append(Node(
            package="tf2_ros",
            executable="static_transform_publisher",
            name="imu_static_tf",
            arguments=[
                f"{imu_x:.9g}", f"{imu_y:.9g}", f"{imu_z:.9g}",
                f"{qx:.9g}", f"{qy:.9g}", f"{qz:.9g}", f"{qw:.9g}",
                base_frame, imu_frame,
            ],
            output="screen",
        ))
    return actions


def generate_launch_description():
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
            # 可选姿态估计（默认全关，保持旧输出不变）。
            DeclareLaunchArgument("estimate_orientation", default_value="false"),
            DeclareLaunchArgument("remove_gyro_bias", default_value="false"),
            DeclareLaunchArgument("calibrate_bias_s", default_value="0.0"),
            DeclareLaunchArgument("attitude_gain", default_value="0.1"),
            DeclareLaunchArgument("bias_tau_s", default_value="10.0"),
            # 可选安装外参 TF（默认不发，保持旧行为）。
            DeclareLaunchArgument("publish_tf", default_value="false"),
            DeclareLaunchArgument("base_frame", default_value="base_link"),
            DeclareLaunchArgument("imu_frame", default_value="imu_link"),
            DeclareLaunchArgument("imu_x", default_value="0.0"),
            DeclareLaunchArgument("imu_y", default_value="0.0"),
            DeclareLaunchArgument("imu_z", default_value="0.0"),
            DeclareLaunchArgument("imu_yaw", default_value="0.0"),
            DeclareLaunchArgument("imu_pitch", default_value="0.0"),
            DeclareLaunchArgument("imu_roll", default_value="0.0"),
            OpaqueFunction(function=_launch_setup),
        ]
    )
