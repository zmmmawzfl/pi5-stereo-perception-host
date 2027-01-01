#!/usr/bin/env bash
# 一键启动 Host 侧 Nav2 浏览器演示（macOS）。
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PI_ENDPOINT="${PI_ENDPOINT:-tcp://10.42.0.1:5555}"
IMU_ENDPOINT="${IMU_ENDPOINT:-tcp://10.42.0.1:5561}"
CONFIG="${CONFIG:-configs/pc640_live.yaml}"
CALIB="${CALIB:-data/calib/stereo_calib_640.npz}"
PREVIEW_PORT="${PREVIEW_PORT:-8080}"
VIEWER_PORT="${VIEWER_PORT:-8090}"
PUBLISH_HZ="${PUBLISH_HZ:-30}"
RUN_DIR="${RUN_DIR:-/tmp/nav2_demo}"
LOG_DIR="${LOG_DIR:-$RUN_DIR}"
ROS_SETUP="${ROS_SETUP:-$HOME/micromamba/envs/ros/setup.bash}"
PYTHON="${PYTHON:-python3}"
NICE_LEVEL="${NICE_LEVEL:-20}"
# 默认使用 ROS 的 python3 和系统 GCD cv2；完整 OpenMP 构建仅在显式指定 OPENCV_OMP_SITE 时加载
# （2027-01-01 在线全帧复测中 OpenMP4 中位/均值略慢，已撤销默认采用，见 latency_optimization.md §3.18）。
OPENCV_THREADS="${OPENCV_THREADS:-2}"
OPENCV_OMP_SITE="${OPENCV_OMP_SITE:-}"
case "$OPENCV_THREADS" in
  ''|*[!0-9]*|0) echo "OPENCV_THREADS 必须是正整数，收到: $OPENCV_THREADS" >&2; exit 2 ;;
esac
# 可选 macOS QoS 实验开关（默认 inherit，不调用 pthread_set_qos_class_self_np）。
POINTCLOUD_QOS_CLASS="${POINTCLOUD_QOS_CLASS:-inherit}"
POINTCLOUD_RECEIVE_QOS_CLASS="${POINTCLOUD_RECEIVE_QOS_CLASS:-inherit}"
# Optional opt-in latency trace path; empty (default) disables all recording.
POINTCLOUD_TIMELINE_OUT="${POINTCLOUD_TIMELINE_OUT:-}"
for qos_var in POINTCLOUD_QOS_CLASS POINTCLOUD_RECEIVE_QOS_CLASS; do
  case "${!qos_var}" in
    inherit|background|utility|default|user-initiated|user-interactive) ;;
    *) echo "$qos_var 必须是 inherit/background/utility/default/user-initiated/user-interactive，收到: ${!qos_var}" >&2; exit 2 ;;
  esac
done
# 可选：WITH_SEMANTIC=1 额外启动可选语义 SLAM 节点（默认关，不影响原演示）；
# WITH_IMU=1 额外启动 imu_node 并让语义节点融合 /imu/data（默认关）。
WITH_SEMANTIC="${WITH_SEMANTIC:-0}"
WITH_IMU="${WITH_IMU:-0}"
# WITH_VIEWER=1 才启动 Nav2 浏览器 viewer（8090，默认关）；它订阅大量话题并推网页，完整栈开销明显。
WITH_VIEWER="${WITH_VIEWER:-0}"
# WITH_SEMANTIC=1 时，SEMANTIC_MAP_TO_ODOM=1 让语义节点发布 map->odom（同时关闭
# nav2_bench 的静态 map->odom）；默认 0 只发布 /semantic/* 话题，不改 Nav2 TF。
SEMANTIC_MAP_TO_ODOM="${SEMANTIC_MAP_TO_ODOM:-0}"
for flag in WITH_SEMANTIC WITH_IMU WITH_VIEWER SEMANTIC_MAP_TO_ODOM; do
  case "${!flag}" in
    0|1) ;;
    *) echo "$flag 必须是 0 或 1，收到: ${!flag}" >&2; exit 2 ;;
  esac
done

if [ -f "$RUN_DIR" ]; then
  echo "RUN_DIR=$RUN_DIR 不是目录" >&2; exit 2
fi
if [ ! -f "$CONFIG" ]; then echo "找不到配置 $CONFIG" >&2; exit 2; fi
if [ ! -f "$CALIB" ]; then echo "找不到标定 $CALIB" >&2; exit 2; fi
mkdir -p "$RUN_DIR" "$LOG_DIR"

if ls "$RUN_DIR"/*.pid >/dev/null 2>&1; then
  for f in "$RUN_DIR"/*.pid; do
    [ -e "$f" ] || continue
    pid="$(cat "$f" 2>/dev/null || true)"
    if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
      echo "已有 Nav2 演示进程在运行（$(basename "$f" .pid) pid=$pid）；先运行 tools/stop_nav2_demo.sh" >&2
      exit 1
    fi
  done
fi

if ! command -v ros2 >/dev/null 2>&1; then
  if [ -f "$ROS_SETUP" ]; then
    # shellcheck disable=SC1090
    set +u
    source "$ROS_SETUP"
    set -u
  else
    echo "找不到 ros2，且未找到 ROS_SETUP=$ROS_SETUP" >&2
    exit 2
  fi
fi
if ! command -v ros2 >/dev/null 2>&1; then echo "source ROS 后仍找不到 ros2" >&2; exit 2; fi
if ! command -v "$PYTHON" >/dev/null 2>&1; then echo "找不到 $PYTHON" >&2; exit 2; fi

if ! nice -n "$NICE_LEVEL" true >/dev/null 2>&1; then
  echo "[start] 无法使用 nice -n $NICE_LEVEL，改为默认优先级" >&2
  NICE_LEVEL=0
fi

export ROS_LOCALHOST_ONLY="${ROS_LOCALHOST_ONLY:-1}"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
if [ -n "$OPENCV_OMP_SITE" ] && [ -d "$OPENCV_OMP_SITE" ]; then
  export PYTHONPATH="$OPENCV_OMP_SITE:$PYTHONPATH"
  echo "[start] OpenCV: 显式指定的 OpenMP 构建, threads=$OPENCV_THREADS"
elif [ -n "$OPENCV_OMP_SITE" ]; then
  echo "[start] OPENCV_OMP_SITE 不存在: $OPENCV_OMP_SITE" >&2
  exit 2
else
  echo "[start] OpenCV: 默认 GCD 构建, threads=$OPENCV_THREADS"
fi

start_proc() {
  name="$1"; shift
  if command -v caffeinate >/dev/null 2>&1; then
    nohup nice -n "$NICE_LEVEL" caffeinate -dimsu "$@" >"$LOG_DIR/$name.log" 2>&1 &
  else
    nohup nice -n "$NICE_LEVEL" "$@" >"$LOG_DIR/$name.log" 2>&1 &
  fi
  echo $! >"$RUN_DIR/$name.pid"
  echo "[start] $name pid=$(cat "$RUN_DIR/$name.pid")"
}

start_proc pointcloud "$PYTHON" -m pc.ros2.pointcloud_node \
  --config "$CONFIG" --calib "$CALIB" --endpoint "$PI_ENDPOINT" \
  --cloud-colors packed-rgb --publish-hz "$PUBLISH_HZ" \
  --frame-id camera_left_optical --no-images \
  --preview-port "$PREVIEW_PORT" --preview-host 0.0.0.0 --opencv-threads "$OPENCV_THREADS" \
  --qos-class "$POINTCLOUD_QOS_CLASS" --qos-receive-class "$POINTCLOUD_RECEIVE_QOS_CLASS" \
  --timeline-out "$POINTCLOUD_TIMELINE_OUT"
start_proc tf_base_link ros2 run tf2_ros static_transform_publisher \
  --x 0 --y 0 --z 0 --frame-id base_link --child-frame-id camera_left
start_proc tf_camera_left_optical ros2 run tf2_ros static_transform_publisher \
  --x 0 --y 0 --z 0 --qx -0.5 --qy 0.5 --qz -0.5 --qw 0.5 \
  --frame-id camera_left --child-frame-id camera_left_optical
if [ "$WITH_SEMANTIC" = 1 ] && [ "$SEMANTIC_MAP_TO_ODOM" = 1 ]; then
  start_proc nav2_bench ros2 launch ros2/launch/nav2_bench.launch.py map_to_odom:=false
else
  start_proc nav2_bench ros2 launch ros2/launch/nav2_bench.launch.py
fi
if [ "$WITH_VIEWER" = 1 ]; then
  start_proc nav2_viewer "$PYTHON" -m tools.nav2_viewer --host 0.0.0.0 --port "$VIEWER_PORT"
fi

if [ "$WITH_IMU" = 1 ]; then
  start_proc imu_node "$PYTHON" -m pc.ros2.imu_node \
    --endpoint "$IMU_ENDPOINT" --topic /imu/data --stats-every 5 --stamp-source receive
fi
if [ "$WITH_SEMANTIC" = 1 ]; then
  # 不用数组拼接可选参数（macOS 自带 bash 3.2 在 set -u 下展开空数组会报错）。
  set -- --objects-topic /stereo/objects --odom-topic /odom --imu-topic /imu/data \
    --rate-hz 5.0 --stats-every 5
  if [ "$WITH_IMU" != 1 ]; then set -- "$@" --no-imu; fi
  if [ "$SEMANTIC_MAP_TO_ODOM" = 1 ]; then set -- "$@" --publish-map-to-odom; fi
  start_proc semantic_slam_node "$PYTHON" -m pc.ros2.semantic_slam_node "$@"
fi

for _ in $(seq 1 20); do
  if lsof -nP -iTCP:"$PREVIEW_PORT" -sTCP:LISTEN >/dev/null 2>&1; then
    if [ "$WITH_VIEWER" != 1 ] || lsof -nP -iTCP:"$VIEWER_PORT" -sTCP:LISTEN >/dev/null 2>&1; then break; fi
  fi
  sleep 0.5
done

HOST_IP="$(ipconfig getifaddr en0 2>/dev/null || ipconfig getifaddr en1 2>/dev/null || true)"
if [ -z "$HOST_IP" ]; then HOST_IP="$(hostname -I 2>/dev/null | awk '{print $1}' || true)"; fi
echo ""
if [ "$WITH_VIEWER" = 1 ]; then
  echo "Nav2 viewer : http://${HOST_IP:-<HOST_IP>}:$VIEWER_PORT/"
else
  echo "Nav2 viewer : off (默认关；WITH_VIEWER=1 可开启)"
fi
echo "Preview     : http://${HOST_IP:-<HOST_IP>}:$PREVIEW_PORT/"
echo "Endpoint    : $PI_ENDPOINT"
if [ "$WITH_SEMANTIC" = 1 ]; then
  echo "Semantic    : on (imu=$([ "$WITH_IMU" = 1 ] && echo "$IMU_ENDPOINT" || echo off), map_to_odom_tf=$SEMANTIC_MAP_TO_ODOM)"
  if [ "$WITH_IMU" = 1 ]; then echo "IMU stream  : Pi 需运行 pi.tools.imu_stream --backend icm45686 --bind 0.0.0.0:${IMU_ENDPOINT##*:}"; fi
else
  echo "Semantic    : off (WITH_SEMANTIC=1 可开启)"
fi
echo "Logs        : $LOG_DIR"
echo "Stop        : $ROOT/tools/stop_nav2_demo.sh"
echo "Viewer      : 默认关；WITH_VIEWER=1 才启动 8090 网页"
echo "若页面无数据，先确认 Edge 已启动：scripts/start_service.sh"
