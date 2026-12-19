#!/usr/bin/env bash
# 一键启动 Host 侧 Nav2 浏览器演示（macOS）。
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PI_ENDPOINT="${PI_ENDPOINT:-tcp://10.42.0.1:5555}"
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
  --preview-port "$PREVIEW_PORT" --preview-host 0.0.0.0 --opencv-threads 2
start_proc tf_base_link ros2 run tf2_ros static_transform_publisher \
  --x 0 --y 0 --z 0 --frame-id base_link --child-frame-id camera_left
start_proc tf_camera_left_optical ros2 run tf2_ros static_transform_publisher \
  --x 0 --y 0 --z 0 --qx -0.5 --qy 0.5 --qz -0.5 --qw 0.5 \
  --frame-id camera_left --child-frame-id camera_left_optical
start_proc nav2_bench ros2 launch ros2/launch/nav2_bench.launch.py
start_proc nav2_viewer "$PYTHON" -m tools.nav2_viewer --host 0.0.0.0 --port "$VIEWER_PORT"

for _ in $(seq 1 20); do
  if lsof -nP -iTCP:"$PREVIEW_PORT" -sTCP:LISTEN >/dev/null 2>&1 && lsof -nP -iTCP:"$VIEWER_PORT" -sTCP:LISTEN >/dev/null 2>&1; then break; fi
  sleep 0.5
done

HOST_IP="$(ipconfig getifaddr en0 2>/dev/null || ipconfig getifaddr en1 2>/dev/null || true)"
if [ -z "$HOST_IP" ]; then HOST_IP="$(hostname -I 2>/dev/null | awk '{print $1}' || true)"; fi
echo ""
echo "Nav2 viewer : http://${HOST_IP:-<HOST_IP>}:$VIEWER_PORT/"
echo "Preview     : http://${HOST_IP:-<HOST_IP>}:$PREVIEW_PORT/"
echo "Endpoint    : $PI_ENDPOINT"
echo "Logs        : $LOG_DIR"
echo "Stop        : $ROOT/tools/stop_nav2_demo.sh"
echo "若页面无数据，先确认 Edge 已启动：scripts/start_service.sh"