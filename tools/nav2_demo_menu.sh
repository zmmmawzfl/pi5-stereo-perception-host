#!/usr/bin/env bash
# Host/Mac 交互式 Nav2 演示控制台：启动/停止/重启/状态/页面/日志。
set -u

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
RUN_DIR="${RUN_DIR:-/tmp/nav2_demo}"
PREVIEW_PORT="${PREVIEW_PORT:-8080}"
VIEWER_PORT="${VIEWER_PORT:-8090}"
PI_ENDPOINT="${PI_ENDPOINT:-tcp://10.42.0.1:5555}"

host_ip() {
  local ip
  ip="$(ipconfig getifaddr en0 2>/dev/null || ipconfig getifaddr en1 2>/dev/null || true)"
  if [ -z "$ip" ]; then ip="$(hostname -I 2>/dev/null | awk '{print $1}' || true)"; fi
  printf '%s' "${ip:-127.0.0.1}"
}

api_url() {
  printf 'http://%s:%s/' "$(host_ip)" "$1"
}

pause() {
  printf '\n按回车返回菜单...'
  read -r _ || true
}

show_status() {
  printf '%s\n' '--- 进程状态 ---'
  local found=0
  if [ -d "$RUN_DIR" ]; then
    for f in "$RUN_DIR"/*.pid; do
      [ -e "$f" ] || continue
      found=1
      local name pid state
      name="$(basename "$f" .pid)"
      pid="$(cat "$f" 2>/dev/null || true)"
      if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then state=RUNNING; else state=STOPPED; fi
      printf '  %-26s %-8s pid=%s\n' "$name" "$state" "${pid:-?}"
    done
  fi
  if [ "$found" = 0 ]; then
    if [ -d "$RUN_DIR" ] && ls "$RUN_DIR"/*.pid >/dev/null 2>&1; then :; else printf '  当前没有 PID 文件（未启动）\n'; fi
  fi
  printf '%s\n' '--- 端口监听 ---'
  local any=0
  for p in "$PREVIEW_PORT" "$VIEWER_PORT"; do
    if lsof -nP -iTCP:"$p" -sTCP:LISTEN >/dev/null 2>&1; then
      any=1
      printf '  端口 %s: LISTEN\n' "$p"
    else
      printf '  端口 %s: 未监听\n' "$p"
    fi
  done
  printf '%s\n' '--- 地址 ---'
  printf '  Nav2 viewer : %s（默认关；WITH_VIEWER=1 才启动）\n' "$(api_url "$VIEWER_PORT")"
  printf '  Preview     : %s\n' "$(api_url "$PREVIEW_PORT")"
  printf '  Pi endpoint : %s\n' "$PI_ENDPOINT"
  printf '  日志目录    : %s\n' "$RUN_DIR"
}

show_logs() {
  local found=0
  for f in "$RUN_DIR"/*.log; do
    [ -e "$f" ] || continue
    found=1
    printf '\n=== %s (最近 15 行) ===\n' "$(basename "$f")"
    tail -n 15 "$f" 2>/dev/null || true
  done
  if [ "$found" = 0 ]; then printf '没有日志文件：%s/*.log\n' "$RUN_DIR"; fi
}

open_pages() {
  local viewer preview
  viewer="$(api_url "$VIEWER_PORT")"
  preview="$(api_url "$PREVIEW_PORT")"
  local viewer_up=0
  if lsof -nP -iTCP:"$VIEWER_PORT" -sTCP:LISTEN >/dev/null 2>&1; then viewer_up=1; fi
  if [ "$viewer_up" = 1 ]; then
    if command -v open >/dev/null 2>&1; then open "$viewer" >/dev/null 2>&1 || true; else xdg-open "$viewer" >/dev/null 2>&1 || true; fi
  else
    printf 'Nav2 viewer 未启动（默认关；WITH_VIEWER=1 可开启），跳过 8090。\n'
  fi
  if command -v open >/dev/null 2>&1; then open "$preview" >/dev/null 2>&1 || true; elif command -v xdg-open >/dev/null 2>&1; then xdg-open "$preview" >/dev/null 2>&1 || true; fi
  printf '已请求打开预览：\n  %s\n' "$preview"
}

while true; do
  clear 2>/dev/null || true
  printf '==============================================\n'
  printf '   Stereo Perception / Nav2 演示控制台 (Mac)\n'
  printf '==============================================\n'
  printf '仓库: %s\n\n' "$ROOT"
  show_status
  printf '\n'
  printf '  1) 启动全部服务\n'
  printf '  2) 停止全部服务\n'
  printf '  3) 重启全部服务\n'
  printf '  4) 打开预览页面（Nav2 页面仅在 viewer 已启动时）\n'
  printf '  5) 查看运行状态 / 地址\n'
  printf '  6) 查看日志（最近 15 行）\n'
  printf '  7) 显示配置说明\n'
  printf '  8) 启动全部服务 + 语义 SLAM（含 IMU 输入）\n'
  printf '  9) 启动全部服务 + 语义 SLAM（仅 odom，无需 IMU）\n'
  printf '  q) 退出菜单（后台进程保持运行）\n\n'
  printf '请选择: '
  read -r choice || exit 0
  case "$choice" in
    1)
      if bash "$ROOT/tools/start_nav2_demo.sh"; then printf '\n已启动。\n'; else printf '\n启动失败，请查看日志。\n'; fi
      pause
      ;;
    2)
      bash "$ROOT/tools/stop_nav2_demo.sh"
      pause
      ;;
    3)
      bash "$ROOT/tools/stop_nav2_demo.sh"
      if bash "$ROOT/tools/start_nav2_demo.sh"; then printf '\n已重启。\n'; else printf '\n重启失败，请查看日志。\n'; fi
      pause
      ;;
    4)
      open_pages
      pause
      ;;
    5)
      show_status
      pause
      ;;
    6)
      show_logs
      pause
      ;;
    7)
      printf '\n脚本: %s/tools/{start,stop}_nav2_demo.sh\n' "$ROOT"
      printf '可覆盖环境变量: PI_ENDPOINT IMU_ENDPOINT PREVIEW_PORT VIEWER_PORT CONFIG CALIB ROS_SETUP NICE_LEVEL\n'
      printf '可选: WITH_VIEWER=1 开 Nav2 网页；WITH_SEMANTIC=1 WITH_IMU=1 SEMANTIC_MAP_TO_ODOM=1（默认全关）\n'
      printf '默认 ROS_SETUP: %s\n' "${ROS_SETUP:-$HOME/micromamba/envs/ros/setup.bash}"
      printf '默认 CONFIG: %s\n' "${CONFIG:-configs/pc640_live.yaml}"
      printf '默认 CALIB: %s\n' "${CALIB:-data/calib/stereo_calib_640.npz}"
      printf 'Pi 端服务需先用 Edge 仓库的 scripts/start_service.sh 启动。\n'
      pause
      ;;
    8)
      if WITH_SEMANTIC=1 WITH_IMU=1 bash "$ROOT/tools/start_nav2_demo.sh"; then printf '\n已启动（语义 SLAM + IMU）。\n'; else printf '\n启动失败，请查看日志。\n'; fi
      pause
      ;;
    9)
      if WITH_SEMANTIC=1 WITH_IMU=0 bash "$ROOT/tools/start_nav2_demo.sh"; then printf '\n已启动（语义 SLAM 仅 odom）。\n'; else printf '\n启动失败，请查看日志。\n'; fi
      pause
      ;;
    q|Q)
      exit 0
      ;;
     *)
      printf '无效选择，请输入 1-9 或 q。\n'
      pause
      ;;
  esac
done
