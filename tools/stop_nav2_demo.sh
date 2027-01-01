#!/usr/bin/env bash
# 停止 Host 侧 Nav2 演示进程（优先按 PID 文件 + 进程树，兜底按进程名）。
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUN_DIR="${RUN_DIR:-/tmp/nav2_demo}"
TERM_GRACE_S="${STOP_TERM_GRACE_S:-5}"

tree_pids() {
  ps -axo pid=,ppid= | awk -v roots="$1" '
    BEGIN { n=split(roots,a," "); for (i=1;i<=n;i++) if (a[i]!="") keep[a[i]]=1 }
    { ppid[$1]=$2; all[$1]=1 }
    END {
      changed=1
      while (changed) {
        changed=0
        for (p in all) {
          if (p in keep) continue
          if (ppid[p] in keep) { keep[p]=1; changed=1 }
        }
      }
      for (p in keep) if (p in all) print p
    }'
}

pattern_pids() {
  ps -axo pid=,command= | awk '
    /pc[.]ros2[.]pointcloud_node/ || /tools[.]nav2_viewer/ || /static_transform_publish[e]r/ || /nav2_bench[.]launch[.]py/ || /[f]ake_base/ || /lib.nav2[_]/ {print $1}' || true
}

roots=""
if [ -d "$RUN_DIR" ]; then
  for f in "$RUN_DIR"/*.pid; do
    [ -e "$f" ] || continue
    pid="$(cat "$f" 2>/dev/null || true)"
    if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then roots="$roots $pid"; fi
  done
fi
pat="$(pattern_pids)"
# roots from pid files + name patterns
if [ -n "$pat" ]; then roots="$roots $pat"; fi
roots="$(echo $roots)"
if [ -z "$roots" ]; then
  echo "没有运行中的 Nav2 演示进程"
  rm -f "$RUN_DIR"/*.pid 2>/dev/null || true
  exit 0
fi
all="$(tree_pids "$roots")"
for pid in $all; do kill -TERM "$pid" 2>/dev/null || true; done
# Wait briefly for graceful shutdown (e.g. opt-in timeline flush) before SIGKILL.
deadline=$((SECONDS + TERM_GRACE_S))
while [ "$SECONDS" -lt "$deadline" ]; do
  alive=0
  for pid in $all; do
    if kill -0 "$pid" 2>/dev/null; then alive=1; break; fi
  done
  [ "$alive" -eq 0 ] && break
  sleep 0.1
done
pat2="$(pattern_pids)"
roots2="$(echo $roots${pat2:+ $pat2})"
all2="$(tree_pids "$roots2")"
for pid in $all2; do kill -KILL "$pid" 2>/dev/null || true; done
rm -f "$RUN_DIR"/*.pid 2>/dev/null || true
echo "已停止 Nav2 演示进程"