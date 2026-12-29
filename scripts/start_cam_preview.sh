#!/bin/bash
set -euo pipefail
BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PORT=${PORT:-8090}
LOG="$BASE_DIR/logs/cam_preview.log"
mkdir -p "$BASE_DIR/logs"

set +u
source /opt/ros/jazzy/setup.bash
set -u

pkill -f '[c]am_preview_ros2_server.py' || true
pkill -f '[q]rb_video_preview.launch.py' || true
pkill -f '[v]ideo_preview_container' || true
sleep 0.4
pkill -9 -f '[c]am_preview_ros2_server.py' 2>/dev/null || true
pkill -9 -f '[v]ideo_preview_container' 2>/dev/null || true
sleep 0.2

nohup "$BASE_DIR/.venv/bin/python" -u "$BASE_DIR/nodes/cam_preview_ros2_server.py" \
  --port "$PORT" </dev/null >"$LOG" 2>&1 &
echo "Started cam_preview_ros2_server.py (PID=$!, PORT=$PORT, LOG=$LOG)"
