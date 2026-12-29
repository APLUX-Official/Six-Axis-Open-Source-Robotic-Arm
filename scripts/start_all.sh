#!/bin/bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
POLICY_LOG="$BASE_DIR/logs/ros2_policy.log"

POLICY_ARGS=()
for arg in "$@"; do
  if [ "$arg" = "--restart-policy" ]; then
    POLICY_ARGS+=("--force")
  fi
done

bash "$SCRIPT_DIR/start_ros2_hw.sh"
bash "$SCRIPT_DIR/start_ros2_policy.sh" "${POLICY_ARGS[@]}"
bash "$SCRIPT_DIR/start_cam_preview.sh"

echo "Waiting for pi05_ros2_policy_node warmup (up to 25s)..."
for _ in $(seq 1 50); do
  if [ -f "$POLICY_LOG" ] && grep -q "pi05_ros2_policy_node ready" "$POLICY_LOG" 2>/dev/null; then
    grep -E "Warmup done|pi05_ros2_policy_node ready" "$POLICY_LOG" | tail -n 2
    echo "All IQ9 nodes ready. Preview: http://<IQ9_IP>:8090"
    exit 0
  fi
  if ! pgrep -f '[p]i05_ros2_policy_node.py' >/dev/null 2>&1; then
    echo "ERROR: pi05_ros2_policy_node.py exited early! Last 20 lines of $POLICY_LOG:" >&2
    tail -n 20 "$POLICY_LOG" >&2 || true
    exit 1
  fi
  sleep 0.5
done

echo "ERROR: Timed out waiting for pi05_ros2_policy_node ready. Last 20 lines of $POLICY_LOG:" >&2
tail -n 20 "$POLICY_LOG" >&2 || true
exit 1
