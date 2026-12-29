#!/bin/bash
set -euo pipefail
BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
NUM_STEPS=${NUM_STEPS:-10}
FORCE_RESTART=${FORCE_RESTART:-0}
for arg in "$@"; do
  if [ "$arg" = "--force" ]; then
    FORCE_RESTART=1
  fi
done

LOG="$BASE_DIR/logs/ros2_policy.log"
mkdir -p "$BASE_DIR/logs"

if [ "$FORCE_RESTART" != "1" ]; then
  EXISTING_PID=$(pgrep -f '[p]i05_ros2_policy_node.py' | head -n 1 || true)
  if [ -n "$EXISTING_PID" ] && [ -f "$LOG" ] && grep -q "pi05_ros2_policy_node ready" "$LOG" 2>/dev/null; then
    echo "pi05_ros2_policy_node.py already running and ready (PID=$EXISTING_PID); reusing it. Pass --force to restart."
    exit 0
  fi
fi

set +u
source /opt/ros/jazzy/setup.bash
set -u
export ADSP_LIBRARY_PATH="/usr/share/qcom/sa8775p/Qualcomm/SA8775P-RIDE/dsp/cdsp;/usr/share/qcom/sa8775p/Qualcomm/SA8775P-RIDE/dsp/cdsp1;/usr/lib/rfsa/adsp;/dsp"

pkill -f '[q]nn_policy.py' || true
pkill -f '[p]i05_ros2_policy_node.py' || true
for _ in $(seq 1 50); do
  if ! pgrep -f '[q]nn_policy.py|[p]i05_ros2_policy_node.py' >/dev/null 2>&1; then
    break
  fi
  sleep 0.2
done
pkill -9 -f '[q]nn_policy.py' 2>/dev/null || true
pkill -9 -f '[p]i05_ros2_policy_node.py' 2>/dev/null || true
sleep 1.0

folded_root="$BASE_DIR/folded_policy"
if [[ "${PI05_IQ9_POLICY_VARIANT:-folded}" == folded && "$NUM_STEPS" == 10 \
      && -s "$folded_root/folded/runtime_config.json" \
      && -f "$folded_root/pi05_ros2_policy_node.py" ]]; then
  nohup "$BASE_DIR/.venv/bin/python" -u "$folded_root/pi05_ros2_policy_node.py" \
    --backend folded --model "$folded_root/folded" \
    --warmup-sample "$folded_root/bench/episode_000002_frame_0045.npz" </dev/null >"$LOG" 2>&1 &
else
  nohup "$BASE_DIR/.venv/bin/python" -u "$BASE_DIR/nodes/pi05_ros2_policy_node.py" \
    --num-steps "$NUM_STEPS" </dev/null >"$LOG" 2>&1 &
fi
echo "Started pi05_ros2_policy_node.py (PID=$!, NUM_STEPS=$NUM_STEPS, LOG=$LOG)"
