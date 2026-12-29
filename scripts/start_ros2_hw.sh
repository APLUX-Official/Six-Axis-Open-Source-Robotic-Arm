#!/bin/bash
set -euo pipefail
BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
resolve_can_by_serial() {
  local want="$1"
  local iface
  for p in /sys/class/net/can*; do
    [ -e "$p" ] || continue
    iface="$(basename "$p")"
    if udevadm info -q property -p "$p" 2>/dev/null | grep -q "ID_SERIAL_SHORT=$want"; then
      echo "$iface"
      return 0
    fi
  done
  return 1
}

LEFT_CAN_SERIAL=${LEFT_CAN_SERIAL:-0039003A5746570F20383839}
RIGHT_CAN_SERIAL=${RIGHT_CAN_SERIAL:-003C00295246570520323934}
LEFT_CAN=${LEFT_CAN:-$(resolve_can_by_serial "$LEFT_CAN_SERIAL" || echo can1)}
RIGHT_CAN=${RIGHT_CAN:-$(resolve_can_by_serial "$RIGHT_CAN_SERIAL" || echo can0)}
SWAP_WRIST_CAMS=${SWAP_WRIST_CAMS:-0}
LOG="$BASE_DIR/logs/ros2_hw.log"
mkdir -p "$BASE_DIR/logs"

set +u
source /opt/ros/jazzy/setup.bash
set -u

for c in "$LEFT_CAN" "$RIGHT_CAN"; do
  sudo -n ip link set "$c" down 2>/dev/null || true
  sudo -n ip link set "$c" up type can bitrate 1000000
done

pkill -f '[q]rb_realsense_mid.launch.py' || true
pkill -f '[r]ealsense_container' || true
pkill -f '[q]rb_zerocopy_cam_node' || true
pkill -f '[p]iper_ros2_node.py' || true
for _ in $(seq 1 15); do
  if ! pgrep -f '[p]iper_ros2_node.py|[q]rb_zerocopy_cam_node|[r]ealsense_container|[q]rb_realsense_mid.launch.py' >/dev/null 2>&1; then
    break
  fi
  sleep 0.2
done
pkill -9 -f '[q]rb_realsense_mid.launch.py' 2>/dev/null || true
pkill -9 -f '[r]ealsense_container' 2>/dev/null || true
pkill -9 -f '[q]rb_zerocopy_cam_node' 2>/dev/null || true
pkill -9 -f '[p]iper_ros2_node.py' 2>/dev/null || true
sleep 0.3

RS_LOG="$BASE_DIR/logs/qrb_realsense.log"
if [ -f "$BASE_DIR/qrb_camera_ws/install/setup.bash" ]; then
  set +u
  source "$BASE_DIR/qrb_camera_ws/install/setup.bash"
  set -u
  nohup ros2 launch "$BASE_DIR/scripts/qrb_realsense_mid.launch.py" </dev/null >"$RS_LOG" 2>&1 &
  echo "Started qrb_ros_camera realsense_container (PID=$!, LOG=$RS_LOG)"
  sleep 1.5
  FRONT_FLAG="--no-front"
else
  FRONT_FLAG=""
fi

CAM_LOG="$BASE_DIR/logs/zerocopy_cam.log"
SWAP_WRIST_CAMS="$SWAP_WRIST_CAMS" nohup "$BASE_DIR/runtime/lib/qrb_zerocopy_cam_node" $FRONT_FLAG </dev/null >"$CAM_LOG" 2>&1 &
echo "Started qrb_zerocopy_cam_node (PID=$!, FLAG=${FRONT_FLAG:-all}, SWAP_WRIST_CAMS=$SWAP_WRIST_CAMS, LOG=$CAM_LOG)"

nohup "$BASE_DIR/.venv/bin/python" -u "$BASE_DIR/nodes/piper_ros2_node.py" \
  --left_can "$LEFT_CAN" --right_can "$RIGHT_CAN" --no-cameras </dev/null >"$LOG" 2>&1 &
echo "Started piper_ros2_node.py (PID=$!, LEFT_CAN=$LEFT_CAN, RIGHT_CAN=$RIGHT_CAN, LOG=$LOG)"
