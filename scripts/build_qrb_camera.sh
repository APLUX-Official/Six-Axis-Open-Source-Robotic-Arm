#!/bin/bash
set -euo pipefail
BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WS_DIR="$BASE_DIR/qrb_camera_ws"

if [ ! -d "$WS_DIR/src/qrb_ros_camera" ]; then
  echo "ERROR: $WS_DIR/src/qrb_ros_camera not found!" >&2
  exit 1
fi

cd "$WS_DIR"
set +u
source /opt/ros/jazzy/setup.bash
set -u

echo "[1/2] Building plugin_discovery..."
colcon build --packages-select plugin_discovery

set +u
source "$WS_DIR/install/setup.bash"
set -u

echo "[2/2] Building qrb_camera 4.0.0 + qrb_ros_camera (RealSense DMA-BUF backend)..."
colcon build \
  --allow-overriding lib_mem_dmabuf qrb_camera qrb_ros_camera qrb_ros_transport_image_type qrb_ros_transport_point_cloud2_type \
  --packages-select lib_mem_dmabuf qrb_ros_transport_image_type qrb_ros_transport_point_cloud2_type qrb_camera qrb_ros_camera

ls -lh "$WS_DIR/install/setup.bash"
echo "qrb_camera_ws build succeeded: $WS_DIR/install/setup.bash"
