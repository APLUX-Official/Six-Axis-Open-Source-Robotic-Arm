#!/bin/bash
set -euo pipefail
NATIVE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LIB_DIR="$(cd "$NATIVE_DIR/.." && pwd)/lib"
BUILD_DIR="$NATIVE_DIR/build_zerocopy"
mkdir -p "$LIB_DIR" "$BUILD_DIR"

set +u
source /opt/ros/jazzy/setup.bash
set -u

g++ -O3 -shared -fPIC -I/usr/include/QNN -I/opt/ros/jazzy/include \
  "$NATIVE_DIR/qnn_runner.cpp" -L/opt/ros/jazzy/lib -llib_mem_dmabuf \
  -Wl,-rpath,/opt/ros/jazzy/lib -ldl -o "$LIB_DIR/libqnn_runner.so"

g++ -O3 -shared -fPIC -I/opt/ros/jazzy/include \
  "$NATIVE_DIR/qrb_vision_bridge.cpp" -L/opt/ros/jazzy/lib -lqrb_inference_manager \
  -Wl,-rpath,/opt/ros/jazzy/lib -o "$LIB_DIR/libqrb_vision_bridge.so"

cmake -S "$NATIVE_DIR" -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE=Release
cmake --build "$BUILD_DIR" -j"$(nproc)"
cp -f "$BUILD_DIR/qrb_zerocopy_cam_node" "$LIB_DIR/qrb_zerocopy_cam_node"
chmod +x "$LIB_DIR/qrb_zerocopy_cam_node"

ls -lh "$LIB_DIR"
