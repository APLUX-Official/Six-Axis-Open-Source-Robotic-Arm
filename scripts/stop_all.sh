#!/bin/bash
set -u
pkill -f '[p]i05_ros2_client.py' || true
pkill -f '[p]i05_ws_client.py' || true
pkill -f '[p]i05_ros2_policy_node.py' || true
pkill -f '[p]iper_ros2_node.py' || true
pkill -f '[q]rb_zerocopy_cam_node' || true
pkill -f '[q]rb_realsense_mid.launch.py' || true
pkill -f '[r]ealsense_container' || true
pkill -f '[q]rb_video_preview.launch.py' || true
pkill -f '[v]ideo_preview_container' || true
pkill -f '[c]am_preview_ros2_server.py' || true
pkill -f '[q]nn_policy.py' || true
pkill -f '[q]nn_policy_nosdk.py' || true
sleep 0.3
pkill -9 -f '[c]am_preview_ros2_server.py' 2>/dev/null || true
pkill -9 -f '[v]ideo_preview_container' 2>/dev/null || true
echo "Stopped all IQ9 nodes and servers"
