#!/bin/bash
set -euo pipefail
BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODE=${1:-dry}
NUM_STEPS=${2:-10000}
PROMPT=${PROMPT:-"pick up the knife and the spoon, and place them into separate boxes"}

set +u
source /opt/ros/jazzy/setup.bash
set -u

cd "$BASE_DIR"
if [ "$MODE" = "dry" ]; then
  exec "$BASE_DIR/.venv/bin/python" -u "$BASE_DIR/nodes/pi05_ros2_client.py" \
    --prompt "$PROMPT" --num-steps "$NUM_STEPS" --dry-run
else
  exec "$BASE_DIR/.venv/bin/python" -u "$BASE_DIR/nodes/pi05_ros2_client.py" \
    --prompt "$PROMPT" --num-steps "$NUM_STEPS" --enable-arms
fi
