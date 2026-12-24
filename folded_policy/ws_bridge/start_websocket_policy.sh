#!/usr/bin/env bash
set -euo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
python=${PI05_IQ9_PYTHON:-"$HOME/pi05_iq9/.venv/bin/python"}

set +u
source /opt/ros/jazzy/setup.bash
set -u

exec "$python" -u "$here/policy_server_v2_ros2.py" "$@"
