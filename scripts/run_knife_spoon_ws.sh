#!/bin/bash
set -euo pipefail
BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
MODE=${1:-dry}
NUM_STEPS=${2:-10000}
WS_HOST=${WS_HOST:-127.0.0.1}
WS_PORT=${WS_PORT:-16673}
PROMPT=${PROMPT:-"pick up the knife and the spoon, and place them into separate boxes"}

if ! "$BASE_DIR/.venv/bin/python" -c "import socket; s=socket.create_connection(('$WS_HOST', int('$WS_PORT')), timeout=2); s.close()" >/dev/null 2>&1; then
  echo "ERROR: WebSocket policy server ws://${WS_HOST}:${WS_PORT} is not reachable!" >&2
  exit 1
fi

set +u
source /opt/ros/jazzy/setup.bash
set -u

cd "$BASE_DIR"
if [ "$MODE" = "dry" ]; then
  exec "$BASE_DIR/.venv/bin/python" -u "$BASE_DIR/nodes/pi05_ws_client.py" \
    --ws-host "$WS_HOST" --ws-port "$WS_PORT" \
    --prompt "$PROMPT" --num-steps "$NUM_STEPS" --dry-run
else
  exec "$BASE_DIR/.venv/bin/python" -u "$BASE_DIR/nodes/pi05_ws_client.py" \
    --ws-host "$WS_HOST" --ws-port "$WS_PORT" \
    --prompt "$PROMPT" --num-steps "$NUM_STEPS" --enable-arms
fi
