English | [简体中文](README.zh-CN.md)

# IQ9 WebSocket Policy Bridge Service

Clients send observations to `ws://<IQ9_IP>:16673`. The bridge is wire-compatible with the MessagePack NumPy format used by `pi0_pi05_docker_new/qnn_infer/policy_server_v2_qnn.py` and forwards observations to the existing IQ9 policy node started by `/home/ubuntu/pi05_iq9/scripts/start_ros2_policy.sh`.

```text
Client → WebSocket Bridge → /qrb_inference_input_tensor  → IQ9 Policy Node
Client ← WebSocket Bridge ← /qrb_inference_output_tensor ← IQ9 Policy Node
```

## Startup

The bridge entrypoint lives under `~/pi05_iq9/folded_policy/ws_bridge/`. Run the command below as `ubuntu` on IQ9 to start it in the foreground. Board-level ROS 2 Jazzy and `~/pi05_iq9/.venv` already provide all dependencies; this entrypoint only starts the WebSocket process.

```bash
cd ~/pi05_iq9/folded_policy
./ws_bridge/start_websocket_policy.sh --host 127.0.0.1 --port 16673
```

An already-running instance can be connected to directly. To launch manually in the background after confirming port `16673` is free:

```bash
cd ~/pi05_iq9/folded_policy
mkdir -p logs
nohup ./ws_bridge/start_websocket_policy.sh --host 127.0.0.1 --port 16673 \
  </dev/null >logs/websocket_policy.log 2>&1 &
printf '%s\n' "$!" > logs/websocket_policy.pid
```

`--timeout` defaults to 15 seconds, covering queueing and waiting for the ROS 2 response. `--default-prompt` specifies the prompt used when a client omits the task (otherwise chosen by the IQ9 policy node). The bridge and backend must share the same `ROS_DOMAIN_ID` and compatible ROS 2 discovery settings; the current IQ9 instance uses the default domain.

## Health Check and Shutdown

Check connectivity and ROS 2 backend discovery from the client machine. HTTP `200` indicates the bridge has discovered matching policy subscriber/publisher endpoints; HTTP `503` indicates it is still waiting for an available backend.

```bash
curl -fsS http://<IQ9_IP>:16673/healthz
```

If it returns `503`, run the following on IQ9 to verify the domain and topics (`/qrb_inference_input_tensor` should have the policy subscriber, and `/qrb_inference_output_tensor` should have the policy publisher):

```bash
source /opt/ros/jazzy/setup.bash
ros2 topic info -v /qrb_inference_input_tensor
ros2 topic info -v /qrb_inference_output_tensor
tail -n 50 ~/pi05_iq9/folded_policy/logs/websocket_policy.log
```

Stop a foreground bridge with `Ctrl+C`. For a background bridge, run `pkill -f '[p]olicy_server_v2_ros2.py'` or verify the PID and send `TERM`:

```bash
cd ~/pi05_iq9/folded_policy
pid=$(cat logs/websocket_policy.pid)
ps -p "$pid" -o args=
if ps -p "$pid" -o args= | grep -Fq '/ws_bridge/policy_server_v2_ros2.py'; then
  kill -TERM "$pid"
fi
```

## Client Protocol

Upon connecting over WebSocket, the client first receives a binary MessagePack metadata frame (action dimension `14`, action chunk length `50`). Each subsequent binary observation frame returns a binary result frame where `actions` is `float32[50,14]` (7 dims for the left arm followed by 7 dims for the right arm). `server_timing.infer_ms` comes from the ROS 2 policy node, and `server_timing.ros2_round_trip_ms` is measured by the bridge. Errors are returned as text frames, which `WebsocketClientPolicy` raises as exceptions.

```python
from openpi_client.websocket_client_policy import WebsocketClientPolicy

policy = WebsocketClientPolicy(host="<IQ9_IP>", port=16673)
print(policy.get_server_metadata())
# Use client-captured RGB images, 14-dim joint state, and task prompt.
# result = policy.infer(observation)
# actions = result["actions"]
```

| Observation   | Preferred Field                | Compatible Aliases                                                                            |
| ------------- | ------------------------------ | --------------------------------------------------------------------------------------------- |
| Front Camera  | `observation_front_image`      | `observation_image_front`, `observation.images.front`                                         |
| Left Wrist    | `observation_left_wrist_image` | `observation_image_left`, `observation.images.left_wrist`                                     |
| Right Wrist   | `observation_right_wrist_image`| `observation_image_right`, `observation.images.right_wrist`                                   |
| Joint State   | `observation_state` (7L + 7R)  | `observation.state`, or `observation_joint_position_left` + `observation_joint_position_right`|
| Task          | `task`                         | `prompt`, or a list whose first item is the prompt string                                     |

Images support HWC and CHW RGB `uint8` as well as `[0,1]` floating-point arrays. Joint states also accept 32-dim vectors padded with 18 trailing zeros. Concurrent client requests are submitted sequentially and matched to ROS 2 replies by request ID.

## Integration Verification

In an isolated ROS domain, the `Pi05Ros2PolicyNode` message adapter and test policy were verified against legacy fields, dual-client requests, invalid inputs, and post-timeout replies. A recorded observation was then sent from the workspace using the bundled `WebsocketClientPolicy` to `<IQ9_IP>:16673`, and the live IQ9 policy returned finite `float32[50,14]` actions with `498.7 ms` policy inference time and `523.2 ms` client round-trip time. [Isolated Test](../logs/websocket_bridge_smoke.log) · [Live Backend Test](../logs/websocket_bridge_live.log)

## Notes

The bridge code and `runtime/msgpack_numpy.py` are bundled directly in `~/pi05_iq9/` with no separate synchronization required.
