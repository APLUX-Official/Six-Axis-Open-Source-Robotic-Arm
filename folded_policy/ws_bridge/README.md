# IQ9 WebSocket 策略桥接服务

客户端通过 `ws://<IQ9_IP>:16673` 发送观测。桥接服务兼容 `pi0_pi05_docker_new/qnn_infer/policy_server_v2_qnn.py` 使用的 MessagePack NumPy 消息格式，再把观测交给 `/home/ubuntu/pi05_iq9/scripts/start_ros2_policy.sh` 对应的现有 IQ9 策略节点。

```text
客户端 → WebSocket 桥接 → /qrb_inference_input_tensor → IQ9 策略节点
客户端 ← WebSocket 桥接 ← /qrb_inference_output_tensor ← IQ9 策略节点
```

## 启动

桥接入口已经放在 IQ9 的 `/home/ubuntu/pi05_knife_spoon_30000/ws_bridge/`。从 IQ9 上以 `ubuntu` 执行以下命令即可前台运行。板上的 ROS 2 Jazzy 和 `~/pi05_iq9/.venv` 已有依赖，桥接入口只启动 WebSocket 进程。

```bash
cd ~/pi05_knife_spoon_30000
./ws_bridge/start_websocket_policy.sh --host <IQ9_IP> --port 16673
```

已启动的实例可以直接连接。需手动后台启动时，在确认 16673 端口空闲后执行以下命令。

```bash
cd ~/pi05_knife_spoon_30000
mkdir -p logs
nohup ./ws_bridge/start_websocket_policy.sh --host <IQ9_IP> --port 16673 \
  </dev/null >logs/websocket_policy.log 2>&1 &
printf '%s\n' "$!" > logs/websocket_policy.pid
```

`--timeout` 默认 15 秒，涵盖排队和等待 ROS 2 回包。`--default-prompt` 可以指定客户端省略任务时使用的提示词，默认由 IQ9 策略节点选择。桥接与后端应使用同一 `ROS_DOMAIN_ID` 和兼容的 ROS 2 发现配置。当前 IQ9 实例使用默认域。

## 检查与停止

在客户端机器检查连通性和 ROS 2 后端发现状态。HTTP 200 表示桥接已发现一组匹配的策略订阅和发布端点，HTTP 503 表示仍在等待可用后端。

```bash
curl -fsS http://<IQ9_IP>:16673/healthz
```

若返回 503，可在 IQ9 执行以下命令核对域和话题。`/qrb_inference_input_tensor` 应有策略订阅，`/qrb_inference_output_tensor` 应有策略发布。

```bash
source /opt/ros/jazzy/setup.bash
ros2 topic info -v /qrb_inference_input_tensor
ros2 topic info -v /qrb_inference_output_tensor
tail -n 50 ~/pi05_knife_spoon_30000/logs/websocket_policy.log
```

前台桥接用 `Ctrl+C` 停止。后台桥接先核对 PID 对应 `policy_server_v2_ros2.py`，再发 `TERM`。

```bash
cd ~/pi05_knife_spoon_30000
pid=$(cat logs/websocket_policy.pid)
ps -p "$pid" -o args=
if ps -p "$pid" -o args= | grep -Fq '/ws_bridge/policy_server_v2_ros2.py'; then
  kill -TERM "$pid"
fi
```

## 客户端协议

WebSocket 建连后先收到一条二进制 MessagePack 元数据，实际动作维度为 14，动作块长度为 50。之后每条二进制观测返回一条二进制结果，`actions` 是 `float32[50,14]`，顺序为左臂 7 维、右臂 7 维。`server_timing.infer_ms` 来自 ROS 2 策略节点，`server_timing.ros2_round_trip_ms` 由桥接计量。错误用文本帧返回，现有 `WebsocketClientPolicy` 会将文本帧报告为异常。

```python
from openpi_client.websocket_client_policy import WebsocketClientPolicy

policy = WebsocketClientPolicy(host="<IQ9_IP>", port=16673)
print(policy.get_server_metadata())
# 使用客户端采集的 RGB 图像、14 维关节状态和任务提示词。
# result = policy.infer(observation)
# actions = result["actions"]
```

| 观测 | 首选字段 | 兼容字段 |
| --- | --- | --- |
| 前视相机 | `observation_front_image` | `observation_image_front`、`observation.images.front` |
| 左腕相机 | `observation_left_wrist_image` | `observation_image_left`、`observation.images.left_wrist` |
| 右腕相机 | `observation_right_wrist_image` | `observation_image_right`、`observation.images.right_wrist` |
| 关节状态 | `observation_state`，左 7 维接右 7 维 | `observation.state`，或 `observation_joint_position_left` 和 `observation_joint_position_right` |
| 任务 | `task` | `prompt`，兼容以第一项为文本的列表 |

图像支持 HWC 和 CHW 的 RGB `uint8`，也支持 `[0,1]` 浮点图像。关节状态兼容末尾 18 维补零的 32 维向量。多个客户端的推理按顺序提交，桥接用请求 ID 匹配 ROS 2 回包。

## 对接验证

隔离 ROS 域内用原 `Pi05Ros2PolicyNode` 的消息适配器和测试策略验证了旧字段、双客户端请求、输入错误及超时后的回包。随后从工作区用仓库自带的 `WebsocketClientPolicy` 发了一帧录制观测到 `<IQ9_IP>:16673`，现有 IQ9 策略返回有限的 `float32[50,14]` 动作。该请求的策略推理为 498.7 ms，客户端往返为 523.2 ms。 [隔离测试](../logs/websocket_bridge_smoke.log) · [现有后端测试](../logs/websocket_bridge_live.log)

## 从工作区同步入口

以下在宿主机工作区根目录执行，适用于更新桥接代码。`baseline/msgpack_numpy.py` 是桥接复用的 NumPy 编解码器。

```bash
root=iq9_pi05/knife_spoon_30000
ssh ubuntu@<IQ9_IP> 'mkdir -p ~/pi05_knife_spoon_30000/ws_bridge ~/pi05_knife_spoon_30000/baseline'
rsync -a "$root/ws_bridge/start_websocket_policy.sh" "$root/ws_bridge/policy_server_v2_ros2.py" "$root/ws_bridge/README.md" \
  ubuntu@<IQ9_IP>:pi05_knife_spoon_30000/ws_bridge/
rsync -a "$root/baseline/msgpack_numpy.py" \
  ubuntu@<IQ9_IP>:pi05_knife_spoon_30000/baseline/
```
