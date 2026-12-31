[English](README.md) | 简体中文

# Pi0.5 on Qualcomm IQ9 (QCS9075) — QIR SDK 端侧双臂部署指南

本项目实现在 **高通 IQ9（QCS9075，Ubuntu 24.04，Hexagon HTP v73 NPU）** 单板上，基于 **QIR SDK（`qirp-sdk` / ROS 2 Jazzy）** 完成 `pi0.5` VLA 模型推理与 **松灵（Agilex）PiPER USB 双机械臂 + 3 路 USB 相机** 的全闭环控制。

- **单板全闭环**：无需外接 GPU 服务器与工控机，相机采集、DMA-BUF 零拷贝、NPU 推理（约 `500 ms`/次）与双臂控制全部运行在一台 IQ9 上；
- **QIR SDK 全链路**：`qrb_ros_camera 4.0`（RealSense 后端）+ `lib_mem_dmabuf` / `qrb_ros_transport_image_type`（DMA-BUF 零拷贝）+ `qrb_ros_tensor_list_msgs/TensorList` + `QAIRT / QNN HTP v73` + `FastRPC`；
- **Web 控制台（`:8090`）**：按需订阅 MJPEG over HTTP 实时三路相机预览（`<100 ms` 低延迟，空闲零编码开销）+ **“停止推理” / “停止并归零位”** 急停按钮。

### 相关文档

- [QIR-SDK 使用清单](docs/QIR_SDK_USAGE.zh-CN.md)
- [IQ9 WebSocket 策略桥接服务](folded_policy/ws_bridge/README.zh-CN.md)

---

## 1. 系统架构

```text
  前视 RealSense D435i ──▶ qrb_ros_camera 4.0 (realsense_container, DMA-BUF) ──▶ /mid_camera/color/image_raw
  左右腕 2× Dabai DC1  ──▶ qrb_zerocopy_cam_node (lib_mem_dmabuf, intra-process) ──▶ /left|right_camera/color/image_raw
                                                                                          │
  松灵 PiPER 双臂(CAN) ◀──▶ piper_ros2_node.py (--no-cameras) ◀── /left|right_joint_states*
                                                                                          │
  控制客户端（二选一）：                                                                   ▼
    • QIR SDK 原生直连: pi05_ros2_client.py ──(qrb_ros_tensor_list_msgs/TensorList)──▶ /pi05_ros2_policy_node (HTP v73)
    • WebSocket 对照版: pi05_ws_client.py   ──▶ policy_server_v2_ros2.py (:16673) ──────▶ /pi05_ros2_policy_node (HTP v73)
                                                                                          │
  Web 预览与急停 (:8090): cam_preview_ros2_server.py (按需订阅 MJPEG over HTTP + 停止/归零位) ◀──┘
```

---

## 2. 硬件清单与接线（裸机 IQ9 + 松灵 USB 机械臂）

| 组件                            | 数量 | 接口与接线说明                                                                             |
| ------------------------------- | ---- | ------------------------------------------------------------------------------------------ |
| **高通 IQ9 开发板**       | 1    | Ubuntu 24.04.4 LTS (aarch64)，QCS9075（双 CDSP HTP v73）                                   |
| **松灵 PiPER 双机械臂**   | 2    | 每条臂配 1 个 **USB-to-CAN 适配器（candleLight / gs_usb）**，通过 USB-C Hub 接入 IQ9 |
| **Intel RealSense D435i** | 1    | 前视主相机，建议接 **USB 3.0** 口                                                    |
| **Orbbec Dabai DC1**      | 2    | 左腕 / 右腕相机，接 USB Hub                                                                |

### 2.1 确认 USB CAN 与相机已识别（序列号永久绑定）

接好线并给机械臂上电后，由于拔插或重启后 `can0`/`can1` 端口号可能随机漂移，建议通过**拔插单侧 + 对比 `ID_SERIAL_SHORT` 硬件序列号**确定左右臂：

```bash
# 1. 先拔掉左臂对应的 USB-to-CAN 适配器，查询当前唯一在线 CAN 口的序列号（即为物理右臂）
for i in /sys/class/net/can*; do
  echo "=== $(basename "$i") ==="
  udevadm info -q property -p "$i" | grep ID_SERIAL_SHORT
done

# 2. 插回左臂 USB-to-CAN 等待 2 秒，再次执行同一命令；新出现的 ID_SERIAL_SHORT 即为物理左臂
for i in /sys/class/net/can*; do
  echo "=== $(basename "$i") ==="
  udevadm info -q property -p "$i" | grep ID_SERIAL_SHORT
done

# 3. 查看 3 个 USB 相机设备
ls -la /dev/v4l/by-id/
```

> **提示**：将查到的左右臂 `ID_SERIAL_SHORT` 写入 [start_ros2_hw.sh](scripts/start_ros2_hw.sh) 第 18–19 行的 `LEFT_CAN_SERIAL` 和 `RIGHT_CAN_SERIAL` 即可实现按序列号永久绑定（默认 fallback 为 `can1`=左臂、`can0`=右臂）。如果发现左右臂方向相反，只需交换这两个序列号或临时运行 `LEFT_CAN=can0 RIGHT_CAN=can1 bash scripts/start_ros2_hw.sh`。

---

## 3. 从零裸机 IQ9 复刻步骤

### 第 1 步：安装 QIR SDK（`qirp-sdk` + ROS 2 Jazzy + QNN）

1. 按高通官方文档在 IQ9 上安装 **QIR SDK（Ubuntu 24.04 / ROS 2 Jazzy）**，确保以下核心包就位：
   - `qirp-sdk`、`qairt-libs`、`qairt-headers`、`qairt-dsp-binaries`、`qcom-fastrpc1`
   - `ros-jazzy-qrb-ros-tensor-list-msgs`、`ros-jazzy-lib-mem-dmabuf`、`ros-jazzy-qrb-ros-transport-image-type`
2. 验证 HTP v73 NPU 硬件通路正常：
   ```bash
   export ADSP_LIBRARY_PATH="/usr/share/qcom/sa8775p/Qualcomm/SA8775P-RIDE/dsp/cdsp;/usr/share/qcom/sa8775p/Qualcomm/SA8775P-RIDE/dsp/cdsp1;/usr/lib/rfsa/adsp;/dsp"
   qnn-platform-validator --backend dsp --testBackend
   # 预期输出包含: Hexagon Architecture V73 及 Unit Test: Passed
   ```

### 第 2 步：安装系统依赖与权限配置

```bash
sudo apt-get update
sudo apt-get install -y \
  ros-jazzy-librealsense2 \
  python3-colcon-common-extensions \
  python3-venv \
  v4l-utils \
  can-utils \
  cmake g++ pkg-config libopencv-dev

# 1. 确保当前用户在 video / dmaheap 相关权限组中（用于访问相机与 /dev/dma_heap/system）
sudo usermod -aG video "$USER"

# 2. 配置免密 ip link（让 start_ros2_hw.sh 自动拉起 1Mbps CAN，无需输入密码）
echo "$USER ALL=(root) NOPASSWD: /usr/sbin/ip link set *" | sudo tee /etc/sudoers.d/piper-can
sudo chmod 0440 /etc/sudoers.d/piper-can
```

*(执行 `usermod` 后建议重新登录 SSH 一次使组权限生效。)*

### 第 3 步：拉取代码并配置 Python 虚拟环境

```bash
cd ~
# 初始化 Git LFS 并克隆本项目至 ~/pi05_iq9
git lfs install
git clone https://github.com/APLUX-Official/Six-Axis-Open-Source-Robotic-Arm.git pi05_iq9
cd ~/pi05_iq9
chmod +x scripts/*.sh runtime/native/build.sh folded_policy/ws_bridge/*.sh

# 使用 --system-site-packages 继承 ROS 2 Jazzy 的 rclpy 与 qrb_ros_tensor_list_msgs
python3 -m venv --system-site-packages .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt
```

### 第 4 步：编译 C++ 零拷贝相机节点与 QNN 运行库

```bash
cd ~/pi05_iq9
bash runtime/native/build.sh
```

编译成功后会在 `runtime/lib/` 下生成：

- `libqnn_runner.so`（QNN HTP v73 + DMA-BUF 运行库）
- `libqrb_vision_bridge.so`
- `qrb_zerocopy_cam_node`（C++ 进程内 `lib_mem_dmabuf` 零拷贝相机容器）

### 第 5 步：（推荐）编译 `qrb_camera 4.0.0` RealSense 后端

系统 `apt` 源自带的 `ros-jazzy-qrb-ros-camera`（`2.0.2`）仅包含 MIPI QMMF 后端，不含 USB RealSense 后端。本仓库已将高通 `qualcomm-qrb-ros` 新版源码（`plugin_discovery`、`lib_mem_dmabuf 1.1.3`、`qrb_ros_transport 1.4.0`、`qrb_camera 4.0.0`、`qrb_ros_camera 4.0.0`）直接随仓打包在 `~/pi05_iq9/qrb_camera_ws/src/` 下，一键编译即可：

```bash
cd ~/pi05_iq9
bash scripts/build_qrb_camera.sh
```

> **注意**：`qrb_camera_ws` 必须位于 `~/pi05_iq9/qrb_camera_ws`（`start_ros2_hw.sh` 通过 `$BASE_DIR/qrb_camera_ws/install/setup.bash` 检测）。若跳过此步，`start_ros2_hw.sh` 会自动回退由 `qrb_zerocopy_cam_node` 统一接管全部 3 路相机（同样走 `lib_mem_dmabuf` 零拷贝）。

### 第 6 步：核验离线编译好的 QNN v73 量化模型文件

本仓库已通过 **Git LFS** 随仓附带离线编译好的 QNN v73 量化模型权重（合计约 `3.5 GB`，位于 `~/pi05_iq9/folded_policy/folded/`）。若克隆时未自动拉取 LFS 大文件，可执行以下命令拉取并校验 SHA256：

```bash
cd ~/pi05_iq9
git lfs pull
cd ~/pi05_iq9/folded_policy/folded && sha256sum -c SHA256SUMS
```

目录完整文件清单（合计 `3.5G`）：

- **量化 `folded` 模型（Vision/Backbone `W8A16` + Action Expert `W4` 混合精度量化，`~500 ms`/次）** → 位于 `~/pi05_iq9/folded_policy/folded/`：
  - `vision_encoder.serialized.bin` + `vision_encoder_binary_info.json`
  - `backbone_part{1,2,3}.serialized.bin` + `backbone_part{1,2,3}_binary_info.json`
  - `action_expert_per.serialized.bin` + `action_expert_per_binary_info.json`
  - `prefix_embedding_fp16.npy`、`norm_stats.json`、`paligemma_tokenizer.model`、`runtime_config.json`、`SHA256SUMS`

---

## 4. 启动与测试流程

> **首次复现建议顺序**：先启动后台服务并在 `http://<IQ9_IP>:8090` 核对三路相机视角与左右臂 CAN 绑定方向，再执行 `run_knife_spoon.sh dry 20` 干跑验证；确认输出正常后，再执行 `run_knife_spoon.sh real 300` 真机抓取。

### 4.1 一键启动后台全套服务

```bash
bash ~/pi05_iq9/scripts/start_all.sh
```

该脚本会依次拉起：

1. `qrb_ros_camera`（前视 RealSense）+ `qrb_zerocopy_cam_node`（腕部相机）+ `piper_ros2_node.py`（双臂 CAN）；
2. `/pi05_ros2_policy_node`（QNN HTP v73 常驻推理服务，自动等待预热完成）；
3. `:8090` Web 预览与急停归零控制台（`cam_preview_ros2_server.py` 按需订阅提供 `/stream/{cam}` MJPEG、`/snap/{cam}`、`/api/status` 与 `/api/stop`、`/api/stop_and_home`）。

> **重要**：`start_all.sh` 默认会**复用已在运行的策略节点**（防止反复杀掉 QNN 进程导致内核 DMA-BUF 泄漏）。仅在更换模型时才传 `--restart-policy`。

### 4.2 检查画面与日志

- 浏览器打开 `http://<IQ9_IP>:8090`，切换 `mid / left / right / 三路并排`，确认三路画面正常；
- 终端查看日志：
  ```bash
  tail -n 15 ~/pi05_iq9/logs/ros2_policy.log     # 确认 QNN warmup 与 ready
  tail -n 5  ~/pi05_iq9/logs/zerocopy_cam.log    # 确认 [QRB-ZeroCopy] 三路 fd 与帧数递增
  ```

### 4.3 干跑测试

```bash
bash ~/pi05_iq9/scripts/run_knife_spoon.sh dry 20
```

正常输出应包含：

- `[QIR-SDK] /mid_camera/color/image_raw publishers=['realsense_camera']`（或 `qrb_usb_cam_node`）
- `[QIR-SDK TensorList] ... npu=~500ms topic=/qrb_inference_output_tensor`
- `Executed control steps: 20`、`Fallback hold steps: 0`。

### 4.4 真机测试与急停归零

```bash
# 上真机执行（请先确认桌面净空、已打开 :8090 控制台准备随时点击停止按钮；单轮验收建议传 300 步）
bash ~/pi05_iq9/scripts/run_knife_spoon.sh real 300
```

- **随时停止并平滑回零位（无物理急停按钮，不推荐直接断电停止）**：
  - 在浏览器 `http://<IQ9_IP>:8090` 点击顶部 **“停止推理”** 或 **“停止并归零位”**（均会平滑回零位）；
  - 或在运行终端按 **`Ctrl+C`**（等待 `2.5s` 平滑回零；1s 后再按一次可强制中止）；
  - 或执行：`pkill -INT -f '[p]i05_(ros2|ws)_client.py'`。

### 4.5 （可选）OpenPI WebSocket Client 对照测试

```bash
# 1. 启动 :16673 WebSocket 桥接（后端仍通过 /qrb_inference_*_tensor 调用常驻策略节点，故需先运行 start_all.sh）
cd ~/pi05_iq9/folded_policy && mkdir -p logs
nohup ./ws_bridge/start_websocket_policy.sh --host 127.0.0.1 --port 16673 \
  </dev/null >logs/websocket_policy.log 2>&1 &
curl -fsS http://127.0.0.1:16673/healthz

# 2. 运行客户端不直接组装 TensorList 的 WebSocket Client（也可填远程 GPU 服务器的 WS_HOST/WS_PORT）
WS_HOST=127.0.0.1 WS_PORT=16673 bash ~/pi05_iq9/scripts/run_knife_spoon_ws.sh dry 20
```

### 4.6 关闭所有后台服务

```bash
bash ~/pi05_iq9/scripts/stop_all.sh
pkill -f '[p]olicy_server_v2_ros2.py' || true
```

---

## 5. 验证是否真正使用 QIR SDK

```bash
source /opt/ros/jazzy/setup.bash
ros2 node list
ros2 topic info -v /qrb_inference_input_tensor
ros2 topic info -v /qrb_inference_output_tensor
curl -fsS http://127.0.0.1:8090/api/status

# 检查推理进程打开的 FastRPC NPU 句柄与 DMA-BUF 映射
PID=$(pgrep -f '[p]i05_ros2_policy_node.py')
ls -la /proc/$PID/fd | grep fastrpc
awk '{print $6}' /proc/$PID/maps | grep -E 'Qnn|cdsprpc|dmabuf' | sort -u
```

---

## 6. 常见问题排查

1. **双臂方向反了（往外走）**：交换 `start_ros2_hw.sh` 中的 `LEFT_CAN_SERIAL` 与 `RIGHT_CAN_SERIAL`。
2. **左右腕相机画面反了**：修改 `start_ros2_hw.sh` 中的 `SWAP_WRIST_CAMS`（在 `1` 与 `0` 之间切换），然后重新执行 `bash ~/pi05_iq9/scripts/start_ros2_hw.sh` 并刷新 `:8090` 页面。
3. **机械臂卸力或断电重上电后 CAN 失效**：在非示教模式下若发现关节可自由移动（卸力），或机械臂 24V 断电重上电后无响应，先执行 `ip -br link show | grep can` 检查状态；若显示 `DOWN`，执行 `sudo ip link set <canX> up type can bitrate 1000000` 重新拉起（若报 `Broken pipe`，请先拔插对应 USB-to-CAN 适配器再拉起），然后重启硬件驱动 `bash ~/pi05_iq9/scripts/start_ros2_hw.sh`。
4. **`open dma heap failed`**：检查 `/dev/dma_heap/system` 权限及当前用户是否在 `video` 组中。
5. **RealSense 重启后打不开**：`qrb_ros_camera 4.0`（或 `qrb_zerocopy_cam_node` 的 `YUYV` 自动探测）已自动规避 Depth/RGB 节点编号漂移问题；若偶发 USB 抢占，重新运行一次 `bash scripts/start_ros2_hw.sh` 即可。
6. **避免频繁 `--restart-policy`**：IQ9 kernel 6.8 FastRPC 在反复强杀重加载数 GB 模型时易累积内核 DMA-BUF 残留，日常直接用 `start_all.sh` 复用常驻策略节点即可。
