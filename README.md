English | [简体中文](README.zh-CN.md)

# Pi0.5 on Qualcomm IQ9 (QCS9075) — On-Device Dual-Arm Deployment Guide with QIR SDK

This project implements closed-loop `pi0.5` VLA model inference and dual-arm control on a single **Qualcomm IQ9 (QCS9075, Ubuntu 24.04, Hexagon HTP v73 NPU)** board using **QIR SDK (`qirp-sdk` / ROS 2 Jazzy)**, driving **two Agilex PiPER USB robotic arms and three USB cameras**.

- **Single-Board Closed-Loop Control**: No external GPU server or industrial PC is required. Camera capture, DMA-BUF zero-copy transport, NPU inference (~`500 ms`/step), and dual-arm control all run on a single IQ9 board.
- **Full QIR SDK Pipeline**: `qrb_ros_camera 4.0` (RealSense backend) + `lib_mem_dmabuf` / `qrb_ros_transport_image_type` (DMA-BUF zero-copy) + `qrb_ros_tensor_list_msgs/TensorList` + `QAIRT / QNN HTP v73` + `FastRPC`.
- **Web Console (`:8090`)**: On-demand MJPEG over HTTP live preview for all three cameras (`<100 ms` latency, zero encoding overhead when idle) plus **"Stop Inference" / "Stop & Home"** emergency-stop buttons.

### Related Documentation

- [QIR-SDK Usage Inventory](docs/QIR_SDK_USAGE.md)
- [IQ9 WebSocket Policy Bridge Service](folded_policy/ws_bridge/README.md)

---

## 1. System Architecture

```text
  Front RealSense D435i  ──▶ qrb_ros_camera 4.0 (realsense_container, DMA-BUF) ──▶ /mid_camera/color/image_raw
  2× Wrist Dabai DC1     ──▶ qrb_zerocopy_cam_node (lib_mem_dmabuf, intra-process) ─▶ /left|right_camera/color/image_raw
                                                                                          │
  Agilex PiPER Arms (CAN)◀──▶ piper_ros2_node.py (--no-cameras) ◀── /left|right_joint_states*
                                                                                          │
  Control Client (choose one):                                                            ▼
    • Native QIR SDK: pi05_ros2_client.py ──(qrb_ros_tensor_list_msgs/TensorList)──▶ /pi05_ros2_policy_node (HTP v73)
    • WebSocket Bridge: pi05_ws_client.py ──▶ policy_server_v2_ros2.py (:16673) ───▶ /pi05_ros2_policy_node (HTP v73)
                                                                                          │
  Web Preview & E-Stop (:8090): cam_preview_ros2_server.py (on-demand MJPEG over HTTP + Stop/Home) ◀──┘
```

---

## 2. Hardware Bill & Wiring (Bare-Metal IQ9 + Agilex USB Robotic Arms)

| Component                 | Qty | Interface & Wiring Notes                                                                                    |
| ------------------------- | --- | ----------------------------------------------------------------------------------------------------------- |
| **Qualcomm IQ9 Dev Board**| 1   | Ubuntu 24.04.4 LTS (aarch64), QCS9075 (dual CDSP HTP v73)                                                   |
| **Agilex PiPER Arms**     | 2   | Each arm connects via 1 **USB-to-CAN adapter (candleLight / gs_usb)** plugged into IQ9 through a USB-C Hub |
| **Intel RealSense D435i** | 1   | Front main camera, recommended on a **USB 3.0** port                                                        |
| **Orbbec Dabai DC1**      | 2   | Left-wrist / right-wrist cameras connected via USB Hub                                                      |

### 2.1 Verify USB-CAN and Camera Enumeration (Permanent Serial Binding)

After connecting all cables and powering on the robotic arms, `can0`/`can1` interface names may drift across unplug/replug or reboots. Identify the left and right arms by **unplugging one adapter and comparing hardware serial numbers (`ID_SERIAL_SHORT`)**:

```bash
# 1. Unplug the left arm's USB-to-CAN adapter and query the remaining online CAN interface (this is the physical right arm)
for i in /sys/class/net/can*; do
  echo "=== $(basename "$i") ==="
  udevadm info -q property -p "$i" | grep ID_SERIAL_SHORT
done

# 2. Replug the left arm's USB-to-CAN adapter, wait 2s, and run the same command; the newly appearing ID_SERIAL_SHORT is the physical left arm
for i in /sys/class/net/can*; do
  echo "=== $(basename "$i") ==="
  udevadm info -q property -p "$i" | grep ID_SERIAL_SHORT
done

# 3. Check the 3 USB camera devices
ls -la /dev/v4l/by-id/
```

> **Tip**: Write the identified serial numbers into `LEFT_CAN_SERIAL` and `RIGHT_CAN_SERIAL` (lines 18–19) of [start_ros2_hw.sh](scripts/start_ros2_hw.sh) to permanently bind the left and right arms by serial number (default fallback: `can1` = left arm, `can0` = right arm). If the left and right arms move in swapped directions, swap those two serial numbers or temporarily run `LEFT_CAN=can0 RIGHT_CAN=can1 bash scripts/start_ros2_hw.sh`.

---

## 3. From-Scratch Setup on Bare-Metal IQ9

### Step 1: Install QIR SDK (`qirp-sdk` + ROS 2 Jazzy + QNN)

1. Follow Qualcomm's official documentation to install **QIR SDK (Ubuntu 24.04 / ROS 2 Jazzy)** on IQ9 and ensure the following core packages are present:
   - `qirp-sdk`, `qairt-libs`, `qairt-headers`, `qairt-dsp-binaries`, `qcom-fastrpc1`
   - `ros-jazzy-qrb-ros-tensor-list-msgs`, `ros-jazzy-lib-mem-dmabuf`, `ros-jazzy-qrb-ros-transport-image-type`
2. Verify the HTP v73 NPU hardware path:
   ```bash
   export ADSP_LIBRARY_PATH="/usr/share/qcom/sa8775p/Qualcomm/SA8775P-RIDE/dsp/cdsp;/usr/share/qcom/sa8775p/Qualcomm/SA8775P-RIDE/dsp/cdsp1;/usr/lib/rfsa/adsp;/dsp"
   qnn-platform-validator --backend dsp --testBackend
   # Expected output includes: Hexagon Architecture V73 and Unit Test: Passed
   ```

### Step 2: Install System Dependencies and Configure Permissions

```bash
sudo apt-get update
sudo apt-get install -y \
  ros-jazzy-librealsense2 \
  python3-colcon-common-extensions \
  python3-venv \
  v4l-utils \
  can-utils \
  cmake g++ pkg-config libopencv-dev

# 1. Ensure the current user is in the video group (for camera and /dev/dma_heap/system access)
sudo usermod -aG video "$USER"

# 2. Configure passwordless ip link (allows start_ros2_hw.sh to bring up 1 Mbps CAN automatically)
echo "$USER ALL=(root) NOPASSWD: /usr/sbin/ip link set *" | sudo tee /etc/sudoers.d/piper-can
sudo chmod 0440 /etc/sudoers.d/piper-can
```

*(Re-login via SSH after `usermod` so the new group membership takes effect.)*

### Step 3: Clone the Repository and Set Up the Python Virtual Environment

```bash
cd ~
# Initialize Git LFS and clone this repository into ~/pi05_iq9
git lfs install
git clone https://github.com/APLUX-Official/Six-Axis-Open-Source-Robotic-Arm.git pi05_iq9
cd ~/pi05_iq9
chmod +x scripts/*.sh runtime/native/build.sh folded_policy/ws_bridge/*.sh

# Use --system-site-packages to inherit ROS 2 Jazzy's rclpy and qrb_ros_tensor_list_msgs
python3 -m venv --system-site-packages .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt
```

### Step 4: Build the C++ Zero-Copy Camera Node and QNN Runner Libraries

```bash
cd ~/pi05_iq9
bash runtime/native/build.sh
```

A successful build generates the following artifacts under `runtime/lib/`:

- `libqnn_runner.so` (QNN HTP v73 + DMA-BUF runtime library)
- `libqrb_vision_bridge.so`
- `qrb_zerocopy_cam_node` (C++ intra-process `lib_mem_dmabuf` zero-copy camera container)

### Step 5: (Recommended) Build the `qrb_camera 4.0.0` RealSense Backend

The `ros-jazzy-qrb-ros-camera` (`2.0.2`) package in the default `apt` repository only ships the MIPI QMMF backend and lacks the USB RealSense backend. This repository bundles Qualcomm's newer `qualcomm-qrb-ros` sources (`plugin_discovery`, `lib_mem_dmabuf 1.1.3`, `qrb_ros_transport 1.4.0`, `qrb_camera 4.0.0`, `qrb_ros_camera 4.0.0`) under `~/pi05_iq9/qrb_camera_ws/src/`. Build them with one command:

```bash
cd ~/pi05_iq9
bash scripts/build_qrb_camera.sh
```

> **Note**: `qrb_camera_ws` must be located at `~/pi05_iq9/qrb_camera_ws` (`start_ros2_hw.sh` checks `$BASE_DIR/qrb_camera_ws/install/setup.bash`). If you skip this step, `start_ros2_hw.sh` automatically falls back to `qrb_zerocopy_cam_node` to handle all 3 cameras (still using `lib_mem_dmabuf` zero-copy transport).

### Step 6: Verify the Offline-Compiled QNN v73 Quantized Model Weights

This repository includes the pre-compiled QNN v73 quantized model weights (~`3.5 GB` total) via **Git LFS** under `~/pi05_iq9/folded_policy/folded/`. If LFS files were not automatically downloaded during `git clone`, pull and verify their SHA256 checksums:

```bash
cd ~/pi05_iq9
git lfs pull
cd ~/pi05_iq9/folded_policy/folded && sha256sum -c SHA256SUMS
```

Complete file list (`3.5G` total):

- **Quantized `folded` model (Vision/Backbone `W8A16` + Action Expert `W4` mixed-precision quantization, ~`500 ms`/step)** → `~/pi05_iq9/folded_policy/folded/`:
  - `vision_encoder.serialized.bin` + `vision_encoder_binary_info.json`
  - `backbone_part{1,2,3}.serialized.bin` + `backbone_part{1,2,3}_binary_info.json`
  - `action_expert_per.serialized.bin` + `action_expert_per_binary_info.json`
  - `prefix_embedding_fp16.npy`, `norm_stats.json`, `paligemma_tokenizer.model`, `runtime_config.json`, `SHA256SUMS`

---

## 4. Startup and Testing Workflow

> **Recommended First-Time Order**: Start the background services and verify all 3 camera views on `http://<IQ9_IP>:8090` plus left/right arm CAN binding first, then run `run_knife_spoon.sh dry 20` for a dry-run check; only proceed to `run_knife_spoon.sh real 300` after the dry-run passes.

### 4.1 Launch All Background Services

```bash
bash ~/pi05_iq9/scripts/start_all.sh
```

This script starts:

1. `qrb_ros_camera` (front RealSense) + `qrb_zerocopy_cam_node` (wrist cameras) + `piper_ros2_node.py` (dual-arm CAN);
2. `/pi05_ros2_policy_node` (persistent QNN HTP v73 inference service, automatically waits until warmup finishes);
3. `:8090` Web preview & emergency-stop/home console (`cam_preview_ros2_server.py`, providing on-demand `/stream/{cam}` MJPEG, `/snap/{cam}`, `/api/status`, `/api/stop`, and `/api/stop_and_home`).

> **Important**: By default, `start_all.sh` **reuses an already-running policy node** (to prevent repeated QNN process kills from leaking kernel DMA-BUF allocations). Pass `--restart-policy` only when switching models.

### 4.2 Check Camera Feeds and Logs

- Open `http://<IQ9_IP>:8090` in a browser and switch between `mid / left / right / side-by-side` to verify all three camera feeds.
- Inspect the logs in a terminal:
  ```bash
  tail -n 15 ~/pi05_iq9/logs/ros2_policy.log     # Verify QNN warmup and ready status
  tail -n 5  ~/pi05_iq9/logs/zerocopy_cam.log    # Verify [QRB-ZeroCopy] fds and incrementing frame counts
  ```

### 4.3 Dry-Run Test

```bash
bash ~/pi05_iq9/scripts/run_knife_spoon.sh dry 20
```

Expected output includes:

- `[QIR-SDK] /mid_camera/color/image_raw publishers=['realsense_camera']` (or `qrb_usb_cam_node`)
- `[QIR-SDK TensorList] ... npu=~500ms topic=/qrb_inference_output_tensor`
- `Executed control steps: 20` and `Fallback hold steps: 0`.

### 4.4 Real-Robot Execution and Emergency Stop / Home

```bash
# Run on real hardware (ensure the workspace is clear and :8090 console is open; 300 steps recommended per acceptance round)
bash ~/pi05_iq9/scripts/run_knife_spoon.sh real 300
```

- **Stop anytime and smoothly return to home (no physical E-stop button; cutting power directly is not recommended)**:
  - Click **"Stop Inference"** or **"Stop & Home"** at the top of `http://<IQ9_IP>:8090` (both smoothly return the arms to home);
  - Or press **`Ctrl+C`** in the terminal (waits `2.5s` for smooth homing; press again after 1s to force-abort);
  - Or run: `pkill -INT -f '[p]i05_(ros2|ws)_client.py'`.

### 4.5 (Optional) OpenPI WebSocket Client Comparison Test

```bash
# 1. Start the :16673 WebSocket bridge (still calls the persistent policy node via /qrb_inference_*_tensor, so run start_all.sh first)
cd ~/pi05_iq9/folded_policy && mkdir -p logs
nohup ./ws_bridge/start_websocket_policy.sh --host 127.0.0.1 --port 16673 \
  </dev/null >logs/websocket_policy.log 2>&1 &
curl -fsS http://127.0.0.1:16673/healthz

# 2. Run the WebSocket client without assembling TensorList on the client side (also works with a remote GPU server via WS_HOST/WS_PORT)
WS_HOST=127.0.0.1 WS_PORT=16673 bash ~/pi05_iq9/scripts/run_knife_spoon_ws.sh dry 20
```

### 4.6 Stop All Background Services

```bash
bash ~/pi05_iq9/scripts/stop_all.sh
pkill -f '[p]olicy_server_v2_ros2.py' || true
```

---

## 5. Verifying Native QIR SDK Usage

```bash
source /opt/ros/jazzy/setup.bash
ros2 node list
ros2 topic info -v /qrb_inference_input_tensor
ros2 topic info -v /qrb_inference_output_tensor
curl -fsS http://127.0.0.1:8090/api/status

# Inspect FastRPC NPU handles and DMA-BUF mappings held by the inference process
PID=$(pgrep -f '[p]i05_ros2_policy_node.py')
ls -la /proc/$PID/fd | grep fastrpc
awk '{print $6}' /proc/$PID/maps | grep -E 'Qnn|cdsprpc|dmabuf' | sort -u
```

---

## 6. Troubleshooting

1. **Arms move in swapped/outward directions**: Swap `LEFT_CAN_SERIAL` and `RIGHT_CAN_SERIAL` in `start_ros2_hw.sh`.
2. **Left/right wrist camera feeds are swapped**: Toggle `SWAP_WRIST_CAMS` (`1` ↔ `0`) in `start_ros2_hw.sh`, then re-run `bash ~/pi05_iq9/scripts/start_ros2_hw.sh` and refresh `:8090`.
3. **Arm goes limp or CAN drops after power-cycling arms**: If any joint moves freely in non-teach mode (loss of holding torque), or an arm stops responding after a 24V power-cycle, check `ip -br link show | grep can`. If an interface is `DOWN`, bring it back up with `sudo ip link set <canX> up type can bitrate 1000000` (if `Broken pipe` occurs, unplug and replug that USB-to-CAN adapter first), then re-run `bash ~/pi05_iq9/scripts/start_ros2_hw.sh`.
4. **`open dma heap failed`**: Check permissions on `/dev/dma_heap/system` and ensure your user is in the `video` group.
5. **RealSense fails to open after reboot**: `qrb_ros_camera 4.0` (or `YUYV` auto-probing in `qrb_zerocopy_cam_node`) automatically avoids Depth/RGB node index drift. If occasional USB contention occurs, re-run `bash scripts/start_ros2_hw.sh`.
6. **Avoid frequent `--restart-policy`**: On IQ9 kernel 6.8, repeatedly force-killing and reloading multi-GB models via FastRPC can accumulate residual kernel DMA-BUF allocations. For daily use, run `start_all.sh` to reuse the persistent policy node.
