English | [简体中文](README.zh-CN.md)

# Pi0.5 on Qualcomm IQ9 (QCS9075) — Demo Usage & Reproduction Guide

This repository provides the on-device `pi0.5` dual-arm manipulation demo for **Qualcomm Dragonwing IQ9 EVK (QCS9075, Ubuntu 24.04.x LTS, Hexagon HTP v73 NPU)**. Powered by **QIR SDK (`qirp-sdk 2.4.4` / ROS 2 Jazzy)**, it runs 3-camera capture, NPU inference (≈ `500 ms`/step), and closed-loop dual-arm control on a single IQ9 board with no external GPU server or x86 IPC.

### Core Specifications

| Item | Specification |
| --- | --- |
| **Host Platform** | Qualcomm Dragonwing IQ9 EVK (QCS9075, Ubuntu 24.04.x LTS `aarch64`, 34 GiB RAM) |
| **Accelerator** | Dual CDSP Hexagon HTP v73 NPU (`qairt-libs 2.49.0` / QNN `2.48.40`) |
| **Robotic Arms** | Agilex PiPER × 2 (6-DoF + 1 gripper = 7 DOF per arm, 14 DOF total) |
| **Cameras** | 1 × Intel RealSense D435i (front) + 2 × Orbbec Dabai DC1 (left/right wrists), `640×480 rgb8` |
| **Policy Model** | `pi0.5` mixed-precision quantized `folded` model (Vision/Backbone `W8A16` + Action Expert `W4`, `3.5 GB`), `[50, 14]` action chunk |
| **Control Rate** | `control_dt = 0.03 s` (≈ 33.3 Hz), `horizon_steps = 40` (≈ `1.2 s` per chunk) |
| **Web Console** | `http://<IQ9_IP>:8090` (live 3-camera MJPEG preview + **Stop Inference** / **Stop & Home**) |

### System Architecture

```text
  Front RealSense D435i  ──▶ qrb_ros_camera 4.0.0 (realsense_container, DMA-BUF) ──▶ /mid_camera/color/image_raw
  2× Wrist Dabai DC1     ──▶ qrb_zerocopy_cam_node (lib_mem_dmabuf, intra-process) ─▶ /left|right_camera/color/image_raw
                                                                                          │
  Agilex PiPER Arms (CAN)◀──▶ piper_ros2_node.py (--no-cameras) ◀── /left|right_joint_states*
                                                                                          │
  Control Client (Native QIR SDK):                                                        ▼
    • pi05_ros2_client.py ──(/qrb_inference_input_tensor: TensorList)──▶ /pi05_ros2_policy_node (HTP v73, ~500ms)
                          ◀─(/qrb_inference_output_tensor: TensorList)─┘
                                                                                          │
  Web Console (http://<IQ9_IP>:8090): cam_preview_ros2_server.py (on-demand MJPEG + Stop/Home) ◀┘
```

### Safety Notes

- After any code, model, or configuration change, always pass `dry 20` before running `real`.
- To stop safely, click **Stop & Home** / **Stop Inference** on `http://<IQ9_IP>:8090` (or press `Ctrl+C` in the terminal) instead of cutting power directly, which causes the arms to lose holding torque and drop.
- Avoid repeatedly force-killing the policy process (reloading multi-GB QNN models via FastRPC on Kernel 6.8 can accumulate residual kernel DMA-BUF allocations); `start_all.sh` reuses the persistent policy node by default.

---

## Prerequisites

- An IQ9 EVK with Ubuntu 24.04, QIR SDK / ROS 2 Jazzy, and HTP v73 NPU ready;
- System packages installed: `ros-jazzy-librealsense2`, `python3-colcon-common-extensions`, `python3-venv`, `git-lfs`, `v4l-utils`, `can-utils`, `cmake`, `g++`, `pkg-config`, `libopencv-dev`;
- Current user added to the `video` group and configured for passwordless `sudo /usr/sbin/ip link set *`.

---

## 1. Installation & Build

### 1.1 Clone Repository & Set Up Python Virtual Environment

```bash
cd ~
git lfs install
git clone https://github.com/APLUX-Official/Six-Axis-Open-Source-Robotic-Arm.git pi05_iq9
cd ~/pi05_iq9
chmod +x scripts/*.sh runtime/native/build.sh

python3 -m venv --system-site-packages .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt
.venv/bin/python -c "import numpy, cv2, piper_sdk, can, sentencepiece, PIL, rclpy; print('VENV_DEPS_OK')"
# Expected: VENV_DEPS_OK
```

### 1.2 Build C++ Zero-Copy Node & `qrb_camera 4.0.0` RealSense Backend

```bash
cd ~/pi05_iq9

# 1. Build the C++ zero-copy camera node and QNN HTP runner libraries (outputs under runtime/lib/)
bash runtime/native/build.sh

# 2. Build the bundled qrb_camera 4.0.0 RealSense backend (workspace must be at ~/pi05_iq9/qrb_camera_ws)
bash scripts/build_qrb_camera.sh
```

> If `build_qrb_camera.sh` is skipped, `start_ros2_hw.sh` automatically falls back to `qrb_zerocopy_cam_node` for all 3 cameras.

### 1.3 Verify Git LFS Model Weights

The 15 quantized model files (`3.5 GB` total) are tracked via Git LFS under `folded_policy/folded/`:

```bash
cd ~/pi05_iq9 && git lfs pull
du -sh ~/pi05_iq9/folded_policy/folded
cd ~/pi05_iq9/folded_policy/folded && sha256sum -c SHA256SUMS
# Expected: 3.5G and all 15 files report OK
```

---

## 2. Running the Demo

### 2.1 Start Background Services

```bash
bash ~/pi05_iq9/scripts/start_all.sh
```

This launches the hardware drivers (`qrb_ros_camera` + `qrb_zerocopy_cam_node` + `piper_ros2_node.py`), the persistent NPU policy node (`/pi05_ros2_policy_node`), and the `:8090` web console (`http://<IQ9_IP>:8090`).

> To restart individual services, run `start_ros2_hw.sh` (cameras + dual-arm CAN), `start_cam_preview.sh` (`:8090` preview), or `start_ros2_policy.sh` (policy node; pass `--force` when switching models).

### 2.2 Verify QIR SDK / DMA-BUF / FastRPC Pipeline

```bash
source /opt/ros/jazzy/setup.bash
ros2 node list | sort
ros2 topic info -v /qrb_inference_input_tensor | grep -E 'Publisher count|Subscription count|Node name'
ros2 topic info -v /qrb_inference_output_tensor | grep -E 'Publisher count|Subscription count|Node name'
tail -n 5 ~/pi05_iq9/logs/zerocopy_cam.log

PID=$(pgrep -f '[p]i05_ros2_policy_node.py' | head -n 1)
ls -la /proc/$PID/fd | grep fastrpc
curl -fsS http://127.0.0.1:8090/api/status
```

### 2.3 Safe Dry-Run

Dry-run executes all 3 camera subscriptions, `TensorList` packing, NPU inference, and action computation without enabling motors or sending CAN commands:

```bash
bash ~/pi05_iq9/scripts/run_knife_spoon.sh dry 20
```

Expected output includes `[QIR-SDK TensorList] req=... npu=~500ms`, `Executed control steps: 20`, `Fallback hold steps: 0`, and `Average control step time: ~50–80 ms` (step-clamping log warnings are normal).

### 2.4 Real-Robot Execution & Stop

After confirming the workspace is clear, arms are at home, and `http://<IQ9_IP>:8090` is open:

```bash
# Defaults to 10000 steps if omitted; 300 steps (~90 s) is recommended for a single acceptance round
bash ~/pi05_iq9/scripts/run_knife_spoon.sh real 300
```

- **Stop & Smooth Homing**: Click **Stop Inference** / **Stop & Home** on `http://<IQ9_IP>:8090`, press `Ctrl+C` once in the terminal (`2.5 s` smooth homing; press a second time after `1 s` to force-abort), or run `pkill -INT -f '[p]i05_ros2_client.py'`.
- **Stop All Background Services**:
  ```bash
  bash ~/pi05_iq9/scripts/stop_all.sh
  ```

---

## 3. Key Parameters

### 3.1 `~/pi05_iq9/nodes/pi05_ros2_client.py`

| Parameter | Default | Description & Tuning |
| --- | --- | --- |
| `prompt` | `"pick up the knife and the spoon, and place them into separate boxes"` | Fixed task prompt (trained on `knife and spoon`, generalizes to fork; keep unchanged) |
| `horizon_steps` | `40` | Steps executed per `[50, 14]` action chunk; smaller refreshes faster, larger is smoother |
| `control_dt` | `0.03` | Control step period in seconds (≈ 33.3 Hz; `40 × 0.03 = 1.2 s`/chunk) |
| `inference_latency_p95_ms` | `550.0` | P95 inference latency estimate (ms); too small triggers `Fallback hold steps > 0` |
| `max_hold_steps` | `40` | Max hold steps while waiting for the next action chunk |
| `max_arm_joint_delta_per_step` | `0.03` | Max joint delta per step (rad); tunable within `0.025–0.035` |
| `smooth_alpha` | `0.35` | Joint EMA smoothing factor (`0–1`); lower is softer |

### 3.2 Driver & Preview Configuration

- **CAN serial binding**: `LEFT_CAN_SERIAL` / `RIGHT_CAN_SERIAL` at lines 18–19 of `~/pi05_iq9/scripts/start_ros2_hw.sh` (or override with `LEFT_CAN=can0 RIGHT_CAN=can1 bash ~/pi05_iq9/scripts/start_ros2_hw.sh`).
- **Wrist camera swap**: `SWAP_WRIST_CAMS` at line 22 of `~/pi05_iq9/scripts/start_ros2_hw.sh` (or pass `SWAP_WRIST_CAMS=1`).
- **`:8090` preview server**: `~/pi05_iq9/nodes/cam_preview_ros2_server.py` supports `--port` (default `8090`) and `--quality` (default `80`).

---

## 4. Troubleshooting

| Symptom | Likely Cause | Resolution |
| --- | --- | --- |
| **`:8090` shows black frames at `0.0 fps`** | `start_ros2_hw.sh` not running or camera node exited | Run `bash ~/pi05_iq9/scripts/start_ros2_hw.sh` and check `~/pi05_iq9/logs/zerocopy_cam.log` |
| **Wrist cameras or arms are swapped** | Wrist camera serial order or CAN serial binding reversed | Pass `SWAP_WRIST_CAMS=1` for wrist cameras; swap `LEFT_CAN_SERIAL` / `RIGHT_CAN_SERIAL` in `start_ros2_hw.sh` for arms |
| **`sha256sum -c` fails on model weights** | Cloned without `git-lfs` or interrupted LFS pull | Run `cd ~/pi05_iq9 && git lfs install && git lfs pull` and re-verify |
| **Policy node exits or stalls before `ready`** | Missing weights, bad `ADSP_LIBRARY_PATH`, or OOM | Check `tail -n 50 ~/pi05_iq9/logs/ros2_policy.log`, verify 15 files in `folded/` and > `10 GiB` free RAM |
| **`open dma heap failed`** | User not in `video` group or SSH session not refreshed | Run `sudo usermod -aG video "$USER"` and re-login via SSH |
| **Available RAM steadily drops (< `15 GiB`)** | Repeatedly force-killing/reloading policy node leaks FastRPC | Reuse the persistent policy node; run `sudo reboot` to reclaim if already accumulated |
