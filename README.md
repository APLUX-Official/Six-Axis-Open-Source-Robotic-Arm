English | [简体中文](README.zh-CN.md)

# Pi0.5 on Qualcomm IQ9 (QCS9075) — On-Device Dual-Arm Software Deployment & Reproduction Guide

This repository implements closed-loop `pi0.5` VLA inference and dual-arm control on a single **Qualcomm Dragonwing IQ9 EVK (QCS9075, Ubuntu 24.04.x LTS, Hexagon HTP v73 NPU)** board using **QIR SDK (`qirp-sdk 2.4.4` / ROS 2 Jazzy)**, driving **two Agilex PiPER USB robotic arms and three USB cameras** with no external GPU server or x86 IPC required.

### Core Specifications

| Item | Specification |
| --- | --- |
| **Host Platform** | Qualcomm Dragonwing IQ9 EVK (QCS9075), Ubuntu 24.04.x LTS (`aarch64`, 34 GiB RAM, Kernel `6.8.0-*-qcom`) |
| **Accelerator** | Dual CDSP Hexagon HTP v73 NPU (`qairt-libs 2.49.0` / model compiled with QNN `2.48.40`) |
| **Robotic Arms** | Agilex PiPER × 2 (6-DoF + 1 gripper = 7 DOF per arm, 14 DOF total) |
| **Cameras** | 1 × Intel RealSense D435i (front) + 2 × Orbbec Dabai DC1 (left/right wrists), `640×480 rgb8` |
| **Policy Model** | `pi0.5` mixed-precision quantized `folded` model (Vision/Backbone `W8A16` + Action Expert `W4`, KV Cache `uint8`, `3.5 GB`), ~`500 ms` per NPU step (outputs `[50, 14]` action chunk) |
| **Control Rate** | `control_dt = 0.03 s` (~33.3 Hz smooth dispatch), `horizon_steps = 40` (~`1.2 s` per chunk) |
| **Web Console** | `http://<IQ9_IP>:8090` (live 3-camera MJPEG preview + **Stop Inference** / **Stop & Home** safety controls) |

### Safety Redlines

1. **Never power on before checking wiring**: IQ9 (`12V 5A`) and the robotic arms (`24V 10A`) use separate power supplies—verify port silkscreen labels and polarity first.
2. **Never skip dry-run before real-robot execution**: After any code, model, or wiring change, always pass `bash ~/pi05_iq9/scripts/run_knife_spoon.sh dry 20` before running `real`.
3. **Prefer the `<IQ9_IP>:8090` Stop button**: There is no physical E-stop button; cutting 24V power directly causes the arms to lose holding torque and drop. Click **Stop & Home** / **Stop Inference** at the top of `http://<IQ9_IP>:8090` (or press `Ctrl+C` in the terminal) first, and cut 24V power only in an unrecoverable emergency (keep hands clear of the arms).
4. **Avoid repeatedly force-killing the policy process**: On Kernel 6.8, repeatedly force-killing and reloading multi-GB QNN models via FastRPC can accumulate residual kernel DMA-BUF allocations. Use `start_ros2_hw.sh` / `start_cam_preview.sh` (or `start_all.sh`, which reuses the persistent policy node by default).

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

---

## 1. IQ9 System & Software Environment Setup

> If using an already-flashed test board, quickly verify **Sections 1.2 and 1.3** and jump to **Section 2**. For a bare-metal IQ9, follow **Sections 1.1–1.7** in order.

### 1.1 Flash Ubuntu 24.04 & Obtain `<IQ9_IP>` / SSH Login

1. Follow Qualcomm's official documentation to flash the **Ubuntu 24.04 IQ-9075** image via `USB0 (ADB)`. Unplug the flashing cable afterward (`USB0` remains unconnected at runtime), connect Ethernet and the `12V 5A` power supply, and boot the board.
2. Log in over the debug UART (`ubuntu`/`ubuntu`, change password on first login) and query the wired `end0` IPv4 address (denoted `<IQ9_IP>` below):
   ```bash
   cat /etc/os-release | grep -E '^PRETTY_NAME='
   # Expected: PRETTY_NAME="Ubuntu 24.04.4 LTS"

   ip -4 -br addr show end0
   # Expected: end0             UP             192.168.128.90/24
   ```
3. Log in over SSH from a PC on the same LAN:
   ```bash
   ssh ubuntu@<IQ9_IP>
   ```

### 1.2 Network & Package Source Pre-Check

The repository and 3.5 GB Git LFS model weights are hosted on GitHub. Verify connectivity from IQ9 before setup:

```bash
# 1. Check GitHub repository and LFS server
curl -I -m 5 https://github.com/APLUX-Official/Six-Axis-Open-Source-Robotic-Arm

# 2. Check PyPI
curl -I -m 5 https://pypi.org/
```

Both should return `HTTP/2 200`. If PyPI is slow, pass `-i https://pypi.tuna.tsinghua.edu.cn/simple` to `pip install`.

### 1.3 Install QIR SDK & Verify HTP v73 NPU Path

1. Configure the QIR PPA and install **QIR SDK (Ubuntu 24.04 / ROS 2 Jazzy)** per Qualcomm's documentation (skip the flashing chapter if already done in 1.1).
2. Verify core package versions:
   ```bash
   dpkg-query -W -f='${Package} ${Version}\n' \
     qairt-dsp-binaries \
     qairt-headers \
     qairt-libs \
     qcom-fastrpc1 \
     qirp-sdk \
     ros-jazzy-lib-mem-dmabuf \
     ros-jazzy-qrb-ros-tensor-list-msgs \
     ros-jazzy-qrb-ros-transport-image-type
   ```
   Expected versions: `qairt-* 2.49.0-0ubuntu1~bpo24.04.2`, `qcom-fastrpc1 1.0.15+repack2`, `qirp-sdk 2.4.4+ubuntu1`, `ros-jazzy-lib-mem-dmabuf 1.1.0ubuntu1`, `ros-jazzy-qrb-ros-tensor-list-msgs 1.0.0`, `ros-jazzy-qrb-ros-transport-image-type 1.3.0ubuntu1`.
3. Verify the Hexagon HTP v73 NPU backend (`ADSP_LIBRARY_PATH` is built into `start_ros2_policy.sh`; only export manually for this check):
   ```bash
   export ADSP_LIBRARY_PATH="/usr/share/qcom/sa8775p/Qualcomm/SA8775P-RIDE/dsp/cdsp;/usr/share/qcom/sa8775p/Qualcomm/SA8775P-RIDE/dsp/cdsp1;/usr/lib/rfsa/adsp;/dsp"
   qnn-platform-validator --backend dsp --testBackend
   # Expected: Backend Hardware : Supported / Backend Libraries : Found / Unit Test : Passed
   ```

### 1.4 Install System Dependencies & Configure Permissions

```bash
sudo apt-get update
sudo apt-get install -y \
  ros-jazzy-librealsense2 \
  python3-colcon-common-extensions \
  python3-venv \
  git-lfs \
  v4l-utils \
  can-utils \
  cmake g++ pkg-config libopencv-dev

# 1. Add current user to video group (for V4L2 cameras and /dev/dma_heap/system)
sudo usermod -aG video "$USER"

# 2. Allow passwordless ip link (for start_ros2_hw.sh to bring up can0/can1)
echo "$USER ALL=(root) NOPASSWD: /usr/sbin/ip link set *" | sudo tee /etc/sudoers.d/piper-can
sudo chmod 0440 /etc/sudoers.d/piper-can
```

> **Note**: Log out and re-login via SSH after `usermod` so the `video` group takes effect, then verify with `groups | grep video && sudo -n -l | grep 'ip link set'`.

### 1.5 Clone Repository & Set Up Python Virtual Environment

```bash
cd ~
git lfs install
git clone https://github.com/APLUX-Official/Six-Axis-Open-Source-Robotic-Arm.git pi05_iq9
cd ~/pi05_iq9
chmod +x scripts/*.sh runtime/native/build.sh
git log -1 --oneline
```

Create a virtual environment inheriting system ROS 2 Jazzy packages and install Python dependencies:

```bash
python3 -m venv --system-site-packages .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt
.venv/bin/python -c "import numpy, cv2, piper_sdk, can, sentencepiece, PIL, rclpy; print('VENV_DEPS_OK')"
# Expected: VENV_DEPS_OK
```

### 1.6 Build C++ Zero-Copy Nodes & `qrb_camera 4.0.0` RealSense Backend

1. Build the C++ zero-copy wrist camera node and QNN HTP runner libraries:
   ```bash
   cd ~/pi05_iq9
   bash runtime/native/build.sh
   # Expected: [100%] Built target qrb_zerocopy_cam_node; generates libqnn_runner.so, libqrb_vision_bridge.so, qrb_zerocopy_cam_node under runtime/lib/
   ```
2. Build the bundled `qrb_camera 4.0.0` RealSense backend (default `apt` `2.0.2` lacks RealSense support):
   ```bash
   cd ~/pi05_iq9
   bash scripts/build_qrb_camera.sh
   ls -lh ~/pi05_iq9/qrb_camera_ws/install/setup.bash \
          ~/pi05_iq9/qrb_camera_ws/install/qrb_camera/lib/camera/libcamera_backend_realsense.so
   # Expected: Summary: 5 packages finished ... qrb_camera_ws build succeeded
   ```

> **Path Constraint & Fallback**: The workspace must reside at `~/pi05_iq9/qrb_camera_ws` (not `~/qrb_camera_ws`). If skipped, `start_ros2_hw.sh` automatically falls back to `qrb_zerocopy_cam_node` for all 3 cameras.

### 1.7 Pull & Verify Git LFS Quantized Model Weights

The quantized `folded` model (Vision/Backbone `W8A16` + Action Expert `W4`, `3.5 GB` total, 15 files) is tracked via Git LFS under `folded_policy/folded/`:

```bash
cd ~/pi05_iq9 && git lfs pull
du -sh ~/pi05_iq9/folded_policy/folded
cd ~/pi05_iq9/folded_policy/folded && sha256sum -c SHA256SUMS
# Expected: 3.5G and all 15 files report OK
```

---

## 2. Power-On Self-Check, `:8090` Preview & Left/Right Direction Binding

### 2.1 Hardware Enumeration Self-Check

Power on the IQ9 (`12V 5A`) first, wait for boot, then power on both robotic arms (`24V 10A`) and verify via SSH:

```bash
# [Check 1] Verify 2 CAN interfaces are enumerated (DOWN before activation is normal)
ip -br link show | grep can

# [Check 2] Verify 3 USB camera primary capture nodes (1 RealSense + 2 distinct Dabai DC1 serials)
ls -la /dev/v4l/by-id/ | grep 'video-index0'
```

### 2.2 Start Hardware Nodes & `<IQ9_IP>:8090` Preview Server

> **Always start `start_ros2_hw.sh` before `start_cam_preview.sh`**: `cam_preview_ros2_server.py` subscribes to ROS 2 image topics; without the hardware nodes running, `:8090` shows black frames at `0.0 fps`.

```bash
bash ~/pi05_iq9/scripts/start_ros2_hw.sh
bash ~/pi05_iq9/scripts/start_cam_preview.sh
```

Expected output includes `Started qrb_ros_camera realsense_container`, `Started qrb_zerocopy_cam_node`, `Started piper_ros2_node.py`, and `Started cam_preview_ros2_server.py (PORT=8090)`. Open `http://<IQ9_IP>:8090` in a browser on the LAN.

### 2.3 Left/Right Wrist Camera Verification & Software Swap

Standing behind the arms facing the table (`left` on your left, `right` on your right), wave your hand in front of the left gripper and verify that only `left` shows movement on `http://<IQ9_IP>:8090`. If swapped, run:

```bash
SWAP_WRIST_CAMS=1 bash ~/pi05_iq9/scripts/start_ros2_hw.sh
```

Once confirmed, edit line 22 of `~/pi05_iq9/scripts/start_ros2_hw.sh` to `SWAP_WRIST_CAMS=${SWAP_WRIST_CAMS:-1}` to make it permanent.

### 2.4 Left/Right Arm (CAN) Non-Destructive Verification & Permanent Serial Binding

> **Prerequisite**: `start_ros2_hw.sh` must be running and both arms powered (`24V`). If the arms hold damping torque, use Method A (never force joints by hand).

#### Method A: Unplug One CAN Adapter + Permanent Serial Binding

1. **Unplug the left arm's** USB-to-CAN adapter. Because `can0`/`can1` names may drift across unplug/replug, query the `ID_SERIAL_SHORT` of the remaining online CAN interface (this is the **physical right arm**):
   ```bash
   for i in /sys/class/net/can*; do
     echo "=== $(basename "$i") ==="
     udevadm info -q property -p "$i" | grep ID_SERIAL_SHORT
   done
   ```
2. **Replug the left arm's** USB-to-CAN adapter, wait 2 seconds, and run the same command (the original serial = **physical right arm**, the newly appearing serial = **physical left arm**):
   ```bash
   for i in /sys/class/net/can*; do
     echo "=== $(basename "$i") ==="
     udevadm info -q property -p "$i" | grep ID_SERIAL_SHORT
   done
   ```
3. **Write permanent serial binding** into lines 18–19 of `~/pi05_iq9/scripts/start_ros2_hw.sh`:
   ```bash
   LEFT_CAN_SERIAL=${LEFT_CAN_SERIAL:-<left_arm_ID_SERIAL_SHORT>}
   RIGHT_CAN_SERIAL=${RIGHT_CAN_SERIAL:-<right_arm_ID_SERIAL_SHORT>}
   ```
4. Save and run `bash ~/pi05_iq9/scripts/start_ros2_hw.sh`, confirming `LEFT_CAN` and `RIGHT_CAN` match the interface-to-serial mapping from Step 2.

#### Method B: Single-Shot Joint Feedback Check (Optional)

If the arms are disabled (or after supporting the arm and running `ros2 service call /piper/disable std_srvs/srv/Trigger "{}"`), read left-arm joint feedback:

```bash
source /opt/ros/jazzy/setup.bash
ros2 topic echo --once /left_joint_states_feedback --field position
```

Gently move the left gripper and run it again: if values change, left-arm binding is correct; if moving the right arm changes it instead, swap `LEFT_CAN_SERIAL` / `RIGHT_CAN_SERIAL` per Method A.

### 2.5 Arm Limp Check & CAN Recovery After Power-Cycle

If any joint moves freely by hand in non-teach mode (limp / loss of holding torque), or after power-cycling the 24V arm supply:

1. **Check CAN interface state and logs**:
   ```bash
   ip -br link show | grep can
   tail -n 10 ~/pi05_iq9/logs/ros2_hw.log   # Healthy logs have no SEND_MESSAGE_FAILED (100017) spam
   ```
2. **If an interface is `DOWN`, bring CAN back up** (example for `can0`; repeat for `can1`; required after every 24V power-cycle):
   ```bash
   sudo ip link set can0 down 2>/dev/null || true
   sudo ip link set can0 up type can bitrate 1000000
   ip -br link show | grep can
   ```
   > If `RTNETLINK answers: Broken pipe` occurs or the port remains `DOWN`, unplug that USB-to-CAN adapter from the Type-C Hub for 2 seconds, replug it, and re-run `sudo ip link set can0 up type can bitrate 1000000` until both are `UP`.
3. **Restart hardware nodes and verify enable** (after ensuring 60 cm clearance and natural home pose):
   ```bash
   bash ~/pi05_iq9/scripts/start_ros2_hw.sh
   source /opt/ros/jazzy/setup.bash
   ros2 service call /piper/enable std_srvs/srv/Trigger "{}"
   # Expected: response: std_srvs.srv.Trigger_Response(success=True, message='Arms enabled')
   ```

---

## 3. Policy Service Startup, QIR SDK Verification & Safe Dry-Run

### 3.1 Start Persistent NPU Policy Node

Loads the 3.5 GB model and runs 1 warmup inference (~15–25 seconds):

```bash
bash ~/pi05_iq9/scripts/start_ros2_policy.sh
sleep 25
tail -n 10 ~/pi05_iq9/logs/ros2_policy.log
```

Expected output includes `QNN warmup 5xx.x ms` and `pi05_ros2_policy_node ready: sub=/qrb_inference_input_tensor -> pub=/qrb_inference_output_tensor`.

> `start_ros2_policy.sh` reuses an already-ready policy node by default; pass `--force` only when switching model weights.

### 3.2 QIR SDK / DMA-BUF / FastRPC Verification

Run after both **2.2** and **3.1** are up:

```bash
source /opt/ros/jazzy/setup.bash

# 1. Running ROS 2 nodes (/qrb_usb_cam_node replaces /realsense_* if qrb_camera_ws was skipped)
ros2 node list | sort

# 2. Front camera publisher and QIR SDK TensorList endpoints
ros2 topic info -v /mid_camera/color/image_raw | grep -E 'Node name|Topic type'
ros2 topic info -v /qrb_inference_input_tensor | grep -E 'Publisher count|Subscription count|Node name'
ros2 topic info -v /qrb_inference_output_tensor | grep -E 'Publisher count|Subscription count|Node name'

# 3. Wrist camera resolution and DMA-BUF zero-copy frame counters (fixed fd, incrementing n)
grep 'Resolved camera' ~/pi05_iq9/logs/zerocopy_cam.log | tail -n 2
tail -n 5 ~/pi05_iq9/logs/zerocopy_cam.log

# 4. FastRPC NPU handle and QNN/DMA-BUF shared library mappings
PID=$(pgrep -f '[p]i05_ros2_policy_node.py' | head -n 1)
ls -la /proc/$PID/fd | grep fastrpc
awk '{print $6}' /proc/$PID/maps | grep -E 'Qnn|cdsprpc|dmabuf' | sort -u

# 5. :8090 preview status (active_clients should be 0 when no browser is open)
curl -fsS http://127.0.0.1:8090/api/status
```

### 3.3 Safe Dry-Run Test

> **Mandatory Gate**: Always pass `dry 20` before real-robot execution. Dry-run executes all 3 camera subscriptions, `TensorList` packing, NPU inference, and action computation without enabling motors or sending CAN commands.

```bash
bash ~/pi05_iq9/scripts/run_knife_spoon.sh dry 20
```

Expected output includes:
- `[QIR-SDK] /mid_camera/color/image_raw publishers=['realsense_camera']` (or `qrb_usb_cam_node`)
- `[QIR-SDK TensorList] req=... npu=~500ms topic=/qrb_inference_output_tensor`
- `Executed control steps: 20`, `Fallback hold steps: 0`, `Average control step time: ~50–80 ms`

> Step-clamping warnings in the logs are normal; seeing the summary lines above confirms the entire pipeline is healthy.

---

## 4. Real-Robot Execution & Safe Stop

### 4.1 Pre-Grasp Safety Checklist

- 60 cm clearance around both arms, no loose cables, bases bolted down;
- Arms at natural home/safe start pose (the client starts from the current joint pose immediately after enable);
- `http://<IQ9_IP>:8090` open with clear 3-camera feeds and cursor ready over **Stop & Home**;
- `bash ~/pi05_iq9/scripts/run_knife_spoon.sh dry 20` just passed with `Fallback hold steps: 0`.

### 4.2 Start Real-Robot Execution

```bash
# Step count defaults to 10000 if omitted; 300 steps (~90 s) is recommended per acceptance round
bash ~/pi05_iq9/scripts/run_knife_spoon.sh real 300
```

The arms move smoothly after the first inference chunk (~500 ms). Slight jitter after returning post-grasp is normal—click **Stop & Home** on `http://<IQ9_IP>:8090`.

### 4.3 Normal Stop & Smooth Homing

1. **Web Console (Recommended)**: Click **Stop Inference** (signals client to home smoothly over `2.5 s` and exit) or **Stop & Home** (stops client and drives quintic-polynomial homing over `2.5 s` from the server).
2. **Terminal `Ctrl+C`**: Press `Ctrl+C` once for `2.5 s` smooth homing; pressing `Ctrl+C` a second time after `1 s` force-aborts immediately without homing (use with caution).
3. **CLI Signal**: `pkill -INT -f '[p]i05_ros2_client.py'` (equivalent to one `Ctrl+C`, homes smoothly).

### 4.4 Abnormal Handling & Recovery

- On trajectory deviation or near-collision, immediately click **Stop & Home** on `http://<IQ9_IP>:8090` (or press `Ctrl+C` once; press twice if an obstacle blocks homing, clear the obstacle, then click **Stop & Home**).
- In an unrecoverable emergency, ensure hands are clear and switch off the `24V 10A` arm power supply.
- Recovery after force-stop or power-off: (1) inspect cables/grippers and place arms near home → (2) power on `24V` and run `bash ~/pi05_iq9/scripts/start_ros2_hw.sh` → (3) re-pass `dry 20` before running `real` again.

---

## 5. Key Parameters & Tuning

### 5.1 `~/pi05_iq9/nodes/pi05_ros2_client.py` Parameters

| Parameter | Default | Description & Tuning |
| --- | --- | --- |
| `prompt` | `"pick up the knife and the spoon, and place them into separate boxes"` | Fixed task prompt (trained on `knife and spoon`, generalizes to fork; keep unchanged) |
| `horizon_steps` | `40` | Steps executed per `[50, 14]` action chunk; smaller refreshes faster, larger is smoother |
| `control_dt` | `0.03` | Control step period in seconds (~33.3 Hz; `40 × 0.03 = 1.2 s` per chunk) |
| `inference_latency_p95_ms` | `550.0` | P95 inference latency estimate (ms); too small triggers `Fallback hold steps > 0`, too large uses staler frames |
| `max_hold_steps` | `40` | Max hold steps while waiting for the next action chunk |
| `max_arm_joint_delta_per_step` | `0.03` | Max joint delta per step (rad); tunable within `0.025–0.035` |
| `smooth_alpha` | `0.35` | Joint EMA smoothing factor (`0–1`); lower is softer with slightly more lag |

### 5.2 CAN / Wrist Camera / `:8090` Parameters

- **Permanent CAN binding**: `LEFT_CAN_SERIAL` / `RIGHT_CAN_SERIAL` at lines 18–19 of `~/pi05_iq9/scripts/start_ros2_hw.sh` (or override temporarily with `LEFT_CAN=can0 RIGHT_CAN=can1 bash ~/pi05_iq9/scripts/start_ros2_hw.sh`).
- **Permanent wrist camera swap**: `SWAP_WRIST_CAMS` at line 22 of `~/pi05_iq9/scripts/start_ros2_hw.sh`.
- **`:8090` server flags**: `~/pi05_iq9/nodes/cam_preview_ros2_server.py` supports `--port` (default `8090`) and `--quality` (default `80`).

---

## 6. Quick Recovery After Reboot & Common Commands

After completing Sections 1 and 2, use these commands after any reboot:

```bash
# 1. Start all background services (standby only, does not move arms)
bash ~/pi05_iq9/scripts/start_all.sh

# 2. Safe dry-run check
bash ~/pi05_iq9/scripts/run_knife_spoon.sh dry 20

# 3. Single real-robot round (300 steps ≈ 90 s)
bash ~/pi05_iq9/scripts/run_knife_spoon.sh real 300
```

Maintenance commands:

```bash
bash ~/pi05_iq9/scripts/start_cam_preview.sh   # Restart :8090 preview only
bash ~/pi05_iq9/scripts/start_ros2_hw.sh       # Restart 3 cameras + dual CAN node only
bash ~/pi05_iq9/scripts/stop_all.sh            # Stop all background nodes and services
```

---

## 7. Troubleshooting FAQ

| Symptom | Likely Cause | Resolution |
| --- | --- | --- |
| **Arms move in swapped/outward directions** | `can0`/`can1` swapped or adapter replaced | Unplug one CAN adapter per Section 2.4 to check `ID_SERIAL_SHORT` and update lines 18–19 of `start_ros2_hw.sh` |
| **`:8090` wrist cameras are swapped** | Dabai DC1 serial lexicographic order is reversed | Run `SWAP_WRIST_CAMS=1 bash ~/pi05_iq9/scripts/start_ros2_hw.sh` and set line 22 permanently |
| **`:8090` shows black frames at `0.0 fps`** | `start_ros2_hw.sh` not running or camera node exited | Run `bash ~/pi05_iq9/scripts/start_ros2_hw.sh` and inspect `tail -n 30 ~/pi05_iq9/logs/zerocopy_cam.log` |
| **RealSense fails after reboot or downgrades** | Connected to USB 2.0 Hub/cable or enumeration contention | Ensure `USB2` + USB 3.0 Hub; re-run `start_ros2_hw.sh` (does not affect the policy node) |
| **Cannot open `http://<IQ9_IP>:8090`** | IP changed, browser proxy enabled, or service stopped | Check IP via `ip -4 -br addr show end0`, disable proxy, verify `curl -fsS http://127.0.0.1:8090/api/status` |
| **`sha256sum -c` fails on model weights** | Cloned without `git-lfs` or interrupted LFS pull | Run `sudo apt-get install -y git-lfs && cd ~/pi05_iq9 && git lfs install && git lfs pull` and re-verify |
| **Policy node exits or stalls before `ready`** | Missing weights, bad `ADSP_LIBRARY_PATH`, or OOM | Check `tail -n 50 ~/pi05_iq9/logs/ros2_policy.log`, verify 15 files in `folded/` and `free -h` > `10 GiB` |
| **`open dma heap failed`** | User not in `video` group or SSH session not refreshed | Run `sudo usermod -aG video "$USER"`, re-login via SSH, and confirm with `groups` |
| **Available RAM steadily drops (< `15 GiB`)** | Repeatedly force-killing/reloading policy node leaks FastRPC | Reuse the persistent policy node in daily runs; `sudo reboot` to reclaim if already accumulated |
| **`apt-get` or `pip install` fails** | Network hiccup, stale apt cache, or missing QIR PPA | Check network and QIR PPA; add `-i https://pypi.tuna.tsinghua.edu.cn/simple` for `pip` |
