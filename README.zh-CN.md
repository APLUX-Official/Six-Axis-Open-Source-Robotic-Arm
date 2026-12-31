[English](README.md) | 简体中文

# Pi0.5 on Qualcomm IQ9 (QCS9075) — Demo 运行与使用指南

本仓库为 **高通 Dragonwing IQ9 EVK（QCS9075，Ubuntu 24.04.x LTS，Hexagon HTP v73 NPU）** 上的 `pi0.5` 双臂桌面抓取 Demo，基于 **QIR SDK（`qirp-sdk 2.4.4` / ROS 2 Jazzy）** 在单板上完成三路相机采集、NPU 推理（约 `500 ms`/步）与双臂闭环控制，无需外接 GPU 服务器或工控机。

### 核心规格

| 项目 | 规格参数 |
| --- | --- |
| **主控平台** | Qualcomm Dragonwing IQ9 EVK（QCS9075，Ubuntu 24.04.x LTS `aarch64`，34 GiB RAM） |
| **加速芯片** | 双 CDSP Hexagon HTP v73 NPU（`qairt-libs 2.49.0` / QNN `2.48.40`） |
| **机械臂** | 松灵（Agilex）PiPER × 2（单臂 6 轴 + 1 夹爪 = 7 DOF，双臂 14 DOF） |
| **相机配置** | 1 × Intel RealSense D435i（前视）+ 2 × Orbbec Dabai DC1（左/右腕），`640×480 rgb8` |
| **交付模型** | `pi0.5` 混合精度量化 `folded` 模型（Vision/Backbone `W8A16` + Action Expert `W4`，`3.5 GB`），`[50, 14]` 动作块 |
| **控制频率** | `control_dt = 0.03 s`（≈ 33.3 Hz），`horizon_steps = 40`（每块约 `1.2 s`） |
| **Web 控制台** | `http://<IQ9_IP>:8090`（实时三路 MJPEG 预览 + **停止推理** / **停止并归零位**） |

### 系统架构

```text
  前视 RealSense D435i ──▶ qrb_ros_camera 4.0.0 (realsense_container, DMA-BUF) ──▶ /mid_camera/color/image_raw
  左右腕 2× Dabai DC1  ──▶ qrb_zerocopy_cam_node (lib_mem_dmabuf, intra-process) ──▶ /left|right_camera/color/image_raw
                                                                                          │
  松灵 PiPER 双臂(CAN) ◀──▶ piper_ros2_node.py (--no-cameras) ◀── /left|right_joint_states*
                                                                                          │
  控制客户端（QIR SDK 直连）：                                                            ▼
    • pi05_ros2_client.py ──(/qrb_inference_input_tensor: TensorList)──▶ /pi05_ros2_policy_node (HTP v73, ~500ms)
                          ◀─(/qrb_inference_output_tensor: TensorList)─┘
                                                                                          │
  Web 控制台 (http://<IQ9_IP>:8090): cam_preview_ros2_server.py (按需 MJPEG + 停止/归零位) ◀┘
```

### 安全提示

- 任何代码、模型或配置改动后，必须先运行 `dry 20` 干跑验证再执行 `real`。
- 异常时优先点击 `http://<IQ9_IP>:8090` 顶部 **“停止并归零位”** / **“停止推理”**（或终端按 `Ctrl+C`），避免直接断电导致机械臂下坠。
- 避免频繁强杀策略进程（Kernel 6.8 FastRPC 重载大模型易残留 DMA-BUF），日常用 `start_all.sh` 默认复用常驻策略节点即可。

---

## 前置环境要求

- 已完成系统与硬件准备的 IQ9 EVK（Ubuntu 24.04 + QIR SDK / ROS 2 Jazzy + HTP v73 NPU 可用）；
- 已安装系统依赖：`ros-jazzy-librealsense2`、`python3-colcon-common-extensions`、`python3-venv`、`git-lfs`、`v4l-utils`、`can-utils`、`cmake`、`g++`、`pkg-config`、`libopencv-dev`；
- 当前用户已加入 `video` 组，且已配置免密 `sudo /usr/sbin/ip link set *`。

---

## 1. 安装与编译

### 1.1 克隆仓库并配置 Python 虚拟环境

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
# 预期输出: VENV_DEPS_OK
```

### 1.2 编译 C++ 零拷贝节点与 `qrb_camera 4.0.0` RealSense 后端

```bash
cd ~/pi05_iq9

# 1. 编译 C++ 零拷贝相机节点与 QNN HTP 运行库（生成至 runtime/lib/）
bash runtime/native/build.sh

# 2. 编译随仓打包的 qrb_camera 4.0.0 RealSense 后端（工作空间必须位于 ~/pi05_iq9/qrb_camera_ws）
bash scripts/build_qrb_camera.sh
```

> 若跳过 `build_qrb_camera.sh`，`start_ros2_hw.sh` 会自动回退由 `qrb_zerocopy_cam_node` 接管全部 3 路相机。

### 1.3 核验 Git LFS 模型权重

仓库内 `folded_policy/folded/` 已通过 Git LFS 托管 15 个量化模型文件（共 `3.5 GB`）：

```bash
cd ~/pi05_iq9 && git lfs pull
du -sh ~/pi05_iq9/folded_policy/folded
cd ~/pi05_iq9/folded_policy/folded && sha256sum -c SHA256SUMS
# 预期输出: 3.5G 且 15 个文件全部显示 OK
```

---

## 2. 运行 Demo

### 2.1 一键启动后台服务

```bash
bash ~/pi05_iq9/scripts/start_all.sh
```

该脚本会依次拉起硬件驱动（`qrb_ros_camera` + `qrb_zerocopy_cam_node` + `piper_ros2_node.py`）、常驻 NPU 策略节点（`/pi05_ros2_policy_node`）以及 `:8090` Web 控制台（`http://<IQ9_IP>:8090`）。

> 若需单独重启某个模块，可分别执行 `start_ros2_hw.sh`（相机与双臂 CAN）、`start_cam_preview.sh`（`:8090` 预览）或 `start_ros2_policy.sh`（策略节点，换模型时加 `--force`）。

### 2.2 核验 QIR SDK / DMA-BUF / FastRPC 通路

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

### 2.3 安全干跑测试

干跑模式完整执行三路相机订阅、`TensorList` 组包、NPU 推理与动作计算，但不使能电机或下发 CAN 指令：

```bash
bash ~/pi05_iq9/scripts/run_knife_spoon.sh dry 20
```

预期输出包含 `[QIR-SDK TensorList] req=... npu=~500ms`、`Executed control steps: 20`、`Fallback hold steps: 0`、`Average control step time: ~50–80 ms`（日志中的常规步长限幅提示属正常现象）。

### 2.4 真机抓取与停止

确认工作区净空、双臂处于自然零位且已在浏览器打开 `http://<IQ9_IP>:8090` 后执行：

```bash
# 省略步数默认 10000 步；单轮验收可传 300 步（约 90 秒）
bash ~/pi05_iq9/scripts/run_knife_spoon.sh real 300
```

- **停止并平滑归零**：在 `http://<IQ9_IP>:8090` 点击 **“停止推理”** / **“停止并归零位”**，或在终端按 1 次 `Ctrl+C`（`2.5 s` 平滑回零；`1 s` 后再按第 2 次强制中止），或执行 `pkill -INT -f '[p]i05_ros2_client.py'`。
- **关闭全部后台服务**：
  ```bash
  bash ~/pi05_iq9/scripts/stop_all.sh
  ```

---

## 3. 关键参数说明

### 3.1 `~/pi05_iq9/nodes/pi05_ros2_client.py`

| 参数 | 默认值 | 说明与调参建议 |
| --- | --- | --- |
| `prompt` | `"pick up the knife and the spoon, and place them into separate boxes"` | 固定任务提示词（训练标签为 `knife and spoon`，可直接泛化抓叉，保持不变） |
| `horizon_steps` | `40` | 每个 `[50, 14]` 动作块实际执行的步数；改小刷新更频，改大更连贯 |
| `control_dt` | `0.03` | 单步控制周期（秒，≈ 33.3 Hz；`40 × 0.03 = 1.2 s`/块） |
| `inference_latency_p95_ms` | `550.0` | 单次推理耗时 P95 估计（ms）；过小易触发 `Fallback hold steps > 0` |
| `max_hold_steps` | `40` | 新动作块未及时返回时的最大保持步数 |
| `max_arm_joint_delta_per_step` | `0.03` | 关节单步最大位移限幅（rad），可微调至 `0.025～0.035` |
| `smooth_alpha` | `0.35` | 关节 EMA 平滑系数（`0～1`），越小越柔和 |

### 3.2 驱动与预览配置

- **CAN 序列号绑定**：`~/pi05_iq9/scripts/start_ros2_hw.sh` 第 18–19 行 `LEFT_CAN_SERIAL` / `RIGHT_CAN_SERIAL`（或临时传 `LEFT_CAN=can0 RIGHT_CAN=can1 bash ~/pi05_iq9/scripts/start_ros2_hw.sh`）。
- **腕部相机对调**：`~/pi05_iq9/scripts/start_ros2_hw.sh` 第 22 行 `SWAP_WRIST_CAMS`（或传 `SWAP_WRIST_CAMS=1`）。
- **`:8090` 预览服务**：`~/pi05_iq9/nodes/cam_preview_ros2_server.py` 支持 `--port`（默认 `8090`）与 `--quality`（默认 `80`）。

---

## 4. 常见问题排查

| 现象 | 常见原因 | 解决方法 |
| --- | --- | --- |
| **`:8090` 画面全黑且 `0.0 fps`** | 未先运行 `start_ros2_hw.sh` 或相机节点异常退出 | 执行 `bash ~/pi05_iq9/scripts/start_ros2_hw.sh` 并查看 `~/pi05_iq9/logs/zerocopy_cam.log` |
| **左右腕相机或双臂方向反了** | 腕部相机序号字典序或 CAN 序列号绑定相反 | 腕部相机传 `SWAP_WRIST_CAMS=1`；双臂交换 `start_ros2_hw.sh` 中 `LEFT_CAN_SERIAL` / `RIGHT_CAN_SERIAL` |
| **模型 `sha256sum -c` 校验失败** | 克隆前未装 `git-lfs` 或 LFS 拉取中断 | 执行 `cd ~/pi05_iq9 && git lfs install && git lfs pull` 后重新校验 |
| **策略节点启动退出 / 卡住不 `ready`** | 权重缺失、`ADSP_LIBRARY_PATH` 异常或内存不足 | 查看 `tail -n 50 ~/pi05_iq9/logs/ros2_policy.log`，确认 `folded/` 15 个文件齐全且可用内存 > `10 GiB` |
| **`open dma heap failed`** | 用户未加入 `video` 组或未重登 SSH | `sudo usermod -aG video "$USER"` 后退出重登 SSH |
| **可用内存持续下降（< `15 GiB`）** | 频繁强杀重载策略节点触发内核 FastRPC 残留 | 日常复用常驻策略节点；若已累积占用可执行 `sudo reboot` 回收 |
