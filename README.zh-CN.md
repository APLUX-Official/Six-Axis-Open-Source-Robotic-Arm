[English](README.md) | 简体中文

# Pi0.5 on Qualcomm IQ9 (QCS9075) — 端侧双臂软件部署与复现指南

本项目实现在 **高通 Dragonwing IQ9 EVK（QCS9075，Ubuntu 24.04.x LTS，Hexagon HTP v73 NPU）** 单板上，基于 **QIR SDK（`qirp-sdk 2.4.4` / ROS 2 Jazzy）** 完成 `pi0.5` VLA 模型推理与 **松灵（Agilex）PiPER USB 双机械臂 + 3 路 USB 相机** 的全闭环控制。无需外接 GPU 服务器或 x86 工控机。

### 核心规格

| 项目 | 规格参数 |
| --- | --- |
| **主控平台** | 高通 Dragonwing IQ9 EVK（QCS9075），Ubuntu 24.04.x LTS（aarch64，34 GiB 内存，Kernel `6.8.0-*-qcom`） |
| **加速芯片** | 双 CDSP Hexagon HTP v73 NPU（`qairt-libs 2.49.0` / 模型编译 QNN `2.48.40`） |
| **机械臂** | 松灵（Agilex）PiPER × 2（单臂 6 轴 + 1 夹爪 = 7 DOF，双臂共 14 DOF） |
| **相机配置** | 1 × Intel RealSense D435i（前视）+ 2 × Orbbec Dabai DC1（左/右腕），`640×480 rgb8` |
| **交付模型** | `pi0.5` 混合精度量化 `folded` 模型（Vision/Backbone `W8A16` + Action Expert `W4`，KV Cache `uint8`，`3.5 GB`），单次 NPU 推理约 `500 ms`（输出 `[50, 14]` 动作块） |
| **控制频率** | `control_dt = 0.03 s`（~33.3 Hz 平滑下发），`horizon_steps = 40`（每块执行约 `1.2 s`） |
| **Web 控制台** | `http://<IQ9_IP>:8090`（实时三路 MJPEG 预览 + **停止推理** / **停止并归零位** 安全控制） |

### 安全红线

1. **禁止未核对线序前上电**：IQ9（12V 5A）与机械臂（24V 10A）使用独立电源，上电前务必核对接口丝印与正负极。
2. **禁止跳过干跑直接真机**：任何代码、模型或接线改动后，必须先通过 `bash ~/pi05_iq9/scripts/run_knife_spoon.sh dry 20` 干跑验证，再执行 `real`。
3. **优先使用 `<IQ9_IP>:8090` 页面停止按钮**：本工位无独立物理急停开关，直接断电会导致机械臂失去维持力矩下坠；异常时优先点击 `http://<IQ9_IP>:8090` 顶部的 **“停止并归零位”** / **“停止推理”** 按钮（或终端按 `Ctrl+C`），仅在完全失控危及人身或设备时才切断机械臂 24V 电源（断电前切勿将手置于机械臂下方）。
4. **避免反复强杀策略推理进程**：Kernel 6.8 FastRPC 在频繁强杀重载 QNN 模型时易累积内核 DMA-BUF 残留；日常仅需重启硬件驱动或预览服务时，请使用 `start_ros2_hw.sh` / `start_cam_preview.sh`（或使用 `start_all.sh`，默认自动复用常驻策略节点）。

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

---

## 1. IQ9 系统与软件环境部署

> 若使用已完成刷机与软件部署的测试机，可快速核对 **1.2** 与 **1.3** 节后直接跳至 **第 2 节**；若为裸机 IQ9，请按 **1.1 ～ 1.7** 节顺序完整执行。

### 1.1 刷写 Ubuntu 24.04 并获取 `<IQ9_IP>` / SSH 登录

1. 参考高通官方文档刷写 **Ubuntu 24.04 IQ-9075** 镜像（通过 `USB0 (ADB)` 口），刷完后拔掉刷机线（运行时 `USB0` 保持空置），接上网线与 12V 5A 电源启动。
2. 通过调试串口（默认账号/密码 `ubuntu`/`ubuntu`，首次登录需改密）查询有线网卡 `end0` IPv4 地址（下文记作 `<IQ9_IP>`）：
   ```bash
   cat /etc/os-release | grep -E '^PRETTY_NAME='
   # 预期输出: PRETTY_NAME="Ubuntu 24.04.4 LTS"

   ip -4 -br addr show end0
   # 预期输出: end0             UP             192.168.128.90/24
   ```
3. 在同一局域网电脑 SSH 登录 IQ9：
   ```bash
   ssh ubuntu@<IQ9_IP>
   ```

### 1.2 网络与软件源前置检查

代码仓库与随仓 Git LFS 模型权重（3.5 GB）均托管在公网 GitHub，部署前在 IQ9 终端检查连通性：

```bash
# 1. 检查公网 GitHub 代码与 LFS 模型服务器
curl -I -m 5 https://github.com/APLUX-Official/Six-Axis-Open-Source-Robotic-Arm

# 2. 检查外网 PyPI 源
curl -I -m 5 https://pypi.org/
```

预期输出均为 `HTTP/2 200`。若 `pypi.org` 较慢，后续 `pip install` 可添加 `-i https://pypi.tuna.tsinghua.edu.cn/simple`。

### 1.3 安装 QIR SDK 并验证 NPU 硬件通路

1. 参考高通官方文档配置 QIR PPA 源并安装 **QIR SDK（Ubuntu 24.04 / ROS 2 Jazzy）**（若已完成 1.1 刷机则跳过文档中的“系统烧录”章节）。
2. 核对核心包版本：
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
   预期版本：`qairt-* 2.49.0-0ubuntu1~bpo24.04.2`、`qcom-fastrpc1 1.0.15+repack2`、`qirp-sdk 2.4.4+ubuntu1`、`ros-jazzy-lib-mem-dmabuf 1.1.0ubuntu1`、`ros-jazzy-qrb-ros-tensor-list-msgs 1.0.0`、`ros-jazzy-qrb-ros-transport-image-type 1.3.0ubuntu1`。
3. 验证 Hexagon HTP v73 NPU 后端（`ADSP_LIBRARY_PATH` 已内置于 `start_ros2_policy.sh`，仅手动验证时需临时导出）：
   ```bash
   export ADSP_LIBRARY_PATH="/usr/share/qcom/sa8775p/Qualcomm/SA8775P-RIDE/dsp/cdsp;/usr/share/qcom/sa8775p/Qualcomm/SA8775P-RIDE/dsp/cdsp1;/usr/lib/rfsa/adsp;/dsp"
   qnn-platform-validator --backend dsp --testBackend
   # 预期输出包含: Backend Hardware : Supported / Backend Libraries : Found / Unit Test : Passed
   ```

### 1.4 安装系统依赖与权限配置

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

# 1. 将当前用户加入 video 组（用于访问 V4L2 相机与 /dev/dma_heap/system）
sudo usermod -aG video "$USER"

# 2. 配置免密 ip link（供 start_ros2_hw.sh 非交互拉起 can0/can1）
echo "$USER ALL=(root) NOPASSWD: /usr/sbin/ip link set *" | sudo tee /etc/sudoers.d/piper-can
sudo chmod 0440 /etc/sudoers.d/piper-can
```

> **注意**：执行 `usermod` 后必须**退出并重新登录一次 SSH** 使 `video` 组权限生效。重登后执行 `groups | grep video && sudo -n -l | grep 'ip link set'` 验证。

### 1.5 拉取代码并配置 Python 虚拟环境

```bash
cd ~
git lfs install
git clone https://github.com/APLUX-Official/Six-Axis-Open-Source-Robotic-Arm.git pi05_iq9
cd ~/pi05_iq9
chmod +x scripts/*.sh runtime/native/build.sh
git log -1 --oneline
```

创建继承系统 ROS 2 Jazzy 环境的虚拟环境并安装 Python 依赖：

```bash
python3 -m venv --system-site-packages .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt
.venv/bin/python -c "import numpy, cv2, piper_sdk, can, sentencepiece, PIL, rclpy; print('VENV_DEPS_OK')"
# 预期输出: VENV_DEPS_OK
```

### 1.6 编译 C++ 零拷贝节点与 `qrb_camera 4.0.0` RealSense 后端

1. 编译 C++ 零拷贝腕部相机节点与 QNN HTP 运行库：
   ```bash
   cd ~/pi05_iq9
   bash runtime/native/build.sh
   # 预期输出: [100%] Built target qrb_zerocopy_cam_node，并在 runtime/lib/ 生成 libqnn_runner.so、libqrb_vision_bridge.so、qrb_zerocopy_cam_node
   ```
2. 编译随仓自带的 `qrb_camera 4.0.0` RealSense 后端（系统 `apt` 版 `2.0.2` 不含 RealSense 后端）：
   ```bash
   cd ~/pi05_iq9
   bash scripts/build_qrb_camera.sh
   ls -lh ~/pi05_iq9/qrb_camera_ws/install/setup.bash \
          ~/pi05_iq9/qrb_camera_ws/install/qrb_camera/lib/camera/libcamera_backend_realsense.so
   # 预期输出: Summary: 5 packages finished ... qrb_camera_ws build succeeded
   ```

> **路径约束与回退机制**：工作空间必须位于 `~/pi05_iq9/qrb_camera_ws`（切勿建在 `~/qrb_camera_ws`）。若跳过本步未编译，`start_ros2_hw.sh` 会自动走回退分支，由 `qrb_zerocopy_cam_node` 接管全部 3 路相机。

### 1.7 拉取量化模型权重并校验完整性

本项目交付模型为 `folded` 混合精度量化模型（Vision/Backbone `W8A16` + Action Expert `W4`，总计 `3.5 GB`，共 15 个文件），已随仓库通过 Git LFS 托管在 `folded_policy/folded/` 目录下：

```bash
cd ~/pi05_iq9 && git lfs pull
du -sh ~/pi05_iq9/folded_policy/folded
cd ~/pi05_iq9/folded_policy/folded && sha256sum -c SHA256SUMS
# 预期输出: 3.5G 且共 15 个文件全部显示 OK
```

---

## 2. 上电自检、`:8090` 预览与左右方向绑定

### 2.1 硬件上电自检（确认已接线并上电）

先接通 IQ9 12V 5A 电源，待启动后再接通双臂 24V 10A 电源，SSH 登录检查：

```bash
# [自检 1] 检查 2 个 CAN 口是否已被内核识别（首次未拉起前显示 DOWN 正常）
ip -br link show | grep can

# [自检 2] 检查 3 个 USB 相机主捕获节点（1 条 RealSense + 2 条不同序列号的 Dabai DC1）
ls -la /dev/v4l/by-id/ | grep 'video-index0'
```

### 2.2 启动硬件节点与 `<IQ9_IP>:8090` 预览服务

> **必须先启动 `start_ros2_hw.sh`，再启动 `start_cam_preview.sh`**：`cam_preview_ros2_server.py` 订阅 ROS 2 图像话题，若未先启动硬件节点，网页画面将全黑且显示 `0.0 fps`。

```bash
bash ~/pi05_iq9/scripts/start_ros2_hw.sh
bash ~/pi05_iq9/scripts/start_cam_preview.sh
```

预期输出包含 `Started qrb_ros_camera realsense_container`、`Started qrb_zerocopy_cam_node`、`Started piper_ros2_node.py` 与 `Started cam_preview_ros2_server.py (PORT=8090)`。在局域网浏览器打开 `http://<IQ9_IP>:8090` 即可查看三路实时画面与顶部停止按钮。

### 2.3 左右腕相机方向核对与软件对调

以站在机械臂后方、面向操作台的视角为准（左手边 `left`、右手边 `right`）：在 `http://<IQ9_IP>:8090` 用手在左臂夹爪前晃动，确认仅 `左腕 (left)` 出现手部动作。若左右腕画面反了，执行软件对调：

```bash
SWAP_WRIST_CAMS=1 bash ~/pi05_iq9/scripts/start_ros2_hw.sh
```

确认无误后，将 `~/pi05_iq9/scripts/start_ros2_hw.sh` 第 22 行改为 `SWAP_WRIST_CAMS=${SWAP_WRIST_CAMS:-1}` 即可永久生效。

### 2.4 左右机械臂（CAN）方向无损校验与永久绑定

> **前置确认**：须已执行 `start_ros2_hw.sh` 且两台机械臂 24V 电源已通电。若机械臂有自锁阻尼无法轻掰，请用方法 A（切勿硬掰关节）。

#### 方法 A：断插单侧 CAN 精准识别 + 永久绑定

1. **拔掉左臂**对应的 USB-to-CAN 适配器 USB 头；由于拔插后 `can0`/`can1` 端口号可能随机变化，直接查询当前唯一在线 CAN 口的硬件序列号 `ID_SERIAL_SHORT`（查到的即为**物理右臂**序列号）：
   ```bash
   for i in /sys/class/net/can*; do
     echo "=== $(basename "$i") ==="
     udevadm info -q property -p "$i" | grep ID_SERIAL_SHORT
   done
   ```
2. **插回左臂** USB-to-CAN，等待 2 秒后再次执行同一命令查询全部 CAN 口的 `ID_SERIAL_SHORT`（对比步骤 1，原有序列号 = **物理右臂**，新出现的序列号 = **物理左臂**）：
   ```bash
   for i in /sys/class/net/can*; do
     echo "=== $(basename "$i") ==="
     udevadm info -q property -p "$i" | grep ID_SERIAL_SHORT
   done
   ```
3. **永久写入绑定配置**：编辑 `~/pi05_iq9/scripts/start_ros2_hw.sh` 第 18–19 行，填入确认的左/右臂实际 `ID_SERIAL_SHORT`：
   ```bash
   LEFT_CAN_SERIAL=${LEFT_CAN_SERIAL:-<左臂的ID_SERIAL_SHORT>}
   RIGHT_CAN_SERIAL=${RIGHT_CAN_SERIAL:-<右臂的ID_SERIAL_SHORT>}
   ```
4. 保存后运行 `bash ~/pi05_iq9/scripts/start_ros2_hw.sh`，对照步骤 2 的“接口名 ↔ 序列号”映射，确认输出的 `LEFT_CAN`、`RIGHT_CAN` 与物理左右臂一致。

#### 方法 B：单次采样对比复核（可选）

若机械臂未使能且关节可轻动（若已使能请先托住臂身再执行 `ros2 service call /piper/disable std_srvs/srv/Trigger "{}"`），先读取静止关节角：

```bash
source /opt/ros/jazzy/setup.bash
ros2 topic echo --once /left_joint_states_feedback --field position
```

轻轻移动左臂夹爪并保持住，再次执行同一命令对比单行输出是否变化：变化则左臂绑定正确；若移动右臂时才变则说明左右接反，按方法 A 更新序列号即可。

### 2.5 机械臂泄力核查与断电重上电恢复

在非示教模式下，若机械臂任意关节可用手自由移动，即为泄力状态。出现卸力或 24V 断电重上电后，按以下步骤恢复：

1. **检查 CAN 口状态与日志**：
   ```bash
   ip -br link show | grep can
   tail -n 10 ~/pi05_iq9/logs/ros2_hw.log   # 正常应无 SEND_MESSAGE_FAILED (100017) 刷屏
   ```
2. **若某路显示 `DOWN`，重新拉起 CAN**（以 `can0` 为例，`can1` 同理；机械臂断电重上电后必做）：
   ```bash
   sudo ip link set can0 down 2>/dev/null || true
   sudo ip link set can0 up type can bitrate 1000000
   ip -br link show | grep can
   ```
   > 若报 `RTNETLINK answers: Broken pipe` 或仍为 `DOWN`，请将故障侧 USB-to-CAN 从 Type-C Hub 拔下等待 2 秒再插回，然后重新执行 `sudo ip link set can0 up type can bitrate 1000000` 直至两路均为 `UP`。
3. **重启硬件节点并验证使能**（确认双臂周边 60 cm 净空且处于自然零位后执行）：
   ```bash
   bash ~/pi05_iq9/scripts/start_ros2_hw.sh
   source /opt/ros/jazzy/setup.bash
   ros2 service call /piper/enable std_srvs/srv/Trigger "{}"
   # 预期输出: response: std_srvs.srv.Trigger_Response(success=True, message='Arms enabled')
   ```

---

## 3. 策略服务启动、通路核验与无臂干跑测试

### 3.1 启动 NPU 常驻策略推理节点

加载 3.5 GB 模型并执行 1 次预热推理（约需 15～25 秒）：

```bash
bash ~/pi05_iq9/scripts/start_ros2_policy.sh
sleep 25
tail -n 10 ~/pi05_iq9/logs/ros2_policy.log
```

预期输出包含 `QNN warmup 5xx.x ms` 与 `pi05_ros2_policy_node ready: sub=/qrb_inference_input_tensor -> pub=/qrb_inference_output_tensor`。

> `start_ros2_policy.sh` 默认复用已就绪的常驻策略节点，仅在更换权重文件时需传 `--force`。

### 3.2 QIR SDK / DMA-BUF / FastRPC 通路核验

确认 **2.2** 与 **3.1** 节节点均已就绪后执行：

```bash
source /opt/ros/jazzy/setup.bash

# 1. 运行中的 ROS 2 节点清单（未编译 qrb_camera_ws 时由 /qrb_usb_cam_node 接管前视相机）
ros2 node list | sort

# 2. 前视相机发布节点与 QIR SDK TensorList 端点
ros2 topic info -v /mid_camera/color/image_raw | grep -E 'Node name|Topic type'
ros2 topic info -v /qrb_inference_input_tensor | grep -E 'Publisher count|Subscription count|Node name'
ros2 topic info -v /qrb_inference_output_tensor | grep -E 'Publisher count|Subscription count|Node name'

# 3. 双腕相机设备解析与 DMA-BUF 零拷贝帧计数（fd 几乎不变且 n 持续递增）
grep 'Resolved camera' ~/pi05_iq9/logs/zerocopy_cam.log | tail -n 2
tail -n 5 ~/pi05_iq9/logs/zerocopy_cam.log

# 4. 推理进程 FastRPC NPU 句柄与 QNN/DMA-BUF 内存库映射
PID=$(pgrep -f '[p]i05_ros2_policy_node.py' | head -n 1)
ls -la /proc/$PID/fd | grep fastrpc
awk '{print $6}' /proc/$PID/maps | grep -E 'Qnn|cdsprpc|dmabuf' | sort -u

# 5. :8090 预览服务状态（关闭网页时 active_clients 应为 0）
curl -fsS http://127.0.0.1:8090/api/status
```

### 3.3 无臂安全干跑测试

> **重要门禁**：必须先执行 `dry 20` 干跑并通过验证，才能进入真机抓取。干跑会完整执行三路相机订阅、`TensorList` 组包、NPU 推理与动作计算，但不会使能电机或下发 CAN 控制指令。

```bash
bash ~/pi05_iq9/scripts/run_knife_spoon.sh dry 20
```

预期输出包含：
- `[QIR-SDK] /mid_camera/color/image_raw publishers=['realsense_camera']`（或 `qrb_usb_cam_node`）
- `[QIR-SDK TensorList] req=... npu=~500ms topic=/qrb_inference_output_tensor`
- `Executed control steps: 20`、`Fallback hold steps: 0`、`Average control step time: ~50–80 ms`

> 日志中出现“关节变化量过大/步长限幅”等常规安全限幅提示属正常现象，末尾达到上述输出即说明整体环境与推理链路完全正常。

---

## 4. 真机抓取测试与安全处置

### 4.1 实抓前安全检查清单

- 双机械臂周边 60 cm 运动范围内无人手、无杂物、无松散线缆，底座已锁紧；
- 双机械臂当前处于自然零位/安全起始姿态（客户端使能后直接以当前位置为起点）；
- 浏览器已打开 `http://<IQ9_IP>:8090`，三路画面清晰，鼠标已置于顶部 **“停止并归零位”** 按钮旁；
- 刚刚已跑通 `bash ~/pi05_iq9/scripts/run_knife_spoon.sh dry 20` 且 `Fallback hold steps: 0`。

### 4.2 启动真机抓取

```bash
# 省略步数默认 10000 步；单轮标准验收可传 300 步（约 90 秒）
bash ~/pi05_iq9/scripts/run_knife_spoon.sh real 300
```

运行时机械臂在首块推理返回（~500 ms）后平缓运动；若抓取完成后回位出现轻微抖动属正常现象，点击 `http://<IQ9_IP>:8090` 顶部 **“停止并归零位”** 即可。

### 4.3 正常停止与平滑归零

1. **网页按钮停止（推荐）**：在 `http://<IQ9_IP>:8090` 点击 **“停止推理”**（通知客户端在 `2.5 s` 内平滑回零退出）或 **“停止并归零位”**（终止客户端后由服务端直接执行五次多项式插值在 `2.5 s` 内强制平滑回零）。
2. **终端按键停止**：按 1 次 `Ctrl+C` 触发 `2.5 s` 平滑回零后退出；`1 s` 后再按第 2 次 `Ctrl+C` 会跳过回零立即中止（慎用）。
3. **命令行信号停止**：`pkill -INT -f '[p]i05_ros2_client.py'`（等效按 1 次 `Ctrl+C`，自动平滑回零）。

### 4.4 异常处置与恢复流程

- 轨迹异常或即将碰撞时，立即点击 `http://<IQ9_IP>:8090` **“停止并归零位”**（或按 1 次 `Ctrl+C`；若回零路径有障碍物则连按 2 次 `Ctrl+C` 原地停住，移开障碍后再归零）。
- 极端失控时确保无人手在机械臂下方后切断机械臂 24V 电源。
- 强停或断电后恢复：① 检查线缆与夹爪并轻扶双臂回近似零位 → ② 开启 24V 电源并执行 `bash ~/pi05_iq9/scripts/start_ros2_hw.sh` → ③ 重新跑通 `dry 20` 后方可再次执行 `real`。

---

## 5. 关键参数与进阶调试

### 5.1 `~/pi05_iq9/nodes/pi05_ros2_client.py` 核心参数

| 参数 | 默认值 | 物理意义与调参建议 |
| --- | --- | --- |
| `prompt` | `"pick up the knife and the spoon, and place them into separate boxes"` | 固定任务提示词（训练标签为 `knife and spoon`，实测可直接泛化抓取餐叉，复现时保持不变） |
| `horizon_steps` | `40` | 每个 `[50, 14]` 动作块实际执行前多少步；改小刷新更频繁，改大更连贯 |
| `control_dt` | `0.03` | 单步控制周期（秒，~33.3 Hz），配合 `horizon_steps=40` 对应每块约 `1.2 s` |
| `inference_latency_p95_ms` | `550.0` | 单次推理耗时 P95 估计值（ms）；改小易导致 `Fallback hold steps > 0`，改大会使预取画面偏旧 |
| `max_hold_steps` | `40` | 新动作块未及时返回时的最大保持步数 |
| `max_arm_joint_delta_per_step` | `0.03` | 关节单步最大位移限幅（rad）；可按需微调至 `0.025～0.035` |
| `smooth_alpha` | `0.35` | 关节 EMA 平滑系数（`0～1`）；越小越柔和但滞后略增 |

### 5.2 CAN / 腕部相机 / `:8090` 参数

- **CAN 永久绑定**：`~/pi05_iq9/scripts/start_ros2_hw.sh` 第 18–19 行 `LEFT_CAN_SERIAL` / `RIGHT_CAN_SERIAL`，或临时传 `LEFT_CAN=can0 RIGHT_CAN=can1 bash ~/pi05_iq9/scripts/start_ros2_hw.sh`。
- **腕部相机永久对调**：`~/pi05_iq9/scripts/start_ros2_hw.sh` 第 22 行 `SWAP_WRIST_CAMS`。
- **`:8090` 预览参数**：`~/pi05_iq9/nodes/cam_preview_ros2_server.py` 支持 `--port`（默认 `8090`）与 `--quality`（默认 `80`）。

---

## 6. 重启后快速恢复与常用命令速查

已完成第 1、2 节部署后，后续每次整机重启可直接执行：

```bash
# 1. 一键拉起全套后台服务（仅待命，不会驱动机械臂）
bash ~/pi05_iq9/scripts/start_all.sh

# 2. 安全干跑自检
bash ~/pi05_iq9/scripts/run_knife_spoon.sh dry 20

# 3. 单轮真机抓取（300 步 ≈ 90 秒）
bash ~/pi05_iq9/scripts/run_knife_spoon.sh real 300
```

常用维护命令：

```bash
bash ~/pi05_iq9/scripts/start_cam_preview.sh   # 仅重启 :8090 预览服务
bash ~/pi05_iq9/scripts/start_ros2_hw.sh       # 仅重启 3 路相机与双臂 CAN 节点
bash ~/pi05_iq9/scripts/stop_all.sh            # 停止全部后台节点与服务
```

---

## 7. 常见故障排查（FAQ）

| 现象 | 常见原因 | 排查与解决方法 |
| --- | --- | --- |
| **左右机械臂方向反了（往外走）** | `can0` 与 `can1` 绑定反了或更换了适配器 | 按 2.4 节断插单侧 CAN 核对 `ID_SERIAL_SHORT`，永久更新 `start_ros2_hw.sh` 第 18–19 行序列号 |
| **`:8090` 左右腕相机画面反了** | 两只 Dabai DC1 序列号字典序与左右工位相反 | 执行 `SWAP_WRIST_CAMS=1 bash ~/pi05_iq9/scripts/start_ros2_hw.sh` 对调并写入第 22 行 |
| **`:8090` 画面全黑且 `0.0 fps`** | 未先运行 `start_ros2_hw.sh` 或相机节点异常退出 | 先执行 `bash ~/pi05_iq9/scripts/start_ros2_hw.sh`，再看 `tail -n 30 ~/pi05_iq9/logs/zerocopy_cam.log` |
| **RealSense 重启后打不开或降级** | 误用 USB 2.0 Hub/线缆或枚举抢占 | 确认接在 IQ9 左侧 `USB2` + USB 3.0 Hub；重跑 `start_ros2_hw.sh`（不影响策略节点） |
| **浏览器打不开 `http://<IQ9_IP>:8090`** | IP 变更、浏览器开代理或服务未启动 | `ip -4 -br addr show end0` 核对 IP；关代理；`curl -fsS http://127.0.0.1:8090/api/status`，不通则重跑 `start_cam_preview.sh` |
| **模型 `sha256sum -c` 校验失败** | 克隆前未装 `git-lfs` 或 LFS 拉取中断 | `sudo apt-get install -y git-lfs && cd ~/pi05_iq9 && git lfs install && git lfs pull` 后重新校验 |
| **策略节点启动退出 / 卡住不 `ready`** | 模型缺失、`ADSP_LIBRARY_PATH` 异常或内存不足 | 检查 `tail -n 50 ~/pi05_iq9/logs/ros2_policy.log`，确认 `folded/` 下 15 个文件齐全且 `free -h` 可用内存 > `10 GiB` |
| **`open dma heap failed`** | 用户未加入 `video` 组或未重登 SSH | `sudo usermod -aG video "$USER"` 后退出重登 SSH，用 `groups` 确认 |
| **可用内存持续下降（< `15 GiB`）** | 频繁强杀重载策略节点触发内核 FastRPC 残留 | 日常复用常驻策略节点，切勿频繁强杀；若已累积占用可执行 `sudo reboot` 回收 |
| **`apt-get` 或 `pip install` 失败** | 外网波动、未 `apt-get update` 或缺 QIR PPA 源 | 检查网络与 QIR PPA 源，`pip` 添加 `-i https://pypi.tuna.tsinghua.edu.cn/simple` |
