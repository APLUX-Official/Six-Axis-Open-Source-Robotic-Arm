[English](QIR_SDK_USAGE.md) | 简体中文

# IQ9 pi0.5 部署中的 QIR-SDK 使用清单

> 说明对象：当前 IQ9 开发板上的 pi0.5 完整链路
> `pi05_ros2_policy_node`（server）+ `pi05_ros2_client.py`（client）+ 相机/硬件节点。
> 设备环境：ROS 2 Jazzy + QIR-SDK（`/opt/ros/jazzy`）+ QNN HTP v73 NPU。
> 本文分两部分：**① 完全使用 QIR-SDK 的部分**、**② 改动很少即可使用 SDK 的部分**。

---

## 0. 链路总览

```mermaid
flowchart LR
  subgraph SDK原生["完全使用 QIR-SDK"]
    RS["RealSense 435i<br/>qrb_ros_camera::CameraNode<br/>DMA-BUF /dev/dma_heap/system"] -->|"/mid_camera/color/image_raw"| CLI
    ZC["qrb_zerocopy_cam_node<br/>lib_mem_dmabuf + qrb_ros_transport_image_type"] -->|"/left_camera /right_camera"| CLI
  end
  subgraph 客户端["client: pi05_ros2_client.py"]
    CLI["订阅 sensor_msgs/Image + JointState<br/>qrb_ros_tensor_list_msgs 组包"]
  end
  CLI -->|"/qrb_inference_input_tensor<br/>TensorList"| SRV
  subgraph 服务端["server: pi05_ros2_policy_node.py"]
    SRV["Pi05Ros2PolicyNode<br/>TensorList in/out"]
    POL["FoldedPolicy (W8/W4)<br/>自定义 libqnn_runner.so<br/>+ QNN HTP v73"]
    SRV --> POL
  end
  SRV -->|"/qrb_inference_output_tensor<br/>TensorList actions[50,14]"| CLI
  CLI -->|"/left_joint_states /right_joint_states"| ARM["piper_ros2_node.py → USB-CAN<br/>can1=左臂 can0=右臂"]
```

---

## 1. 完全使用 QIR-SDK 的部分

### 1.1 Server 侧

#### (1) `qrb_ros_camera`：`qrb_ros::camera::CameraNode`（前视相机）

- 文件：`scripts/qrb_realsense_mid.launch.py`
- 按 SDK 官方范式编写：`ComposableNodeContainer` + `ComposableNode(package="qrb_ros_camera", plugin="qrb_ros::camera::CameraNode")`。
- 关键参数（原生参数名）：
  - `camera_backend=realsense`、`stream_name=["color"]`、`color.format=rgb8`、`color.width=640`、`color.height=480`、`color.fps=15`
  - `dma_heap=/dev/dma_heap/system`（SDK 相机节点直接把帧放进 DMA-BUF heap）
  - `buffer_count=8`、`queue_depth=4`、`publish_metadata=False`、`enable_pointcloud=False`
- 主题重映射沿用 SDK 默认命名：`/cam0_color → /mid_camera/color/image_raw`。
- `extra_arguments=[{"use_intra_process_comms": True}]`，与 SDK 示例一致。
- 启动方式：`start_ros2_hw.sh` 检测到 `$BASE_DIR/qrb_camera_ws/install/setup.bash`（即 `~/pi05_iq9/qrb_camera_ws/install/setup.bash`）后执行 `ros2 launch`；否则前视相机由自研节点兜底，且零拷贝节点不再抢 RealSense。

#### (2) `qrb_ros_transport_image_type` + `lib_mem_dmabuf`：DMA-BUF 零拷贝图像传输

- 文件：`runtime/native/qrb_zerocopy_cam_node.cpp`
- **消息类型与内存分配全部用 SDK 提供的接口**：
  - `#include "qrb_ros_transport_image_type/image.hpp"` → 发布 `qrb_ros::transport::type::Image`
  - `#include "lib_mem_dmabuf/dmabuf.hpp"` → `lib_mem_dmabuf::DmaBuffer::alloc(frame_bytes, "/dev/dma_heap/system")`
  - 生命周期按 SDK 规范：`map() → sync_start() → 写数据 → sync_end() → unmap()`，再把 `msg->dmabuf = std::move(dmabuf)` 挂到消息上。
- 构建方式同样是 SDK 的 ament 依赖：`find_package(lib_mem_dmabuf REQUIRED)`、`find_package(qrb_ros_transport_image_type REQUIRED)` + `ament_target_dependencies(...)`。
- 自研 runner 里也用同一套：`runtime/native/qnn_runner.cpp` 用 `lib_mem_dmabuf::DmaBuffer` 为模型输入分配 DMA-BUF，并通过 QNN `memRegister` 注册 fd，让 HTP 直接读（失败则回落普通内存）。
- 效果：`[QRB-ZeroCopy] mid(fd=...,n=...) left(fd=...,n=...) right(fd=...,n=...)` 日志中 fd 固定、计数递增。

#### (3) `qrb_ros_tensor_list_msgs`：TensorList 推理消息约定

- 文件：`nodes/pi05_ros2_policy_node.py`（server）、`nodes/pi05_ros2_client.py`（client）
- **主题名直接用 SDK 官方约定**（SDK 自带示例 `sample_object_detection/launch_with_qrb_ros_camera.py` 也是 `/qrb_inference_input_tensor → /qrb_inference_output_tensor`）：

  - client `create_publisher(TensorList, "/qrb_inference_input_tensor", 10)`
  - server `create_subscription(TensorList, "/qrb_inference_input_tensor", ...)` / `create_publisher(TensorList, "/qrb_inference_output_tensor", 10)`
- 输入张量（`Tensor.name` / `data_type` / `shape` / `data`，全部是 `qrb_ros_tensor_list_msgs` 原生字段）：

  | name                  | dtype       | shape       | 含义     |
  | --------------------- | ----------- | ----------- | -------- |
  | `front_image`       | 1 (uint8)   | 480×640×3 | 前视相机 |
  | `left_wrist_image`  | 1           | 480×640×3 | 左腕相机 |
  | `right_wrist_image` | 1           | 480×640×3 | 右腕相机 |
  | `joint_left`        | 2 (float32) | 7           | 左臂关节 |
  | `joint_right`       | 2 (float32) | 7           | 右臂关节 |

  输出：`actions`，`data_type=2`，`shape=[50,14]`。
- 请求/响应关联用 `header.frame_id` 承载：入向 `req_id|prompt`，出向 `req_id|infer_ms`（SDK 消息结构里 `header` 本来就是标准字段，未改消息定义）。
- 客户端还会读 `qrb_ros_tensor_list_msgs.__file__`、用 `get_subscriptions_info_by_topic("/qrb_inference_input_tensor")` 做就绪自检，并打印 `[QIR-SDK TensorList] req=... rtt=... npu=...ms`。

#### (4) 双臂硬件与手臂话题（沿用 SDK/ROS 生态接口）

- `nodes/piper_ros2_node.py` 通过 `piper_sdk` 走 USB-CAN（`can1` 左臂、`can0` 右臂，序列号固定），对外只暴露标准 `sensor_msgs/JointState`：
  - 订阅 `/left_joint_states`、`/right_joint_states`（client 下发）
  - 发布 `/left_joint_states_feedback`、`/right_joint_states_feedback`（反馈）
- `/piper/enable` 用标准 `std_srvs/srv/Trigger`，client 用 `create_client(Trigger, ...)` 使能电机。
- 相机预览 `nodes/cam_preview_ros2_server.py` 按需订阅标准 `sensor_msgs/Image` 和 `JointState`（无人查看网页时自动退订），提供 MJPEG over HTTP 预览与急停接口，不引入任何私有消息。

### 1.2 Client 侧

`nodes/pi05_ros2_client.py` 完全按 SDK 生态对接：

| 方向 | 话题                                                                         | 类型                                    | 来源                      |
| ---- | ---------------------------------------------------------------------------- | --------------------------------------- | ------------------------- |
| 订阅 | `/mid_camera/color/image_raw`、`/left_camera/...`、`/right_camera/...` | `sensor_msgs/Image`                   | QIR 相机节点 / 零拷贝节点 |
| 订阅 | `/left_joint_states_feedback`、`/right_joint_states_feedback`            | `sensor_msgs/JointState`              | piper 节点                |
| 发布 | `/qrb_inference_input_tensor`                                              | `qrb_ros_tensor_list_msgs/TensorList` | **SDK 约定**        |
| 订阅 | `/qrb_inference_output_tensor`                                             | `qrb_ros_tensor_list_msgs/TensorList` | **SDK 约定**        |
| 发布 | `/left_joint_states`、`/right_joint_states`                              | `sensor_msgs/JointState`              | piper 节点                |
| 服务 | `/piper/enable`                                                            | `std_srvs/srv/Trigger`                | piper 节点                |

- 启动时解析 `ROS_DISTRO`、打印 `qrb_ros_tensor_list_msgs` 路径与主题发布/订阅者，用于确认 SDK 环境生效。
- 运行时日志 `[QIR-SDK TensorList] req=... rtt=... npu=...ms topic=/qrb_inference_output_tensor`，其中 `npu` 直接取 server 回填的 `infer_ms`。

## 2. 少量改动 SDK 的部分

### 2.1 `qrb_inference_manager`（`ros-jazzy-qrb-inference-manager` / `qrb_ros_nn_inference`）— 已封装并已使能

- 封装文件：`runtime/native/qrb_vision_bridge.cpp`
  - 依赖 SDK 头 `qrb_inference_manager.hpp`，链接 `-lqrb_inference_manager`（`-Wl,-rpath,/opt/ros/jazzy/lib`）。
  - 3 个 C ABI：`qrb_vis_init(model_path, backend_option)`（构造 `qrb::inference_mgr::QrbInferenceManager`）、`qrb_vis_run(...)`（`mgr->inference_execute(in_vec)` + `mgr->get_output_tensors()`）、`qrb_vis_destroy`。
  - 之所以加这层：`QrbInferenceManager` 是 C++ 类，Python 侧用 `ctypes` 调不了，薄桥接后 Python 可直用。
- Python 侧：`runtime/qnn_policy.py` 的 `QrbVisionRunner`
  - `backend_so="/usr/lib/libQnnHtp.so"`，输出缓冲固定 `(1,256,2048)` float32，方法 `run_fp16()`。
  - 启用条件：`use_qrb_sdk=True` **且** 存在 `vision_encoder_fp32io.bin` **且** 存在 `libqrb_vision_bridge.so`。
- **当前已使能**：
  - 启用后 `QrbVisionRunner` 加载 `vision_encoder_fp32io.bin` 走 `qrb_inference_manager`，metadata 里 `qir_sdk_vision` 字段为 `qrb_inference_manager`（未命中条件时回落 `qnn_runner`）。
  - 反向开关为 `qnn_policy.py --no-qrb-sdk`；`pi05_knife_spoon_30000/bench.py:55` 的 baseline 分支仍保留 `use_qrb_sdk=False`。
  - **生效前提**：① 模型目录下需存在 `vision_encoder_fp32io.bin`（当前 `folded/` 里没有，需单独准备）；② 服务需以 `Pi05QnnBinPolicy` 路径启动，而当前在跑的 `--backend folded` 走 `FoldedPolicy`（其 `libqnn_runner.so` 直调 QNN，不含 SDK 桥接）。日志中未见 `qir_sdk_vision: qrb_inference_manager` 即说明尚未实际命中。

### 2.2 `lib_mem_dmabuf` + QNN

- 文件：`runtime/native/qnn_runner.cpp` → `runtime/lib/libqnn_runner.so`
- **`qrb_inference_manager` 的单模型单输入限制，直接用 QNN C API**（`QnnInterface`/`QnnGraph`/`QnnContext`）+ **SDK 的 `lib_mem_dmabuf`**。
- 只改了这些点：
  - 自己 `dlopen` `libQnnHtp.so` / `libQnnSystem.so`，手工 load context binary；
  - 输入用 `lib_mem_dmabuf::DmaBuffer::alloc(..., "/dev/dma_heap/system")` + `memRegister(fd)`；
  - 输出/中间张量走 QNN 原生内存，失败自动回落 RAW 路径（日志 `[QNN-DMABUF] ... using RAW fallback`）。
- 粒度上把 pi0.5 拆成多个 context binary 逐段执行：
  `vision_encoder` / `backbone_part1..3`（或 `vlm_prefix_part1..2`）/ `action_expert_per`，模型目录 `folded/` 里就是这些 `*.serialized.bin` + `*_binary_info.json`。

### 2.3 `qrb_zerocopy_cam_node` — SDK 传输壳 + OpenCV 采集

- 消息层、内存层是 SDK 的（见 1.1 (2)）；
- 只把「采集」这一段换成 OpenCV：`cv::VideoCapture`（V4L2），Dabai 走 MJPG、RealSense 走 YUYV，15 Hz（66 ms 周期），再 `memcpy` 进 DMA-BUF。
- 设备发现用 `/dev/v4l/by-id` + `/sys/class/video4linux/*/name`，不写死索引（索引在 IQ9 上不稳定）。
- 也就是说：**画面是「拷贝进 DMA-BUF」，不是相机硬件直出到 DMA-BUF**。要真正端到端零拷贝，应把双腕相机也换成 `qrb_ros_camera::CameraNode`（见 3. 原因）。

### 2.4 Python 侧读图 — 用 `sensor_msgs/Image` 而非 dmabuf 直读

- client 和预览服务都用 `sensor_msgs/Image` 订阅，再 `cv2` 解成 BGR/RGB。
- 没有走 `qrb_ros_transport_image_type` 的 dmabuf 字段（SDK 的 `Image` 消息是 C++ 侧类型，Python 需要额外 binding）。改动极小、可读性/稳定性最好，代价是多一次拷贝（640×480×3 × 3 路 ≈ 2.8 MB/帧）。

---

## 3. 为什么这样改

| 改动点                                                                                    | 不直接用 SDK 原生的原因                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| ----------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 不用 `qrb_ros_nn_inference` 节点、自己写 `pi05_ros2_policy_node`                      | SDK 的 nn_inference 是「一个模型 = 一个节点」的通用模式，适合单输入单输出（如 YOLO）。pi0.5 一次推理要按 prompt 动态 tokenize（`paligemma_tokenizer.model`，最长 200 token）、跑 5~6 段 context binary、在 host 侧算 mask/RoPE（`runtime/host_tensors.py`）、再做量化编解码（`encode/decode` 的 scale/offset）。这些都是**跨段状态**，塞不进单个通用节点。                                                                                                                                                                                     |
| 不让 `qrb_inference_manager` 跑整图，只让它跑 `vision_encoder`                        | `QrbInferenceManager` 的接口是 `inference_execute(vector<uint8_t>)` → `get_output_tensors()`，**只接受单输入、只返回一组输出**，且无法在段间传递 native 张量。pi0.5 的 backbone 是 part1→part2→part3 串联，还带 18 层 KV cache（`key/value_cache_l0..l17`）直接喂给 `action_expert`，必须拿到「同一个 QNN 设备缓冲区里的 fd」才能免拷贝续跑。所以 vision_encoder 已接入 `qrb_inference_manager`，而 backbone/action_expert 仍在自研 runner 里做 native 直连（`_require_native` 严格校验 dataType/dimensions/quantizeParams 一致）。 |
| 自己 `dlopen` QNN 而不用 SDK 的 context 加载封装                                        | 量化模型是 **W8/W4 mixed-precision folded 图**（`runtime_config.json` 里 `graph_profile=tutorial03_folded`），需要自定义 I/O dtype 映射和 int8/uint16 等类型（`QNN_DTYPE_MAP` 里补了 `0x0308/0x0316/0x0408/0x0416/0x0108/0x0116`）；`fp16` 原版图 `vision_encoder_fp32io.bin` 才能走 SDK 路径，性能/精度都不如 folded，所以实际部署选 folded。                                                                                                                                                                                           |
| `qrb_zerocopy_cam_node` 用 OpenCV 采集                                                  | IQ9 上两路 Dabai 腕部相机是 USB UVC，需要 MJPG 才够 15 fps，`qrb_ros_camera` 的 realsense 后端不覆盖这种组合（前视 RealSense 才用它）。为了不魔改 SDK 相机插件，只保留 SDK 的**传输/内存**部分，采集放在节点里，属于最小侵入。                                                                                                                                                                                                                                                                                                                     |
| client 用 `sensor_msgs/Image` 收图                                                      | 与 `qrb_ros_camera` / `qrb_zerocopy_cam_node` 都能互通（两种节点都发标准 `Image` 头），且 Python 侧不需要 dmabuf 映射、不会踩 fd 生命周期；推理总耗时 ~500 ms，多一次 ~10 ms 的拷贝占比可接受。                                                                                                                                                                                                                                                                                                                                                      |
| 保留 `/qrb_inference_input_tensor` / `/qrb_inference_output_tensor` 与 `TensorList` | 这是 SDK 生态的公共契约：这样 `qrb_ros_nn_inference`、`ws_bridge`、任何 SDK 示例/调试工具都能直接接进来看流量，也是「只替换内部实现、不动对外接口」的关键。                                                                                                                                                                                                                                                                                                                                                                                            |
| 加了 `ws_bridge/policy_server_v2_ros2.py`                                               | 兼容外部 OpenPI（MessagePack over WS）调用方；桥只是翻译，不引入第二套推理。                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |

---

## 4. 已安装但当前**未使用**的 QIR-SDK 组件

（ `/opt/ros/jazzy/share` 已装，链路里没有订阅者/发布者）

| 包                                                                               | 用途                                | 未用原因                                                                                                                                                                                                                  |
| -------------------------------------------------------------------------------- | ----------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `qrb_ros_nn_inference`                                                         | 通用 NN 推理节点                    | 同上：pi0.5 多段/动态 prompt，用不上                                                                                                                                                                                      |
| `qrb_ros_colorspace_convert`                                                   | NV12/RGB 色彩空间转换               | 其 OpenGLES 后端在无显示器环境下报 `Failed to get default display / EGL init failed`；推理侧在 Python 内做预处理 |
| `qrb_ros_cv_tensor_common_process`                                             | letterbox/resize/normalize 前置处理 | 预处理（`resize_with_pad_hwc` → 224×224 → `[-1,1]`）在 Python 里做，便于和训练侧对齐                                                                                                                               |
| `qrb_ros_yolo_process`                                                         | 检测后处理                          | 没有检测任务                                                                                                                                                                                                              |
| `qrb_ros_video`                                                                | 视频编码/推流                       | 无头环境下 `qrb_ros_colorspace_convert` EGL 初始化失败，Python 软转 NV12+DDS 会抢占推理带宽；`:8090` 改用按需 MJPEG over HTTP（低延迟且不干扰推理） |
| `qrb_ros_vision_msgs`                                                          | 检测/分割结果消息                   | 无                                                                                                                                                                                                                        |
| `qrb_ros_camera`（对双腕相机）                                                 | 相机插件                            | 已用于**前视 RealSense**（见 1.1(1)）；双腕 Dabai 未走它                                                                                                                                                            |
| 其他（`qrb_ros_imu`、`qrb_ros_battery`、AMR/SLAM/audio/system_monitor 系列） | 机器人平台通用件                    | 本任务只用双臂 + 3 相机                                                                                                                                                                                                   |

---

## 5. 一行速查

- **完全用 SDK**：前视相机（`qrb_ros_camera::CameraNode` + launch）、图像零拷贝传输（`qrb_ros_transport_image_type` + `lib_mem_dmabuf` + `/dev/dma_heap/system`）、推理消息与主题（`qrb_ros_tensor_list_msgs/TensorList`，`/qrb_inference_{input,output}_tensor`）、手臂/使能话题（`JointState`、`Trigger`）。
- **改动很少**：`qrb_inference_manager` 用 `qrb_vision_bridge.cpp` 包了一层（源码已使能：`use_qrb_sdk=True`，需 `vision_encoder_fp32io.bin` 且在 `Pi05QnnBinPolicy` 路径下才真正命中）、自研 `qnn_runner.cpp` 直接调 QNN HTP（沿用 SDK 的 DMA-BUF 分配）、零拷贝节点用 OpenCV 采集后拷进 DMA-BUF、Python 侧用 `sensor_msgs/Image` 读图。
- **为什么改**：pi0.5 需要多段 context binary 串行 + 18 层 KV cache 直连 + 动态 prompt tokenize + W8/W4 folded 量化编解码，SDK 的通用单输入推理节点/manage 接口覆盖不了；同时对外接口保持 SDK 约定，方便复用生态工具。

---

## 附：核对命令（IQ9 上执行）

```bash
# 1) SDK 装了什么
ls /opt/ros/jazzy/share | grep -E '^qrb|^dmabuf|^lib_mem'
ls /opt/ros/jazzy/lib | grep -E 'qrb_inference_manager|qrb_camera'

# 2) 当前谁在跑
pgrep -af 'pi05_ros2_policy_node|qrb_zerocopy_cam_node|qrb_realsense_mid|piper_ros2_node|policy_server_v2|cam_preview_ros2_server'

# 3) SDK 主题是否通
ros2 topic info /qrb_inference_input_tensor -v
ros2 topic info /qrb_inference_output_tensor -v

# 4) 零拷贝是否生效
tail -n 20 /home/ubuntu/pi05_iq9/logs/zerocopy_cam.log     # [QRB-ZeroCopy] fd 固定、n 递增
grep 'QNN-DMABUF' /home/ubuntu/pi05_iq9/logs/ros2_policy.log

# 5) 服务端 metadata 里 qir_sdk_vision 是哪一个
grep -o '"qir_sdk_vision": *"[^"]*"' /home/ubuntu/pi05_iq9/logs/ros2_policy.log

# 6) :8090 预览服务状态
curl -fsS http://127.0.0.1:8090/api/status
```
