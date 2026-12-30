English | [简体中文](QIR_SDK_USAGE.zh-CN.md)

# QIR-SDK Usage Inventory in IQ9 pi0.5 Deployment

> Scope: Complete `pi0.5` pipeline running on the IQ9 dev board:
> `pi05_ros2_policy_node` (server) + `pi05_ros2_client.py` (client) + camera/hardware nodes.
> Environment: ROS 2 Jazzy + QIR-SDK (`/opt/ros/jazzy`) + QNN HTP v73 NPU.
> Divided into two parts: **(1) Components using QIR-SDK natively** and **(2) Components using QIR-SDK with minimal adaptations**.

---

## 0. Pipeline Overview

```mermaid
flowchart LR
  subgraph NativeSDK["Native QIR-SDK"]
    RS["RealSense 435i<br/>qrb_ros_camera::CameraNode<br/>DMA-BUF /dev/dma_heap/system"] -->|"/mid_camera/color/image_raw"| CLI
    ZC["qrb_zerocopy_cam_node<br/>lib_mem_dmabuf + qrb_ros_transport_image_type"] -->|"/left_camera /right_camera"| CLI
  end
  subgraph Client["client: pi05_ros2_client.py"]
    CLI["Subscribes sensor_msgs/Image + JointState<br/>Packs qrb_ros_tensor_list_msgs"]
  end
  CLI -->|"/qrb_inference_input_tensor<br/>TensorList"| SRV
  subgraph Server["server: pi05_ros2_policy_node.py"]
    SRV["Pi05Ros2PolicyNode<br/>TensorList in/out"]
    POL["FoldedPolicy (W8/W4)<br/>Custom libqnn_runner.so<br/>+ QNN HTP v73"]
    SRV --> POL
  end
  SRV -->|"/qrb_inference_output_tensor<br/>TensorList actions[50,14]"| CLI
  CLI -->|"/left_joint_states /right_joint_states"| ARM["piper_ros2_node.py → USB-CAN<br/>can1=Left can0=Right"]
```

---

## 1. Components Using QIR-SDK Natively

### 1.1 Server Side

#### (1) `qrb_ros_camera`: `qrb_ros::camera::CameraNode` (Front Camera)

- File: `scripts/qrb_realsense_mid.launch.py`
- Implemented following the official SDK pattern: `ComposableNodeContainer` + `ComposableNode(package="qrb_ros_camera", plugin="qrb_ros::camera::CameraNode")`.
- Key native parameters:
  - `camera_backend=realsense`, `stream_name=["color"]`, `color.format=rgb8`, `color.width=640`, `color.height=480`, `color.fps=15`
  - `dma_heap=/dev/dma_heap/system` (the SDK camera node places frames directly into the DMA-BUF heap)
  - `buffer_count=8`, `queue_depth=4`, `publish_metadata=False`, `enable_pointcloud=False`
- Topic remapping follows SDK defaults: `/cam0_color → /mid_camera/color/image_raw`.
- `extra_arguments=[{"use_intra_process_comms": True}]`, matching the SDK examples.
- Launch behavior: `start_ros2_hw.sh` checks `$BASE_DIR/qrb_camera_ws/install/setup.bash` (`~/pi05_iq9/qrb_camera_ws/install/setup.bash`) and runs `ros2 launch`. Otherwise, the custom zero-copy node acts as fallback for the front camera without contending for RealSense when `qrb_ros_camera` is active.

#### (2) `qrb_ros_transport_image_type` + `lib_mem_dmabuf`: DMA-BUF Zero-Copy Image Transport

- File: `runtime/native/qrb_zerocopy_cam_node.cpp`
- **Both message types and memory allocation use SDK-provided APIs**:
  - `#include "qrb_ros_transport_image_type/image.hpp"` → publishes `qrb_ros::transport::type::Image`
  - `#include "lib_mem_dmabuf/dmabuf.hpp"` → `lib_mem_dmabuf::DmaBuffer::alloc(frame_bytes, "/dev/dma_heap/system")`
  - Lifecycle follows the SDK specification: `map() → sync_start() → write data → sync_end() → unmap()`, then attaches `msg->dmabuf = std::move(dmabuf)`.
- Built via SDK `ament` dependencies: `find_package(lib_mem_dmabuf REQUIRED)`, `find_package(qrb_ros_transport_image_type REQUIRED)`, and `ament_target_dependencies(...)`.
- The custom runner uses the same mechanism: `runtime/native/qnn_runner.cpp` allocates model input buffers via `lib_mem_dmabuf::DmaBuffer` and registers the fd with QNN `memRegister` so HTP can read directly (falling back to regular memory on failure).
- Observable effect: `[QRB-ZeroCopy] mid(fd=...,n=...) left(fd=...,n=...) right(fd=...,n=...)` logs show fixed fds and incrementing frame counters.

#### (3) `qrb_ros_tensor_list_msgs`: `TensorList` Inference Message Contract

- Files: `nodes/pi05_ros2_policy_node.py` (server), `nodes/pi05_ros2_client.py` (client)
- **Topic names follow the official SDK convention** (matching SDK's own `sample_object_detection/launch_with_qrb_ros_camera.py`: `/qrb_inference_input_tensor → /qrb_inference_output_tensor`):
  - Client: `create_publisher(TensorList, "/qrb_inference_input_tensor", 10)`
  - Server: `create_subscription(TensorList, "/qrb_inference_input_tensor", ...)` / `create_publisher(TensorList, "/qrb_inference_output_tensor", 10)`
- Input tensors (`Tensor.name`, `data_type`, `shape`, `data` are all native `qrb_ros_tensor_list_msgs` fields):

  | name                  | dtype       | shape       | Description       |
  | --------------------- | ----------- | ----------- | ----------------- |
  | `front_image`         | 1 (uint8)   | 480×640×3   | Front camera      |
  | `left_wrist_image`    | 1           | 480×640×3   | Left-wrist camera |
  | `right_wrist_image`   | 1           | 480×640×3   | Right-wrist camera|
  | `joint_left`          | 2 (float32) | 7           | Left-arm joints   |
  | `joint_right`         | 2 (float32) | 7           | Right-arm joints  |

  Output: `actions`, `data_type=2`, `shape=[50,14]`.
- Request/response correlation uses the standard `header.frame_id` field (`req_id|prompt` inbound, `req_id|infer_ms` outbound) without modifying message definitions.
- The client also inspects `qrb_ros_tensor_list_msgs.__file__`, checks readiness via `get_subscriptions_info_by_topic("/qrb_inference_input_tensor")`, and logs `[QIR-SDK TensorList] req=... rtt=... npu=...ms`.

#### (4) Dual-Arm Hardware and Joint Topics (Standard SDK/ROS Ecosystem Interfaces)

- `nodes/piper_ros2_node.py` communicates over USB-CAN via `piper_sdk` (`can1` left arm, `can0` right arm, pinned by serial number) and exposes only standard `sensor_msgs/JointState`:
  - Subscribes: `/left_joint_states`, `/right_joint_states` (commands from client)
  - Publishes: `/left_joint_states_feedback`, `/right_joint_states_feedback` (state feedback)
- `/piper/enable` uses standard `std_srvs/srv/Trigger`, called by the client via `create_client(Trigger, ...)` to enable motors.
- `nodes/cam_preview_ros2_server.py` subscribes on demand to standard `sensor_msgs/Image` and `JointState` (unsubscribes automatically when no browser viewer is connected), serving MJPEG over HTTP preview and E-stop endpoints without private message types.

### 1.2 Client Side

`nodes/pi05_ros2_client.py` integrates strictly via standard ROS / QIR-SDK interfaces:

| Direction | Topic                                                                         | Type                                   | Source                      |
| --------- | ----------------------------------------------------------------------------- | -------------------------------------- | --------------------------- |
| Subscribe | `/mid_camera/color/image_raw`, `/left_camera/...`, `/right_camera/...`        | `sensor_msgs/Image`                    | QIR camera / zero-copy node |
| Subscribe | `/left_joint_states_feedback`, `/right_joint_states_feedback`                 | `sensor_msgs/JointState`               | PiPER node                  |
| Publish   | `/qrb_inference_input_tensor`                                                 | `qrb_ros_tensor_list_msgs/TensorList`  | **SDK Convention**          |
| Subscribe | `/qrb_inference_output_tensor`                                                | `qrb_ros_tensor_list_msgs/TensorList`  | **SDK Convention**          |
| Publish   | `/left_joint_states`, `/right_joint_states`                                   | `sensor_msgs/JointState`               | PiPER node                  |
| Service   | `/piper/enable`                                                               | `std_srvs/srv/Trigger`                 | PiPER node                  |

- At startup, the client resolves `ROS_DISTRO` and prints the `qrb_ros_tensor_list_msgs` path plus topic publishers/subscribers to confirm the SDK environment is active.
- Runtime logs print `[QIR-SDK TensorList] req=... rtt=... npu=...ms topic=/qrb_inference_output_tensor`, where `npu` is taken directly from the server's `infer_ms`.

## 2. Components Using QIR-SDK with Minimal Adaptations

### 2.1 `qrb_inference_manager` (`ros-jazzy-qrb-inference-manager` / `qrb_ros_nn_inference`) — Wrapped and Enabled

- Wrapper file: `runtime/native/qrb_vision_bridge.cpp`
  - Includes SDK header `qrb_inference_manager.hpp` and links `-lqrb_inference_manager` (`-Wl,-rpath,/opt/ros/jazzy/lib`).
  - Exposes 3 C ABI functions: `qrb_vis_init(model_path, backend_option)` (constructs `qrb::inference_mgr::QrbInferenceManager`), `qrb_vis_run(...)` (`mgr->inference_execute(in_vec)` + `mgr->get_output_tensors()`), and `qrb_vis_destroy`.
  - Reason for the thin bridge: `QrbInferenceManager` is a C++ class that Python `ctypes` cannot invoke directly.
- Python side: `QrbVisionRunner` in `runtime/qnn_policy.py`
  - Uses `backend_so="/usr/lib/libQnnHtp.so"`, fixed `(1,256,2048)` float32 output buffer, and `run_fp16()`.
  - Activation condition: `use_qrb_sdk=True` **and** `vision_encoder_fp32io.bin` exists **and** `libqrb_vision_bridge.so` exists.
- **Current status**:
  - When active, `QrbVisionRunner` loads `vision_encoder_fp32io.bin` via `qrb_inference_manager` and sets metadata `qir_sdk_vision` to `qrb_inference_manager` (falling back to `qnn_runner` otherwise).
  - Reverse toggle: `qnn_policy.py --no-qrb-sdk`; the baseline branch in `pi05_knife_spoon_30000/bench.py:55` retains `use_qrb_sdk=False`.
  - **Preconditions**: (1) `vision_encoder_fp32io.bin` must exist in the model directory (not present in `folded/`, must be prepared separately); (2) the service must run on the `Pi05QnnBinPolicy` path, whereas the currently active `--backend folded` runs `FoldedPolicy` (whose `libqnn_runner.so` calls QNN directly without the SDK bridge). Not seeing `qir_sdk_vision: qrb_inference_manager` in logs indicates this path is not hit under `folded`.

### 2.2 `lib_mem_dmabuf` + QNN

- File: `runtime/native/qnn_runner.cpp` → `runtime/lib/libqnn_runner.so`
- **To bypass `qrb_inference_manager`'s single-model/single-input limitation, we call the QNN C API directly** (`QnnInterface` / `QnnGraph` / `QnnContext`) paired with **SDK's `lib_mem_dmabuf`**.
- Specific adaptations:
  - Dynamically loads `libQnnHtp.so` / `libQnnSystem.so` via `dlopen` and loads context binaries manually;
  - Allocates inputs using `lib_mem_dmabuf::DmaBuffer::alloc(..., "/dev/dma_heap/system")` + `memRegister(fd)`;
  - Uses QNN native memory for output/intermediate tensors, automatically falling back to RAW buffers on failure (`[QNN-DMABUF] ... using RAW fallback`).
- Executes `pi0.5` stage by stage across multiple context binaries: `vision_encoder` / `backbone_part1..3` (or `vlm_prefix_part1..2`) / `action_expert_per`, corresponding to `*.serialized.bin` + `*_binary_info.json` in `folded/`.

### 2.3 `qrb_zerocopy_cam_node` — SDK Transport Shell + OpenCV Capture

- Message type and memory allocation are native SDK (see 1.1 (2)).
- Only the capture stage is replaced with OpenCV `cv::VideoCapture` (V4L2), using MJPG for Dabai and YUYV for RealSense at 15 Hz (66 ms period), then `memcpy` into DMA-BUF.
- Discovers devices via `/dev/v4l/by-id` + `/sys/class/video4linux/*/name` instead of hardcoded `/dev/video*` indices (which drift on IQ9).
- In short: **frames are copied into DMA-BUF rather than written directly by camera hardware**. True end-to-end zero-copy requires switching the wrist cameras to `qrb_ros_camera::CameraNode` (see Section 3 for rationale).

### 2.4 Python Image Ingestion — `sensor_msgs/Image` Instead of Direct `dmabuf` Reads

- Both the client and preview server subscribe to `sensor_msgs/Image` and decode to BGR/RGB via `cv2`.
- They do not read the `dmabuf` field of `qrb_ros_transport_image_type` directly (because that `Image` message is a C++ type requiring extra Python bindings). This keeps changes minimal with maximum readability and stability at the cost of one extra copy (3 × 640×480×3 ≈ 2.8 MB/frame).

---

## 3. Design Rationale

| Adaptation                                                                 | Why Not Pure Native SDK                                                                                                                                                                                                                                                                                                                                                                                                      |
| -------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Custom `pi05_ros2_policy_node` instead of `qrb_ros_nn_inference`           | `qrb_ros_nn_inference` follows a generic "one model = one node" pattern suited for single-input/single-output models (e.g., YOLO). Each `pi0.5` inference step requires dynamic prompt tokenization (`paligemma_tokenizer.model`, up to 200 tokens), 5–6 sequential context binaries, host-side mask/RoPE calculation (`runtime/host_tensors.py`), and quantization encode/decode (`scale/offset`). These cross-stage states cannot fit into one generic node. |
| `qrb_inference_manager` used only for `vision_encoder`, not the full graph | `QrbInferenceManager` exposes `inference_execute(vector<uint8_t>)` → `get_output_tensors()`, accepting **only a single input and returning a single output group** with no cross-stage native tensor handoff. `pi0.5`'s backbone runs `part1→part2→part3` with 18-layer KV caches (`key/value_cache_l0..l17`) fed directly into `action_expert`, requiring the same QNN device buffer `fd` for zero-copy continuation. Thus `vision_encoder` uses `qrb_inference_manager`, while backbone/action_expert use native direct handoff in our runner (`_require_native` strictly checks `dataType`/`dimensions`/`quantizeParams`). |
| Custom `dlopen` of QNN instead of SDK context-loading wrapper              | The quantized model is a **W8/W4 mixed-precision folded graph** (`graph_profile=tutorial03_folded` in `runtime_config.json`), requiring custom I/O dtype mappings and int8/uint16 types (`QNN_DTYPE_MAP` adds `0x0308/0x0316/0x0408/0x0416/0x0108/0x0116`). Only the un-folded `fp16` `vision_encoder_fp32io.bin` works via the SDK path, which has lower performance/accuracy than `folded`. |
| OpenCV capture inside `qrb_zerocopy_cam_node`                              | The two Dabai wrist cameras are USB UVC devices requiring MJPG to sustain 15 fps, which `qrb_ros_camera`'s RealSense backend does not cover (used for the front RealSense instead). To avoid modifying the SDK camera plugin, we keep the SDK **transport/memory** layer and handle capture inside the node. |
| Client reads `sensor_msgs/Image`                                           | Interoperates cleanly with both `qrb_ros_camera` and `qrb_zerocopy_cam_node` (both publish standard `Image` headers) without Python DMA-BUF mapping or fd lifetime hazards. Compared to ~500 ms total inference time, one ~10 ms copy is negligible. |
| Keeping `/qrb_inference_input_tensor` / `/qrb_inference_output_tensor` and `TensorList` | Preserves the public SDK ecosystem contract so `qrb_ros_nn_inference`, `ws_bridge`, and any SDK sample/debug tool can attach directly—replacing only the internals while keeping external interfaces intact. |
| Adding `ws_bridge/policy_server_v2_ros2.py`                                | Provides compatibility for external OpenPI (`MessagePack over WS`) callers; acts purely as a protocol translator without introducing a second inference engine. |

---

## 4. Installed but Currently **Unused** QIR-SDK Components

(Installed under `/opt/ros/jazzy/share`, with no publishers/subscribers in this pipeline)

| Package                                                                           | Purpose                              | Reason Unused                                                                                                                                                                                          |
| --------------------------------------------------------------------------------- | ------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `qrb_ros_nn_inference`                                                            | Generic NN inference node            | Same as above: `pi0.5` requires multi-stage execution and dynamic prompts                                                                                                                              |
| `qrb_ros_colorspace_convert`                                                      | NV12/RGB colorspace conversion       | Its OpenGLES backend reports `Failed to get default display / EGL init failed` in headless mode; inference preprocessing runs in Python                                                                |
| `qrb_ros_cv_tensor_common_process`                                                | letterbox/resize/normalize pre-proc  | Preprocessing (`resize_with_pad_hwc` → 224×224 → `[-1,1]`) runs in Python to stay aligned with training                                                                                                |
| `qrb_ros_yolo_process`                                                            | Detection post-processing            | No object detection task                                                                                                                                                                               |
| `qrb_ros_video`                                                                   | Video encoding/streaming             | `qrb_ros_colorspace_convert` EGL init fails in headless mode, and software NV12+DDS competes for inference bandwidth; `:8090` uses on-demand MJPEG over HTTP instead                                  |
| `qrb_ros_vision_msgs`                                                             | Detection/segmentation messages      | Not needed                                                                                                                                                                                             |
| `qrb_ros_camera` (for wrist cameras)                                              | Camera plugin                        | Already used for the **front RealSense** (see 1.1 (1)); wrist Dabai cameras do not use it                                                                                                              |
| Others (`qrb_ros_imu`, `qrb_ros_battery`, AMR/SLAM/audio/system_monitor packages) | General robotics platform components | This task only uses dual arms + 3 cameras                                                                                                                                                              |

---

## 5. One-Line Summary

- **Pure QIR-SDK**: Front camera (`qrb_ros_camera::CameraNode` + launch), zero-copy image transport (`qrb_ros_transport_image_type` + `lib_mem_dmabuf` + `/dev/dma_heap/system`), inference messages & topics (`qrb_ros_tensor_list_msgs/TensorList`, `/qrb_inference_{input,output}_tensor`), and arm/enable topics (`JointState`, `Trigger`).
- **Minimal Adaptations**: `qrb_inference_manager` wrapped by `qrb_vision_bridge.cpp` (enabled in code with `use_qrb_sdk=True`, active only with `vision_encoder_fp32io.bin` under `Pi05QnnBinPolicy`), custom `qnn_runner.cpp` calling QNN HTP directly (using SDK DMA-BUF allocation), OpenCV capture copied into DMA-BUF in `qrb_zerocopy_cam_node`, and `sensor_msgs/Image` ingestion on the Python side.
- **Why**: `pi0.5` needs sequential multi-stage context binaries + direct 18-layer KV cache handoff + dynamic prompt tokenization + W8/W4 folded quantization encode/decode, which exceed generic single-input SDK nodes/managers; meanwhile, external interfaces remain strictly SDK-compliant for ecosystem tooling.

---

## Appendix: Verification Commands (Run on IQ9)

```bash
# 1) Installed SDK packages and libraries
ls /opt/ros/jazzy/share | grep -E '^qrb|^dmabuf|^lib_mem'
ls /opt/ros/jazzy/lib | grep -E 'qrb_inference_manager|qrb_camera'

# 2) Currently running processes
pgrep -af 'pi05_ros2_policy_node|qrb_zerocopy_cam_node|qrb_realsense_mid|piper_ros2_node|policy_server_v2|cam_preview_ros2_server'

# 3) SDK topic connectivity
ros2 topic info /qrb_inference_input_tensor -v
ros2 topic info /qrb_inference_output_tensor -v

# 4) Zero-copy verification
tail -n 20 /home/ubuntu/pi05_iq9/logs/zerocopy_cam.log     # [QRB-ZeroCopy] fixed fd, incrementing n
grep 'QNN-DMABUF' /home/ubuntu/pi05_iq9/logs/ros2_policy.log

# 5) Check qir_sdk_vision in server metadata
grep -o '"qir_sdk_vision": *"[^"]*"' /home/ubuntu/pi05_iq9/logs/ros2_policy.log

# 6) :8090 preview service status
curl -fsS http://127.0.0.1:8090/api/status
```
