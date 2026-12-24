#!/usr/bin/env python3
"""QIR SDK ROS 2 Jazzy async smooth client for dual-arm PiPER + pi05 on IQ9.

Ported from deploy/17/pi05client.py (async_chunk_smooth_v5_diagnostics):
  - Subscribes to /mid_camera/color/image_raw, /left_camera/color/image_raw,
    /right_camera/color/image_raw, /left_joint_states_feedback, /right_joint_states_feedback
  - Publishes to /left_joint_states, /right_joint_states
  - Calls /piper/enable (std_srvs/srv/Trigger) when --enable-arms and not --dry-run
  - Invokes pi05_ros2_policy_node via QIR SDK `qrb_ros_tensor_list_msgs/msg/TensorList`
    (/qrb_inference_input_tensor -> /qrb_inference_output_tensor)
"""
from __future__ import annotations

import argparse
import dataclasses
import logging
import math
import os
import signal
import sys
import threading
import time
import traceback
import uuid
from typing import Optional, Tuple

import cv2
import numpy as np
import qrb_ros_tensor_list_msgs
import rclpy
from qrb_ros_tensor_list_msgs.msg import Tensor, TensorList
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions
from sensor_msgs.msg import Image as ROSImage
from sensor_msgs.msg import JointState
from std_srvs.srv import Trigger

SCRIPT_VERSION = "ros2_jazzy_qrb_async_chunk_smooth_v5"


@dataclasses.dataclass
class Args:
    prompt: str = "pick up the knife and the spoon, and place them into separate boxes"
    num_steps: int = 10000
    horizon_steps: int = 50
    control_dt: float = 0.025

    fixed_prefetch_step: int = -1
    inference_latency_p95_ms: float = 550.0
    prefetch_safety_steps: int = 1
    finish_old_chunk_first: bool = True

    max_hold_steps: int = 40
    max_pending_wait_steps: int = 120

    alignment_search_radius: int = 8
    alignment_backtrack_steps: int = 6
    alignment_temporal_weight: float = 0.001
    preferred_remaining_after_alignment: int = 0
    preferred_alignment_cost_slack: float = 0.0
    min_remaining_after_alignment: int = 0
    pad_active_chunk_to_horizon: bool = False
    left_alignment_weight: float = 1.0
    right_alignment_weight: float = 1.0

    use_commanded_joints_for_policy: bool = True

    transition_blend_steps: int = 4
    high_alignment_blend_threshold: float = 0.02
    high_alignment_blend_steps: int = 24

    wait_goal_after_chunk: bool = False
    wait_goal_timeout: float = 0.3
    wait_goal_tolerance: float = 0.04

    print_action_every: int = 20
    diagnostic_top_k_joints: int = 4
    diagnostic_alignment_window: int = 6
    diagnostic_print_alignment_candidates: bool = True
    diagnostic_feedback_delta_threshold: float = 0.08
    diagnostic_chunk_delta_threshold: float = 0.05

    # 抖动抑制：低通(EMA) + 每步位移限幅 + 加速度限幅 + 死区
    max_arm_joint_delta_per_step: float = 0.03
    max_gripper_delta_per_step: float = 0.02
    max_arm_joint_delta_accel_per_step: float = 0.006
    max_gripper_delta_accel_per_step: float = 0.01
    smooth_alpha: float = 0.35
    smooth_gripper_alpha: float = 0.35
    joint_deadband: float = 0.0015
    gripper_deadband: float = 0.0003

    gripper_threshold: float = 0.0
    gripper_open: float = 0.07

    dry_run: bool = False
    enable_arms: bool = True
    return_home_on_exit: bool = True
    home_duration: float = 2.5
    home_gripper: float = 0.068
    disable_on_exit: bool = False
    infer_timeout_sec: float = 15.0


def _resize_with_pad_hwc(img: np.ndarray, target_h: int = 224, target_w: int = 224) -> np.ndarray:
    h, w = img.shape[:2]
    if h == target_h and w == target_w:
        return img
    ratio = max(w / float(target_w), h / float(target_h))
    new_w = max(1, int(w / ratio))
    new_h = max(1, int(h / ratio))
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    canvas = np.zeros((target_h, target_w, 3), dtype=np.uint8)
    x0 = (target_w - new_w) // 2
    y0 = (target_h - new_h) // 2
    canvas[y0 : y0 + new_h, x0 : x0 + new_w] = resized
    return canvas


def _ros_img_to_rgb224(msg: ROSImage) -> np.ndarray:
    arr = np.frombuffer(bytes(msg.data), dtype=np.uint8)
    enc = (msg.encoding or "rgb8").lower()
    if "bgr" in enc:
        img = arr.reshape(msg.height, msg.width, 3)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    elif "rgba" in enc:
        img = arr.reshape(msg.height, msg.width, 4)[:, :, :3]
    elif "bgra" in enc:
        img = cv2.cvtColor(arr.reshape(msg.height, msg.width, 4), cv2.COLOR_BGRA2RGB)
    else:
        img = arr.reshape(msg.height, msg.width, 3)
    return np.ascontiguousarray(_resize_with_pad_hwc(img, 224, 224), dtype=np.uint8)


class Ros2RobotController(Node):
    def __init__(self, args: Args):
        super().__init__("pi05_ros2_client")
        self.args = args
        self._obs_lock = threading.Lock()
        self._infer_lock = threading.Lock()
        self._pending_reqs: dict[str, tuple[threading.Event, list]] = {}

        self.joint_names_left = [f"left_joint{i}" for i in range(1, 8)]
        self.joint_names_right = [f"right_joint{i}" for i in range(1, 8)]

        self._current_valid_image: Optional[np.ndarray] = None
        self._current_valid_wrist_image_left: Optional[np.ndarray] = None
        self._current_valid_wrist_image_right: Optional[np.ndarray] = None
        self._current_valid_joint_states_left: Optional[np.ndarray] = None
        self._current_valid_joint_states_right: Optional[np.ndarray] = None
        self._last_joint_feedback_time_left: Optional[float] = None
        self._last_joint_feedback_time_right: Optional[float] = None

        self._last_sent_joint_goal_left: Optional[np.ndarray] = None
        self._last_sent_joint_goal_right: Optional[np.ndarray] = None
        self._last_step_delta_left: Optional[np.ndarray] = None
        self._last_step_delta_right: Optional[np.ndarray] = None

        self.create_subscription(ROSImage, "/mid_camera/color/image_raw", self._cb_mid_cam, 1)
        self.create_subscription(ROSImage, "/left_camera/color/image_raw", self._cb_left_cam, 1)
        self.create_subscription(ROSImage, "/right_camera/color/image_raw", self._cb_right_cam, 1)
        self.create_subscription(JointState, "/left_joint_states_feedback", self._cb_left_fb, 1)
        self.create_subscription(JointState, "/right_joint_states_feedback", self._cb_right_fb, 1)

        self.pub_left_cmd = self.create_publisher(JointState, "/left_joint_states", 1)
        self.pub_right_cmd = self.create_publisher(JointState, "/right_joint_states", 1)

        self.pub_infer_in = self.create_publisher(TensorList, "/qrb_inference_input_tensor", 10)
        self.create_subscription(TensorList, "/qrb_inference_output_tensor", self._cb_infer_out, 10)

    def _cb_mid_cam(self, msg: ROSImage) -> None:
        img = _ros_img_to_rgb224(msg)
        with self._obs_lock:
            self._current_valid_image = img

    def _cb_left_cam(self, msg: ROSImage) -> None:
        img = _ros_img_to_rgb224(msg)
        with self._obs_lock:
            self._current_valid_wrist_image_left = img

    def _cb_right_cam(self, msg: ROSImage) -> None:
        img = _ros_img_to_rgb224(msg)
        with self._obs_lock:
            self._current_valid_wrist_image_right = img

    def _cb_left_fb(self, msg: JointState) -> None:
        arr = np.asarray(msg.position[:7], dtype=np.float32)
        if arr.size == 7:
            with self._obs_lock:
                self._current_valid_joint_states_left = arr
                self._last_joint_feedback_time_left = time.monotonic()

    def _cb_right_fb(self, msg: JointState) -> None:
        arr = np.asarray(msg.position[:7], dtype=np.float32)
        if arr.size == 7:
            with self._obs_lock:
                self._current_valid_joint_states_right = arr
                self._last_joint_feedback_time_right = time.monotonic()

    def _cb_infer_out(self, msg: TensorList) -> None:
        req_id, _, timing = (msg.header.frame_id or "").partition("|")
        with self._infer_lock:
            entry = self._pending_reqs.get(req_id)
        if entry is None:
            return
        evt, box = entry
        t0 = msg.tensor_list[0]
        shape = tuple(int(d) for d in t0.shape)
        actions = np.frombuffer(bytes(t0.data), dtype=np.float32).reshape(shape).copy()
        box.append((actions, timing))
        evt.set()

    def infer_over_ros2(self, obs: dict, stop_evt: Optional[threading.Event] = None) -> np.ndarray:
        req_id = uuid.uuid4().hex[:12]
        evt = threading.Event()
        box: list = []
        with self._infer_lock:
            self._pending_reqs[req_id] = (evt, box)

        msg = TensorList()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = f"{req_id}|{obs.get('prompt', self.args.prompt)}"

        def _make_tensor(name: str, arr: np.ndarray, dtype_code: int) -> Tensor:
            t = Tensor()
            t.name = name
            t.data_type = dtype_code
            t.shape = [int(d) for d in arr.shape]
            t.data = np.ascontiguousarray(arr).tobytes()
            return t

        msg.tensor_list = [
            _make_tensor("front_image", obs["observation_front_image"], 1),
            _make_tensor("left_wrist_image", obs["observation_left_wrist_image"], 1),
            _make_tensor("right_wrist_image", obs["observation_right_wrist_image"], 1),
            _make_tensor("joint_left", obs["observation_joint_position_left"].astype(np.float32), 2),
            _make_tensor("joint_right", obs["observation_joint_position_right"].astype(np.float32), 2),
        ]
        t_pub = time.monotonic()
        self.pub_infer_in.publish(msg)
        deadline = time.monotonic() + self.args.infer_timeout_sec
        ok = False
        while time.monotonic() < deadline:
            if stop_evt is not None and stop_evt.is_set():
                with self._infer_lock:
                    self._pending_reqs.pop(req_id, None)
                raise InterruptedError("Inference aborted by stop signal")
            if evt.wait(timeout=0.05):
                ok = True
                break
        with self._infer_lock:
            self._pending_reqs.pop(req_id, None)
        if not ok or not box:
            raise TimeoutError(f"ROS 2 TensorList inference timeout after {self.args.infer_timeout_sec}s")
        rt_ms = (time.monotonic() - t_pub) * 1000.0
        actions, timing = box[0]
        _print_with_timestamp(
            f"[QIR-SDK TensorList] req={req_id} rtt={rt_ms:.1f}ms npu={timing or 'n/a'}ms topic=/qrb_inference_output_tensor"
        )
        return actions

    def observation_snapshot(self) -> dict:
        with self._obs_lock:
            return {
                "image": None if self._current_valid_image is None else self._current_valid_image.copy(),
                "wrist_left": None if self._current_valid_wrist_image_left is None else self._current_valid_wrist_image_left.copy(),
                "wrist_right": None if self._current_valid_wrist_image_right is None else self._current_valid_wrist_image_right.copy(),
                "joints_left": None if self._current_valid_joint_states_left is None else self._current_valid_joint_states_left.copy(),
                "joints_right": None if self._current_valid_joint_states_right is None else self._current_valid_joint_states_right.copy(),
                "feedback_time_left": self._last_joint_feedback_time_left,
                "feedback_time_right": self._last_joint_feedback_time_right,
                "cmd_left": None if self._last_sent_joint_goal_left is None else self._last_sent_joint_goal_left.copy(),
                "cmd_right": None if self._last_sent_joint_goal_right is None else self._last_sent_joint_goal_right.copy(),
            }

    def seed_command_state_from_current_joints(self, log: bool = True) -> None:
        snap = self.observation_snapshot()
        with self._obs_lock:
            if self._last_sent_joint_goal_left is None and snap["joints_left"] is not None:
                self._last_sent_joint_goal_left = np.asarray(snap["joints_left"], dtype=np.float32).copy()
                self._last_step_delta_left = np.zeros(7, dtype=np.float32)
            if self._last_sent_joint_goal_right is None and snap["joints_right"] is not None:
                self._last_sent_joint_goal_right = np.asarray(snap["joints_right"], dtype=np.float32).copy()
                self._last_step_delta_right = np.zeros(7, dtype=np.float32)
        if log:
            _print_with_timestamp("已用当前反馈关节状态初始化执行端平滑器。")

    def last_sent_action(self) -> Optional[np.ndarray]:
        with self._obs_lock:
            if self._last_sent_joint_goal_left is None or self._last_sent_joint_goal_right is None:
                return None
            return np.concatenate([self._last_sent_joint_goal_left, self._last_sent_joint_goal_right], axis=0).copy()

    def _smooth_target(
        self, raw_target: np.ndarray, last_goal: Optional[np.ndarray], last_delta: Optional[np.ndarray]
    ) -> Tuple[np.ndarray, np.ndarray, dict]:
        target = np.asarray(raw_target, dtype=np.float32).copy()
        if last_goal is None:
            return target, np.zeros_like(target), {
                "clipped": False, "max_raw_delta": 0.0, "max_velocity_delta": 0.0,
                "max_final_delta": 0.0, "clipped_delta": np.zeros_like(target),
            }
        raw_delta = target - last_goal

        # 1) 一阶低通(EMA)：滤掉策略输出的高频抖动，避免每 33ms 把噪声原样送到机械臂
        alpha = np.array(
            [self.args.smooth_alpha] * 6 + [self.args.smooth_gripper_alpha], dtype=np.float32
        )
        alpha = np.clip(alpha, 1e-3, 1.0)
        filtered_delta = raw_delta * alpha

        # 2) 每步位移限幅
        max_delta = np.array([self.args.max_arm_joint_delta_per_step] * 6 + [self.args.max_gripper_delta_per_step], dtype=np.float32)
        clipped_delta = np.clip(filtered_delta, -max_delta, max_delta)
        velocity_delta = clipped_delta.copy()
        limited = bool(np.any(np.abs(velocity_delta - filtered_delta) > 1e-6))

        # 3) 加速度(速度变化)限幅
        max_accel = np.array([self.args.max_arm_joint_delta_accel_per_step] * 6 + [self.args.max_gripper_delta_accel_per_step], dtype=np.float32)
        if last_delta is not None and np.any(max_accel > 0.0):
            for idx in range(len(clipped_delta)):
                if max_accel[idx] > 0.0:
                    limited_before = clipped_delta[idx]
                    clipped_delta[idx] = np.clip(
                        clipped_delta[idx], last_delta[idx] - max_accel[idx], last_delta[idx] + max_accel[idx]
                    )
                    if abs(clipped_delta[idx] - limited_before) > 1e-6:
                        limited = True

        # 4) 死区：小于阈值的微动直接归零，保持指令不变（避免 mdeg 级持续抖颤）
        deadband = np.array([self.args.joint_deadband] * 6 + [self.args.gripper_deadband], dtype=np.float32)
        final_delta = np.where(np.abs(clipped_delta) < deadband, 0.0, clipped_delta).astype(np.float32)
        final_target = last_goal + final_delta
        return final_target, final_delta, {
            "clipped": limited,
            "max_raw_delta": float(np.max(np.abs(raw_delta))),
            "max_velocity_delta": float(np.max(np.abs(velocity_delta))),
            "max_final_delta": float(np.max(np.abs(final_delta))),
            "clipped_delta": final_target - target,
        }

    def publish_raw_targets(self, left_target, right_target) -> None:
        if self.args.dry_run:
            return
        now = self.get_clock().now().to_msg()
        l_msg = JointState()
        l_msg.header.stamp = now
        l_msg.name = self.joint_names_left
        l_msg.position = [float(x) for x in left_target[:7]]
        r_msg = JointState()
        r_msg.header.stamp = now
        r_msg.name = self.joint_names_right
        r_msg.position = [float(x) for x in right_target[:7]]
        self.pub_left_cmd.publish(l_msg)
        self.pub_right_cmd.publish(r_msg)

    def publish_action_point(self, action_point: np.ndarray, log: bool = False) -> None:
        action_point = np.asarray(action_point, dtype=np.float32).reshape(-1)
        left_raw = action_point[:7].copy()
        right_raw = action_point[7:14].copy()
        if self.args.gripper_threshold > 0.0:
            left_raw[6] = self.args.gripper_open if left_raw[6] > self.args.gripper_threshold else 0.0
            right_raw[6] = self.args.gripper_open if right_raw[6] > self.args.gripper_threshold else 0.0

        with self._obs_lock:
            left_t, left_d, l_stats = self._smooth_target(left_raw, self._last_sent_joint_goal_left, self._last_step_delta_left)
            right_t, right_d, r_stats = self._smooth_target(right_raw, self._last_sent_joint_goal_right, self._last_step_delta_right)
            self._last_sent_joint_goal_left = left_t.copy()
            self._last_sent_joint_goal_right = right_t.copy()
            self._last_step_delta_left = left_d.copy()
            self._last_step_delta_right = right_d.copy()

        self.publish_raw_targets(left_t, right_t)
        if l_stats["clipped"] or r_stats["clipped"]:
            diff = np.concatenate([l_stats["clipped_delta"], r_stats["clipped_delta"]], axis=0)
            _print_with_timestamp(
                f"关节目标变化过大，已限幅: max_raw_delta={max(l_stats['max_raw_delta'], r_stats['max_raw_delta']):.4f}, "
                f"max_final_delta={max(l_stats['max_final_delta'], r_stats['max_final_delta']):.4f}, "
                f"limited_joints=({_format_top_joint_deltas(diff, self.args.diagnostic_top_k_joints)})"
            )
        if log:
            _print_with_timestamp(f"下发的左臂关节目标: {_format_numpy_array(left_t)}")
            _print_with_timestamp(f"下发的右臂关节目标: {_format_numpy_array(right_t)}")

    def hold_last_position(self, log: bool = False) -> bool:
        with self._obs_lock:
            if self._last_sent_joint_goal_left is None or self._last_sent_joint_goal_right is None:
                return False
            left_t = self._last_sent_joint_goal_left.copy()
            right_t = self._last_sent_joint_goal_right.copy()
            self._last_step_delta_left = np.zeros(7, dtype=np.float32)
            self._last_step_delta_right = np.zeros(7, dtype=np.float32)
        self.publish_raw_targets(left_t, right_t)
        if log:
            _print_with_timestamp("异步推理尚未返回，保持最后一次关节目标以维持平滑连续性。")
        return True


def _print_with_timestamp(message: str) -> None:
    now = time.localtime()
    ms = int((time.time() % 1.0) * 1000)
    print(f"[{now.tm_min:02d}-{now.tm_sec:02d}-{ms:03d}] {message}", flush=True)


def _format_numpy_array(arr: np.ndarray) -> str:
    return f"[{', '.join(f'{x:.4f}' for x in np.asarray(arr).flat)}]"


def _format_top_joint_deltas(delta: np.ndarray, top_k: int = 4) -> str:
    delta = np.asarray(delta, dtype=np.float32).reshape(-1)
    if delta.size == 0 or top_k <= 0:
        return ""
    idx = np.argsort(np.abs(delta))[::-1][: min(top_k, delta.size)]
    return ", ".join(f"j{int(i)}={float(delta[i]):+.4f}" for i in idx)


def load_observation(controller: Ros2RobotController) -> dict:
    snap = controller.observation_snapshot()
    now_mono = time.monotonic()
    for name, img in (("前置相机", snap["image"]), ("左腕相机", snap["wrist_left"]), ("右腕相机", snap["wrist_right"])):
        _print_with_timestamp(f"（已获取）{name}图像，尺寸: {img.shape}, 平均像素值: {float(np.mean(img)):.2f}")

    jl, jr = snap["joints_left"], snap["joints_right"]
    if controller.args.use_commanded_joints_for_policy and snap["cmd_left"] is not None and snap["cmd_right"] is not None:
        jl, jr = snap["cmd_left"], snap["cmd_right"]
        fb = np.concatenate([snap["joints_left"], snap["joints_right"]], axis=0)
        cmd = np.concatenate([jl, jr], axis=0)
        _print_with_timestamp(f"推理观测使用最后下发目标关节状态，feedback 与 command 最大差值: {float(np.max(np.abs(cmd - fb))):.4f}")
    age_l = (now_mono - snap["feedback_time_left"]) * 1000.0 if snap["feedback_time_left"] else -1.0
    age_r = (now_mono - snap["feedback_time_right"]) * 1000.0 if snap["feedback_time_right"] else -1.0
    _print_with_timestamp(f"关节反馈年龄: left={age_l:.1f}ms, right={age_r:.1f}ms")

    return {
        "observation_front_image": snap["image"],
        "observation_left_wrist_image": snap["wrist_left"],
        "observation_right_wrist_image": snap["wrist_right"],
        "observation_joint_position_left": jl,
        "observation_joint_position_right": jr,
        "prompt": controller.args.prompt,
    }


def wait_for_all_observations(controller: Ros2RobotController, timeout_sec: float = 12.0) -> None:
    _print_with_timestamp("Waiting for initial valid observations...")
    deadline = time.monotonic() + timeout_sec
    while rclpy.ok():
        snap = controller.observation_snapshot()
        if all(snap[k] is not None for k in ("image", "wrist_left", "wrist_right", "joints_left", "joints_right")):
            _print_with_timestamp("所有 initial valid observations 观测已接收!")
            return
        if time.monotonic() > deadline:
            missing = [k for k in ("image", "wrist_left", "wrist_right", "joints_left", "joints_right") if snap[k] is None]
            raise TimeoutError(f"等待观测超时，缺失: {missing}")
        time.sleep(0.02)


@dataclasses.dataclass
class AsyncInferenceResult:
    actions: np.ndarray
    request_step: int
    response_step: int
    request_time: float
    response_time: float

    @property
    def latency_sec(self) -> float:
        return self.response_time - self.request_time


class AsyncActionPrefetcher:
    def __init__(self, controller: Ros2RobotController, get_global_step):
        self.controller = controller
        self.get_global_step = get_global_step
        self._lock = threading.Lock()
        self._pending = False
        self._result: Optional[AsyncInferenceResult] = None
        self.latency_history: list[float] = []

    def is_pending(self) -> bool:
        with self._lock:
            return self._pending

    def start(self, request_step: int) -> bool:
        with self._lock:
            if self._pending or self._result is not None:
                return False
            self._pending = True
        threading.Thread(target=self._run, args=(request_step,), daemon=True).start()
        _print_with_timestamp(f"异步推理已启动: request_step={request_step}")
        return True

    def _run(self, request_step: int) -> None:
        t0 = time.monotonic()
        try:
            obs = load_observation(self.controller)
            actions = self.controller.infer_over_ros2(obs)
            t1 = time.monotonic()
            resp_step = self.get_global_step()
            res = AsyncInferenceResult(actions, request_step, resp_step, t0, t1)
            with self._lock:
                self._result = res
                self._pending = False
                self.latency_history = (self.latency_history + [res.latency_sec])[-50:]
            _print_with_timestamp(
                f"异步推理完成: latency={res.latency_sec * 1000:.1f}ms, "
                f"request_step={request_step}, response_step={resp_step}, shape={actions.shape}"
            )
        except Exception as exc:
            with self._lock:
                self._pending = False
            _print_with_timestamp(f"Async inference failed: {exc}")
            traceback.print_exc()

    def pop_ready_result(self) -> Optional[AsyncInferenceResult]:
        with self._lock:
            res = self._result
            self._result = None
            return res

    def estimate_latency_p95_sec(self, default_ms: float) -> float:
        with self._lock:
            hist = list(self.latency_history)
        if len(hist) < 3:
            return default_ms / 1000.0
        return float(np.percentile(hist, 95))


def select_aligned_start(new_actions: np.ndarray, current_target: Optional[np.ndarray], nominal: int, args: Args) -> tuple[int, dict]:
    if current_target is None or new_actions.shape[0] <= 1:
        return nominal, {"cost": 0.0, "joint_cost": 0.0}
    lo = max(0, nominal - args.alignment_backtrack_steps)
    hi = min(new_actions.shape[0] - 1, nominal + args.alignment_search_radius)
    best_i, best_cost, best_jcost = nominal, float("inf"), float("inf")
    for idx in range(lo, hi + 1):
        d = new_actions[idx, :14] - current_target[:14]
        jcost = max(
            args.left_alignment_weight * float(np.max(np.abs(d[:7]))),
            args.right_alignment_weight * float(np.max(np.abs(d[7:14]))),
        )
        cost = jcost + args.alignment_temporal_weight * abs(idx - nominal)
        if cost < best_cost:
            best_i, best_cost, best_jcost = idx, cost, jcost
    return best_i, {"cost": best_cost, "joint_cost": best_jcost}


def build_transition_actions(current_target: Optional[np.ndarray], next_actions: np.ndarray, blend_steps: int) -> np.ndarray:
    if current_target is None or blend_steps <= 0 or next_actions.shape[0] == 0:
        return next_actions
    start = current_target[:14].astype(np.float32)
    end = next_actions[0, :14].astype(np.float32)
    pts = []
    for k in range(1, blend_steps + 1):
        a = k / float(blend_steps + 1)
        s = a * a * (3.0 - 2.0 * a)
        pts.append((start + (end - start) * s)[None, :])
    return np.concatenate(pts + [next_actions[:, :14]], axis=0)


def _call_trigger(node: Node, srv_name: str, timeout: float = 5.0) -> None:
    cli = node.create_client(Trigger, srv_name)
    if not cli.wait_for_service(timeout_sec=timeout):
        _print_with_timestamp(f"警告：服务 {srv_name} 不可用")
        return
    fut = cli.call_async(Trigger.Request())
    deadline = time.monotonic() + timeout
    while not fut.done() and time.monotonic() < deadline:
        time.sleep(0.02)
    if fut.done() and fut.result() is not None:
        resp = fut.result()
        _print_with_timestamp(f"Service {srv_name} -> success={resp.success}, message={resp.message}")


def return_to_home(
    controller: Ros2RobotController, start: np.ndarray, gripper: float, duration_s: float, abort_evt: threading.Event
) -> bool:
    target = np.array([0.0] * 6 + [gripper] + [0.0] * 6 + [gripper], dtype=np.float64)
    start = np.asarray(start, dtype=np.float64).reshape(14)
    hz = 50.0
    steps = max(4, int(round(max(duration_s, 0.2) * hz)))
    dt = 1.0 / hz
    next_tick = time.monotonic()
    for i in range(1, steps + 1):
        if abort_evt.is_set():
            return False
        a = i / float(steps)
        s = a * a * a * (10.0 - 15.0 * a + 6.0 * a * a)
        vec = start + (target - start) * s
        controller.publish_raw_targets(vec[:7].tolist(), vec[7:14].tolist())
        next_tick += dt
        rest = next_tick - time.monotonic()
        if rest > 0:
            time.sleep(rest)
    for _ in range(15):
        if abort_evt.is_set():
            return False
        controller.publish_raw_targets(target[:7].tolist(), target[7:14].tolist())
        time.sleep(dt)
    return True


def parse_args() -> Args:
    defaults = Args()
    parser = argparse.ArgumentParser(description="pi05 QIR SDK ROS 2 Jazzy client")
    for f in dataclasses.fields(Args):
        val = getattr(defaults, f.name)
        flags = [f"--{f.name.replace('_', '-')}"]
        if "_" in f.name:
            flags.append(f"--{f.name}")
        if isinstance(val, bool):
            grp = parser.add_mutually_exclusive_group()
            grp.add_argument(*flags, dest=f.name, action="store_true")
            grp.add_argument(f"--no-{f.name.replace('_', '-')}", f"--no_{f.name}", dest=f.name, action="store_false")
            parser.set_defaults(**{f.name: val})
        else:
            parser.add_argument(*flags, dest=f.name, type=type(val), default=val)
    ns, _ = parser.parse_known_args()
    return Args(**vars(ns))


def main(args: Args) -> None:
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    controller = Ros2RobotController(args)
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(controller)
    spin_thread = threading.Thread(target=executor.spin, daemon=True)
    spin_thread.start()

    stop_evt = threading.Event()
    homing_evt = threading.Event()
    force_abort_evt = threading.Event()
    homing_start_t = [0.0]

    def _on_sig(signum: int, _frame) -> None:
        if homing_evt.is_set():
            if time.monotonic() - homing_start_t[0] < 1.0:
                return
            force_abort_evt.set()
            return
        if not stop_evt.is_set():
            stop_evt.set()
            _print_with_timestamp(f"收到停止信号 ({signum})，即将停止推理并回零位...")

    signal.signal(signal.SIGINT, _on_sig)
    signal.signal(signal.SIGTERM, _on_sig)

    _print_with_timestamp(f"Script version: {SCRIPT_VERSION}")
    if args.enable_arms and not args.dry_run:
        _call_trigger(controller, "/piper/enable")

    wait_for_all_observations(controller, 12.0)
    controller.seed_command_state_from_current_joints(log=True)

    global_lock = threading.Lock()
    global_step = [0]

    def get_gs() -> int:
        with global_lock:
            return global_step[0]

    def inc_gs() -> int:
        with global_lock:
            global_step[0] += 1
            return global_step[0]

    wait_deadline = time.monotonic() + 5.0
    while controller.pub_infer_in.get_subscription_count() == 0 and time.monotonic() < wait_deadline and rclpy.ok():
        time.sleep(0.1)
    if controller.pub_infer_in.get_subscription_count() == 0:
        _print_with_timestamp(
            "错误：未检测到 /pi05_ros2_policy_node（/qrb_inference_input_tensor 无订阅者），"
            "请先确认 bash /home/ubuntu/pi05_iq9/scripts/start_ros2_policy.sh 已成功启动（查看 logs/ros2_policy.log）。"
        )
        executor.shutdown()
        controller.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        sys.exit(1)

    cam_pubs = [e.node_name for e in controller.get_publishers_info_by_topic("/mid_camera/color/image_raw")]
    infer_subs = [e.node_name for e in controller.get_subscriptions_info_by_topic("/qrb_inference_input_tensor")]
    _print_with_timestamp(
        f"[QIR-SDK] ROS_DISTRO={os.environ.get('ROS_DISTRO', '')} | "
        f"AMENT_PREFIX_PATH={os.environ.get('AMENT_PREFIX_PATH', '')}"
    )
    _print_with_timestamp(f"[QIR-SDK] qrb_ros_tensor_list_msgs={qrb_ros_tensor_list_msgs.__file__}")
    _print_with_timestamp(
        "[QIR-SDK] pub=/qrb_inference_input_tensor -> sub=/qrb_inference_output_tensor "
        "(qrb_ros_tensor_list_msgs/msg/TensorList)"
    )
    _print_with_timestamp(f"[QIR-SDK] /mid_camera/color/image_raw publishers={cam_pubs}")
    _print_with_timestamp(f"[QIR-SDK] /qrb_inference_input_tensor subscribers={infer_subs}")

    prefetcher = AsyncActionPrefetcher(controller, get_gs)
    start_t = time.monotonic()
    chunks_received = 0
    hold_steps_total = 0

    try:
        _print_with_timestamp("Getting initial action via ROS 2 TensorList...")
        t0 = time.monotonic()
        active_actions = controller.infer_over_ros2(load_observation(controller), stop_evt=stop_evt)
        chunks_received = 1
        _print_with_timestamp(f"Initial action received in {(time.monotonic()-t0)*1000:.1f}ms. Shape: {active_actions.shape}")
        while not stop_evt.is_set() and rclpy.ok() and get_gs() < args.num_steps:
            exec_steps = min(args.horizon_steps, active_actions.shape[0])
            lat_p95 = prefetcher.estimate_latency_p95_sec(args.inference_latency_p95_ms)
            lat_steps = int(math.ceil(lat_p95 / max(args.control_dt, 1e-6)))
            prefetch_step = int(np.clip(exec_steps - (lat_steps + args.prefetch_safety_steps), 0, max(exec_steps - 1, 0)))
            _print_with_timestamp(f"\n执行 action chunk #{chunks_received}: shape={active_actions.shape}, exec_steps={exec_steps}, prefetch_step={prefetch_step}")

            prefetch_started = False
            next_tick = time.monotonic()
            for local_i in range(exec_steps):
                if stop_evt.is_set() or not rclpy.ok() or get_gs() >= args.num_steps:
                    break
                should_log = local_i == 0 or (local_i + 1) % args.print_action_every == 0 or local_i == exec_steps - 1
                controller.publish_action_point(active_actions[local_i], log=should_log)
                cur_step = inc_gs()
                if not prefetch_started and local_i + 1 >= prefetch_step:
                    prefetcher.start(request_step=cur_step)
                    prefetch_started = True
                # 用单调时钟对齐节拍，消除 time.sleep 累积的 dt 抖动
                next_tick += args.control_dt
                rest = next_tick - time.monotonic()
                if rest > 0:
                    time.sleep(rest)
                else:
                    next_tick = time.monotonic()

            if stop_evt.is_set() or get_gs() >= args.num_steps:
                break

            res = prefetcher.pop_ready_result()
            hold_steps = 0
            while res is None and prefetcher.is_pending() and hold_steps < args.max_hold_steps + args.max_pending_wait_steps and not stop_evt.is_set():
                if controller.hold_last_position(log=(hold_steps == 0)):
                    hold_steps += 1
                    hold_steps_total += 1
                next_tick += args.control_dt
                rest = next_tick - time.monotonic()
                if rest > 0:
                    time.sleep(rest)
                else:
                    next_tick = time.monotonic()
                res = prefetcher.pop_ready_result()

            if stop_evt.is_set():
                break
            if res is None:
                _print_with_timestamp("警告：执行同步 fallback 推理。")
                ts = time.monotonic()
                acts = controller.infer_over_ros2(load_observation(controller))
                res = AsyncInferenceResult(acts, get_gs(), get_gs(), ts, time.monotonic())

            chunks_received += 1
            switch_gap = max(0, get_gs() - res.request_step)
            nominal = min(switch_gap, max(res.actions.shape[0] - 1, 0))
            cur_target = controller.last_sent_action()
            aligned_idx, ainfo = select_aligned_start(res.actions, cur_target, nominal, args)
            blend = args.transition_blend_steps
            if ainfo["joint_cost"] > args.high_alignment_blend_threshold:
                blend = max(blend, args.high_alignment_blend_steps)
            active_actions = build_transition_actions(cur_target, res.actions[aligned_idx:], blend)
            _print_with_timestamp(
                f"切换到下一段 action: aligned={aligned_idx}/{res.actions.shape[0]}, blend={blend}, latency={res.latency_sec*1000:.1f}ms"
            )
    except InterruptedError:
        pass
    finally:
        stop_evt.set()
        if not args.dry_run and args.return_home_on_exit:
            homing_start_t[0] = time.monotonic()
            homing_evt.set()
            last_cmd = controller.last_sent_action()
            if last_cmd is None:
                snap = controller.observation_snapshot()
                if snap["joints_left"] is not None and snap["joints_right"] is not None:
                    last_cmd = np.concatenate([snap["joints_left"], snap["joints_right"]]).astype(np.float64)
            start = last_cmd if last_cmd is not None else np.array([0.0] * 6 + [args.home_gripper] + [0.0] * 6 + [args.home_gripper])
            _print_with_timestamp(f"正在平滑回零位 (duration={args.home_duration:.1f}s)...")
            ok_home = return_to_home(controller, start, args.home_gripper, args.home_duration, force_abort_evt)
            _print_with_timestamp("已回到零位。" if ok_home else "回零被中止。")
        if not args.dry_run and args.disable_on_exit:
            _call_trigger(controller, "/piper/disable")

        elapsed = max(time.monotonic() - start_t, 1e-6)
        gs = get_gs()
        _print_with_timestamp(
            f"\nTotal time taken: {elapsed:.2f} s\n"
            f"Executed control steps: {gs}\n"
            f"Chunks received: {chunks_received}\n"
            f"Fallback hold steps: {hold_steps_total}\n"
            f"Average control step time: {1000.0 * elapsed / max(gs, 1):.2f} ms"
        )
        executor.shutdown()
        controller.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main(parse_args())
