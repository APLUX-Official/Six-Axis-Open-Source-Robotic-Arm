#!/usr/bin/env python3
"""Native QIR SDK ROS 2 Jazzy hardware node for dual-arm PiPER + 3 USB cameras on IQ9.

Interfaces with `piper_sdk` (can0=left, can1=right by default) and V4L2 cameras,
publishing and subscribing to standard ROS 2 topics:
  Publishers:
    /mid_camera/color/image_raw       (sensor_msgs/msg/Image, rgb8)
    /left_camera/color/image_raw      (sensor_msgs/msg/Image, rgb8)
    /right_camera/color/image_raw     (sensor_msgs/msg/Image, rgb8)
    /left_joint_states_feedback       (sensor_msgs/msg/JointState, 7-DoF)
    /right_joint_states_feedback      (sensor_msgs/msg/JointState, 7-DoF)
  Subscribers:
    /left_joint_states                (sensor_msgs/msg/JointState, 7-DoF)
    /right_joint_states               (sensor_msgs/msg/JointState, 7-DoF)
  Services:
    /piper/enable                     (std_srvs/srv/Trigger)
    /piper/disable                    (std_srvs/srv/Trigger)
"""
from __future__ import annotations

import argparse
import glob
import math
import os
import re
import subprocess
import threading
import time
from typing import Dict, List, Optional

import cv2
import numpy as np
import rclpy
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import Image as ROSImage
from sensor_msgs.msg import JointState
from std_srvs.srv import Trigger

RAD_TO_MDEG = (180.0 / math.pi) * 1000.0
MDEG_TO_RAD = (math.pi / 180.0) * 0.001

LEFT_JOINT_NAMES = [f"left_joint{i}" for i in range(1, 8)]
RIGHT_JOINT_NAMES = [f"right_joint{i}" for i in range(1, 8)]


def _rgb_to_ros_image(rgb: np.ndarray, stamp, frame_id: str) -> ROSImage:
    msg = ROSImage()
    msg.header.stamp = stamp
    msg.header.frame_id = frame_id
    h, w, c = rgb.shape
    msg.height = h
    msg.width = w
    msg.encoding = "rgb8"
    msg.is_bigendian = 0
    msg.step = w * c
    msg.data = rgb.tobytes()
    return msg


class CamPublisher:
    def __init__(self, node: Node, name: str, path: str, topic: str, fps: float = 15.0) -> None:
        self.node = node
        self.name = name
        self.path = path
        self.topic = topic
        self.fps = fps
        self.pub = node.create_publisher(ROSImage, topic, 1)
        self.count = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        cap = None
        fails = 0
        period = 1.0 / max(self.fps, 1.0)
        fourcc = "YUYV" if "RealSense" in self.path or self.name == "front" else "MJPG"
        while not self._stop.is_set() and rclpy.ok():
            if cap is None or not cap.isOpened():
                cap = cv2.VideoCapture(self.path, cv2.CAP_V4L2)
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                cap.set(cv2.CAP_PROP_FPS, self.fps)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                if not cap.isOpened():
                    time.sleep(1.0)
                    continue
            t0 = time.monotonic()
            ok, bgr = cap.read()
            if ok and bgr is not None:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                self.pub.publish(_rgb_to_ros_image(rgb, self.node.get_clock().now().to_msg(), self.name))
                self.count += 1
                fails = 0
            else:
                fails += 1
                elapsed = time.monotonic() - t0
                if elapsed > 1.5 or fails >= 5:
                    self.node.get_logger().warn(
                        f"Camera {self.name} read failed (elapsed={elapsed:.2f}s, fails={fails}); reopening..."
                    )
                    cap.release()
                    cap = None
                    fails = 0
                    time.sleep(0.5)
                else:
                    time.sleep(0.01)
                continue
            rest = period - (time.monotonic() - t0)
            if rest > 0:
                time.sleep(rest)
        if cap is not None:
            cap.release()

    def stop(self) -> None:
        self._stop.set()


class PiperRos2Node(Node):
    def __init__(self, args: argparse.Namespace) -> None:
        super().__init__("piper_ros2_node")
        self.args = args
        self.lock = threading.Lock()
        self.left = None
        self.right = None
        self.cams: Dict[str, CamPublisher] = {}
        self._last_speed_sent: Dict[int, int] = {}
        self._status_poll_t: Dict[int, float] = {}
        self._ctrl_mode_cache: Dict[int, int] = {}
        self._last_joint_cmd: Dict[int, tuple] = {}
        self._gripper_closed: Dict[int, bool] = {}
        self._last_gripper_cmd: Dict[int, tuple] = {}
        self.enabled = False

        self.pub_left_fb = self.create_publisher(JointState, "/left_joint_states_feedback", 1)
        self.pub_right_fb = self.create_publisher(JointState, "/right_joint_states_feedback", 1)

        self._init_arms()
        if not getattr(self.args, "no_cameras", False):
            self._init_cameras()
        else:
            self.get_logger().info("Skipping Python cameras (--no-cameras); handled by qrb_zerocopy_cam_node")

        self.sub_left = self.create_subscription(JointState, "/left_joint_states", self._cb_left, 1)
        self.sub_right = self.create_subscription(JointState, "/right_joint_states", self._cb_right, 1)
        self.srv_enable = self.create_service(Trigger, "/piper/enable", self._srv_enable)
        self.srv_disable = self.create_service(Trigger, "/piper/disable", self._srv_disable)

        if self.args.enable_on_start:
            self.enable()

        self._fb_timer = self.create_timer(1.0 / max(self.args.state_hz, 1.0), self._publish_feedback)
        self.get_logger().info("piper_ros2_node ready")

    @staticmethod
    def _find_realsense_rgb() -> Optional[str]:
        def _vnum(path: str) -> int:
            m = re.search(r"video(\d+)$", path)
            return int(m.group(1)) if m else 9999

        for sys_dir in sorted(glob.glob("/sys/class/video4linux/video*"), key=_vnum):
            name_file = os.path.join(sys_dir, "name")
            try:
                with open(name_file, "r", encoding="utf-8", errors="ignore") as f:
                    if "RealSense" not in f.read():
                        continue
                dev = f"/dev/{os.path.basename(sys_dir)}"
                out = subprocess.check_output(
                    ["v4l2-ctl", "-d", dev, "--list-formats"],
                    stderr=subprocess.STDOUT,
                    text=True,
                    timeout=2.0,
                )
                if "YUYV" in out:
                    return dev
            except Exception:
                continue
        return None

    def _resolve_cams(self) -> Dict[str, str]:
        out: Dict[str, str] = {}
        by_id = sorted(glob.glob("/dev/v4l/by-id/*-video-index0"))
        dabai = [p for p in by_id if "Dabai" in p or "Sonix" in p]
        rs = [p for p in by_id if "RealSense" in p]
        if self.args.cam_front != "auto":
            out["front"] = self.args.cam_front
        else:
            rs_rgb = self._find_realsense_rgb()
            if rs_rgb:
                out["front"] = rs_rgb
            elif rs:
                out["front"] = rs[-1]
        if self.args.cam_left != "auto":
            out["left_wrist"] = self.args.cam_left
        elif len(dabai) >= 2:
            out["left_wrist"] = dabai[1]
        if self.args.cam_right != "auto":
            out["right_wrist"] = self.args.cam_right
        elif dabai:
            out["right_wrist"] = dabai[0]
        return out

    def _init_arms(self) -> None:
        from piper_sdk import C_PiperInterface_V2

        self.left = C_PiperInterface_V2(can_name=self.args.left_can, judge_flag=False, can_auto_init=True)
        self.left.ConnectPort()
        if self.args.right_can != self.args.left_can:
            self.right = C_PiperInterface_V2(can_name=self.args.right_can, judge_flag=False, can_auto_init=True)
            self.right.ConnectPort()
        else:
            self.right = self.left
        time.sleep(0.4)
        self.get_logger().info(f"PiPER arms connected (left={self.args.left_can}, right={self.args.right_can})")

    def _init_cameras(self) -> None:
        cam_paths = self._resolve_cams()
        self.get_logger().info(f"Resolved cameras: {cam_paths}")
        topic_map = {
            "front": "/mid_camera/color/image_raw",
            "left_wrist": "/left_camera/color/image_raw",
            "right_wrist": "/right_camera/color/image_raw",
        }
        for name, topic in topic_map.items():
            path = cam_paths.get(name)
            if not path:
                self.get_logger().warn(f"Camera {name} not found; topic {topic} will have no frames")
                continue
            self.cams[name] = CamPublisher(self, name, path, topic, fps=self.args.cam_fps)
            time.sleep(0.4)

        deadline = time.time() + 8.0
        while time.time() < deadline and rclpy.ok():
            if self.cams and all(c.count > 0 for c in self.cams.values()):
                break
            time.sleep(0.1)
        self.get_logger().info(f"Cameras publishing: { {k: c.count for k, c in self.cams.items()} }")

    @staticmethod
    def _read_arm(arm) -> List[float]:
        jm = arm.GetArmJointMsgs()
        gm = arm.GetArmGripperMsgs()
        return [
            jm.joint_state.joint_1 * MDEG_TO_RAD,
            jm.joint_state.joint_2 * MDEG_TO_RAD,
            jm.joint_state.joint_3 * MDEG_TO_RAD,
            jm.joint_state.joint_4 * MDEG_TO_RAD,
            jm.joint_state.joint_5 * MDEG_TO_RAD,
            jm.joint_state.joint_6 * MDEG_TO_RAD,
            gm.gripper_state.grippers_angle * 1e-6,
        ]

    def _write_arm(self, arm, vec7: List[float]) -> None:
        speed = int(self.args.speed_ratio)
        j = [int(round(float(vec7[i]) * RAD_TO_MDEG)) for i in range(6)]
        g = int(round(max(0.0, min(0.1, float(vec7[6]))) * 1_000_000.0))
        aid = id(arm)

        # 状态查询降频：原先每 33ms 每条臂都读一次 GetArmStatus，平白增加回调延迟与抖动。
        now = time.monotonic()
        if now - self._status_poll_t.get(aid, 0.0) >= self.args.status_poll_period:
            try:
                ctrl_mode = getattr(getattr(arm.GetArmStatus(), "arm_status", None), "ctrl_mode", 0x01)
            except Exception:
                ctrl_mode = 0x01
            self._status_poll_t[aid] = now
            self._ctrl_mode_cache[aid] = ctrl_mode
        else:
            ctrl_mode = self._ctrl_mode_cache.get(aid, 0x01)
        if ctrl_mode != 0x01 or self._last_speed_sent.get(aid) != speed:
            arm.MotionCtrl_2(0x01, 0x01, speed, 0x00)
            self._last_speed_sent[aid] = speed

        # 指令去重：关节 mdeg 与上次完全一致时不重发 CAN 帧
        j_key = (j[0], j[1], j[2], j[3], j[4], j[5])
        if self._last_joint_cmd.get(aid) != j_key:
            arm.JointCtrl(j[0], j[1], j[2], j[3], j[4], j[5])
            self._last_joint_cmd[aid] = j_key

        # 夹爪滞回：阈值附近来回翻转会让 effort 在 4800/1800 之间跳变并发出嗡嗡声，
        # 这里加 15mm 回差，避免每个 tick 都切换。
        was_closed = self._gripper_closed.get(aid, True)
        if g < 15000:
            closed = True
        elif g > 30000:
            closed = False
        else:
            closed = was_closed
        self._gripper_closed[aid] = closed
        if closed:
            g = 0
            effort = 4800
        else:
            effort = 1800
        g_key = (g, effort)
        if self._last_gripper_cmd.get(aid) != g_key:
            arm.GripperCtrl(g, effort, 0x01, 0)
            self._last_gripper_cmd[aid] = g_key

    def _cb_left(self, msg: JointState) -> None:
        if len(msg.position) < 7:
            return
        with self.lock:
            self._write_arm(self.left, list(msg.position[:7]))

    def _cb_right(self, msg: JointState) -> None:
        if len(msg.position) < 7 or self.right is self.left:
            return
        with self.lock:
            self._write_arm(self.right, list(msg.position[:7]))

    def enable(self) -> None:
        with self.lock:
            self._last_speed_sent.clear()
            self._status_poll_t.clear()
            self._ctrl_mode_cache.clear()
            self._last_joint_cmd.clear()
            self._last_gripper_cmd.clear()
            seen = set()
            for arm in (self.left, self.right):
                if arm is None or id(arm) in seen:
                    continue
                seen.add(id(arm))
                try:
                    st = getattr(arm.GetArmStatus(), "arm_status", None)
                    ctrl_mode = getattr(st, "ctrl_mode", 0x00)
                    teach_status = getattr(st, "teach_status", 0x00)
                    if ctrl_mode == 0x02:
                        arm.MotionCtrl_1(0x00, 0x00, 0x02)
                        time.sleep(0.05)
                    if ctrl_mode != 0x01 and teach_status != 0x00:
                        arm.MotionCtrl_1(0x02, 0x00, 0x00)
                        time.sleep(0.1)
                except Exception:
                    pass
                t_en = time.time() + self.args.enable_timeout
                while time.time() < t_en:
                    try:
                        if arm.EnablePiper():
                            break
                    except Exception:
                        pass
                    time.sleep(0.05)
                ok_ctrl = False
                for _ in range(15):
                    arm.MotionCtrl_2(0x01, 0x01, int(self.args.speed_ratio), 0x00)
                    time.sleep(0.05)
                    try:
                        if getattr(getattr(arm.GetArmStatus(), "arm_status", None), "ctrl_mode", None) == 0x01:
                            ok_ctrl = True
                            break
                    except Exception:
                        pass
                if not ok_ctrl:
                    try:
                        arm.MasterSlaveConfig(0xFC, 0x00, 0x00, 0x00)
                        time.sleep(0.1)
                        t_en2 = time.time() + 2.0
                        while time.time() < t_en2:
                            if arm.EnablePiper():
                                break
                            time.sleep(0.05)
                        for _ in range(10):
                            arm.MotionCtrl_2(0x01, 0x01, int(self.args.speed_ratio), 0x00)
                            time.sleep(0.05)
                            if getattr(getattr(arm.GetArmStatus(), "arm_status", None), "ctrl_mode", None) == 0x01:
                                break
                    except Exception as exc:
                        self.get_logger().warn(f"enable fallback failed: {exc}")
            self.enabled = True
        self.get_logger().info("Arms enabled")

    def disable(self) -> None:
        with self.lock:
            for arm in (self.left, self.right):
                if arm is not None:
                    try:
                        arm.DisableArm(7)
                    except Exception as exc:
                        self.get_logger().warn(f"disable failed: {exc}")
            self.enabled = False
        self.get_logger().info("Arms disabled")

    def _srv_enable(self, _req, resp: Trigger.Response) -> Trigger.Response:
        try:
            self.enable()
            resp.success = True
            resp.message = "Arms enabled"
        except Exception as exc:
            resp.success = False
            resp.message = str(exc)
        return resp

    def _srv_disable(self, _req, resp: Trigger.Response) -> Trigger.Response:
        try:
            self.disable()
            resp.success = True
            resp.message = "Arms disabled"
        except Exception as exc:
            resp.success = False
            resp.message = str(exc)
        return resp

    def _publish_feedback(self) -> None:
        with self.lock:
            left_pos = self._read_arm(self.left)
            right_pos = self._read_arm(self.right)
        now = self.get_clock().now().to_msg()

        msg_l = JointState()
        msg_l.header.stamp = now
        msg_l.name = LEFT_JOINT_NAMES
        msg_l.position = left_pos
        self.pub_left_fb.publish(msg_l)

        msg_r = JointState()
        msg_r.header.stamp = now
        msg_r.name = RIGHT_JOINT_NAMES
        msg_r.position = right_pos
        self.pub_right_fb.publish(msg_r)

    def shutdown(self) -> None:
        for cam in self.cams.values():
            cam.stop()


def main() -> None:
    parser = argparse.ArgumentParser(description="Native QIR SDK ROS 2 Jazzy hardware node for dual-arm PiPER")
    parser.add_argument("--left_can", default="can1")
    parser.add_argument("--right_can", default="can0")
    parser.add_argument("--cam_front", default="auto")
    parser.add_argument("--cam_left", default="auto")
    parser.add_argument("--cam_right", default="auto")
    parser.add_argument("--cam_fps", type=float, default=15.0)
    parser.add_argument("--state_hz", type=float, default=50.0)
    parser.add_argument("--speed_ratio", type=int, default=75)
    parser.add_argument("--enable_timeout", type=float, default=2.5)
    parser.add_argument("--status_poll_period", type=float, default=0.5,
                        help="周期性读取 GetArmStatus 的最小间隔(秒)，避免每条指令都读 CAN")
    parser.add_argument("--enable-on-start", action="store_true")
    parser.add_argument("--no-cameras", action="store_true", help="Skip Python camera capture (use C++ qrb_zerocopy_cam_node)")
    args, ros_args = parser.parse_known_args()

    rclpy.init(args=ros_args)
    node = PiperRos2Node(args)
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
