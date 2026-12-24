#!/usr/bin/env python3
"""QIR SDK ROS 2 Jazzy Policy Inference Node for pi05 on IQ9 (HTP v73 NPU).

Uses QIR SDK's `qrb_ros_tensor_list_msgs/msg/TensorList` topic convention:
  Subscribes: /qrb_inference_input_tensor  (front_image, left_wrist_image, right_wrist_image, joint_left, joint_right)
  Publishes:  /qrb_inference_output_tensor (actions [50, 14] float32)
"""
from __future__ import annotations

import argparse
import os
import pathlib
import signal
import sys
import traceback

import numpy as np
import rclpy
from rclpy.node import Node
from qrb_ros_tensor_list_msgs.msg import Tensor, TensorList

_RUNTIME_DIR = str(pathlib.Path(__file__).resolve().parent.parent / "runtime")
if _RUNTIME_DIR not in sys.path:
    sys.path.insert(0, _RUNTIME_DIR)
from qnn_policy import Pi05QnnBinPolicy  # noqa: E402


class Pi05Ros2PolicyNode(Node):
    def __init__(self, policy: Pi05QnnBinPolicy) -> None:
        super().__init__("pi05_ros2_policy_node")
        self.policy = policy
        self.pub = self.create_publisher(TensorList, "/qrb_inference_output_tensor", 10)
        self.sub = self.create_subscription(TensorList, "/qrb_inference_input_tensor", self._on_input, 10)
        self.get_logger().info(
            "pi05_ros2_policy_node ready: sub=/qrb_inference_input_tensor -> pub=/qrb_inference_output_tensor"
        )

    def _on_input(self, msg: TensorList) -> None:
        try:
            frame_id = msg.header.frame_id or ""
            req_id, _, prompt = frame_id.partition("|")
            tmap = {t.name: t for t in msg.tensor_list}

            def _u8_img(name: str) -> np.ndarray:
                t = tmap[name]
                shape = tuple(int(d) for d in t.shape)
                return np.frombuffer(bytes(t.data), dtype=np.uint8).reshape(shape)

            def _f32_vec(name: str) -> np.ndarray:
                t = tmap[name]
                return np.frombuffer(bytes(t.data), dtype=np.float32).copy()

            obs = {
                "observation_front_image": _u8_img("front_image"),
                "observation_left_wrist_image": _u8_img("left_wrist_image"),
                "observation_right_wrist_image": _u8_img("right_wrist_image"),
                "observation_joint_position_left": _f32_vec("joint_left"),
                "observation_joint_position_right": _f32_vec("joint_right"),
            }
            if prompt:
                obs["prompt"] = prompt

            res = self.policy.infer(obs)
            actions = np.ascontiguousarray(res["actions"], dtype=np.float32)
            infer_ms = float(res["policy_timing"]["infer_ms"])

            out_msg = TensorList()
            out_msg.header.stamp = self.get_clock().now().to_msg()
            out_msg.header.frame_id = f"{req_id}|{infer_ms:.1f}"
            t_out = Tensor()
            t_out.name = "actions"
            t_out.data_type = 2  # float32
            t_out.shape = [int(d) for d in actions.shape]
            t_out.data = actions.tobytes()
            out_msg.tensor_list = [t_out]
            self.pub.publish(out_msg)
        except Exception as exc:
            self.get_logger().error(f"Inference callback failed: {exc}\n{traceback.format_exc()}")


def main() -> None:
    base_dir = "/home/ubuntu/pi05_iq9/models/pi05_knife_spoon"
    parser = argparse.ArgumentParser(description="IQ9 pi05 QIR SDK ROS 2 Policy Node")
    parser.add_argument("--bin-dir", default=f"{base_dir}/qnn_v73_bins")
    parser.add_argument("--embed-path", default=f"{base_dir}/qnn_v73_bins/text_embedder_weight_fp16.npy")
    parser.add_argument("--norm-stats", default=f"{base_dir}/norm_stats.json")
    parser.add_argument("--tokenizer", default=f"{base_dir}/paligemma_tokenizer.model")
    parser.add_argument("--num-steps", type=int, default=10)
    parser.add_argument("--prompt", default="pick up the knife and the spoon, and place them into separate boxes")
    parser.add_argument("--no-warmup", action="store_true")
    args, ros_args = parser.parse_known_args()

    policy = Pi05QnnBinPolicy(
        bin_dir=args.bin_dir,
        embed_path=args.embed_path,
        norm_stats_path=args.norm_stats,
        tokenizer_path=args.tokenizer,
        default_prompt=args.prompt,
        num_steps=args.num_steps,
        use_qrb_sdk=False,
    )
    if not args.no_warmup:
        dummy = {
            "observation_front_image": np.zeros((480, 640, 3), dtype=np.uint8),
            "observation_left_wrist_image": np.zeros((480, 640, 3), dtype=np.uint8),
            "observation_right_wrist_image": np.zeros((480, 640, 3), dtype=np.uint8),
            "observation_joint_position_left": np.zeros(7, dtype=np.float32),
            "observation_joint_position_right": np.zeros(7, dtype=np.float32),
            "prompt": args.prompt,
        }
        out = policy.infer(dummy)
        print(
            f"Warmup done in {out['policy_timing']['infer_ms']:.1f}ms: "
            f"shape={out['actions'].shape} range=[{out['actions'].min():.3f}, {out['actions'].max():.3f}]",
            flush=True,
        )

    rclpy.init(args=ros_args)
    node = Pi05Ros2PolicyNode(policy)

    def _on_sigterm(_signum, _frame):
        if rclpy.ok():
            rclpy.shutdown()

    signal.signal(signal.SIGTERM, _on_sigterm)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        policy.close()


if __name__ == "__main__":
    main()
