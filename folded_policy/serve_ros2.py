#!/usr/bin/env python3
"""Serve a candidate IQ9 policy on the board's ROS 2 TensorList interface."""
import argparse
import os
from pathlib import Path
import sys

import rclpy
from rclpy.executors import ExternalShutdownException

from bench import DEFAULT_DSP, DEFAULT_ROOT, load_policy, read_observation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--board-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--backend", choices=("folded",), default="folded")
    parser.set_defaults(steps=10)
    parser.add_argument("--warmup-sample", type=Path, required=True)
    args, ros_args = parser.parse_known_args()
    os.environ.setdefault(
        "ADSP_LIBRARY_PATH",
        f"{DEFAULT_DSP / 'cdsp'};{DEFAULT_DSP / 'cdsp1'};/usr/lib/rfsa/adsp;/dsp",
    )
    policy = load_policy(args)
    sys.path.insert(0, str(args.board_root / "nodes"))
    from pi05_ros2_policy_node import Pi05Ros2PolicyNode
    try:
        result = policy.infer(read_observation(args.warmup_sample))
        print(f"QNN warmup {result['policy_timing']['infer_ms']:.1f} ms", flush=True)
        rclpy.init(args=ros_args)
        node = Pi05Ros2PolicyNode(policy)
        try:
            rclpy.spin(node)
        except (KeyboardInterrupt, ExternalShutdownException):
            pass
        finally:
            node.destroy_node()
            rclpy.try_shutdown()
    finally:
        policy.close()


if __name__ == "__main__":
    main()
