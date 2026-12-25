#!/usr/bin/env python3
"""Serve the IQ9 ROS 2 policy through the OpenPI MessagePack WebSocket protocol."""
import argparse
import asyncio
from http import HTTPStatus
import logging
import math
from pathlib import Path
import signal
import sys
from threading import Thread
from uuid import uuid4

import msgpack
import numpy as np
from qrb_ros_tensor_list_msgs.msg import Tensor, TensorList
import rclpy
from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions
from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosed

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "runtime"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "baseline"))
from msgpack_numpy import packb, unpack_array

LOG = logging.getLogger("iq9_websocket_policy")
INPUT_TOPIC = "/qrb_inference_input_tensor"
OUTPUT_TOPIC = "/qrb_inference_output_tensor"
ACTION_SHAPE = (50, 14)
METADATA = {
    "policy_type": "pi05",
    "embodiment_tag": "agilex",
    "action_horizon": ACTION_SHAPE[0],
    "action_dim": ACTION_SHAPE[1],
    "max_action_dim": 32,
    "num_inference_timesteps": 10,
    "backend": "iq9_ros2",
}
CAMERAS = {
    "front_image": ("observation_front_image", "observation_image_front", "observation.images.front"),
    "left_wrist_image": ("observation_left_wrist_image", "observation_image_left", "observation.images.left_wrist"),
    "right_wrist_image": ("observation_right_wrist_image", "observation_image_right", "observation.images.right_wrist"),
}


class PolicyUnavailable(RuntimeError):
    pass


def decode_array(value):
    if b"__ndarray__" in value or b"__npgeneric__" in value:
        dtype = np.dtype(value[b"dtype"])
        if dtype.kind not in "buif" or dtype.itemsize > 8:
            raise ValueError("unsupported NumPy dtype")
        if b"__ndarray__" in value:
            shape = value[b"shape"]
            if (not isinstance(shape, list) or len(shape) > 3
                    or any(type(size) is not int or size < 0 for size in shape)
                    or not isinstance(value[b"data"], bytes)
                    or len(value[b"data"]) != math.prod(shape) * dtype.itemsize):
                raise ValueError("invalid NumPy array payload")
    return unpack_array(value)


def rgb_image(value):
    image = np.asarray(value)
    if image.ndim != 3 or min(image.shape) < 1:
        raise ValueError("expected a three-dimensional RGB image")
    if image.shape[-1] != 3 and image.shape[0] == 3:
        image = image.transpose(1, 2, 0)
    if image.shape[-1] != 3 or max(image.shape[:2]) > 4096:
        raise ValueError("expected RGB HWC or CHW, up to 4096 pixels per side")
    if image.dtype.kind == "f" and np.isfinite(image).all() and image.min() >= 0 and image.max() <= 1:
        image = (255 * image).astype(np.uint8)
    if image.dtype != np.uint8:
        raise ValueError("RGB images must be uint8 or float in [0, 1]")
    return image


def fields_from_observation(obs, default_prompt):
    if not isinstance(obs, dict):
        raise ValueError("expected an observation mapping")
    tensors = []
    for name, keys in CAMERAS.items():
        key = next((key for key in keys if key in obs), None)
        if key is None:
            raise ValueError(f"missing {keys[0]}")
        tensors.append((name, 1, rgb_image(obs[key])))

    state = obs.get("observation_state", obs.get("observation.state"))
    if state is None:
        left = np.asarray(obs.get("observation_joint_position_left"), dtype=np.float32)
        right = np.asarray(obs.get("observation_joint_position_right"), dtype=np.float32)
        if left.shape != (7,) or right.shape != (7,):
            raise ValueError("expected observation_state or two 7-element joint vectors")
    else:
        state = np.asarray(state, dtype=np.float32)
        if state.shape == (32,) and np.all(state[14:] == 0):
            state = state[:14]
        if state.shape != (14,):
            raise ValueError("observation_state must contain 14 joints or 14 joints padded with zeros to 32")
        left, right = np.split(state, 2)
    if not np.isfinite(left).all() or not np.isfinite(right).all():
        raise ValueError("joint values must be finite")
    tensors.extend((('joint_left', 2, left), ('joint_right', 2, right)))

    prompt = obs.get("task", obs.get("prompt"))
    if isinstance(prompt, list):
        prompt = next(iter(prompt), None)
    if prompt is None or prompt == "":
        prompt = default_prompt
    if not isinstance(prompt, str) or len(prompt) > 4096:
        raise ValueError("task or prompt must be text of at most 4096 characters")
    return tensors, prompt


def decode_action(reply, infer_ms):
    if len(reply.tensor_list) != 1:
        raise PolicyUnavailable("ROS 2 policy returned an invalid tensor list")
    tensor = reply.tensor_list[0]
    shape = tuple(tensor.shape)
    if (tensor.name != "actions" or tensor.data_type != 2 or shape != ACTION_SHAPE
            or len(tensor.data) != math.prod(ACTION_SHAPE) * 4):
        raise PolicyUnavailable("ROS 2 policy returned an invalid action tensor")
    actions = np.frombuffer(bytes(tensor.data), dtype="<f4").reshape(shape)
    if not np.isfinite(actions).all() or not math.isfinite(infer_ms) or infer_ms < 0:
        raise PolicyUnavailable("ROS 2 policy returned invalid action values or timings")
    return actions


class RosPolicyBridge(Node):
    def __init__(self, input_topic, output_topic):
        super().__init__("pi05_websocket_bridge")
        self.publisher = self.create_publisher(TensorList, input_topic, 10)
        self.subscription = self.create_subscription(TensorList, output_topic, self.on_response, 10)
        self.loop = asyncio.get_running_loop()
        self.lock = asyncio.Lock()
        self.pending = None

    def ready(self):
        return self.publisher.get_subscription_count() == 1 and self.subscription.get_publisher_count() == 1

    def on_response(self, reply):
        self.loop.call_soon_threadsafe(self.deliver, reply)

    def deliver(self, reply):
        request_id, sep, timing = reply.header.frame_id.partition("|")
        if self.pending is None:
            return
        expected, future = self.pending
        if request_id != expected or future.done():
            return
        try:
            infer_ms = float(timing) if sep else math.nan
            future.set_result((decode_action(reply, infer_ms), infer_ms))
        except ValueError:
            future.set_exception(PolicyUnavailable("ROS 2 policy returned an invalid inference time"))
        except PolicyUnavailable as error:
            future.set_exception(error)

    async def infer(self, fields, prompt, timeout):
        async with asyncio.timeout(timeout), self.lock:
            if not self.ready():
                raise PolicyUnavailable("Expected one ready ROS 2 policy endpoint. Check /healthz and the ROS domain.")
            request_id = uuid4().hex
            msg = TensorList()
            msg.header.frame_id = f"{request_id}|{prompt}"
            msg.header.stamp = self.get_clock().now().to_msg()
            for name, dtype, data in fields:
                tensor = Tensor()
                tensor.name, tensor.data_type = name, dtype
                tensor.shape, tensor.data = list(data.shape), data.tobytes()
                msg.tensor_list.append(tensor)
            future = self.loop.create_future()
            self.pending = request_id, future
            started = self.loop.time()
            try:
                self.publisher.publish(msg)
                actions, infer_ms = await future
            finally:
                self.pending = None
            return {"actions": actions, "server_timing": {
                "infer_ms": infer_ms, "ros2_round_trip_ms": (self.loop.time() - started) * 1000,
            }}


async def run_server(args):
    node = RosPolicyBridge(args.input_topic, args.output_topic)
    loop = asyncio.get_running_loop()
    stopped = asyncio.Event()
    executor = SingleThreadedExecutor()

    def spin():
        try:
            executor.spin()
        except ExternalShutdownException:
            pass
        finally:
            loop.call_soon_threadsafe(stopped.set)

    async def handler(socket):
        try:
            await socket.send(packb(METADATA))
            async for message in socket:
                try:
                    if not isinstance(message, bytes):
                        raise ValueError("expected a binary MessagePack message")
                    obs = msgpack.unpackb(message, object_hook=decode_array)
                    fields, prompt = fields_from_observation(obs, args.default_prompt)
                except (ValueError, TypeError, KeyError, OverflowError, msgpack.UnpackException) as error:
                    LOG.info("Invalid observation from %s: %s", socket.remote_address, error)
                    await socket.send(f"Invalid observation: {error}")
                    continue
                try:
                    await socket.send(packb(await node.infer(fields, prompt, args.timeout)))
                except TimeoutError:
                    await socket.send(f"Timed out after {args.timeout:g} seconds waiting for the ROS 2 policy")
                except PolicyUnavailable as error:
                    await socket.send(str(error))
        except ConnectionClosed:
            pass

    def health(socket, request):
        if request.path in ("/healthz", "/health"):
            if node.ready():
                return socket.respond(HTTPStatus.OK, "OK\n")
            return socket.respond(HTTPStatus.SERVICE_UNAVAILABLE, "Waiting for one ROS 2 policy endpoint\n")
        return None

    executor.add_node(node)
    worker = Thread(target=spin, name="ros2-policy-bridge")
    worker.start()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stopped.set)
    try:
        async with serve(handler, args.host, args.port, process_request=health,
                         compression=None, max_size=100 * 1024 * 1024, max_queue=2):
            LOG.info("Listening on ws://%s:%d, ROS 2 %s -> %s",
                     args.host, args.port, args.input_topic, args.output_topic)
            await stopped.wait()
    finally:
        executor.shutdown()
        worker.join()
        node.destroy_node()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=16673)
    parser.add_argument("--timeout", type=float, default=15)
    parser.add_argument("--default-prompt", default="")
    parser.add_argument("--input-topic", default=INPUT_TOPIC)
    parser.add_argument("--output-topic", default=OUTPUT_TOPIC)
    args, ros_args = parser.parse_known_args()
    if ros_args and ros_args[0] != "--ros-args":
        parser.error(f"unrecognized arguments: {' '.join(ros_args)}")
    if not 0 < args.port < 65536 or not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("port must be 1–65535 and timeout must be positive and finite")
    if args.input_topic == args.output_topic:
        parser.error("input and output topics must differ")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    rclpy.init(args=ros_args, signal_handler_options=SignalHandlerOptions.NO)
    try:
        asyncio.run(run_server(args))
    finally:
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
