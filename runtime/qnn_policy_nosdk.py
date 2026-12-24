#!/usr/bin/env python3
"""pi05 ONNX Runtime CPU-only WebSocket Policy Server (No QIR SDK / No QNN).

Standalone copy for side-by-side library comparison against the QIR SDK
QNN-accelerated server (`iq9_policy_server.py` on :16675).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import pathlib
import sys
import time
import traceback
from typing import Any

import numpy as np
import onnxruntime as ort
import sentencepiece as spm
import websockets
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import msgpack_numpy  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("iq9_policy_server_nosdk")

NUM_LAYERS = 18
PREFIX_LEN = 256 * 3 + 200  # 968
HORIZON = 50
MAX_TOKEN_LEN = 200
ACTION_DIM = 32
PHYSICAL_ACTION_DIM = 14


def resize_with_pad_hwc(img: np.ndarray, target_h: int = 224, target_w: int = 224) -> np.ndarray:
    pil_img = Image.fromarray(np.asarray(img, dtype=np.uint8))
    cur_w, cur_h = pil_img.size
    if cur_w == target_w and cur_h == target_h:
        return np.asarray(pil_img, dtype=np.uint8)
    ratio = max(cur_w / target_w, cur_h / target_h)
    new_w = int(cur_w / ratio)
    new_h = int(cur_h / ratio)
    resized = pil_img.resize((new_w, new_h), Image.BILINEAR)
    canvas = Image.new(pil_img.mode, (target_w, target_h), (0, 0, 0))
    canvas.paste(resized, ((target_w - new_w) // 2, (target_h - new_h) // 2))
    return np.asarray(canvas, dtype=np.uint8)


def preprocess_image(img: np.ndarray) -> np.ndarray:
    arr = resize_with_pad_hwc(img, 224, 224).astype(np.float32)
    arr = arr / 127.5 - 1.0
    arr = np.transpose(arr, (2, 0, 1))[None, :, :, :]
    return np.ascontiguousarray(arr, dtype=np.float32)


class PaligemmaPi05Tokenizer:
    def __init__(self, model_path: str, max_len: int = MAX_TOKEN_LEN) -> None:
        self._sp = spm.SentencePieceProcessor()
        self._sp.Load(model_path)
        self._max_len = max_len

    def tokenize(self, prompt: str, state_norm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        cleaned = prompt.strip().replace("_", " ").replace("\n", " ")
        bins = np.linspace(-1.0, 1.0, 256 + 1)[:-1]
        discretized = np.digitize(state_norm, bins=bins) - 1
        state_str = " ".join(map(str, discretized))
        full_prompt = f"Task: {cleaned}, State: {state_str};\nAction: "
        tokens = self._sp.EncodeAsIds(full_prompt) + self._sp.EncodeAsIds("\n")
        tokens_len = len(tokens)
        if tokens_len < self._max_len:
            pad_len = self._max_len - tokens_len
            mask = [True] * tokens_len + [False] * pad_len
            tokens = tokens + [0] * pad_len
        else:
            tokens = tokens[: self._max_len]
            mask = [True] * self._max_len
        return np.asarray(tokens, dtype=np.int64)[None, :], np.asarray(mask, dtype=bool)[None, :]


def _build_cpu_session(onnx_path: pathlib.Path) -> ort.InferenceSession:
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])
    logger.info("Loaded %-22s providers=%s", onnx_path.name, sess.get_providers())
    return sess


class Pi05CpuPolicy:
    def __init__(
        self,
        model_dir: str,
        norm_stats_path: str,
        tokenizer_path: str,
        default_prompt: str,
        num_steps: int = 10,
    ) -> None:
        self.default_prompt = default_prompt
        self.num_steps = int(num_steps)
        self.rng = np.random.default_rng()

        stats = json.load(open(norm_stats_path))["norm_stats"]
        self.state_mean = np.asarray(stats["state"]["mean"], dtype=np.float32)[:ACTION_DIM]
        self.state_std = np.asarray(stats["state"]["std"], dtype=np.float32)[:ACTION_DIM]
        self.act_mean = np.asarray(stats["actions"]["mean"], dtype=np.float32)[:ACTION_DIM]
        self.act_std = np.asarray(stats["actions"]["std"], dtype=np.float32)[:ACTION_DIM]

        self.tokenizer = PaligemmaPi05Tokenizer(tokenizer_path, max_len=MAX_TOKEN_LEN)

        mdir = pathlib.Path(model_dir)
        self.sess_vis = _build_cpu_session(mdir / "vision_encoder.onnx")
        self.sess_txt = _build_cpu_session(mdir / "text_embedder.onnx")
        self.sess_vlm = _build_cpu_session(mdir / "vlm_prefix.onnx")
        self.sess_exp = _build_cpu_session(mdir / "action_expert_step.onnx")

        self.metadata = {
            "policy": "pi05_agilex_base_onnx_cpu",
            "backend": "onnxruntime-cpu-nosdk",
            "model_dir": str(mdir),
            "action_dim": PHYSICAL_ACTION_DIM,
            "physical_action_dim": PHYSICAL_ACTION_DIM,
            "action_horizon": HORIZON,
            "prompt": default_prompt,
        }

    def infer(self, obs: dict) -> dict:
        t0 = time.monotonic()
        left = np.asarray(obs["observation_joint_position_left"], dtype=np.float32).reshape(7)
        right = np.asarray(obs["observation_joint_position_right"], dtype=np.float32).reshape(7)
        state14 = np.concatenate([left, right], axis=0)
        state32 = np.zeros(ACTION_DIM, dtype=np.float32)
        state32[:14] = state14
        state_norm = (state32 - self.state_mean) / (self.state_std + 1e-6)

        prompt = obs.get("prompt") or self.default_prompt
        tokens, lang_mask = self.tokenizer.tokenize(prompt, state_norm)

        imgs = [
            preprocess_image(obs["observation_front_image"]),
            preprocess_image(obs["observation_left_wrist_image"]),
            preprocess_image(obs["observation_right_wrist_image"]),
        ]
        img_embs = [self.sess_vis.run(None, {"image": im})[0] for im in imgs]
        lang_emb = self.sess_txt.run(None, {"lang_tokens": tokens})[0]
        prefix_embs = np.ascontiguousarray(np.concatenate(img_embs + [lang_emb], axis=1), dtype=np.float32)

        img_pad = np.ones((1, 256 * 3), dtype=np.float32)
        prefix_pad = np.concatenate([img_pad, lang_mask.astype(np.float32)], axis=1)
        prefix_att_2d = prefix_pad[:, None, :] * prefix_pad[:, :, None]
        prefix_att_4d = np.where(prefix_att_2d[:, None, :, :] > 0.5, 0.0, -2.3819763e38).astype(np.float32)
        prefix_pos_ids = (np.cumsum(prefix_pad, axis=1) - 1).astype(np.int64)

        kv_outs = self.sess_vlm.run(
            None,
            {
                "prefix_embs": prefix_embs,
                "attention_mask": prefix_att_4d,
                "position_ids": prefix_pos_ids,
            },
        )
        kv_feed: dict[str, np.ndarray] = {}
        for i in range(NUM_LAYERS):
            kv_feed[f"past_key_{i}"] = kv_outs[i]
            kv_feed[f"past_value_{i}"] = kv_outs[NUM_LAYERS + i]

        prefix_len_valid = int(prefix_pad.sum())
        suffix_pad_2d = np.ones((1, HORIZON, HORIZON), dtype=np.float32)
        prefix_pad_2d = np.broadcast_to(prefix_pad[:, None, :], (1, HORIZON, PREFIX_LEN))
        full_att_2d = np.concatenate([prefix_pad_2d, suffix_pad_2d], axis=2)
        full_att_4d = np.where(full_att_2d[:, None, :, :] > 0.5, 0.0, -2.3819763e38).astype(np.float32)
        suffix_pos_ids = (prefix_len_valid + np.arange(HORIZON, dtype=np.int64))[None, :]

        x_t = self.rng.normal(size=(1, HORIZON, ACTION_DIM)).astype(np.float32)
        dt = np.float32(-1.0 / self.num_steps)
        t_val = 1.0
        for _ in range(self.num_steps):
            v_t = self.sess_exp.run(
                None,
                {
                    "x_t": x_t,
                    "timestep": np.array([t_val], dtype=np.float32),
                    "attention_mask": full_att_4d,
                    "position_ids": suffix_pos_ids,
                    **kv_feed,
                },
            )[0]
            x_t = x_t + dt * v_t
            t_val += float(dt)

        actions32 = x_t[0] * (self.act_std + 1e-6) + self.act_mean
        actions14 = np.ascontiguousarray(actions32[:, :PHYSICAL_ACTION_DIM], dtype=np.float32)
        infer_ms = (time.monotonic() - t0) * 1000.0
        return {"actions": actions14, "policy_timing": {"infer_ms": infer_ms}}


async def handle_ws(websocket, policy: Pi05CpuPolicy) -> None:
    addr = getattr(websocket, "remote_address", None)
    logger.info("Client connected from %s", addr)
    packer = msgpack_numpy.Packer()
    await websocket.send(packer.pack(policy.metadata))
    try:
        while True:
            try:
                raw = await websocket.recv()
            except websockets.ConnectionClosed:
                logger.info("Client disconnected: %s", addr)
                break
            t0 = time.monotonic()
            obs = msgpack_numpy.unpackb(raw)
            out = await asyncio.to_thread(policy.infer, obs)
            out["server_timing"] = {"infer_ms": (time.monotonic() - t0) * 1000.0}
            await websocket.send(packer.pack(out))
    except Exception:
        logger.error("Error handling client %s:\n%s", addr, traceback.format_exc())


async def serve(host: str, port: int, policy: Pi05CpuPolicy) -> None:
    logger.info("Starting no-SDK CPU server on ws://%s:%d", host, port)
    async with websockets.serve(
        lambda ws: handle_ws(ws, policy),
        host,
        port,
        compression=None,
        max_size=None,
    ):
        await asyncio.Future()


def main() -> None:
    base_dir = "/home/ubuntu/pi05_iq9/models/pi05_knife_spoon"
    parser = argparse.ArgumentParser(description="IQ9 pi05 ONNX CPU policy server (No SDK)")
    parser.add_argument("--model-dir", default=f"{base_dir}/onnx_models")
    parser.add_argument("--norm-stats", default=f"{base_dir}/norm_stats.json")
    parser.add_argument("--tokenizer", default=f"{base_dir}/paligemma_tokenizer.model")
    parser.add_argument("--num-steps", type=int, default=10)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=16676)
    parser.add_argument("--prompt", default="pick up the knife and the spoon, and place them into separate boxes")
    parser.add_argument("--no-warmup", action="store_true")
    args = parser.parse_args()

    policy = Pi05CpuPolicy(
        model_dir=args.model_dir,
        norm_stats_path=args.norm_stats,
        tokenizer_path=args.tokenizer,
        default_prompt=args.prompt,
        num_steps=args.num_steps,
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
        logger.info("Warmup done in %.1fms", out["policy_timing"]["infer_ms"])

    asyncio.run(serve(args.host, args.port, policy))


if __name__ == "__main__":
    main()
