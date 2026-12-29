#!/usr/bin/env python3
"""pi05 ONNX Runtime + QNN EP WebSocket Policy Server for IQ9 (<IQ9_IP>).

Runs the 4 exported ONNX subgraphs (vision_encoder, text_embedder, vlm_prefix,
action_expert_step) via ONNX Runtime + QNNExecutionProvider (Hexagon HTP NPU)
with CPU fallback, exposing the exact openpi WebSocket + msgpack_numpy protocol
expected by `pi05client.py` on <ROBOT_HOST_IP>.
"""
from __future__ import annotations

import argparse
import asyncio
import ctypes
import json
import logging
import os
import pathlib
import sys
import time
import traceback
from dataclasses import dataclass
from typing import Any

import numpy as np
try:
    import onnxruntime as ort
except ImportError:
    ort = None  # type: ignore[assignment]
import sentencepiece as spm
import websockets
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import msgpack_numpy  # noqa: E402

try:
    import onnxruntime_qnn  # type: ignore
except ImportError:
    onnxruntime_qnn = None

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("iq9_policy_server")

NUM_LAYERS = 18
PREFIX_LEN = 256 * 3 + 200  # 968
HORIZON = 50
TOTAL_LEN = PREFIX_LEN + HORIZON  # 1018
MAX_TOKEN_LEN = 200
ACTION_DIM = 32
PHYSICAL_ACTION_DIM = 14


def resize_with_pad_hwc(img: np.ndarray, target_h: int = 224, target_w: int = 224) -> np.ndarray:
    """Match openpi_client.image_tools.resize_with_pad for uint8 HWC RGB image."""
    pil_img = Image.fromarray(np.asarray(img, dtype=np.uint8))
    cur_w, cur_h = pil_img.size
    if cur_w == target_w and cur_h == target_h:
        return np.asarray(pil_img, dtype=np.uint8)
    ratio = max(cur_w / target_w, cur_h / target_h)
    new_w = int(cur_w / ratio)
    new_h = int(cur_h / ratio)
    resized = pil_img.resize((new_w, new_h), Image.BILINEAR)
    canvas = Image.new(pil_img.mode, (target_w, target_h), (0, 0, 0))
    pad_w0 = (target_w - new_w) // 2
    pad_h0 = (target_h - new_h) // 2
    canvas.paste(resized, (pad_w0, pad_h0))
    return np.asarray(canvas, dtype=np.uint8)


def preprocess_image(img: np.ndarray) -> np.ndarray:
    """Convert uint8 HWC [0,255] RGB -> float32 [1,3,224,224] in [-1, 1]."""
    arr = resize_with_pad_hwc(img, 224, 224).astype(np.float32)
    arr = arr / 127.5 - 1.0
    arr = np.transpose(arr, (2, 0, 1))[None, :, :, :]
    return np.ascontiguousarray(arr, dtype=np.float32)


class PaligemmaPi05Tokenizer:
    """Matches openpi.models.tokenizer.PaligemmaTokenizer for pi05 (discrete_state_input=True)."""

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
        return (
            np.asarray(tokens, dtype=np.int64)[None, :],
            np.asarray(mask, dtype=bool)[None, :],
        )


def _build_session(
    onnx_path: pathlib.Path,
    ep_mode: str,
    cache_dir: pathlib.Path | None = None,
) -> ort.InferenceSession:
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    providers: list[Any] = []
    if ep_mode == "qnn" and onnxruntime_qnn is not None:
        qnn_opts: dict[str, str] = {
            "backend_path": onnxruntime_qnn.get_qnn_htp_path(),
            "htp_performance_mode": "burst",
            "htp_graph_finalization_optimization_mode": "3",
            "enable_htp_fp16_precision": "1",
        }
        if cache_dir is not None:
            cache_dir.mkdir(parents=True, exist_ok=True)
            so.add_session_config_entry("ep.context_enable", "1")
            so.add_session_config_entry(
                "ep.context_file_path", str(cache_dir / f"{onnx_path.stem}_ctx.onnx")
            )
        providers.append(("QNNExecutionProvider", qnn_opts))
    providers.append("CPUExecutionProvider")
    sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=providers)
    logger.info("Loaded %-22s providers=%s", onnx_path.name, sess.get_providers())
    return sess


class Pi05OnnxPolicy:
    def __init__(
        self,
        model_dir: str,
        norm_stats_path: str,
        tokenizer_path: str,
        default_prompt: str,
        ep_mode: str = "qnn",
        num_steps: int = 10,
        cache_dir: str | None = None,
    ) -> None:
        self.default_prompt = default_prompt
        self.num_steps = int(num_steps)
        self.rng = np.random.default_rng()

        if ep_mode == "qnn" and onnxruntime_qnn is not None:
            ep_name = onnxruntime_qnn.get_ep_name()
            if ep_name not in ort.get_available_providers():
                ort.register_execution_provider_library(ep_name, onnxruntime_qnn.get_library_path())

        stats = json.load(open(norm_stats_path))["norm_stats"]
        self.state_mean = np.asarray(stats["state"]["mean"], dtype=np.float32)[:ACTION_DIM]
        self.state_std = np.asarray(stats["state"]["std"], dtype=np.float32)[:ACTION_DIM]
        self.act_mean = np.asarray(stats["actions"]["mean"], dtype=np.float32)[:ACTION_DIM]
        self.act_std = np.asarray(stats["actions"]["std"], dtype=np.float32)[:ACTION_DIM]

        self.tokenizer = PaligemmaPi05Tokenizer(tokenizer_path, max_len=MAX_TOKEN_LEN)

        mdir = pathlib.Path(model_dir)
        cdir = pathlib.Path(cache_dir) if cache_dir else None
        self.sess_vis = _build_session(mdir / "vision_encoder.onnx", ep_mode, cdir)
        self.sess_txt = _build_session(mdir / "text_embedder.onnx", ep_mode, cdir)
        self.sess_vlm = _build_session(mdir / "vlm_prefix.onnx", ep_mode, cdir)
        self.sess_exp = _build_session(mdir / "action_expert_step.onnx", ep_mode, cdir)

        self.metadata = {
            "policy": "pi05_agilex_base_onnx",
            "backend": f"onnxruntime-{ep_mode}",
            "model_dir": str(mdir),
            "action_dim": PHYSICAL_ACTION_DIM,
            "physical_action_dim": PHYSICAL_ACTION_DIM,
            "action_horizon": HORIZON,
            "prompt": default_prompt,
        }

    def close(self) -> None:
        if getattr(self, "_state", None) is not None:
            try:
                self._lib.qnn_runner_destroy(self._state)
            finally:
                self._state = None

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
        prefix_embs = np.ascontiguousarray(
            np.concatenate(img_embs + [lang_emb], axis=1), dtype=np.float32
        )

        img_pad = np.ones((1, 256 * 3), dtype=np.float32)
        prefix_pad = np.concatenate([img_pad, lang_mask.astype(np.float32)], axis=1)
        prefix_att_2d = prefix_pad[:, None, :] * prefix_pad[:, :, None]
        prefix_att_4d = np.where(
            prefix_att_2d[:, None, :, :] > 0.5, 0.0, -2.3819763e38
        ).astype(np.float32)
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
        full_att_4d = np.where(
            full_att_2d[:, None, :, :] > 0.5, 0.0, -2.3819763e38
        ).astype(np.float32)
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
        return {
            "actions": actions14,
            "policy_timing": {"infer_ms": infer_ms},
        }


QNN_DTYPE_MAP: dict[int, np.dtype] = {
    0x0216: np.dtype(np.float16),
    0x0232: np.dtype(np.float32),
    0x0032: np.dtype(np.int32),
    0x0064: np.dtype(np.int64),
    0x0016: np.dtype(np.int16),
    0x0008: np.dtype(np.int8),
}


@dataclass
class _QnnTensorMeta:
    name: str
    dtype: np.dtype
    shape: tuple[int, ...]
    nbytes: int


class QnnGraphRunner:
    """In-process wrapper around a single QNN HTP context binary graph."""

    def __init__(self, lib: ctypes.CDLL, state: int, bin_path: pathlib.Path, info_path: pathlib.Path) -> None:
        self._lib = lib
        self._state = state
        self._gh = lib.qnn_runner_load_context(state, str(bin_path).encode("utf-8"))
        if not self._gh:
            raise RuntimeError(f"qnn_runner_load_context failed for {bin_path}")

        info = json.loads(info_path.read_text())["info"]["graphs"][0]["info"]
        in_shapes = {t["info"]["name"]: tuple(t["info"]["dimensions"]) for t in info["graphInputs"]}
        out_shapes = {t["info"]["name"]: tuple(t["info"]["dimensions"]) for t in info["graphOutputs"]}

        n_in = lib.qnn_runner_get_num_inputs(self._gh)
        n_out = lib.qnn_runner_get_num_outputs(self._gh)

        name_p = ctypes.c_char_p()
        dt_c = ctypes.c_int()
        nb_c = ctypes.c_uint64()

        self.inputs: list[_QnnTensorMeta] = []
        for i in range(n_in):
            if lib.qnn_runner_get_input_info(self._gh, i, ctypes.byref(name_p), ctypes.byref(dt_c), ctypes.byref(nb_c)) != 0:
                raise RuntimeError(f"get_input_info failed idx={i}")
            name = name_p.value.decode("utf-8")
            dtype = QNN_DTYPE_MAP[dt_c.value]
            self.inputs.append(_QnnTensorMeta(name=name, dtype=dtype, shape=in_shapes[name], nbytes=int(nb_c.value)))

        self.outputs: list[_QnnTensorMeta] = []
        self._out_bufs: list[np.ndarray] = []
        for i in range(n_out):
            if lib.qnn_runner_get_output_info(self._gh, i, ctypes.byref(name_p), ctypes.byref(dt_c), ctypes.byref(nb_c)) != 0:
                raise RuntimeError(f"get_output_info failed idx={i}")
            name = name_p.value.decode("utf-8")
            dtype = QNN_DTYPE_MAP[dt_c.value]
            shape = out_shapes[name]
            buf = np.empty(shape, dtype=dtype)
            assert buf.nbytes == int(nb_c.value), f"{name}: {buf.nbytes} != {nb_c.value}"
            self.outputs.append(_QnnTensorMeta(name=name, dtype=dtype, shape=shape, nbytes=int(nb_c.value)))
            self._out_bufs.append(buf)

        self._in_ptrs = (ctypes.c_void_p * n_in)()
        self._out_ptrs = (ctypes.c_void_p * n_out)(*(b.ctypes.data for b in self._out_bufs))
        logger.info("Loaded QNN bin %-24s (in=%d, out=%d)", bin_path.name, n_in, n_out)

    def run(self, feed: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        kept: list[np.ndarray] = []
        for i, spec in enumerate(self.inputs):
            arr = feed[spec.name]
            if arr.dtype != spec.dtype or not arr.flags["C_CONTIGUOUS"]:
                arr = np.ascontiguousarray(arr, dtype=spec.dtype)
            if arr.nbytes != spec.nbytes:
                raise ValueError(f"Input {spec.name} nbytes {arr.nbytes} != expected {spec.nbytes}")
            kept.append(arr)
            self._in_ptrs[i] = arr.ctypes.data
        rc = self._lib.qnn_runner_execute(self._state, self._gh, self._in_ptrs, self._out_ptrs)
        if rc != 0:
            raise RuntimeError(f"qnn_runner_execute failed rc={rc}")
        return {spec.name: buf for spec, buf in zip(self.outputs, self._out_bufs)}


class QrbVisionRunner:
    """QIR SDK (ros-jazzy-qrb-inference-manager) runner for single-input vision_encoder_fp32io.bin."""

    def __init__(
        self,
        bin_path: pathlib.Path,
        bridge_so: str | None = None,
        backend_so: str = "/usr/lib/libQnnHtp.so",
    ) -> None:
        if bridge_so is None:
            bridge_so = str(pathlib.Path(__file__).resolve().parent / "lib" / "libqrb_vision_bridge.so")
        lib = ctypes.CDLL(bridge_so)
        lib.qrb_vis_init.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
        lib.qrb_vis_init.restype = ctypes.c_void_p
        lib.qrb_vis_run.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t
        ]
        lib.qrb_vis_run.restype = ctypes.c_int
        lib.qrb_vis_destroy.argtypes = [ctypes.c_void_p]
        self._lib = lib
        self._handle = lib.qrb_vis_init(str(bin_path).encode("utf-8"), backend_so.encode("utf-8"))
        if not self._handle:
            raise RuntimeError(f"qrb_vis_init failed for {bin_path}")
        self._out_f32 = np.empty((1, 256, 2048), dtype=np.float32)
        logger.info("Loaded QIR SDK qrb_inference_manager %-24s", bin_path.name)

    def run_fp16(self, img_f32: np.ndarray) -> np.ndarray:
        arr = np.ascontiguousarray(img_f32, dtype=np.float32)
        rc = self._lib.qrb_vis_run(
            self._handle,
            arr.ctypes.data,
            arr.nbytes,
            self._out_f32.ctypes.data,
            self._out_f32.nbytes,
        )
        if rc != 0:
            raise RuntimeError(f"qrb_vis_run failed rc={rc}")
        return np.ascontiguousarray(self._out_f32, dtype=np.float16)


class Pi05QnnBinPolicy:
    """In-process QNN HTP v73 context-binary inference for pi05 on IQ9."""

    def __init__(
        self,
        bin_dir: str,
        embed_path: str,
        norm_stats_path: str,
        tokenizer_path: str,
        default_prompt: str,
        num_steps: int = 10,
        runner_so: str | None = None,
        use_qrb_sdk: bool = True,
    ) -> None:
        if runner_so is None:
            runner_so = str(pathlib.Path(__file__).resolve().parent / "lib" / "libqnn_runner.so")
        self.default_prompt = default_prompt
        self.num_steps = int(num_steps)
        self.rng = np.random.default_rng()

        if "ADSP_LIBRARY_PATH" not in os.environ:
            os.environ["ADSP_LIBRARY_PATH"] = (
                "/usr/share/qcom/sa8775p/Qualcomm/SA8775P-RIDE/dsp/cdsp;/usr/lib/rfsa/adsp;/dsp"
            )

        stats = json.load(open(norm_stats_path))["norm_stats"]
        self.state_mean = np.asarray(stats["state"]["mean"], dtype=np.float32)[:ACTION_DIM]
        self.state_std = np.asarray(stats["state"]["std"], dtype=np.float32)[:ACTION_DIM]
        self.act_mean = np.asarray(stats["actions"]["mean"], dtype=np.float32)[:ACTION_DIM]
        self.act_std = np.asarray(stats["actions"]["std"], dtype=np.float32)[:ACTION_DIM]

        self.tokenizer = PaligemmaPi05Tokenizer(tokenizer_path, max_len=MAX_TOKEN_LEN)
        self.embed_table = np.load(embed_path)
        logger.info("Loaded embed table %s shape=%s dtype=%s", embed_path, self.embed_table.shape, self.embed_table.dtype)

        lib = ctypes.CDLL(runner_so)
        lib.qnn_runner_init.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
        lib.qnn_runner_init.restype = ctypes.c_void_p
        lib.qnn_runner_init_device.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int]
        lib.qnn_runner_init_device.restype = ctypes.c_void_p
        lib.qnn_runner_load_context.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        lib.qnn_runner_load_context.restype = ctypes.c_void_p
        lib.qnn_runner_get_num_inputs.argtypes = [ctypes.c_void_p]
        lib.qnn_runner_get_num_outputs.argtypes = [ctypes.c_void_p]
        lib.qnn_runner_get_input_info.argtypes = [
            ctypes.c_void_p, ctypes.c_int,
            ctypes.POINTER(ctypes.c_char_p), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_uint64),
        ]
        lib.qnn_runner_get_output_info.argtypes = [
            ctypes.c_void_p, ctypes.c_int,
            ctypes.POINTER(ctypes.c_char_p), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_uint64),
        ]
        lib.qnn_runner_execute.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p),
        ]
        lib.qnn_runner_destroy.argtypes = [ctypes.c_void_p]
        lib.qnn_runner_destroy.restype = None

        self._lib = lib
        self._state = lib.qnn_runner_init(b"/usr/lib/libQnnHtp.so", b"/usr/lib/libQnnSystem.so")
        if not self._state:
            raise RuntimeError("qnn_runner_init failed")

        bdir = pathlib.Path(bin_dir)
        qrb_vis_bin = bdir / "vision_encoder_fp32io.bin"
        qrb_bridge = str(pathlib.Path(__file__).resolve().parent / "lib" / "libqrb_vision_bridge.so")
        self.g_qrb_vis: QrbVisionRunner | None = None
        self.g_vis: QnnGraphRunner | None = None
        if use_qrb_sdk and qrb_vis_bin.is_file() and os.path.isfile(qrb_bridge):
            self.g_qrb_vis = QrbVisionRunner(qrb_vis_bin, bridge_so=qrb_bridge)
        else:
            self.g_vis = QnnGraphRunner(lib, self._state, bdir / "vision_encoder.bin", bdir / "vision_encoder_info.json")
        if (bdir / "vlm_prefix_p1.bin").is_file() and (bdir / "vlm_prefix_p2.bin").is_file() and (bdir / "vlm_prefix_p3.bin").is_file():
            self.vlm_mode = 3
            self.g_vlm1 = QnnGraphRunner(lib, self._state, bdir / "vlm_prefix_p1.bin", bdir / "vlm_prefix_p1_info.json")
            self.g_vlm2 = QnnGraphRunner(lib, self._state, bdir / "vlm_prefix_p2.bin", bdir / "vlm_prefix_p2_info.json")
            self.g_vlm3: QnnGraphRunner | None = QnnGraphRunner(
                lib, self._state, bdir / "vlm_prefix_p3.bin", bdir / "vlm_prefix_p3_info.json"
            )
        else:
            self.vlm_mode = 2
            self.g_vlm1 = QnnGraphRunner(lib, self._state, bdir / "vlm_prefix_part1.bin", bdir / "vlm_prefix_part1_info.json")
            self.g_vlm2 = QnnGraphRunner(lib, self._state, bdir / "vlm_prefix_part2.bin", bdir / "vlm_prefix_part2_info.json")
            self.g_vlm3 = None
        self.g_exp = QnnGraphRunner(lib, self._state, bdir / "action_expert_step.bin", bdir / "action_expert_step_info.json")

        self.metadata = {
            "policy": "pi05_agilex_base_qnn_v73",
            "backend": "qnn-htp-v73-fp16",
            "qir_sdk_vision": "qrb_inference_manager" if self.g_qrb_vis is not None else "qnn_runner",
            "bin_dir": str(bdir),
            "action_dim": PHYSICAL_ACTION_DIM,
            "physical_action_dim": PHYSICAL_ACTION_DIM,
            "action_horizon": HORIZON,
            "prompt": default_prompt,
        }

    def close(self) -> None:
        if getattr(self, "_state", None) is not None:
            try:
                self._lib.qnn_runner_destroy(self._state)
            finally:
                self._state = None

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

        t_vis0 = time.monotonic()
        imgs_f32 = [
            preprocess_image(obs["observation_front_image"]),
            preprocess_image(obs["observation_left_wrist_image"]),
            preprocess_image(obs["observation_right_wrist_image"]),
        ]
        if self.g_qrb_vis is not None:
            img_embs = [self.g_qrb_vis.run_fp16(im) for im in imgs_f32]
        else:
            assert self.g_vis is not None
            img_embs = [self.g_vis.run({"image": im.astype(np.float16)})["img_emb"].copy() for im in imgs_f32]
        vis_ms = (time.monotonic() - t_vis0) * 1000.0

        lang_emb = self.embed_table[tokens]
        prefix_embs = np.ascontiguousarray(np.concatenate(img_embs + [lang_emb], axis=1), dtype=np.float16)

        img_pad = np.ones((1, 256 * 3), dtype=np.float32)
        prefix_pad = np.concatenate([img_pad, lang_mask.astype(np.float32)], axis=1)
        prefix_att_2d = prefix_pad[:, None, :] * prefix_pad[:, :, None]
        prefix_att_4d = np.where(prefix_att_2d[:, None, :, :] > 0.5, 0.0, -1e4).astype(np.float16)
        prefix_pos_ids = (np.cumsum(prefix_pad, axis=1) - 1).astype(np.int32)

        t_vlm1 = time.monotonic()
        o1 = self.g_vlm1.run({
            "prefix_embs": prefix_embs,
            "attention_mask": prefix_att_4d,
            "position_ids": prefix_pos_ids,
        })
        vlm1_ms = (time.monotonic() - t_vlm1) * 1000.0

        t_vlm2 = time.monotonic()
        o2 = self.g_vlm2.run({
            "hidden_states": o1["hidden_states"],
            "attention_mask": prefix_att_4d,
            "position_ids": prefix_pos_ids,
        })
        vlm2_ms = (time.monotonic() - t_vlm2) * 1000.0

        kv_feed: dict[str, np.ndarray] = {}
        vlm3_ms = 0.0
        if self.vlm_mode == 3:
            assert self.g_vlm3 is not None
            t_vlm3 = time.monotonic()
            o3 = self.g_vlm3.run({
                "hidden_states": o2["hidden_states_out"],
                "attention_mask": prefix_att_4d,
                "position_ids": prefix_pos_ids,
            })
            vlm3_ms = (time.monotonic() - t_vlm3) * 1000.0
            for i in range(6):
                kv_feed[f"past_key_{i}"] = o1[f"past_key_{i}"]
                kv_feed[f"past_value_{i}"] = o1[f"past_value_{i}"]
            for i in range(6, 12):
                kv_feed[f"past_key_{i}"] = o2[f"past_key_{i}"]
                kv_feed[f"past_value_{i}"] = o2[f"past_value_{i}"]
            for i in range(12, NUM_LAYERS):
                kv_feed[f"past_key_{i}"] = o3[f"past_key_{i}"]
                kv_feed[f"past_value_{i}"] = o3[f"past_value_{i}"]
        else:
            for i in range(9):
                kv_feed[f"past_key_{i}"] = o1[f"past_key_{i}"]
                kv_feed[f"past_value_{i}"] = o1[f"past_value_{i}"]
            for i in range(9, NUM_LAYERS):
                kv_feed[f"past_key_{i}"] = o2[f"past_key_{i}"]
                kv_feed[f"past_value_{i}"] = o2[f"past_value_{i}"]

        prefix_len_valid = int(prefix_pad.sum())
        suffix_pad_2d = np.ones((1, HORIZON, HORIZON), dtype=np.float32)
        prefix_pad_2d = np.broadcast_to(prefix_pad[:, None, :], (1, HORIZON, PREFIX_LEN))
        full_att_2d = np.concatenate([prefix_pad_2d, suffix_pad_2d], axis=2)
        full_att_4d = np.where(full_att_2d[:, None, :, :] > 0.5, 0.0, -1e4).astype(np.float16)
        suffix_pos_ids = (prefix_len_valid + np.arange(HORIZON, dtype=np.int32))[None, :]

        t_exp0 = time.monotonic()
        x_t = self.rng.normal(size=(1, HORIZON, ACTION_DIM)).astype(np.float32)
        dt = np.float32(-1.0 / self.num_steps)
        t_val = 1.0
        for _ in range(self.num_steps):
            v_t = self.g_exp.run({
                "x_t": x_t.astype(np.float16),
                "timestep": np.array([t_val], dtype=np.float16),
                "attention_mask": full_att_4d,
                "position_ids": suffix_pos_ids,
                **kv_feed,
            })["v_t"].astype(np.float32)
            x_t = x_t + dt * v_t
            t_val += float(dt)
        exp_ms = (time.monotonic() - t_exp0) * 1000.0

        actions32 = x_t[0] * (self.act_std + 1e-6) + self.act_mean
        actions14 = np.ascontiguousarray(actions32[:, :PHYSICAL_ACTION_DIM], dtype=np.float32)
        infer_ms = (time.monotonic() - t0) * 1000.0
        logger.info(
            "QNN infer %.1fms (vis=%.1fms vlm1=%.1fms vlm2=%.1fms vlm3=%.1fms exp=%.1fms)",
            infer_ms, vis_ms, vlm1_ms, vlm2_ms, vlm3_ms, exp_ms,
        )
        return {
            "actions": actions14,
            "policy_timing": {
                "infer_ms": infer_ms,
                "vis_ms": vis_ms,
                "vlm1_ms": vlm1_ms,
                "vlm2_ms": vlm2_ms,
                "vlm3_ms": vlm3_ms,
                "exp_ms": exp_ms,
            },
        }


async def handle_ws(websocket, policy: Pi05OnnxPolicy) -> None:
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


async def serve(host: str, port: int, policy: Pi05OnnxPolicy) -> None:
    logger.info("Starting IQ9 websocket server on ws://%s:%d", host, port)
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
    parser = argparse.ArgumentParser(description="IQ9 pi05 ONNX/QNN policy server")
    parser.add_argument("--backend", choices=["qnn_bin", "onnx"], default="qnn_bin")
    parser.add_argument("--bin-dir", default=f"{base_dir}/qnn_v73_bins")
    parser.add_argument("--embed-path", default=f"{base_dir}/qnn_v73_bins/text_embedder_weight_fp16.npy")
    parser.add_argument("--model-dir", default=f"{base_dir}/onnx_models")
    parser.add_argument("--norm-stats", default=f"{base_dir}/norm_stats.json")
    parser.add_argument("--tokenizer", default=f"{base_dir}/paligemma_tokenizer.model")
    parser.add_argument("--cache-dir", default=f"{base_dir}/qnn_cache")
    parser.add_argument("--ep", choices=["qnn", "cpu"], default="qnn")
    parser.add_argument("--num-steps", type=int, default=10)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=16675)
    parser.add_argument(
        "--prompt",
        default="pick up the knife and the spoon, and place them into separate boxes",
    )
    parser.add_argument("--no-qrb-sdk", action="store_true", help="Disable QIR SDK qrb_inference_manager for vision_encoder")
    parser.add_argument("--no-warmup", action="store_true")
    args = parser.parse_args()

    if args.backend == "qnn_bin":
        policy: Any = Pi05QnnBinPolicy(
            bin_dir=args.bin_dir,
            embed_path=args.embed_path,
            norm_stats_path=args.norm_stats,
            tokenizer_path=args.tokenizer,
            default_prompt=args.prompt,
            num_steps=args.num_steps,
            use_qrb_sdk=not args.no_qrb_sdk,
        )
    else:
        policy = Pi05OnnxPolicy(
            model_dir=args.model_dir,
            norm_stats_path=args.norm_stats,
            tokenizer_path=args.tokenizer,
            default_prompt=args.prompt,
            ep_mode=args.ep,
            num_steps=args.num_steps,
            cache_dir=args.cache_dir if args.ep == "qnn" else None,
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
        logger.info(
            "Warmup done in %.1fms: actions shape=%s range=[%.3f, %.3f]",
            out["policy_timing"]["infer_ms"],
            out["actions"].shape,
            float(out["actions"].min()),
            float(out["actions"].max()),
        )

    asyncio.run(serve(args.host, args.port, policy))


if __name__ == "__main__":
    main()
