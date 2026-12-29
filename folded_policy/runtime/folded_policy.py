"""IQ9 in-process policy for the folded QAIRT Pi0.5 graphs."""
import ctypes
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from .host_tensors import build_host_tensors

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PACKAGE_ROOT.parent
for _p in (REPO_ROOT / "runtime", PACKAGE_ROOT / "baseline"):
    if _p.is_dir():
        sys.path.insert(0, str(_p))
        break
from qnn_policy import PaligemmaPi05Tokenizer, QNN_DTYPE_MAP, QnnGraphRunner, preprocess_image

QNN_DTYPE_MAP.update({
    0x0308: np.dtype(np.int8),
    0x0316: np.dtype(np.int16),
    0x0408: np.dtype(np.uint8),
    0x0416: np.dtype(np.uint16),
    0x0108: np.dtype(np.uint8),
    0x0116: np.dtype(np.uint16),
})


class Tokenizer(PaligemmaPi05Tokenizer):
    def tokenize(self, prompt, state):
        prompt = prompt.strip().replace("_", " ").replace("\n", " ")
        indices = np.digitize(state, bins=np.linspace(-1.0, 1.0, 257)[:-1]) - 1
        state_text = " ".join(map(str, indices))
        ids = self._sp.encode(f"Task: {prompt}, State: {state_text};\nAction: ", add_bos=True)
        ids = ids[:self._max_len]
        tokens = np.zeros((1, self._max_len), dtype=np.int32)
        mask = np.zeros(tokens.shape, dtype=bool)
        tokens[0, :len(ids)] = ids
        mask[0, :len(ids)] = True
        return tokens, mask


def tensor_specs(info, key):
    return {item["info"]["name"]: item["info"] for item in info[key]}


def scale_offset(spec):
    data_type = spec["dataType"]
    if "FIXED_POINT" not in data_type:
        return None
    quant = spec["quantizeParams"]
    if quant["quantizationEncoding"] != "QNN_QUANTIZATION_ENCODING_SCALE_OFFSET":
        raise ValueError(f"unsupported I/O encoding for {spec['name']}: {quant}")
    value = quant["scaleOffset"]
    scale, offset = float(value["scale"]), int(value["offset"])
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError(f"invalid scale for {spec['name']}: {scale}")
    return scale, offset


class Graph(QnnGraphRunner):
    def __init__(self, lib, state, models, name):
        metadata = models / f"{name}_binary_info.json"
        info = json.loads(metadata.read_text())["info"]["graphs"][0]["info"]
        super().__init__(lib, state, models / f"{name}.serialized.bin", metadata)
        self.input_specs = tensor_specs(info, "graphInputs")
        self.output_specs = tensor_specs(info, "graphOutputs")
        self.input_types = {spec.name: spec.dtype for spec in self.inputs}
        self.input_quant = {key: scale_offset(spec) for key, spec in self.input_specs.items()}
        self.output_quant = {key: scale_offset(spec) for key, spec in self.output_specs.items()}

    def encode(self, name, array):
        dtype = self.input_types[name]
        quant = self.input_quant[name]
        if quant is None:
            return np.ascontiguousarray(array, dtype=dtype)
        scale, offset = quant
        limits = np.iinfo(dtype)
        return np.clip(np.rint(array / scale) - offset, limits.min, limits.max).astype(dtype)

    def decode(self, name, array):
        quant = self.output_quant[name]
        value = array.astype(np.float32)
        if quant is None:
            return value
        scale, offset = quant
        return (value + offset) * scale

    def run_inputs(self, feed, native=None):
        encoded = {name: self.encode(name, array) for name, array in feed.items()}
        if native:
            encoded.update(native)
        return self.run(encoded)


def open_runner(library):
    lib = ctypes.CDLL(str(library))
    char, ptr, integer = ctypes.c_char_p, ctypes.c_void_p, ctypes.c_int
    size = ctypes.POINTER(ctypes.c_uint64)
    functions = {
        "init": ([char, char], ptr),
        "load_context": ([ptr, char], ptr),
        "get_num_inputs": ([ptr], integer),
        "get_num_outputs": ([ptr], integer),
        "get_input_info": ([ptr, integer, ctypes.POINTER(char), ctypes.POINTER(integer), size], integer),
        "get_output_info": ([ptr, integer, ctypes.POINTER(char), ctypes.POINTER(integer), size], integer),
        "execute": ([ptr, ptr, ctypes.POINTER(ptr), ctypes.POINTER(ptr)], integer),
        "destroy": ([ptr], None),
    }
    for name, (args, result) in functions.items():
        fun = getattr(lib, f"qnn_runner_{name}")
        fun.argtypes, fun.restype = args, result
    return lib


class FoldedPolicy:
    def __init__(self, models):
        models = Path(models)
        runtime = json.loads((models / "runtime_config.json").read_text())
        if runtime["graph_profile"] != "tutorial03_folded":
            raise ValueError("expected tutorial03_folded graphs")
        stats = json.loads((models / "norm_stats.json").read_text())["norm_stats"]
        self.state_mean, self.state_std = self._moments(stats["state"])
        self.action_mean, self.action_std = self._moments(stats["actions"])
        self.tokenizer = Tokenizer(str(models / "paligemma_tokenizer.model"), max_len=200)
        self.rng = np.random.default_rng()
        self.default_prompt = "pick up knife and spoon and put them into different boxes"
        self.parts = runtime["backbone_parts"]
        self.embedding = np.load(models / "prefix_embedding_fp16.npy", mmap_mode="r")
        runner_so = REPO_ROOT / "runtime/lib/libqnn_runner.so"
        if not runner_so.is_file():
            runner_so = PACKAGE_ROOT / "baseline/libqnn_runner.so"
        self._lib = open_runner(runner_so)
        self._state = self._lib.qnn_runner_init(b"/usr/lib/libQnnHtp.so", b"/usr/lib/libQnnSystem.so")
        if not self._state:
            raise RuntimeError("QNN HTP initialization failed")
        try:
            self.vision = Graph(self._lib, self._state, models, "vision_encoder")
            self.backbone = [Graph(self._lib, self._state, models, part["name"]) for part in self.parts]
            self.expert = Graph(self._lib, self._state, models, "action_expert_per")
            self.kv_names = {
                f"{target}_cache_l{layer}": f"{source}_cache_l{layer}"
                for layer in range(18) for source, target in (("k", "key"), ("v", "value"))
            }
            backbone_outputs = {
                name: spec for graph in self.backbone for name, spec in graph.output_specs.items()
            }
            for expert_key, backbone_key in self.kv_names.items():
                self._require_native(backbone_outputs[backbone_key], self.expert.input_specs[expert_key])
            for part, graph, next_part, next_graph in zip(
                self.parts, self.backbone, self.parts[1:], self.backbone[1:]
            ):
                self._require_native(graph.output_specs[part["output"]], next_graph.input_specs[next_part["input"]])
        except BaseException:
            self.close()
            raise

    @staticmethod
    def _require_native(a, b):
        keys = ("dataType", "dimensions", "quantizeParams")
        if any(a[key] != b[key] for key in keys):
            raise ValueError(f"native interface mismatch: {a['name']} / {b['name']}")

    @staticmethod
    def _moments(stats):
        return np.asarray(stats["mean"], dtype=np.float32), np.asarray(stats["std"], dtype=np.float32)

    def close(self):
        if self._state:
            self._lib.qnn_runner_destroy(self._state)
            self._state = None

    def infer(self, observation):
        start = perf_counter()
        state = np.zeros(32, dtype=np.float32)
        state[:7] = observation["observation_joint_position_left"]
        state[7:14] = observation["observation_joint_position_right"]
        state = (state - self.state_mean) / (self.state_std + 1e-6)
        tokens, mask = self.tokenizer.tokenize(observation.get("prompt") or self.default_prompt, state)
        host = build_host_tensors(mask)

        vision_start = perf_counter()
        embeddings = []
        for camera in ("front", "left_wrist", "right_wrist"):
            image = preprocess_image(observation[f"observation_{camera}_image"])
            embedding = self.vision.run_inputs({"img1": image})["img_emb1"]
            embeddings.append(self.vision.decode("img_emb1", embedding))
        vision_ms = (perf_counter() - vision_start) * 1000

        backbone_start = perf_counter()
        prefix = np.concatenate([*embeddings, self.embedding[tokens].astype(np.float32)], axis=1)
        part_inputs = {
            "rope_sin": host["prefix_sin"], "rope_cos": host["prefix_cos"],
            "prefix_att_2d": host["prefix_att_2d"],
        }
        first_input = self.parts[0]["input"]
        hidden = self.backbone[0].encode(first_input, prefix.reshape(1, 121, 8, 2048))
        kv = {}
        for part, graph in zip(self.parts, self.backbone, strict=True):
            output = graph.run_inputs(part_inputs, native={part["input"]: hidden})
            kv.update(output)
            if part["output"] is not None:
                hidden = output[part["output"]]
        native_kv = {dst: kv[src] for dst, src in self.kv_names.items()}
        backbone_ms = (perf_counter() - backbone_start) * 1000

        expert_start = perf_counter()
        x = self.rng.normal(size=(1, 50, 32)).astype(np.float32)
        feed = {
            "full_att_4d": self.expert.encode("full_att_4d", host["full_att_4d"]),
            "rope_emb_sin": self.expert.encode("rope_emb_sin", host["suffix_sin"]),
            "rope_emb_cos": self.expert.encode("rope_emb_cos", host["suffix_cos"]),
            **native_kv,
        }
        for step in range(10):
            feed["x_t"] = self.expert.encode("x_t", x)
            feed["time_step"] = self.expert.encode("time_step", np.array([1 - step / 10], dtype=np.float32))
            x = self.expert.decode("action_emb", self.expert.run(feed)["action_emb"])
        expert_ms = (perf_counter() - expert_start) * 1000

        actions = x[0, :, :14] * (self.action_std[:14] + 1e-6) + self.action_mean[:14]
        return {
            "actions": actions,
            "policy_timing": {
                "infer_ms": (perf_counter() - start) * 1000, "vis_ms": vision_ms,
                "backbone_ms": backbone_ms, "exp_ms": expert_ms,
            },
        }
