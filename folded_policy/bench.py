#!/usr/bin/env python3
"""Run fixed observations in-process and save board timings and action chunks."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

DEFAULT_ROOT = Path.home() / "pi05_iq9"
DEFAULT_DSP = Path("/usr/share/qcom/sa8775p/Qualcomm/SA8775P-RIDE/dsp")


def read_observation(path):
    with np.load(path, allow_pickle=False) as data:
        left, right = np.split(data["observation.state"], 2)
        return {
            "observation_front_image": data["observation.images.front"],
            "observation_left_wrist_image": data["observation.images.left_wrist"],
            "observation_right_wrist_image": data["observation.images.right_wrist"],
            "observation_joint_position_left": left,
            "observation_joint_position_right": right,
            "prompt": str(data["prompt"].item()),
        }


def percentiles(values):
    return {name: float(np.percentile(values, p)) for name, p in (("p50", 50), ("p95", 95))}


def temperatures():
    return {
        zone.name: {"type": (zone / "type").read_text().strip(), "raw": int((zone / "temp").read_text())}
        for zone in sorted(Path("/sys/class/thermal").glob("thermal_zone*"))
        if os.access(zone / "temp", os.R_OK)
    }


def load_policy(args):
    if args.backend == "baseline":
        sys.path.insert(0, str(args.board_root / "runtime"))
        from qnn_policy import Pi05QnnBinPolicy

        bins = args.model / "qnn_v73_bins"
        return Pi05QnnBinPolicy(
            bin_dir=str(bins),
            embed_path=str(bins / "text_embedder_weight_fp16.npy"),
            norm_stats_path=str(args.model / "norm_stats.json"),
            tokenizer_path=str(args.model / "paligemma_tokenizer.model"),
            default_prompt="",
            num_steps=args.steps,
            use_qrb_sdk=False,
        )
    from runtime.folded_policy import FoldedPolicy

    return FoldedPolicy(args.model)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--board-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--backend", choices=("baseline", "folded"), default="baseline")
    parser.add_argument("--samples", nargs="+", type=Path, required=True)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.repeat < 1 or args.warmup < 0 or args.steps < 1:
        parser.error("repeat and steps must be positive and warmup cannot be negative")
    if args.backend == "folded" and args.steps != 10:
        parser.error("folded expert uses a fixed Euler step of 0.1")
    if args.model is None:
        if args.backend != "baseline":
            parser.error("--model is required for folded")
        args.model = args.board_root / "models/pi05_knife_spoon"

    os.environ.setdefault(
        "ADSP_LIBRARY_PATH",
        f"{DEFAULT_DSP / 'cdsp'};{DEFAULT_DSP / 'cdsp1'};/usr/lib/rfsa/adsp;/dsp",
    )
    samples = [(path, read_observation(path)) for path in args.samples]
    thermal_before = temperatures()
    started = time.perf_counter()
    policy = load_policy(args)
    load_ms = (time.perf_counter() - started) * 1000
    rows, actions = [], []
    try:
        for index in range(args.warmup + args.repeat * len(samples)):
            warmup = index < args.warmup
            sample_index = 0 if warmup else (index - args.warmup) % len(samples)
            path, obs = samples[sample_index]
            policy.rng = np.random.default_rng(20261222 + sample_index)
            start = time.perf_counter()
            result = policy.infer(obs)
            wall_ms = (time.perf_counter() - start) * 1000
            action = np.asarray(result["actions"], dtype=np.float32)
            if action.shape != (50, 14) or not np.isfinite(action).all():
                raise ValueError(f"invalid actions for {path}: {action.shape}")
            rows.append({
                "sample": path.name, "sample_index": sample_index, "warmup": warmup,
                "wall_ms": wall_ms, **result["policy_timing"],
            })
            actions.append(action.copy())
            print(json.dumps(rows[-1]), flush=True)
    finally:
        policy.close()

    warm = [row for row in rows if not row["warmup"]]
    report = {
        "backend": args.backend, "model": str(args.model.resolve()), "steps": args.steps,
        "iterations": len(warm), "load_ms": load_ms, "first_request_ms": rows[0]["wall_ms"],
        "temperature_before": thermal_before, "temperature_after": temperatures(),
        "samples": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path, _ in samples},
        "timing_ms": {key: percentiles([row[key] for row in warm]) for key in warm[0] if key.endswith("_ms")},
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    np.save(args.output.with_suffix(".npy"), np.stack(actions), allow_pickle=False)


if __name__ == "__main__":
    main()
