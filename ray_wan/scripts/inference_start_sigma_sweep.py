from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

import torch

from ray_wan.inference.teacher import inference
from ray_wan.scripts.inference_10uuid_smoke import (
    _build_dataset,
    _load_bundle,
    _set_text_encoder,
    _write_mode_outputs,
    front_motion_score,
    write_mp4_or_frames,
)
from ray_wan.training.train_ray import CONFIGS


def _checkpoint_ready(checkpoint_dir: Path) -> bool:
    required = ("metadata.json", "low_lora.pt", "shared_modules.pt")
    return checkpoint_dir.is_dir() and all((checkpoint_dir / name).exists() for name in required)


def _sigma_label(value: float) -> str:
    return f"{value:.3f}".rstrip("0").rstrip(".").replace(".", "p")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--config", choices=sorted(CONFIGS), default="stage_a41_12h_warmup30_vdrop")
    parser.add_argument("--dataset-idx", type=int, default=0)
    parser.add_argument("--start-sigma", type=float, required=True)
    parser.add_argument("--num-steps", type=int, default=40)
    parser.add_argument("--guide-scale", type=float, default=3.5)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=20260428)
    args = parser.parse_args()

    if not _checkpoint_ready(args.checkpoint_dir):
        raise FileNotFoundError(f"checkpoint is not ready: {args.checkpoint_dir}")
    if not 0.0 <= args.start_sigma <= 1.0:
        raise ValueError(f"expected start_sigma in [0, 1], got {args.start_sigma}")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    config = CONFIGS[args.config]
    dataset = _build_dataset(args.config, max_items=None)
    sample = dataset[args.dataset_idx]
    uuid = str(sample["uuid"])
    sigma_label = _sigma_label(args.start_sigma)
    sample_dir = args.output_dir / f"sigma_{sigma_label}" / uuid
    sample_dir.mkdir(parents=True, exist_ok=True)

    bundle = _load_bundle(args.checkpoint_dir, args.config, device)
    _set_text_encoder(bundle, sample, device)

    front = sample["rgb"][0]
    gt_targets = sample["rgb"][1:]
    motion = front_motion_score(front)
    if motion <= 0.01:
        raise ValueError(f"front video appears frozen for uuid={uuid}; motion_score={motion:.6f}")

    front_device = front.to(device)
    K_all = sample["K"].to(device)
    E_all = sample["E"].to(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.time()
    pred = inference(
        front_device,
        K_all,
        E_all,
        uuid,
        bundle,
        num_steps=args.num_steps,
        guide_scale=args.guide_scale,
        start_sigma=args.start_sigma,
        use_high_expert=False,
    )
    elapsed = time.time() - started
    peak_gb = torch.cuda.max_memory_allocated(device) / 1024**3 if device.type == "cuda" else 0.0

    fps = int(config.data.target_fps)
    write_mp4_or_frames(sample_dir / "front_input.mp4", front, fps)
    for local_idx, label in enumerate(("cross_left", "cross_right", "rear_left", "rear_right", "rear_tele")):
        write_mp4_or_frames(sample_dir / f"gt_{label}.mp4", gt_targets[local_idx], fps)
    outputs = _write_mode_outputs(sample_dir, f"a1_start_sigma_{sigma_label}", front, gt_targets, pred, fps)

    metadata: dict[str, Any] = {
        "uuid": uuid,
        "dataset_idx": args.dataset_idx,
        "checkpoint_dir": str(args.checkpoint_dir),
        "config": args.config,
        "start_sigma": args.start_sigma,
        "num_steps": args.num_steps,
        "guide_scale": args.guide_scale,
        "use_high_expert": False,
        "front_motion_score": motion,
        "elapsed_sec": elapsed,
        "gpu_peak_memory_gb": peak_gb,
        "pred_shape": list(pred.shape),
        "outputs": outputs,
    }
    (sample_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    summary_path = args.output_dir / f"summary_sigma_{sigma_label}.json"
    summary_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    print(json.dumps(metadata, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
