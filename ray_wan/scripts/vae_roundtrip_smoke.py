from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import torch

from ray_wan.data.multiview_dataset import RayMultiViewDataConfig, RaySixCamDataset
from ray_wan.models.wan_vae import load_wan21_vae, normalize_rgb_for_wan_vae
from ray_wan.scripts.inference_10uuid_smoke import write_mp4_or_frames
from ray_wan.training.train_ray import CONFIGS


def _build_dataset(config_name: str, max_items: int) -> RaySixCamDataset:
    config = CONFIGS[config_name]
    data = replace(config.data, max_items=max_items, text_drop_prob=0.0)
    return RaySixCamDataset(
        RayMultiViewDataConfig(
            data_root=data.data_root,
            text_emb_cache_root=data.text_emb_cache_root,
            uuid_allowlist_json=data.uuid_allowlist_json,
            clip_length=data.clip_length,
            output_size=data.output_size,
            target_fps=data.target_fps,
            clip_anchor_seconds=data.clip_anchor_seconds,
            clip_jitter_seconds=data.clip_jitter_seconds,
            use_undistorted_simplecalib=data.use_undistorted_simplecalib,
            use_offline_extrinsics=data.use_offline_extrinsics,
            text_drop_prob=data.text_drop_prob,
            max_items=data.max_items,
            num_workers=0,
        )
    )


def _stats(tensor: torch.Tensor) -> dict[str, float | list[int] | str]:
    x = tensor.detach().float().cpu()
    return {
        "shape": list(x.shape),
        "dtype": str(tensor.dtype),
        "min": float(x.min()),
        "max": float(x.max()),
        "mean": float(x.mean()),
        "std": float(x.std()),
    }


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="stage_a41_12h_warmup30_vdrop")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/vae_roundtrip_smoke"))
    parser.add_argument("--max-items", type=int, default=1)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("vae_roundtrip_smoke requires one CUDA GPU")
    device = torch.device("cuda")
    config = CONFIGS[args.config]
    dataset = _build_dataset(args.config, args.max_items)
    sample = dataset[0]
    uuid = sample["uuid"]
    front_raw = sample["rgb"][0]
    front_norm = normalize_rgb_for_wan_vae(front_raw.permute(1, 0, 2, 3).contiguous(), source_range="raw_0_255")

    vae = load_wan21_vae(config.checkpoints.vae_path, dtype=torch.bfloat16, device=device)
    latent = vae.encode([front_norm.to(device)])[0]
    decoded = vae.decode([latent])[0].detach().cpu()

    out_dir = args.output_dir / uuid
    out_dir.mkdir(parents=True, exist_ok=True)
    fps = int(config.data.target_fps)
    write_mp4_or_frames(out_dir / "front_raw.mp4", front_raw, fps=fps)
    write_mp4_or_frames(out_dir / "front_roundtrip.mp4", decoded.permute(1, 0, 2, 3).contiguous(), fps=fps)

    stats = {
        "uuid": uuid,
        "config": args.config,
        "front_raw": _stats(front_raw),
        "front_norm": _stats(front_norm),
        "latent": _stats(latent),
        "decoded": _stats(decoded),
        "output_dir": str(out_dir),
    }
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2, sort_keys=True) + "\n")
    print(json.dumps(stats, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
