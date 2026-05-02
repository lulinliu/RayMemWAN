from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import torch

from ray_wan.configs.smoke import SMOKE_CONFIG
from ray_wan.data.multiview_dataset import RayMultiViewDataConfig, RaySixCamDataset
from ray_wan.inference.teacher import RayWanInferenceBundle, inference
from ray_wan.models.ray_wan_dit import RayWanDiT
from ray_wan.models.wan22_backbone import load_wan22_expert
from ray_wan.models.wan22_lora import inject_lora_into_wan22_expert
from ray_wan.models.wan_vae import load_wan21_vae, precompute_blank_image_cond_latent
from ray_wan.training.checkpoint import load_checkpoint
from ray_wan.training.schedulers import FlowMatchScheduler


class CachedTextEncoder:
    def __init__(self, text_emb: torch.Tensor, text_mask: torch.Tensor, null_emb: torch.Tensor, null_mask: torch.Tensor) -> None:
        self.text_emb = text_emb
        self.text_mask = text_mask
        self.null_emb = null_emb
        self.null_mask = null_mask

    def encode_cached(self, prompt: str) -> tuple[torch.Tensor, torch.Tensor]:
        del prompt
        return self.text_emb, self.text_mask

    def null_cached(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.null_emb, self.null_mask


def _load_bundle(checkpoint_dir: Path, device: torch.device) -> RayWanInferenceBundle:
    config = SMOKE_CONFIG
    vae = load_wan21_vae(config.checkpoints.vae_path, dtype=torch.bfloat16, device=device)
    blank = precompute_blank_image_cond_latent(
        vae,
        output_size=config.data.output_size,
        clip_length=config.data.clip_length,
        device=device,
        dtype=torch.bfloat16,
    )
    payload = load_checkpoint(checkpoint_dir)

    low = load_wan22_expert(config.checkpoints.wan22_low_dir, dtype=torch.bfloat16, device=device)
    inject_lora_into_wan22_expert(low, rank=config.model.lora_rank, alpha=config.model.lora_alpha)
    low_dit = RayWanDiT(low, blank_image_cond_latent=blank).to(device=device, dtype=torch.bfloat16).eval()
    if "low_lora" not in payload:
        raise FileNotFoundError(f"expected low_lora.pt in {checkpoint_dir}")
    low_dit.load_state_dict(payload["low_lora"], strict=False)
    if "shared_modules" in payload:
        shared = torch.nn.ModuleDict({
            "plucker_mlp": low_dit.plucker_mlp,
            "cam_id_embed": low_dit.cam_id_embed,
            "cross_view": low_dit.cross_view,
        })
        shared.load_state_dict(payload["shared_modules"], strict=False)

    high = load_wan22_expert(config.checkpoints.wan22_high_dir, dtype=torch.bfloat16, device=device)
    inject_lora_into_wan22_expert(high, rank=config.model.lora_rank, alpha=config.model.lora_alpha)
    high_dit = RayWanDiT(high, blank_image_cond_latent=blank).to(device=device, dtype=torch.bfloat16).eval()
    if "shared_modules" in payload:
        shared = torch.nn.ModuleDict({
            "plucker_mlp": high_dit.plucker_mlp,
            "cam_id_embed": high_dit.cam_id_embed,
            "cross_view": high_dit.cross_view,
        })
        shared.load_state_dict(payload["shared_modules"], strict=False)

    return RayWanInferenceBundle(
        vae=vae,
        low_dit=low_dit,
        high_dit=high_dit,
        text_encoder=CachedTextEncoder(
            text_emb=torch.empty(0),
            text_mask=torch.empty(0, dtype=torch.bool),
            null_emb=torch.empty(0),
            null_mask=torch.empty(0, dtype=torch.bool),
        ),
        scheduler=FlowMatchScheduler(),
    )


def _load_sample() -> dict[str, torch.Tensor | str]:
    data_cfg = replace(
        SMOKE_CONFIG.data,
        max_items=1,
        text_drop_prob=0.0,
        num_workers=0,
    )
    dataset = RaySixCamDataset(
        RayMultiViewDataConfig(
            data_root=data_cfg.data_root,
            text_emb_cache_root=data_cfg.text_emb_cache_root,
            uuid_allowlist_json=data_cfg.uuid_allowlist_json,
            clip_length=data_cfg.clip_length,
            output_size=data_cfg.output_size,
            target_fps=data_cfg.target_fps,
            clip_anchor_seconds=data_cfg.clip_anchor_seconds,
            clip_jitter_seconds=data_cfg.clip_jitter_seconds,
            use_undistorted_simplecalib=data_cfg.use_undistorted_simplecalib,
            use_offline_extrinsics=data_cfg.use_offline_extrinsics,
            text_drop_prob=data_cfg.text_drop_prob,
            max_items=data_cfg.max_items,
            num_workers=data_cfg.num_workers,
        )
    )
    return dataset[0]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--num-steps", type=int, default=2)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    device = torch.device(args.device)
    sample = _load_sample()
    bundle = _load_bundle(args.checkpoint_dir, device)
    bundle.text_encoder = CachedTextEncoder(
        text_emb=sample["text_emb"].unsqueeze(0).to(torch.bfloat16),
        text_mask=sample["text_mask"].unsqueeze(0),
        null_emb=sample["text_emb"].unsqueeze(0).to(torch.bfloat16) * 0.0,
        null_mask=sample["text_mask"].unsqueeze(0),
    )
    front_rgb = sample["rgb"][0].to(device)
    K_all = sample["K"].to(device)
    E_all = sample["E"].to(device)
    out = inference(front_rgb, K_all, E_all, str(sample["uuid"]), bundle, num_steps=args.num_steps, guide_scale=3.5)
    if out.shape[0] != 5:
        raise ValueError(f"expected 5 target videos, got output shape {tuple(out.shape)}")
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps({"shape": list(out.shape), "front_preserved": bundle.last_front_preserved}, indent=2))


if __name__ == "__main__":
    main()
