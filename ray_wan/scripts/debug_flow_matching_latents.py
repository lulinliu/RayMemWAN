from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch

from ray_wan.data.multiview_dataset import RayMultiViewDataConfig, RaySixCamDataset
from ray_wan.inference.teacher import _decode_targets
from ray_wan.models.plucker import compute_plucker_rays
from ray_wan.models.wan_vae import load_wan21_vae, normalize_rgb_for_wan_vae, precompute_blank_image_cond_latent
from ray_wan.models.wan22_backbone import load_wan22_expert
from ray_wan.models.wan22_lora import inject_lora_into_wan22_expert
from ray_wan.models.ray_wan_dit import RayWanDiT
from ray_wan.scripts.inference_10uuid_smoke import (
    VIEW_LABELS,
    _draw_label,
    _to_uint8,
    write_mp4_or_frames,
    write_png,
)
from ray_wan.training.checkpoint import load_checkpoint
from ray_wan.training.train_ray import CONFIGS


def _build_dataset(config_name: str, max_items: int | None) -> RaySixCamDataset:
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


def _stats(tensor: torch.Tensor) -> dict[str, Any]:
    x = tensor.detach().float().cpu()
    return {
        "shape": list(x.shape),
        "dtype": str(tensor.dtype),
        "min": float(x.min()),
        "max": float(x.max()),
        "mean": float(x.mean()),
        "std": float(x.std()),
    }


def _write_view_grid(path: Path, videos_vcthw: torch.Tensor, labels: list[str], fps: int) -> None:
    if videos_vcthw.ndim != 5:
        raise ValueError(f"expected videos shape (V, C, T, H, W), got {tuple(videos_vcthw.shape)}")
    frames = []
    for frame_idx in range(videos_vcthw.shape[2]):
        row = []
        for view_idx, label in enumerate(labels):
            row.append(_draw_label(_to_uint8(videos_vcthw[view_idx, :, frame_idx]), label))
        frames.append(torch.cat(row, dim=2))
    write_mp4_or_frames(path, torch.stack(frames, dim=0), fps=fps)
    write_png(path.with_suffix(".mid.png"), frames[len(frames) // 2])


def _load_low_dit(config_name: str, checkpoint_dir: Path, blank: torch.Tensor, device: torch.device) -> RayWanDiT:
    config = CONFIGS[config_name]
    payload = load_checkpoint(checkpoint_dir)
    low = load_wan22_expert(config.checkpoints.wan22_low_dir, dtype=torch.bfloat16, device=device)
    inject_lora_into_wan22_expert(low, rank=config.model.lora_rank, alpha=config.model.lora_alpha)
    dit = RayWanDiT(low, blank_image_cond_latent=blank).to(device=device, dtype=torch.bfloat16).eval()
    if "low_lora" not in payload:
        raise FileNotFoundError(f"expected low_lora in checkpoint {checkpoint_dir}")
    dit.load_state_dict(payload["low_lora"], strict=False)
    if "shared_modules" in payload:
        shared = torch.nn.ModuleDict(
            {
                "plucker_mlp": dit.plucker_mlp,
                "cam_id_embed": dit.cam_id_embed,
                "cross_view": dit.cross_view,
            }
        )
        shared.load_state_dict(payload["shared_modules"], strict=False)
    return dit


@torch.no_grad()
def _encode_all_views(vae: object, rgb: torch.Tensor, device: torch.device) -> torch.Tensor:
    z_views = []
    for view_idx in range(rgb.shape[0]):
        video = normalize_rgb_for_wan_vae(
            rgb[view_idx].permute(1, 0, 2, 3).contiguous().to(device),
            source_range="raw_0_255",
        )
        z_views.append(vae.encode([video])[0])
    return torch.stack(z_views, dim=0)


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="stage_a41_12h_warmup30_vdrop")
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dataset-idx", type=int, default=0)
    parser.add_argument("--sigmas", nargs="+", type=float, default=[0.1, 0.3, 0.5, 0.8])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=20260428)
    args = parser.parse_args()

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")

    torch.manual_seed(args.seed)
    config = CONFIGS[args.config]
    dataset = _build_dataset(args.config, max_items=None)
    sample = dataset[args.dataset_idx]
    uuid = str(sample["uuid"])
    out_dir = args.output_dir / uuid
    out_dir.mkdir(parents=True, exist_ok=True)

    vae = load_wan21_vae(config.checkpoints.vae_path, dtype=torch.bfloat16, device=device)
    rgb = sample["rgb"]
    z_all = _encode_all_views(vae, rgb, device)
    clean_decoded = torch.stack(vae.decode([item for item in z_all]), dim=0).detach().cpu()
    clean_vcthw = clean_decoded

    blank = precompute_blank_image_cond_latent(
        vae,
        output_size=config.data.output_size,
        clip_length=config.data.clip_length,
        device=device,
        dtype=torch.bfloat16,
    )
    dit = _load_low_dit(args.config, args.checkpoint_dir, blank, device)

    K_all = sample["K"].unsqueeze(0).to(device, dtype=torch.float32)
    E_all = sample["E"].unsqueeze(0).to(device, dtype=torch.float32)
    plucker = compute_plucker_rays(K_all, E_all, h_tok=z_all.shape[-2] // 2, w_tok=z_all.shape[-1] // 2)
    plucker = plucker[:, :, : z_all.shape[2]].to(dtype=z_all.dtype)
    view_ids = torch.arange(6, device=device)
    text_emb = sample["text_emb"].unsqueeze(0).to(device=device, dtype=torch.bfloat16)
    text_mask = sample["text_mask"].unsqueeze(0).to(device=device)

    z_batch = z_all.unsqueeze(0)
    eps = torch.randn_like(z_batch)
    eps[:, 0] = 0

    fps = int(config.data.target_fps)
    write_mp4_or_frames(out_dir / "front_raw.mp4", rgb[0], fps=fps)
    _write_view_grid(out_dir / "clean_gt_roundtrip_all_views.mp4", clean_vcthw, list(VIEW_LABELS), fps)

    stats: dict[str, Any] = {
        "uuid": uuid,
        "dataset_idx": args.dataset_idx,
        "checkpoint_dir": str(args.checkpoint_dir),
        "config": args.config,
        "rgb": _stats(rgb),
        "z_all": _stats(z_all),
        "clean_decoded": _stats(clean_decoded),
        "sigmas": {},
    }

    labels = [f"GT {label}" for label in VIEW_LABELS[1:]]
    for sigma_float in args.sigmas:
        sigma = torch.tensor([sigma_float], device=device, dtype=z_batch.dtype)
        sigma_b = sigma.view(1, 1, 1, 1, 1, 1)
        z_sigma = (1.0 - sigma_b) * z_batch + sigma_b * eps
        v_target = eps - z_batch
        z_sigma[:, 0] = z_batch[:, 0]
        v_target[:, 0] = 0

        noisy_decoded = _decode_targets(vae, z_sigma[0, 1:]).detach().cpu()
        v_hat = dit(z_sigma, sigma, text_emb, text_mask, plucker, view_ids)
        z0_from_target = z_sigma - sigma_b * v_target
        z0_hat = z_sigma - sigma_b * v_hat
        x0_target_err = (z0_from_target[:, 1:] - z_batch[:, 1:]).float().pow(2).mean().sqrt()
        v_mse = (v_hat[:, 1:] - v_target[:, 1:]).float().pow(2).mean()
        x0_mse = (z0_hat[:, 1:] - z_batch[:, 1:]).float().pow(2).mean()
        pred_x0_decoded = _decode_targets(vae, z0_hat[0, 1:]).detach().cpu()

        suffix = str(sigma_float).replace(".", "p")
        _write_view_grid(out_dir / f"noisy_sigma_{suffix}.mp4", noisy_decoded, [f"noisy {label}" for label in VIEW_LABELS[1:]], fps)
        _write_view_grid(out_dir / f"pred_x0_sigma_{suffix}.mp4", pred_x0_decoded, [f"x0hat {label}" for label in VIEW_LABELS[1:]], fps)
        _write_view_grid(out_dir / f"gt_targets_sigma_{suffix}.mp4", clean_vcthw[1:], labels, fps)

        stats["sigmas"][str(sigma_float)] = {
            "z_sigma": _stats(z_sigma),
            "v_target": _stats(v_target),
            "v_hat": _stats(v_hat),
            "z0_hat": _stats(z0_hat),
            "noisy_decoded": _stats(noisy_decoded),
            "pred_x0_decoded": _stats(pred_x0_decoded),
            "x0_from_target_rmse": float(x0_target_err.detach().cpu()),
            "v_mse": float(v_mse.detach().cpu()),
            "x0_mse": float(x0_mse.detach().cpu()),
        }

    if device.type == "cuda":
        stats["gpu_peak_memory_gb"] = torch.cuda.max_memory_allocated(device) / 1024**3
    (out_dir / "debug_stats.json").write_text(json.dumps(stats, indent=2, sort_keys=True) + "\n")
    print(json.dumps(stats, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
