from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

import torch

from ray_wan.configs.stage_a41_p4 import STAGE_A41_P4_CONFIG
from ray_wan.data.multiview_dataset import RayMultiViewDataConfig, RaySixCamDataset
from ray_wan.data.rig_parquet import SENSOR_ORDER
from ray_wan.data.text_emb_cache import load_text_embedding
from ray_wan.data.transforms import se3_log_rotation_angle
from ray_wan.inference.teacher_p4 import RayWanP4InferenceBundle, inference_p4
from ray_wan.inference.teacher_p3 import encode_target_first_frame_latents, validate_p3_target_views
from ray_wan.models.ray_wan_dit_p3 import RayWanDiTP3
from ray_wan.models.wan22_backbone import load_wan22_expert
from ray_wan.models.wan22_lora import inject_lora_into_wan22_expert
from ray_wan.models.wan_vae import load_wan21_vae, precompute_blank_image_cond_latent
from ray_wan.scripts.inference_p3_smoke import (
    CachedTextEncoder,
    _jsonable,
    _load_one_sample,
    _make_comparison_grid,
    _write_mp4,
)
from ray_wan.training.checkpoint import load_checkpoint
from ray_wan.training.schedulers import FlowMatchScheduler


CONFIGS = {"stage_a41_p4": STAGE_A41_P4_CONFIG}


def _build_dataset(config_name: str) -> RaySixCamDataset:
    config = CONFIGS[config_name]
    data_cfg = config.data
    return RaySixCamDataset(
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
            text_drop_prob=0.0,
            max_items=None,
            num_workers=0,
            include_p4_front_pose=True,
        )
    )


def _p4_shared_modules(dit: RayWanDiTP3) -> torch.nn.ModuleDict:
    return torch.nn.ModuleDict(
        {
            "plucker_mlp": dit.plucker_mlp,
            "cam_id_embed": dit.cam_id_embed,
            "role_embed": dit.role_embed,
            "cross_view": dit.cross_view,
        }
    )


def _build_p4_dit(
    expert_dir: Path,
    checkpoint_state: dict[str, torch.Tensor] | None,
    shared_state: dict[str, torch.Tensor] | None,
    config_name: str,
    device: torch.device,
) -> tuple[RayWanDiTP3, dict[str, Any]]:
    config = CONFIGS[config_name]
    expert = load_wan22_expert(expert_dir, dtype=torch.bfloat16, device=device)
    inject_lora_into_wan22_expert(expert, rank=config.model.lora_rank, alpha=config.model.lora_alpha)
    vae = load_wan21_vae(config.checkpoints.vae_path, dtype=torch.bfloat16, device=device)
    blank = precompute_blank_image_cond_latent(
        vae,
        output_size=config.data.output_size,
        clip_length=config.data.clip_length,
        device=device,
        dtype=torch.bfloat16,
    )
    if hasattr(vae, "model"):
        vae.model.to("cpu")
    if device.type == "cuda":
        torch.cuda.empty_cache()

    dit = RayWanDiTP3(
        expert,
        blank_image_cond_latent=blank,
        dim_attn=config.model.cross_view_dim_attn,
        heads=config.model.cross_view_heads,
        cross_view_blocks=config.model.cross_view_blocks,
    ).to(device=device, dtype=torch.bfloat16)
    if checkpoint_state is None:
        missing: list[str] = []
        unexpected: list[str] = []
        lora_source = "frozen_base"
    else:
        missing_keys, unexpected_keys = dit.load_state_dict(checkpoint_state, strict=False)
        missing = list(missing_keys)
        unexpected = list(unexpected_keys)
        lora_source = "checkpoint_lora"
    shared_missing: list[str] = []
    shared_unexpected: list[str] = []
    if shared_state is not None:
        shared_missing, shared_unexpected = _p4_shared_modules(dit).load_state_dict(shared_state, strict=False)
    dit.eval().requires_grad_(False)
    return dit, {
        "lora_source": lora_source,
        "missing_lora_keys": missing,
        "unexpected_lora_keys": unexpected,
        "missing_shared_keys": list(shared_missing),
        "unexpected_shared_keys": list(shared_unexpected),
    }


def _load_bundle(
    checkpoint_dir: Path,
    config_name: str,
    sample: dict[str, Any],
    device: torch.device,
    *,
    use_frozen_high_base: bool = False,
) -> tuple[RayWanP4InferenceBundle, dict[str, Any]]:
    config = CONFIGS[config_name]
    payload = load_checkpoint(checkpoint_dir)
    if "low_lora" not in payload:
        raise FileNotFoundError(f"expected low_lora.pt in P4 checkpoint: {checkpoint_dir}")

    low_dit, low_load_info = _build_p4_dit(
        config.checkpoints.wan22_low_dir,
        payload["low_lora"],
        payload.get("shared_modules"),
        config_name,
        device,
    )
    high_dit = None
    high_load_info: dict[str, Any] | None = None
    high_source = "none"
    if "high_lora" in payload:
        high_dit, high_load_info = _build_p4_dit(
            config.checkpoints.wan22_high_dir,
            payload["high_lora"],
            payload.get("shared_modules"),
            config_name,
            device,
        )
        high_source = "checkpoint_lora"
    elif use_frozen_high_base:
        high_dit, high_load_info = _build_p4_dit(
            config.checkpoints.wan22_high_dir,
            None,
            payload.get("shared_modules"),
            config_name,
            device,
        )
        high_source = "frozen_high_base"

    vae = load_wan21_vae(config.checkpoints.vae_path, dtype=torch.bfloat16, device=device)
    null_emb, null_mask = load_text_embedding(config.data.text_emb_cache_root, "null")
    text_encoder = CachedTextEncoder(
        text_emb=sample["text_emb"].unsqueeze(0).to(device=device, dtype=torch.bfloat16),
        text_mask=sample["text_mask"].unsqueeze(0).to(device=device),
        null_emb=null_emb.unsqueeze(0).to(device=device, dtype=torch.bfloat16),
        null_mask=null_mask.unsqueeze(0).to(device=device),
    )
    bundle = RayWanP4InferenceBundle(
        vae=vae,
        low_dit=low_dit,
        high_dit=high_dit,
        text_encoder=text_encoder,
        scheduler=FlowMatchScheduler(),
    )
    return bundle, {
        "checkpoint_metadata": payload.get("metadata", {}),
        "has_low_lora": True,
        "has_high_lora": "high_lora" in payload,
        "has_shared_modules": "shared_modules" in payload,
        "use_frozen_high_base_requested": use_frozen_high_base,
        "high_source": high_source,
        "low_load_info": low_load_info,
        "high_load_info": high_load_info,
    }


def _ensure_no_requested_outputs(output_dir: Path, target_views: list[int]) -> None:
    requested = [
        output_dir / "front_input.mp4",
        output_dir / "comparison_grid.mp4",
        output_dir / "config_used.json",
        output_dir / "summary.json",
        *[output_dir / f"gt_view_{view_id}.mp4" for view_id in target_views],
        *[output_dir / f"pred_view_{view_id}.mp4" for view_id in target_views],
    ]
    existing = [str(path) for path in requested if path.exists()]
    if existing:
        raise FileExistsError("refusing to overwrite existing P4 smoke outputs: " + ", ".join(existing))


def _front_pose_summary(T_anchor_front: torch.Tensor) -> dict[str, float]:
    T = T_anchor_front.detach().float().cpu()
    trans = T[:, :3, 3].norm(dim=-1)
    angles = se3_log_rotation_angle(T)
    jumps = (T[1:, :3, 3] - T[:-1, :3, 3]).norm(dim=-1) if T.shape[0] > 1 else torch.zeros(1)
    return {
        "T_anchor_front_translation_norm_min": float(trans.min().item()),
        "T_anchor_front_translation_norm_max": float(trans.max().item()),
        "T_anchor_front_rotation_angle_min": float(angles.min().item()),
        "T_anchor_front_rotation_angle_max": float(angles.max().item()),
        "T_anchor_front_frame_to_frame_jump_max": float(jumps.max().item()),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", choices=sorted(CONFIGS), default="stage_a41_p4")
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--uuid", type=str, default=None)
    parser.add_argument("--target-views", nargs=3, type=int, default=[1, 3, 5])
    parser.add_argument("--trajectory-source", choices=("dataset", "identity", "planner"), default="dataset")
    parser.add_argument("--num-steps", type=int, default=10)
    parser.add_argument("--start-sigma", type=float, default=0.9)
    parser.add_argument("--guide-scale", type=float, default=3.5)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=20260429)
    parser.add_argument(
        "--use-frozen-high-base",
        action="store_true",
        help="Use the original frozen high expert for sigma above the MoE boundary when no high_lora checkpoint is present.",
    )
    parser.add_argument(
        "--condition-target-first-frame",
        action="store_true",
        help="Clamp each target view's first latent frame to that view's GT first-frame condition during denoising.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.trajectory_source != "dataset":
        raise NotImplementedError(f"trajectory source {args.trajectory_source!r} is not implemented")
    target_views = validate_p3_target_views(args.target_views)
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    _ensure_no_requested_outputs(output_dir, target_views)
    device = torch.device(args.device)
    dataset = _build_dataset(args.config)
    dataset_idx, sample, motion = _load_one_sample(dataset, args.uuid)
    uuid = str(sample["uuid"])

    config = CONFIGS[args.config]
    config_used = {
        "args": _jsonable(vars(args)),
        "config_name": args.config,
        "config": _jsonable(config),
        "selected_dataset_idx": dataset_idx,
        "selected_uuid": uuid,
        "target_views": target_views,
        "sensors": SENSOR_ORDER,
    }
    (output_dir / "config_used.json").write_text(json.dumps(config_used, indent=2, sort_keys=True))

    bundle, load_info = _load_bundle(
        args.checkpoint_dir,
        args.config,
        sample,
        device,
        use_frozen_high_base=args.use_frozen_high_base,
    )
    front = sample["rgb"][0]
    gt_targets = sample["rgb"][target_views]
    K_all = sample["K"].to(device=device)
    E_all = sample["E"].to(device=device)
    T_anchor_front = sample["T_anchor_front"].to(device=device)
    target_first_latents = (
        encode_target_first_frame_latents(bundle.vae, gt_targets.to(device=device))
        if args.condition_target_first_frame
        else None
    )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.time()
    pred = inference_p4(
        front.to(device),
        K_all,
        E_all,
        T_anchor_front,
        uuid,
        target_views,
        bundle,
        num_steps=args.num_steps,
        guide_scale=args.guide_scale,
        start_sigma=args.start_sigma,
        high_switch_sigma=config.model.moe_boundary_sigma,
        use_high_expert=bundle.high_dit is not None,
        target_first_latents=target_first_latents,
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed_sec = time.time() - started
    peak_gb = torch.cuda.max_memory_allocated(device) / 1024**3 if device.type == "cuda" else 0.0

    pred_tchw = pred.detach().cpu().permute(0, 2, 1, 3, 4).contiguous()
    fps = config.data.target_fps
    video_outputs: dict[str, Any] = {
        "front_input": _write_mp4(output_dir / "front_input.mp4", front, fps),
        "gt": {},
        "pred": {},
    }
    for local_idx, view_id in enumerate(target_views):
        video_outputs["gt"][str(view_id)] = _write_mp4(output_dir / f"gt_view_{view_id}.mp4", gt_targets[local_idx], fps)
        video_outputs["pred"][str(view_id)] = _write_mp4(output_dir / f"pred_view_{view_id}.mp4", pred_tchw[local_idx], fps)
    grid = _make_comparison_grid(front, gt_targets, pred_tchw, target_views)
    video_outputs["comparison_grid"] = _write_mp4(output_dir / "comparison_grid.mp4", grid, fps)

    summary = {
        "uuid": uuid,
        "dataset_idx": dataset_idx,
        "checkpoint_dir": str(args.checkpoint_dir),
        "config": args.config,
        "target_views": target_views,
        "stream_view_ids": [0, *target_views],
        "stream_role_ids": [0, 1, 1, 1],
        "trajectory_source": args.trajectory_source,
        "num_steps": args.num_steps,
        "start_sigma": args.start_sigma,
        "guide_scale": args.guide_scale,
        "condition_target_first_frame": args.condition_target_first_frame,
        "target_first_latent_condition_shape": list(target_first_latents.shape) if target_first_latents is not None else None,
        "use_frozen_high_base": args.use_frozen_high_base,
        "high_p4_checkpoint_available": load_info["has_high_lora"],
        "high_p4_checkpoint_missing": not load_info["has_high_lora"],
        "high_p4_expert_available": bundle.high_dit is not None,
        "high_p4_frozen_base_used": load_info["high_source"] == "frozen_high_base",
        "full_sigma_mode": load_info["high_source"] if args.start_sigma >= 1.0 else "low_sigma_only",
        "full_sigma_quality_validated": bool(bundle.high_dit is not None and args.start_sigma >= 1.0),
        "front_motion_score": motion,
        "front_preserved": bundle.last_front_preserved,
        "pred_shape": list(pred.shape),
        "elapsed_sec": elapsed_sec,
        "gpu_peak_memory_gb": peak_gb,
        "load_info": load_info,
        "outputs": video_outputs,
    }
    summary.update(_front_pose_summary(sample["T_anchor_front"]))
    if bundle.high_dit is None:
        summary["warning"] = "low-only P4 inference was used; full sigma=1.0 quality is not validated"
    elif load_info["high_source"] == "frozen_high_base":
        summary["warning"] = "frozen high-base baseline was used above the MoE boundary; trained Stage B high_lora quality is not validated"
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
