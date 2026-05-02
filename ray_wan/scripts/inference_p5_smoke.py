from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

import torch

from ray_wan.configs.stage_a41_p5_vace import P5_SHARED_NOISE_ALPHA, STAGE_A41_P5_VACE_CONFIG
from ray_wan.data.multiview_dataset import RayMultiViewDataConfig, RaySixCamDataset
from ray_wan.data.rig_parquet import SENSOR_ORDER
from ray_wan.data.text_emb_cache import load_text_embedding
from ray_wan.data.transforms import se3_log_rotation_angle
from ray_wan.inference.teacher_p5 import RayWanP5InferenceBundle, inference_p5
from ray_wan.models.ray_wan_dit_p5_vace import RayWanDiTP5VACE
from ray_wan.models.wan21_vace_backbone import default_wan21_vace_dir, load_wan21_vace_expert
from ray_wan.models.wan21_vace_lora import inject_lora_into_wan21_vace_expert
from ray_wan.models.wan_vae import load_wan21_vae
from ray_wan.scripts.inference_p3_smoke import (
    CachedTextEncoder,
    _jsonable,
    _load_one_sample,
    _make_comparison_grid,
    _write_mp4,
)
from ray_wan.training.checkpoint_p5 import load_checkpoint_p5
from ray_wan.training.schedulers import FlowMatchScheduler
from ray_wan.training.train_ray_p5 import ray_shared_modules_p5


CONFIGS = {"stage_a41_p5_vace": STAGE_A41_P5_VACE_CONFIG}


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


def _build_p5_dit(
    checkpoint_state: dict[str, torch.Tensor],
    shared_state: dict[str, torch.Tensor] | None,
    config_name: str,
    device: torch.device,
    wan21_vace_dir: Path | None,
) -> tuple[RayWanDiTP5VACE, dict[str, list[str]]]:
    config = CONFIGS[config_name]
    expert = load_wan21_vace_expert(wan21_vace_dir or default_wan21_vace_dir(), dtype=torch.bfloat16, device=device)
    inject_lora_into_wan21_vace_expert(expert, rank=config.model.lora_rank, alpha=config.model.lora_alpha)
    dit = RayWanDiTP5VACE(
        expert,
        dim_attn=config.model.cross_view_dim_attn,
        heads=config.model.cross_view_heads,
        cross_view_blocks=config.model.cross_view_blocks,
    ).to(device=device, dtype=torch.bfloat16)
    missing, unexpected = dit.load_state_dict(checkpoint_state, strict=False)
    shared_missing: list[str] = []
    shared_unexpected: list[str] = []
    if shared_state is not None:
        shared_missing, shared_unexpected = ray_shared_modules_p5(dit).load_state_dict(shared_state, strict=False)
    dit.eval().requires_grad_(False)
    return dit, {
        "missing_p5_lora_keys": list(missing),
        "unexpected_p5_lora_keys": list(unexpected),
        "missing_shared_keys": list(shared_missing),
        "unexpected_shared_keys": list(shared_unexpected),
    }


def _load_bundle(
    checkpoint_dir: Path,
    config_name: str,
    sample: dict[str, Any],
    device: torch.device,
    wan21_vace_dir: Path | None,
) -> tuple[RayWanP5InferenceBundle, dict[str, Any]]:
    config = CONFIGS[config_name]
    payload = load_checkpoint_p5(checkpoint_dir)
    if "p5_lora" not in payload:
        raise FileNotFoundError(f"expected p5_lora.pt in P5 checkpoint: {checkpoint_dir}")
    dit, load_info = _build_p5_dit(
        payload["p5_lora"],
        payload.get("shared_modules"),
        config_name,
        device,
        wan21_vace_dir,
    )
    vae = load_wan21_vae(config.checkpoints.vae_path, dtype=torch.bfloat16, device=device)
    null_emb, null_mask = load_text_embedding(config.data.text_emb_cache_root, "null")
    text_encoder = CachedTextEncoder(
        text_emb=sample["text_emb"].unsqueeze(0).to(device=device, dtype=torch.bfloat16),
        text_mask=sample["text_mask"].unsqueeze(0).to(device=device),
        null_emb=null_emb.unsqueeze(0).to(device=device, dtype=torch.bfloat16),
        null_mask=null_mask.unsqueeze(0).to(device=device),
    )
    return (
        RayWanP5InferenceBundle(
            vae=vae,
            dit=dit,
            text_encoder=text_encoder,
            scheduler=FlowMatchScheduler(),
        ),
        {
            "checkpoint_metadata": payload.get("metadata", {}),
            "has_p5_lora": True,
            "has_shared_modules": "shared_modules" in payload,
            "p5_load_info": load_info,
        },
    )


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
        raise FileExistsError("refusing to overwrite existing P5 smoke outputs: " + ", ".join(existing))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", choices=sorted(CONFIGS), default="stage_a41_p5_vace")
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--wan21-vace-dir", type=Path, default=None)
    parser.add_argument("--uuid", type=str, default=None)
    parser.add_argument("--target-views", nargs=5, type=int, default=[1, 2, 3, 4, 5])
    parser.add_argument("--trajectory-source", choices=("dataset", "identity", "planner"), default="dataset")
    parser.add_argument("--num-steps", type=int, default=10)
    parser.add_argument("--start-sigma", type=float, default=1.0)
    parser.add_argument("--guide-scale", type=float, default=3.5)
    parser.add_argument("--shared-noise-alpha", type=float, default=P5_SHARED_NOISE_ALPHA)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=20260430)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.trajectory_source != "dataset":
        raise NotImplementedError(f"trajectory source {args.trajectory_source!r} is not implemented")
    target_views = [int(item) for item in args.target_views]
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
    (output_dir / "config_used.json").write_text(
        json.dumps(
            {
                "args": _jsonable(vars(args)),
                "config_name": args.config,
                "config": _jsonable(config),
                "selected_dataset_idx": dataset_idx,
                "selected_uuid": uuid,
                "target_views": target_views,
                "sensors": SENSOR_ORDER,
            },
            indent=2,
            sort_keys=True,
        )
    )

    bundle, load_info = _load_bundle(args.checkpoint_dir, args.config, sample, device, args.wan21_vace_dir)
    front = sample["rgb"][0]
    gt_targets = sample["rgb"][target_views]
    K_all = sample["K"].to(device=device)
    E_all = sample["E"].to(device=device)
    T_anchor_front = sample["T_anchor_front"].to(device=device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.time()
    pred = inference_p5(
        front.to(device),
        K_all,
        E_all,
        T_anchor_front,
        uuid,
        bundle,
        target_views=target_views,
        num_steps=args.num_steps,
        guide_scale=args.guide_scale,
        start_sigma=args.start_sigma,
        shared_noise_alpha=args.shared_noise_alpha,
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
    video_outputs["comparison_grid"] = _write_mp4(
        output_dir / "comparison_grid.mp4",
        _make_comparison_grid(front, gt_targets, pred_tchw, target_views),
        fps,
    )
    summary = {
        "uuid": uuid,
        "dataset_idx": dataset_idx,
        "checkpoint_dir": str(args.checkpoint_dir),
        "config": args.config,
        "target_views": target_views,
        "trajectory_source": args.trajectory_source,
        "training_family": "p5_vace_sync_front_multiview_completion",
        "num_steps": args.num_steps,
        "start_sigma": args.start_sigma,
        "guide_scale": args.guide_scale,
        "shared_noise_alpha": args.shared_noise_alpha,
        "front_motion_score": motion,
        "front_preserved": bundle.last_front_preserved,
        "pred_shape": list(pred.shape),
        "elapsed_sec": elapsed_sec,
        "gpu_peak_memory_gb": peak_gb,
        "load_info": load_info,
        "outputs": video_outputs,
    }
    summary.update(_front_pose_summary(sample["T_anchor_front"]))
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
