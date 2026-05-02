from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import torch

from ray_wan.configs.default import TrainConfig
from ray_wan.configs.stage_a41_p5_vace import P5_SHARED_NOISE_ALPHA, P5_SYNC_TEMPORAL_WINDOW, STAGE_A41_P5_VACE_CONFIG
from ray_wan.models.ray_wan_dit_p5_vace import RayWanDiTP5VACE
from ray_wan.models.wan21_vace_backbone import default_wan21_vace_dir, load_wan21_vace_expert_node_broadcast
from ray_wan.models.wan21_vace_lora import inject_lora_into_wan21_vace_expert
from ray_wan.training.checkpoint_p5 import load_checkpoint_p5, save_checkpoint_p5
from ray_wan.training.distributed import build_node_local_context, setup_distributed, wrap_ddp
from ray_wan.training.forward_ray import RayTrainingComponents
from ray_wan.training.forward_ray_p5 import training_step_ray_p5
from ray_wan.training.schedulers import FlowMatchScheduler
from ray_wan.training.train_ray import (
    HybridLRScheduler,
    HybridOptimizer,
    build_dataloader,
    total_steps_for_stage,
    trainable_params,
    use_node_broadcast_load,
)
from ray_wan.training.train_ray_p3 import _mean_loss_for_logging, enable_p3_static_graph_for_ddp
from ray_wan.training.train_ray_p4 import build_dataset_p4


CONFIGS: dict[str, TrainConfig] = {
    "stage_a41_p5_vace": STAGE_A41_P5_VACE_CONFIG,
}


def ray_shared_modules_p5(dit: RayWanDiTP5VACE) -> torch.nn.ModuleDict:
    return torch.nn.ModuleDict(
        {
            "plucker_mlp": dit.plucker_mlp,
            "cam_id_embed": dit.cam_id_embed,
            "role_embed": dit.role_embed,
            "trajectory_mlp": dit.trajectory_mlp,
            "sync_front": dit.sync_front,
            "adjacent_view": dit.adjacent_view,
        }
    )


def initialize_p5_from_checkpoint(dit: RayWanDiTP5VACE, checkpoint_dir: Path) -> dict[str, list[str]]:
    payload = load_checkpoint_p5(checkpoint_dir)
    load_info: dict[str, list[str]] = {
        "missing_p5_lora_keys": [],
        "unexpected_p5_lora_keys": [],
        "missing_shared_keys": [],
        "unexpected_shared_keys": [],
    }
    if "p5_lora" in payload:
        missing, unexpected = dit.load_state_dict(payload["p5_lora"], strict=False)
        load_info["missing_p5_lora_keys"] = list(missing)
        load_info["unexpected_p5_lora_keys"] = list(unexpected)
    if "shared_modules" in payload:
        missing, unexpected = ray_shared_modules_p5(dit).load_state_dict(payload["shared_modules"], strict=False)
        load_info["missing_shared_keys"] = list(missing)
        load_info["unexpected_shared_keys"] = list(unexpected)
    return load_info


def build_components_p5(
    config: TrainConfig,
    device: torch.device | str,
    resume_from: Path | None = None,
    wan21_vace_dir: Path | None = None,
    sync_temporal_window: int = P5_SYNC_TEMPORAL_WINDOW,
    enable_adjacent_attention: bool = True,
    enable_motion_embedding: bool = True,
) -> RayTrainingComponents:
    from ray_wan.models.wan_vae import load_wan21_vae

    node_context = build_node_local_context() if use_node_broadcast_load() else None
    vae = load_wan21_vae(config.checkpoints.vae_path, dtype=torch.bfloat16, device=device)
    expert = load_wan21_vace_expert_node_broadcast(
        wan21_vace_dir or default_wan21_vace_dir(),
        dtype=torch.bfloat16,
        device=device,
        node_context=node_context,
    )
    inject_lora_into_wan21_vace_expert(expert, rank=config.model.lora_rank, alpha=config.model.lora_alpha)
    dit = RayWanDiTP5VACE(
        expert,
        dim_attn=config.model.cross_view_dim_attn,
        heads=config.model.cross_view_heads,
        cross_view_blocks=config.model.cross_view_blocks,
        sync_temporal_window=sync_temporal_window,
        enable_adjacent_attention=enable_adjacent_attention,
        enable_motion_embedding=enable_motion_embedding,
    ).to(device=device, dtype=torch.bfloat16)
    if resume_from is not None:
        initialize_p5_from_checkpoint(dit, Path(resume_from))
    dit.enable_gradient_checkpointing(use_reentrant=False)
    return RayTrainingComponents(vae=vae, low_dit=dit, shared_modules=ray_shared_modules_p5(dit))


def run_training_p5(
    config: TrainConfig,
    output_dir: Path,
    resume_from: Path | None = None,
    num_steps: int | None = None,
    device: str | None = None,
    wan21_vace_dir: Path | None = None,
    shared_noise_alpha: float = P5_SHARED_NOISE_ALPHA,
    sync_temporal_window: int = P5_SYNC_TEMPORAL_WINDOW,
    enable_adjacent_attention: bool = True,
    enable_motion_embedding: bool = True,
    num_targets: int = 5,
) -> None:
    context = setup_distributed(device)
    components = build_components_p5(
        config,
        context.device,
        resume_from=resume_from,
        wan21_vace_dir=wan21_vace_dir,
        sync_temporal_window=sync_temporal_window,
        enable_adjacent_attention=enable_adjacent_attention,
        enable_motion_embedding=enable_motion_embedding,
    )
    dataset = build_dataset_p4(config)
    loader = build_dataloader(config, dataset, distributed=context.is_distributed)
    dit = components.low_dit

    new_params = trainable_params(components.shared_modules)
    lora_params = [param for name, param in dit.named_parameters() if "lora_" in name and param.requires_grad]
    optimizer = HybridOptimizer(new_params, lora_params, config)
    if context.is_distributed:
        ddp_dit = wrap_ddp(dit, context.local_rank)
        enable_p3_static_graph_for_ddp(ddp_dit)
        components.low_dit = ddp_dit

    total_steps = int(num_steps or total_steps_for_stage(config, "A.1"))
    lr_scheduler = HybridLRScheduler(optimizer, total_steps, config.optim.warmup_steps, config.optim.cosine_min_lr_ratio)
    flow_scheduler = FlowMatchScheduler()
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / config.run.train_log_name

    iterator = iter(loader)
    for step in range(1, total_steps + 1):
        step_start = time.perf_counter()
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            batch = next(iterator)
        optimizer.zero_grad(set_to_none=True)
        result = training_step_ray_p5(
            batch,
            components,
            flow_scheduler,
            context.device,
            num_targets=num_targets,
            shared_noise_alpha=shared_noise_alpha,
        )
        result.loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable_params(dit), config.optim.grad_clip)
        optimizer.step()
        lr_scheduler.step()
        loss_mean_all_ranks = _mean_loss_for_logging(result.loss)
        if context.device.type == "cuda":
            torch.cuda.synchronize(context.device)
        step_time_sec = time.perf_counter() - step_start
        if context.rank == 0:
            with log_path.open("a") as handle:
                serializable = {
                    key: (float(value.item()) if isinstance(value, torch.Tensor) else value)
                    for key, value in result.metrics.items()
                }
                serializable["loss_mean_all_ranks"] = loss_mean_all_ranks
                serializable["step"] = step
                serializable["step_time_sec"] = step_time_sec
                handle.write(json.dumps(serializable, sort_keys=True) + "\n")
            if step % config.run.save_every == 0 or step == total_steps:
                save_checkpoint_p5(components, optimizer, step, output_dir)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", choices=sorted(CONFIGS), default="stage_a41_p5_vace")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resume-from", type=Path, default=None)
    parser.add_argument("--num-steps", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--latent-cache-root", type=Path, default=None)
    parser.add_argument("--wan21-vace-dir", type=Path, default=None)
    parser.add_argument("--shared-noise-alpha", type=float, default=P5_SHARED_NOISE_ALPHA)
    parser.add_argument("--sync-temporal-window", type=int, default=P5_SYNC_TEMPORAL_WINDOW)
    parser.add_argument("--num-targets", type=int, default=5)
    parser.add_argument("--disable-adjacent-attention", action="store_true")
    parser.add_argument("--disable-motion-embedding", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = CONFIGS[args.config]
    if args.num_workers is not None:
        config = replace(config, data=replace(config.data, num_workers=args.num_workers))
    if args.latent_cache_root is not None:
        config = replace(
            config,
            latent_cache=replace(config.latent_cache, use_latent_cache=True, latent_cache_root=args.latent_cache_root),
        )
    run_training_p5(
        config,
        args.output_dir,
        resume_from=args.resume_from,
        num_steps=args.num_steps,
        device=args.device,
        wan21_vace_dir=args.wan21_vace_dir,
        shared_noise_alpha=args.shared_noise_alpha,
        sync_temporal_window=args.sync_temporal_window,
        enable_adjacent_attention=not args.disable_adjacent_attention,
        enable_motion_embedding=not args.disable_motion_embedding,
        num_targets=args.num_targets,
    )


if __name__ == "__main__":
    main()
