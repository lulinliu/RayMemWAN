from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import torch
import torch.distributed as dist  # noqa: F401  (kept for symmetry with P6.3 trainer)

from ray_wan.configs.default import TrainConfig
from ray_wan.configs.stage_a41_p61_vace import (
    P61_CONDITION_ENCODER_LAYERS,
    P61_FRONT_CONDITION_NOISE_MAX,
    P61_FRONT_CONDITION_NOISE_MIN,
    P61_FRONT_CONDITION_NOISE_PROB,
    P61_NEIGHBOR_CONDITION_NOISE_MAX,
    P61_NEIGHBOR_CONDITION_NOISE_MIN,
    P61_NEIGHBOR_CONDITION_NOISE_PROB,
    P61_SEMANTIC_QUERIES,
    P61_SYNC_TEMPORAL_WINDOW,
)
from ray_wan.configs.stage_a41_p65_vace import (
    P65_GEO_HEAD_DIM,
    P65_GEO_PROJECTION_TEMPERATURE,
    P65_GRAPH_GATE_INIT_BIAS,
    STAGE_A41_P65_VACE_1P3B_CONFIG,
    STAGE_A41_P65_VACE_CONFIG,
)
from torch.utils.data import DataLoader, DistributedSampler

from ray_wan.data.latent_cache_dataset import RayLatentCacheDataConfig
from ray_wan.data.p65_warp_dataset import RayLatentCacheDatasetP65, ray_latent_cache_collate_p65
from ray_wan.models.ray_wan_dit_p65_vace import RayWanDiTP65VACE
from ray_wan.models.wan21_vace_backbone import default_wan21_vace_dir, load_wan21_vace_expert_node_broadcast
from ray_wan.models.wan21_vace_lora import inject_lora_into_wan21_vace_expert
from ray_wan.training.checkpoint_p65 import load_checkpoint_p65, save_checkpoint_p65
from ray_wan.training.distributed import build_node_local_context, setup_distributed, wrap_ddp
from ray_wan.training.forward_ray import RayTrainingComponents
from ray_wan.training.forward_ray_p61 import P61_TARGET_VIEWS
from ray_wan.training.forward_ray_p65 import training_step_ray_p65
from ray_wan.training.schedulers import FlowMatchScheduler
from ray_wan.training.train_ray import (
    HybridLRScheduler,
    build_dataloader,
    total_steps_for_stage,
    trainable_params,
    use_node_broadcast_load,
)
from ray_wan.training.train_ray_p3 import enable_p3_static_graph_for_ddp
from ray_wan.training.train_ray_p61 import P61HybridOptimizer, _mean_loss_for_logging_p61, parse_target_view_sequence


CONFIGS: dict[str, TrainConfig] = {
    "stage_a41_p65_vace": STAGE_A41_P65_VACE_CONFIG,
    "stage_a41_p65_vace_1p3b": STAGE_A41_P65_VACE_1P3B_CONFIG,
}


def _nonfinite_gradient_summary(module: torch.nn.Module, limit: int = 32) -> dict[str, object]:
    bad_params: list[dict[str, object]] = []
    total_nonfinite = 0
    for name, param in module.named_parameters():
        grad = param.grad
        if grad is None:
            continue
        finite = torch.isfinite(grad)
        if bool(finite.all().item()):
            continue
        nonfinite_count = int((~finite).sum().detach().cpu().item())
        total_nonfinite += nonfinite_count
        finite_abs = grad.detach()[finite].float().abs()
        max_abs_finite = float(finite_abs.max().cpu().item()) if finite_abs.numel() > 0 else None
        bad_params.append({"name": name, "shape": list(param.shape), "dtype": str(param.dtype),
                            "nonfinite_count": nonfinite_count, "max_abs_finite_grad": max_abs_finite})
    return {"total_nonfinite_grad_values": total_nonfinite, "bad_param_count": len(bad_params),
            "bad_params": bad_params[:limit], "truncated": len(bad_params) > limit}


def ray_shared_modules_p65(dit: RayWanDiTP65VACE) -> torch.nn.ModuleDict:
    return torch.nn.ModuleDict({
        "plucker_mlp": dit.plucker_mlp,
        "cam_id_embed": dit.cam_id_embed,
        "role_embed": dit.role_embed,
        "condition_type_embed": dit.condition_type_embed,
        "availability_embed": dit.availability_embed,
        "trajectory_mlp": dit.trajectory_mlp,
        "condition_encoder": dit.condition_encoder,
        "semantic_resampler": dit.semantic_resampler,
        "graph_memory": dit.graph_memory,
        "target_pose_mlp": dit.target_pose_mlp,
        "target_view_mod_embed": dit.target_view_mod_embed,
    })


def initialize_p65_from_checkpoint(dit: RayWanDiTP65VACE, checkpoint_dir: Path) -> dict[str, list[str]]:
    payload = load_checkpoint_p65(checkpoint_dir)
    info: dict[str, list[str]] = {"missing_p65_lora_keys": [], "unexpected_p65_lora_keys": [],
                                   "missing_shared_keys": [], "unexpected_shared_keys": []}
    if "p65_lora" in payload:
        m, u = dit.load_state_dict(payload["p65_lora"], strict=False)
        info["missing_p65_lora_keys"] = list(m); info["unexpected_p65_lora_keys"] = list(u)
    if "shared_modules" in payload:
        m, u = ray_shared_modules_p65(dit).load_state_dict(payload["shared_modules"], strict=False)
        info["missing_shared_keys"] = list(m); info["unexpected_shared_keys"] = list(u)
    return info


def build_components_p65(
    config: TrainConfig,
    device: torch.device | str,
    resume_from: Path | None = None,
    wan21_vace_dir: Path | None = None,
    sync_temporal_window: int = P61_SYNC_TEMPORAL_WINDOW,
    condition_encoder_layers: int = P61_CONDITION_ENCODER_LAYERS,
    semantic_queries: int = P61_SEMANTIC_QUERIES,
    enable_motion_embedding: bool = True,
    graph_gate_init_bias: float = P65_GRAPH_GATE_INIT_BIAS,
    geo_head_dim: int = P65_GEO_HEAD_DIM,
    geo_projection_temperature: float = P65_GEO_PROJECTION_TEMPERATURE,
) -> RayTrainingComponents:
    from ray_wan.models.wan_vae import load_wan21_vae

    node_context = build_node_local_context() if use_node_broadcast_load() else None
    vae = load_wan21_vae(config.checkpoints.vae_path, dtype=torch.bfloat16, device=device)
    expert = load_wan21_vace_expert_node_broadcast(
        wan21_vace_dir or default_wan21_vace_dir(), dtype=torch.bfloat16, device=device,
        node_context=node_context,
    )
    inject_lora_into_wan21_vace_expert(expert, rank=config.model.lora_rank, alpha=config.model.lora_alpha)
    dit = RayWanDiTP65VACE(
        expert,
        dim_attn=config.model.cross_view_dim_attn,
        heads=config.model.cross_view_heads,
        cross_view_blocks=config.model.cross_view_blocks,
        sync_temporal_window=sync_temporal_window,
        condition_encoder_layers=condition_encoder_layers,
        semantic_queries=semantic_queries,
        enable_motion_embedding=enable_motion_embedding,
        graph_gate_init_bias=graph_gate_init_bias,
        geo_head_dim=geo_head_dim,
        geo_projection_temperature=geo_projection_temperature,
    ).to(device=device, dtype=torch.bfloat16)
    if resume_from is not None:
        initialize_p65_from_checkpoint(dit, Path(resume_from))
    dit.enable_gradient_checkpointing(use_reentrant=False)
    return RayTrainingComponents(vae=vae, low_dit=dit, shared_modules=ray_shared_modules_p65(dit))


def build_dataloader_p65(
    config: TrainConfig,
    dataset: RayLatentCacheDatasetP65,
    distributed: bool = False,
    num_replicas: int | None = None,
    rank: int | None = None,
) -> DataLoader:
    """P6.5 dataloader. Uses the P6.5 collate so warped_target_latents and
    warped_target_visibility are stacked into the batch dict."""
    sampler = DistributedSampler(dataset, num_replicas=num_replicas, rank=rank) if distributed else None
    return DataLoader(
        dataset,
        batch_size=config.run.batch_size_per_gpu,
        sampler=sampler,
        shuffle=sampler is None,
        num_workers=config.data.num_workers,
        collate_fn=ray_latent_cache_collate_p65,
    )


def build_dataset_p65(
    config: TrainConfig,
    restrict_to_existing_sidecars: bool = False,
    require_p65adj_sidecar: bool = False,
) -> RayLatentCacheDatasetP65:
    if not config.latent_cache.use_latent_cache:
        raise ValueError("P6.5 requires latent_cache.use_latent_cache=True (sidecar lives next to latent cache)")
    if config.latent_cache.latent_cache_root is None:
        raise ValueError("P6.5 requires latent_cache_root to be set")
    data_cfg = RayLatentCacheDataConfig(
        latent_cache_root=config.latent_cache.latent_cache_root,
        text_emb_cache_root=config.data.text_emb_cache_root,
        cache_version=config.latent_cache.cache_version,
        text_drop_prob=config.data.text_drop_prob,
        max_items=config.data.max_items,
    )
    return RayLatentCacheDatasetP65(
        data_cfg, require_p4_sidecar=True,
        restrict_to_existing_sidecars=restrict_to_existing_sidecars,
        require_p65adj_sidecar=require_p65adj_sidecar,
    )


def run_training_p65(
    config: TrainConfig,
    output_dir: Path,
    resume_from: Path | None = None,
    num_steps: int | None = None,
    device: str | None = None,
    wan21_vace_dir: Path | None = None,
    front_condition_noise_prob: float = P61_FRONT_CONDITION_NOISE_PROB,
    front_condition_noise_min: float = P61_FRONT_CONDITION_NOISE_MIN,
    front_condition_noise_max: float = P61_FRONT_CONDITION_NOISE_MAX,
    neighbor_condition_noise_prob: float = P61_NEIGHBOR_CONDITION_NOISE_PROB,
    neighbor_condition_noise_min: float = P61_NEIGHBOR_CONDITION_NOISE_MIN,
    neighbor_condition_noise_max: float = P61_NEIGHBOR_CONDITION_NOISE_MAX,
    sync_temporal_window: int = P61_SYNC_TEMPORAL_WINDOW,
    condition_encoder_layers: int = P61_CONDITION_ENCODER_LAYERS,
    semantic_queries: int = P61_SEMANTIC_QUERIES,
    enable_motion_embedding: bool = True,
    target_view_sequence: tuple[int, ...] | None = None,
    graph_gate_init_bias: float = P65_GRAPH_GATE_INIT_BIAS,
    geo_head_dim: int = P65_GEO_HEAD_DIM,
    geo_projection_temperature: float = P65_GEO_PROJECTION_TEMPERATURE,
    rear_loss_weight: float = 1.0,
    restrict_to_existing_sidecars: bool = False,
    require_p65adj_sidecar: bool = False,
) -> None:
    context = setup_distributed(device)
    components = build_components_p65(
        config, context.device, resume_from=resume_from, wan21_vace_dir=wan21_vace_dir,
        sync_temporal_window=sync_temporal_window, condition_encoder_layers=condition_encoder_layers,
        semantic_queries=semantic_queries, enable_motion_embedding=enable_motion_embedding,
        graph_gate_init_bias=graph_gate_init_bias, geo_head_dim=geo_head_dim,
        geo_projection_temperature=geo_projection_temperature,
    )
    dataset = build_dataset_p65(
        config,
        restrict_to_existing_sidecars=restrict_to_existing_sidecars,
        require_p65adj_sidecar=require_p65adj_sidecar,
    )
    loader = build_dataloader_p65(
        config, dataset,
        distributed=context.is_distributed,
        num_replicas=context.world_size if context.is_distributed else None,
        rank=context.rank if context.is_distributed else None,
    )
    dit = components.low_dit
    new_params = trainable_params(components.shared_modules)
    lora_params = [p for n, p in dit.named_parameters() if "lora_" in n and p.requires_grad]
    optimizer = P61HybridOptimizer(new_params, lora_params, config)
    if context.is_distributed:
        ddp_dit = wrap_ddp(dit, context.local_rank)
        enable_p3_static_graph_for_ddp(ddp_dit)
        components.low_dit = ddp_dit

    total_steps = int(num_steps or total_steps_for_stage(config, "A.1"))
    lr_scheduler = HybridLRScheduler(optimizer, total_steps, config.optim.warmup_steps, config.optim.cosine_min_lr_ratio)
    flow_scheduler = FlowMatchScheduler(shift=config.model.sigma_shift)
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / config.run.train_log_name
    iterator = iter(loader)
    for step in range(1, total_steps + 1):
        step_start = time.perf_counter()
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(loader); batch = next(iterator)
        optimizer.zero_grad(set_to_none=True)
        target_view = None
        if target_view_sequence is not None:
            target_view = target_view_sequence[(step - 1) % len(target_view_sequence)]
        result = training_step_ray_p65(
            batch, components, flow_scheduler, context.device, target_view=target_view,
            front_condition_noise_prob=front_condition_noise_prob,
            front_condition_noise_min=front_condition_noise_min,
            front_condition_noise_max=front_condition_noise_max,
            neighbor_condition_noise_prob=neighbor_condition_noise_prob,
            neighbor_condition_noise_min=neighbor_condition_noise_min,
            neighbor_condition_noise_max=neighbor_condition_noise_max,
            rear_loss_weight=rear_loss_weight,
        )
        if not torch.isfinite(result.loss.detach()).all():
            raise RuntimeError(f"P6.5 non-finite loss at step {step}: {result.loss.detach().float().item()}")
        result.loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(trainable_params(dit), config.optim.grad_clip, error_if_nonfinite=False)
        if not torch.isfinite(grad_norm.detach()).all():
            summary = _nonfinite_gradient_summary(dit)
            summary.update({"step": step, "rank": context.rank,
                            "loss": float(result.loss.detach().float().item()),
                            "target_view": int(result.metrics["target_view"]),
                            "grad_norm": float(grad_norm.detach().float().item())})
            with (output_dir / f"nonfinite_grad_rank{context.rank}.jsonl").open("a") as h:
                h.write(json.dumps(summary, sort_keys=True) + "\n")
            first_bad = summary["bad_params"][0]["name"] if summary["bad_params"] else "<unknown>"
            raise RuntimeError(f"P6.5 non-finite gradients at step {step}; first_bad_param={first_bad}")
        optimizer.step(); lr_scheduler.step()
        loss_mean_all_ranks = _mean_loss_for_logging_p61(result.loss)
        if context.device.type == "cuda":
            torch.cuda.synchronize(context.device)
        step_time_sec = time.perf_counter() - step_start
        if context.rank == 0:
            with log_path.open("a") as h:
                ser = {k: (float(v.item()) if isinstance(v, torch.Tensor) else v) for k, v in result.metrics.items()}
                ser["loss_mean_all_ranks"] = loss_mean_all_ranks
                ser["grad_norm"] = float(grad_norm.detach().float().item())
                ser["flow_shift"] = float(flow_scheduler.shift)
                ser["new_module_optimizer"] = "torch.optim.AdamW"
                ser["step"] = step; ser["step_time_sec"] = step_time_sec
                h.write(json.dumps(ser, sort_keys=True) + "\n")
            if step % config.run.save_every == 0 or step == total_steps:
                save_checkpoint_p65(components, optimizer, step, output_dir)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", choices=sorted(CONFIGS), default="stage_a41_p65_vace")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--resume-from", type=Path, default=None)
    p.add_argument("--num-steps", type=int, default=None)
    p.add_argument("--num-workers", type=int, default=None)
    p.add_argument("--warmup-steps", type=int, default=None)
    p.add_argument("--save-every", type=int, default=None)
    p.add_argument("--new-module-lr", type=float, default=None)
    p.add_argument("--lora-lr", type=float, default=None)
    p.add_argument("--grad-clip", type=float, default=None)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--latent-cache-root", type=Path, default=None)
    p.add_argument("--wan21-vace-dir", type=Path, default=None)
    p.add_argument("--front-condition-noise-prob", type=float, default=P61_FRONT_CONDITION_NOISE_PROB)
    p.add_argument("--front-condition-noise-min", type=float, default=P61_FRONT_CONDITION_NOISE_MIN)
    p.add_argument("--front-condition-noise-max", type=float, default=P61_FRONT_CONDITION_NOISE_MAX)
    p.add_argument("--neighbor-condition-noise-prob", type=float, default=P61_NEIGHBOR_CONDITION_NOISE_PROB)
    p.add_argument("--neighbor-condition-noise-min", type=float, default=P61_NEIGHBOR_CONDITION_NOISE_MIN)
    p.add_argument("--neighbor-condition-noise-max", type=float, default=P61_NEIGHBOR_CONDITION_NOISE_MAX)
    p.add_argument("--sync-temporal-window", type=int, default=P61_SYNC_TEMPORAL_WINDOW)
    p.add_argument("--condition-encoder-layers", type=int, default=P61_CONDITION_ENCODER_LAYERS)
    p.add_argument("--semantic-queries", type=int, default=P61_SEMANTIC_QUERIES)
    p.add_argument("--graph-gate-init-bias", type=float, default=P65_GRAPH_GATE_INIT_BIAS)
    p.add_argument("--geo-head-dim", type=int, default=P65_GEO_HEAD_DIM)
    p.add_argument("--geo-projection-temperature", type=float, default=P65_GEO_PROJECTION_TEMPERATURE)
    p.add_argument("--rear-loss-weight", type=float, default=1.0)
    p.add_argument("--target-view-sequence", type=str, default=None,
                   help=f"Comma-separated P6.5 target views to cycle through, e.g. 1,2,3,4,5. Valid targets: {P61_TARGET_VIEWS}.")
    p.add_argument("--disable-motion-embedding", action="store_true")
    p.add_argument("--restrict-to-existing-sidecars", action="store_true",
                   help="Only use clips whose P6.5 sidecar (clip_<id>_p65.pt) is already on disk. "
                        "Use this for smoke / partial-sidecar runs while the offline build is still in flight.")
    p.add_argument("--require-p65adj-sidecar", action="store_true",
                   help="P6.5 v1: also load and merge the temporal-lookback adjacent sidecar "
                        "clip_<id>_p65adj.pt. Visibility-max merge happens in the dataset.")
    p.add_argument("--max-items", type=int, default=None,
                   help="Cap dataset to N clips (after sidecar filtering). For overfit experiments.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    config = CONFIGS[args.config]
    if args.num_workers is not None:
        config = replace(config, data=replace(config.data, num_workers=args.num_workers))
    if args.max_items is not None:
        config = replace(config, data=replace(config.data, max_items=int(args.max_items)))
    if args.warmup_steps is not None:
        config = replace(config, optim=replace(config.optim, warmup_steps=args.warmup_steps))
    if args.save_every is not None:
        config = replace(config, run=replace(config.run, save_every=args.save_every))
    if args.new_module_lr is not None or args.lora_lr is not None or args.grad_clip is not None:
        config = replace(config, optim=replace(config.optim,
            new_module_lr=config.optim.new_module_lr if args.new_module_lr is None else args.new_module_lr,
            lora_lr=config.optim.lora_lr if args.lora_lr is None else args.lora_lr,
            grad_clip=config.optim.grad_clip if args.grad_clip is None else args.grad_clip))
    if args.latent_cache_root is not None:
        config = replace(config, latent_cache=replace(config.latent_cache,
            use_latent_cache=True, latent_cache_root=args.latent_cache_root))
    run_training_p65(
        config, args.output_dir, resume_from=args.resume_from, num_steps=args.num_steps,
        device=args.device, wan21_vace_dir=args.wan21_vace_dir,
        front_condition_noise_prob=args.front_condition_noise_prob,
        front_condition_noise_min=args.front_condition_noise_min,
        front_condition_noise_max=args.front_condition_noise_max,
        neighbor_condition_noise_prob=args.neighbor_condition_noise_prob,
        neighbor_condition_noise_min=args.neighbor_condition_noise_min,
        neighbor_condition_noise_max=args.neighbor_condition_noise_max,
        sync_temporal_window=args.sync_temporal_window,
        condition_encoder_layers=args.condition_encoder_layers,
        semantic_queries=args.semantic_queries,
        enable_motion_embedding=not args.disable_motion_embedding,
        target_view_sequence=parse_target_view_sequence(args.target_view_sequence),
        graph_gate_init_bias=args.graph_gate_init_bias,
        geo_head_dim=args.geo_head_dim,
        geo_projection_temperature=args.geo_projection_temperature,
        rear_loss_weight=args.rear_loss_weight,
        restrict_to_existing_sidecars=args.restrict_to_existing_sidecars,
        require_p65adj_sidecar=args.require_p65adj_sidecar,
    )


if __name__ == "__main__":
    main()
