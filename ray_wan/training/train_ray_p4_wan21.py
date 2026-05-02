from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import torch

from ray_wan.configs.default import TrainConfig
from ray_wan.configs.stage_a41_p4_wan21 import STAGE_A41_P4_WAN21_CONFIG
from ray_wan.training.checkpoint_wan21 import save_checkpoint_wan21
from ray_wan.training.distributed import setup_distributed, wrap_ddp
from ray_wan.training.forward_ray_wan21 import training_step_ray_p4_wan21
from ray_wan.training.schedulers import FlowMatchScheduler
from ray_wan.training.train_ray import HybridLRScheduler, HybridOptimizer, build_dataloader, total_steps_for_stage, trainable_params
from ray_wan.training.train_ray_p3 import _mean_loss_for_logging, enable_p3_static_graph_for_ddp
from ray_wan.training.train_ray_p3_wan21 import build_components_p3_wan21
from ray_wan.training.train_ray_p4 import build_dataset_p4


CONFIGS: dict[str, TrainConfig] = {
    "stage_a41_p4_wan21": STAGE_A41_P4_WAN21_CONFIG,
}


def run_training_p4_wan21(
    config: TrainConfig,
    output_dir: Path,
    resume_from: Path | None = None,
    num_steps: int | None = None,
    device: str | None = None,
    wan21_i2v_dir: Path | None = None,
) -> None:
    context = setup_distributed(device)
    components = build_components_p3_wan21(config, context.device, resume_from=resume_from, wan21_i2v_dir=wan21_i2v_dir)
    dataset = build_dataset_p4(config)
    loader = build_dataloader(config, dataset, distributed=context.is_distributed)
    dit = components.low_dit

    new_params = trainable_params(dit.plucker_mlp) + trainable_params(dit.cam_id_embed) + trainable_params(dit.role_embed) + trainable_params(dit.cross_view)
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
        result = training_step_ray_p4_wan21(batch, components, flow_scheduler, context.device)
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
                save_checkpoint_wan21(components, optimizer, step, output_dir)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", choices=sorted(CONFIGS), default="stage_a41_p4_wan21")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resume-from", type=Path, default=None)
    parser.add_argument("--num-steps", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--latent-cache-root", type=Path, default=None)
    parser.add_argument("--wan21-i2v-dir", type=Path, default=None)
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
    run_training_p4_wan21(
        config,
        args.output_dir,
        resume_from=args.resume_from,
        num_steps=args.num_steps,
        device=args.device,
        wan21_i2v_dir=args.wan21_i2v_dir,
    )


if __name__ == "__main__":
    main()
