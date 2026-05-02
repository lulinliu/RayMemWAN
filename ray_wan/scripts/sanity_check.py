from __future__ import annotations

import argparse
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch

from ray_wan.configs.default import CheckpointConfig, DataConfig
from ray_wan.data.multiview_dataset import RayMultiViewDataConfig, RaySixCamDataset
from ray_wan.models.plucker import compute_plucker_rays
from ray_wan.models.wan22_backbone import check_patch_embedding_accepts_36_channels, load_wan22_expert
from ray_wan.models.wan22_lora import expected_lora_trainable_params, inject_lora_into_wan22_expert
from ray_wan.models.wan_vae import load_wan21_vae


@dataclass(frozen=True)
class SanityItem:
    name: str
    fn: Callable[[argparse.Namespace], None]


def _check_load_checkpoints(args: argparse.Namespace) -> None:
    ckpt = CheckpointConfig()
    for path in (ckpt.vae_path, ckpt.umt5_path, ckpt.umt5_tokenizer, ckpt.wan22_low_dir, ckpt.wan22_high_dir):
        if not Path(path).exists():
            raise FileNotFoundError(f"expected checkpoint asset to exist: {path}")
    if not args.skip_heavy_load:
        low = load_wan22_expert(ckpt.wan22_low_dir, device="cpu")
        high = load_wan22_expert(ckpt.wan22_high_dir, device="cpu")
        if getattr(low, "in_dim", None) != 36 or getattr(high, "in_dim", None) != 36:
            raise ValueError("expected both Wan2.2-I2V experts to have in_dim=36")
        load_wan21_vae(ckpt.vae_path, device=args.device)


def _check_official_demo(args: argparse.Namespace) -> None:
    if args.skip_official_demo:
        return
    if args.official_demo_command is None:
        raise ValueError("expected --official-demo-command with the exact Wan2.2 demo command to run")
    cmd = args.official_demo_command
    subprocess.run(cmd, check=True, cwd=Path(__file__).resolve().parents[2])


def _check_dataset_one_uuid(args: argparse.Namespace) -> None:
    data_cfg = DataConfig()
    ds = RaySixCamDataset(
        RayMultiViewDataConfig(
            data_root=data_cfg.data_root,
            text_emb_cache_root=args.text_cache,
            clip_length=5,
            max_items=1,
            text_drop_prob=0.0,
        )
    )
    sample = ds[0]
    if sample["rgb"].shape[:3] != (6, 5, 3):
        raise ValueError(f"expected dataset rgb prefix shape (6, 5, 3), got {tuple(sample['rgb'].shape)}")


def _check_plucker_math(args: argparse.Namespace) -> None:
    del args
    K = torch.eye(3).expand(1, 6, 3, 3).clone()
    K[..., 0, 0] = 16
    K[..., 1, 1] = 16
    E = torch.eye(4).expand(1, 6, 4, 4).clone()
    rays = compute_plucker_rays(K, E, h_tok=2, w_tok=2)
    norms = torch.linalg.vector_norm(rays[:, :, :, :3], dim=3)
    if not torch.allclose(norms, torch.ones_like(norms), atol=1e-5):
        raise ValueError("expected Plucker ray directions to be unit norm")


def _check_lora_param_count(args: argparse.Namespace) -> None:
    ckpt = CheckpointConfig()
    expert = load_wan22_expert(ckpt.wan22_low_dir, device="cpu")
    result = inject_lora_into_wan22_expert(expert)
    expected = expected_lora_trainable_params()
    if result.trainable_params != expected:
        raise ValueError(f"expected LoRA trainable params {expected}, got {result.trainable_params}")
    if check_patch_embedding_accepts_36_channels(expert, device="cpu") != (1, 5120, 1, 1, 1):
        raise ValueError("expected real Wan2.2 patch_embedding to accept 36 channels")


def _check_forward_smoke_1gpu(args: argparse.Namespace) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("forward smoke 1 GPU requires CUDA")
    raise RuntimeError("forward smoke 1 GPU must be launched via slurm/stage0_sanity.sbatch after all checkpoints are available")


def _check_ddp_smoke_2gpu(args: argparse.Namespace) -> None:
    del args
    raise RuntimeError("2 GPU DDP smoke must be launched via slurm/stage_a0_2gpu.sbatch")


SANITY_ITEMS: tuple[SanityItem, ...] = (
    SanityItem("load_checkpoints", _check_load_checkpoints),
    SanityItem("official_demo", _check_official_demo),
    SanityItem("dataset_one_uuid", _check_dataset_one_uuid),
    SanityItem("plucker_math", _check_plucker_math),
    SanityItem("lora_param_count", _check_lora_param_count),
    SanityItem("forward_smoke_1gpu", _check_forward_smoke_1gpu),
    SanityItem("ddp_smoke_2gpu", _check_ddp_smoke_2gpu),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stop-after", type=int, default=len(SANITY_ITEMS))
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--python", type=str, default="/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python")
    parser.add_argument("--text-cache", type=Path, default=Path("text_cache"))
    parser.add_argument("--official-demo-command", nargs="+", default=None)
    parser.add_argument("--skip-official-demo", action="store_true")
    parser.add_argument("--skip-heavy-load", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    for idx, item in enumerate(SANITY_ITEMS, start=1):
        if idx > args.stop_after:
            break
        try:
            item.fn(args)
        except Exception as exc:
            raise SystemExit(f"sanity item {idx} ({item.name}) failed: {exc}") from exc
        print(f"sanity item {idx} ({item.name}) passed", flush=True)


if __name__ == "__main__":
    main()
