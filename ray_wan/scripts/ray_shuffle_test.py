from __future__ import annotations

import argparse
from pathlib import Path

import torch


def shuffle_camera_rays(plucker: torch.Tensor, order: torch.Tensor | None = None) -> torch.Tensor:
    if plucker.ndim != 6 or plucker.shape[1] != 6:
        raise ValueError(f"expected plucker shape (B, 6, T, 6, H, W), got {tuple(plucker.shape)}")
    if order is None:
        order = torch.randperm(6, device=plucker.device)
    if order.shape != (6,):
        raise ValueError(f"expected order shape (6,), got {tuple(order.shape)}")
    return plucker[:, order]


def swap_camera_ids(view_ids: torch.Tensor, order: torch.Tensor | None = None) -> torch.Tensor:
    if view_ids.shape != (6,):
        raise ValueError(f"expected view_ids shape (6,), got {tuple(view_ids.shape)}")
    if order is None:
        order = torch.randperm(6, device=view_ids.device)
    if order.shape != (6,):
        raise ValueError(f"expected order shape (6,), got {tuple(order.shape)}")
    return view_ids[order]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--mode", choices=("ray_shuffle", "camera_id_swap"), required=True)
    args = parser.parse_args()
    raise SystemExit(f"{args.mode} requires trained inference checkpoints; requested checkpoint {args.checkpoint}")


if __name__ == "__main__":
    main()
