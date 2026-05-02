from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import torch

from ray_wan.inference.teacher_p4 import RayWanP4InferenceBundle, inference_p4
from ray_wan.training.schedulers import FlowMatchScheduler


class TextEncoderLike(Protocol):
    def encode_cached(self, prompt: str) -> tuple[torch.Tensor, torch.Tensor]: ...
    def null_cached(self) -> tuple[torch.Tensor, torch.Tensor]: ...


@dataclass
class RayWanP4Wan21InferenceBundle:
    vae: object
    dit: torch.nn.Module
    text_encoder: TextEncoderLike
    scheduler: FlowMatchScheduler
    last_front_preserved: bool = False


@torch.no_grad()
def inference_p4_wan21(
    front_rgb: torch.Tensor,
    K_all: torch.Tensor,
    E_all: torch.Tensor,
    T_anchor_front: torch.Tensor,
    text_prompt: str,
    target_views: list[int],
    bundle: RayWanP4Wan21InferenceBundle,
    num_steps: int = 40,
    guide_scale: float = 3.5,
    start_sigma: float = 1.0,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    p4_bundle = RayWanP4InferenceBundle(
        vae=bundle.vae,
        low_dit=bundle.dit,
        high_dit=None,
        text_encoder=bundle.text_encoder,
        scheduler=bundle.scheduler,
    )
    out = inference_p4(
        front_rgb,
        K_all,
        E_all,
        T_anchor_front,
        text_prompt,
        target_views,
        p4_bundle,
        num_steps=num_steps,
        guide_scale=guide_scale,
        start_sigma=start_sigma,
        generator=generator,
    )
    bundle.last_front_preserved = p4_bundle.last_front_preserved
    return out


inference = inference_p4_wan21
