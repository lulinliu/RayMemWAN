from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import torch

from ray_wan.inference.teacher_p3 import RayWanP3InferenceBundle, inference_p3
from ray_wan.training.schedulers import FlowMatchScheduler


class TextEncoderLike(Protocol):
    def encode_cached(self, prompt: str) -> tuple[torch.Tensor, torch.Tensor]: ...
    def null_cached(self) -> tuple[torch.Tensor, torch.Tensor]: ...


@dataclass
class RayWanP3Wan21InferenceBundle:
    vae: object
    dit: torch.nn.Module
    text_encoder: TextEncoderLike
    scheduler: FlowMatchScheduler
    last_front_preserved: bool = False


@torch.no_grad()
def inference_p3_wan21(
    front_rgb: torch.Tensor,
    K_all: torch.Tensor,
    E_all: torch.Tensor,
    text_prompt: str,
    target_views: list[int],
    bundle: RayWanP3Wan21InferenceBundle,
    num_steps: int = 40,
    guide_scale: float = 3.5,
    start_sigma: float = 1.0,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    p3_bundle = RayWanP3InferenceBundle(
        vae=bundle.vae,
        low_dit=bundle.dit,
        high_dit=None,
        text_encoder=bundle.text_encoder,
        scheduler=bundle.scheduler,
    )
    out = inference_p3(
        front_rgb,
        K_all,
        E_all,
        text_prompt,
        target_views,
        p3_bundle,
        num_steps=num_steps,
        guide_scale=guide_scale,
        start_sigma=start_sigma,
        generator=generator,
    )
    bundle.last_front_preserved = p3_bundle.last_front_preserved
    return out


inference = inference_p3_wan21
