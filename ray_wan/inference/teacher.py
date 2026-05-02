from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import torch

from ray_wan.models.wan_vae import normalize_rgb_for_wan_vae
from ray_wan.models.plucker import compute_plucker_rays
from ray_wan.training.schedulers import FlowMatchScheduler


class TextEncoderLike(Protocol):
    def encode_cached(self, prompt: str) -> tuple[torch.Tensor, torch.Tensor]: ...
    def null_cached(self) -> tuple[torch.Tensor, torch.Tensor]: ...


@dataclass
class RayWanInferenceBundle:
    vae: object
    low_dit: torch.nn.Module
    high_dit: torch.nn.Module
    text_encoder: TextEncoderLike
    scheduler: FlowMatchScheduler
    last_front_preserved: bool = False


def _encode_front(vae: object, front_rgb: torch.Tensor) -> torch.Tensor:
    if front_rgb.ndim != 4 or front_rgb.shape[1] != 3:
        raise ValueError(f"expected front_rgb shape (T, 3, H, W), got {tuple(front_rgb.shape)}")
    video = normalize_rgb_for_wan_vae(front_rgb.permute(1, 0, 2, 3).contiguous(), source_range="raw_0_255")
    encoded = vae.encode([video])[0]
    return encoded


def _decode_targets(vae: object, z_targets: torch.Tensor) -> torch.Tensor:
    decoded = vae.decode([item for item in z_targets])
    return torch.stack(decoded, dim=0)


def sigmas_descending_from_start(
    scheduler: FlowMatchScheduler,
    num_steps: int,
    start_sigma: float,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    if num_steps <= 0:
        raise ValueError(f"expected num_steps > 0, got {num_steps}")
    if not 0.0 <= start_sigma <= 1.0:
        raise ValueError(f"expected start_sigma in [0, 1], got {start_sigma}")
    start = torch.tensor(float(start_sigma), device=device, dtype=dtype)
    start_t = scheduler.t_for_sigma(start)
    # num_steps is the number of denoising intervals, so include the terminal
    # sigma=0 boundary as an extra point.
    t = torch.linspace(float(start_t), 0.0, num_steps + 1, device=device, dtype=dtype)
    return scheduler.sigmas_for(t)


@torch.no_grad()
def inference(
    front_rgb: torch.Tensor,
    K_all: torch.Tensor,
    E_all: torch.Tensor,
    text_prompt: str,
    bundle: RayWanInferenceBundle,
    num_steps: int = 40,
    guide_scale: float = 3.5,
    start_sigma: float = 1.0,
    high_switch_sigma: float = 0.900,
    use_high_expert: bool = True,
) -> torch.Tensor:
    device = front_rgb.device
    z_front = _encode_front(bundle.vae, front_rgb).to(device)
    z_targets = torch.randn(5, *z_front.shape, device=device, dtype=z_front.dtype)
    z = torch.cat([z_front.unsqueeze(0), z_targets], dim=0).unsqueeze(0)
    plucker = compute_plucker_rays(
        K_all.unsqueeze(0).to(device),
        E_all.unsqueeze(0).to(device),
        h_tok=z.shape[-2] // 2,
        w_tok=z.shape[-1] // 2,
    )
    plucker = plucker[:, :, : z.shape[3]]
    text_emb, text_mask = bundle.text_encoder.encode_cached(text_prompt)
    null_emb, null_mask = bundle.text_encoder.null_cached()
    text_emb = text_emb.to(device)
    text_mask = text_mask.to(device)
    null_emb = null_emb.to(device)
    null_mask = null_mask.to(device)
    view_ids = torch.arange(6, device=device)

    sigmas = sigmas_descending_from_start(bundle.scheduler, num_steps, start_sigma, device=device, dtype=z.dtype)
    for sigma_value, next_sigma in zip(sigmas[:-1], sigmas[1:]):
        sigma = sigma_value.view(1)
        expert = bundle.high_dit if use_high_expert and float(sigma_value) > high_switch_sigma else bundle.low_dit
        z[:, 0] = z_front
        v_cond = expert(z, sigma, text_emb, text_mask, plucker, view_ids)
        v_uncond = expert(z, sigma, null_emb, null_mask, plucker, view_ids)
        v_pred = v_uncond + guide_scale * (v_cond - v_uncond)
        z = z + (next_sigma - sigma_value).view(1, 1, 1, 1, 1, 1) * v_pred
        z[:, 0] = z_front

    bundle.last_front_preserved = bool(torch.allclose(z[:, 0], z_front.unsqueeze(0)))
    return _decode_targets(bundle.vae, z[0, 1:6])
