from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import torch

from ray_wan.data.transforms import se3_inverse
from ray_wan.models.plucker import compute_plucker_rays
from ray_wan.training.schedulers import FlowMatchScheduler
from ray_wan.inference.teacher_p3 import (
    _decode_targets,
    _encode_front,
    _ensure_batched_mask,
    _ensure_batched_text,
    _normalize_target_first_latents,
    build_canonical_p3_streams,
    canonical_p3_stream_ids,
    sigmas_descending_from_start,
    validate_p3_target_views,
)


FRONT_IDX = 0


class TextEncoderLike(Protocol):
    def encode_cached(self, prompt: str) -> tuple[torch.Tensor, torch.Tensor]: ...
    def null_cached(self) -> tuple[torch.Tensor, torch.Tensor]: ...


@dataclass
class RayWanP4InferenceBundle:
    vae: object
    low_dit: torch.nn.Module
    high_dit: torch.nn.Module | None
    text_encoder: TextEncoderLike
    scheduler: FlowMatchScheduler
    last_front_preserved: bool = False


def build_p4_plucker_streams(
    K_all: torch.Tensor,
    E_all: torch.Tensor,
    T_anchor_front: torch.Tensor,
    stream_view_ids: torch.Tensor,
    latent_frames: int,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    if K_all.ndim != 3 or K_all.shape != (6, 3, 3):
        raise ValueError(f"expected K_all shape (6,3,3), got {tuple(K_all.shape)}")
    if E_all.ndim != 3 or E_all.shape != (6, 4, 4):
        raise ValueError(f"expected E_all shape (6,4,4), got {tuple(E_all.shape)}")
    if T_anchor_front.ndim != 3 or T_anchor_front.shape[-2:] != (4, 4):
        raise ValueError(f"expected T_anchor_front shape (T,4,4), got {tuple(T_anchor_front.shape)}")
    if stream_view_ids.ndim != 1:
        raise ValueError(f"expected stream_view_ids shape (S,), got {tuple(stream_view_ids.shape)}")
    if latent_frames <= 0:
        raise ValueError(f"expected latent_frames > 0, got {latent_frames}")
    if T_anchor_front.shape[0] < latent_frames:
        raise ValueError(f"expected T_anchor_front temporal dim >= {latent_frames}, got {T_anchor_front.shape[0]}")

    device = stream_view_ids.device
    K = K_all.unsqueeze(0).to(device=device, dtype=torch.float32)
    E = E_all.to(device=device, dtype=torch.float32)
    T = T_anchor_front.to(device=device, dtype=torch.float32)
    E_front_cam = se3_inverse(E[FRONT_IDX : FRONT_IDX + 1]) @ E
    E_anchor_cam = T[None, :, None] @ E_front_cam[None, None]
    plucker_all = compute_plucker_rays(K, E_anchor_cam, h_tok=30, w_tok=52)
    plucker_streams = plucker_all[:, stream_view_ids]
    if plucker_streams.shape[2] < latent_frames:
        raise ValueError(f"expected plucker temporal dim >= {latent_frames}, got {plucker_streams.shape[2]}")
    plucker_streams = plucker_streams[:, :, :latent_frames]
    return plucker_streams if dtype is None else plucker_streams.to(dtype=dtype)


def _select_p4_expert(
    bundle: RayWanP4InferenceBundle,
    sigma: torch.Tensor,
    high_switch_sigma: float,
    use_high_expert: bool,
) -> torch.nn.Module:
    if use_high_expert and bundle.high_dit is not None and float(sigma.detach().float().cpu()) > high_switch_sigma:
        return bundle.high_dit
    return bundle.low_dit


@torch.no_grad()
def inference_p4(
    front_rgb: torch.Tensor,
    K_all: torch.Tensor,
    E_all: torch.Tensor,
    T_anchor_front: torch.Tensor,
    text_prompt: str,
    target_views: list[int],
    bundle: RayWanP4InferenceBundle,
    num_steps: int = 40,
    guide_scale: float = 3.5,
    start_sigma: float = 0.9,
    high_switch_sigma: float = 0.9,
    use_high_expert: bool = False,
    target_first_latents: torch.Tensor | None = None,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    device = front_rgb.device
    validate_p3_target_views(target_views)
    z_front = _encode_front(bundle.vae, front_rgb).to(device=device)
    streams = build_canonical_p3_streams(z_front, target_views, generator=generator)
    z_streams = streams.z_streams
    z_front_batched = z_front.unsqueeze(0)
    target_first_latents_batched = (
        _normalize_target_first_latents(target_first_latents, z_streams) if target_first_latents is not None else None
    )
    plucker_streams = build_p4_plucker_streams(
        K_all.to(device),
        E_all.to(device),
        T_anchor_front.to(device),
        streams.stream_view_ids,
        latent_frames=z_streams.shape[3],
        dtype=z_streams.dtype,
    )

    text_emb, text_mask = bundle.text_encoder.encode_cached(text_prompt)
    null_emb, null_mask = bundle.text_encoder.null_cached()
    text_emb = _ensure_batched_text(text_emb, "text_emb").to(device=device)
    text_mask = _ensure_batched_mask(text_mask, "text_mask").to(device=device)
    null_emb = _ensure_batched_text(null_emb, "null_emb").to(device=device)
    null_mask = _ensure_batched_mask(null_mask, "null_mask").to(device=device)

    sigmas = sigmas_descending_from_start(bundle.scheduler, num_steps, start_sigma, device=device, dtype=z_streams.dtype)
    for sigma_value, sigma_next in zip(sigmas[:-1], sigmas[1:]):
        sigma = sigma_value.view(1)
        expert = _select_p4_expert(bundle, sigma_value, high_switch_sigma, use_high_expert)
        z_streams[:, 0] = z_front_batched
        if target_first_latents_batched is not None:
            z_streams[:, 1:4, :, 0] = target_first_latents_batched
        v_cond = expert(
            z_streams,
            sigma,
            text_emb,
            text_mask,
            plucker_streams,
            streams.stream_view_ids,
            streams.stream_role_ids,
        )
        v_uncond = expert(
            z_streams,
            sigma,
            null_emb,
            null_mask,
            plucker_streams,
            streams.stream_view_ids,
            streams.stream_role_ids,
        )
        v_pred = v_uncond + guide_scale * (v_cond - v_uncond)
        z_streams = z_streams + (sigma_next - sigma_value).view(1, 1, 1, 1, 1, 1) * v_pred
        z_streams[:, 0] = z_front_batched
        if target_first_latents_batched is not None:
            z_streams[:, 1:4, :, 0] = target_first_latents_batched

    bundle.last_front_preserved = bool(torch.equal(z_streams[:, 0], z_front_batched))
    return _decode_targets(bundle.vae, z_streams[0, 1:4])


inference = inference_p4
