from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol

import torch

from ray_wan.inference.teacher_p3 import (
    _decode_targets,
    _encode_front,
    _ensure_batched_mask,
    _ensure_batched_text,
    sigmas_descending_from_start,
)
from ray_wan.training.forward_ray_p5 import (
    FRONT_IDX,
    P5_TARGET_VIEWS,
    build_p5_dynamic_plucker_streams,
    canonical_p5_target_views,
    p5_stream_ids,
)
from ray_wan.training.schedulers import FlowMatchScheduler


class TextEncoderLike(Protocol):
    def encode_cached(self, prompt: str) -> tuple[torch.Tensor, torch.Tensor]: ...
    def null_cached(self) -> tuple[torch.Tensor, torch.Tensor]: ...


@dataclass
class RayWanP5InferenceBundle:
    vae: object
    dit: torch.nn.Module
    text_encoder: TextEncoderLike
    scheduler: FlowMatchScheduler
    last_front_preserved: bool = False


@dataclass(frozen=True)
class P5InferenceStreams:
    z_streams: torch.Tensor
    stream_view_ids: torch.Tensor
    stream_role_ids: torch.Tensor


def build_canonical_p5_streams(
    z_front: torch.Tensor,
    target_views: list[int] | tuple[int, ...] | None = None,
    shared_noise_alpha: float = 0.5,
    private_noise: torch.Tensor | None = None,
    shared_noise: torch.Tensor | None = None,
    generator: torch.Generator | None = None,
) -> P5InferenceStreams:
    if z_front.ndim == 4:
        z_front_batched = z_front.unsqueeze(0)
    elif z_front.ndim == 5:
        z_front_batched = z_front
    else:
        raise ValueError(f"expected z_front shape (16,T,H,W) or (B,16,T,H,W), got {tuple(z_front.shape)}")
    if z_front_batched.shape[1] != 16:
        raise ValueError(f"expected z_front latent channel dim 16, got {tuple(z_front_batched.shape)}")
    if not 0.0 <= float(shared_noise_alpha) <= 1.0:
        raise ValueError(f"expected shared_noise_alpha in [0, 1], got {shared_noise_alpha}")

    views = canonical_p5_target_views(target_views)
    batch = z_front_batched.shape[0]
    target_shape = (batch, len(views), *z_front_batched.shape[1:])
    if private_noise is None:
        private_noise = torch.randn(
            target_shape,
            device=z_front_batched.device,
            dtype=z_front_batched.dtype,
            generator=generator,
        )
    if tuple(private_noise.shape) != target_shape:
        raise ValueError(f"expected private_noise shape {target_shape}, got {tuple(private_noise.shape)}")
    if shared_noise is None:
        shared_noise = torch.randn(
            (batch, 1, *z_front_batched.shape[1:]),
            device=z_front_batched.device,
            dtype=z_front_batched.dtype,
            generator=generator,
        )
    expected_shared = (batch, 1, *z_front_batched.shape[1:])
    if tuple(shared_noise.shape) != expected_shared:
        raise ValueError(f"expected shared_noise shape {expected_shared}, got {tuple(shared_noise.shape)}")

    alpha = float(shared_noise_alpha)
    target_noise = alpha * shared_noise.to(device=z_front_batched.device, dtype=z_front_batched.dtype)
    target_noise = target_noise + math.sqrt(max(0.0, 1.0 - alpha * alpha)) * private_noise.to(
        device=z_front_batched.device,
        dtype=z_front_batched.dtype,
    )
    stream_view_ids, stream_role_ids = p5_stream_ids(views, device=z_front_batched.device)
    z_streams = torch.cat([z_front_batched.unsqueeze(1), target_noise], dim=1)
    return P5InferenceStreams(
        z_streams=z_streams,
        stream_view_ids=stream_view_ids,
        stream_role_ids=stream_role_ids,
    )


def build_p5_plucker_streams(
    K_all: torch.Tensor,
    E_all: torch.Tensor,
    T_anchor_front: torch.Tensor,
    stream_view_ids: torch.Tensor,
    latent_frames: int,
    h_tok: int,
    w_tok: int,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    if K_all.ndim != 3 or K_all.shape != (6, 3, 3):
        raise ValueError(f"expected K_all shape (6,3,3), got {tuple(K_all.shape)}")
    if E_all.ndim != 3 or E_all.shape != (6, 4, 4):
        raise ValueError(f"expected E_all shape (6,4,4), got {tuple(E_all.shape)}")
    if T_anchor_front.ndim != 3 or T_anchor_front.shape[-2:] != (4, 4):
        raise ValueError(f"expected T_anchor_front shape (T,4,4), got {tuple(T_anchor_front.shape)}")
    return build_p5_dynamic_plucker_streams(
        K_all.unsqueeze(0).to(device=stream_view_ids.device, dtype=torch.float32),
        E_all.unsqueeze(0).to(device=stream_view_ids.device, dtype=torch.float32),
        T_anchor_front.unsqueeze(0).to(device=stream_view_ids.device, dtype=torch.float32),
        stream_view_ids,
        latent_frames=latent_frames,
        h_tok=h_tok,
        w_tok=w_tok,
        dtype=dtype,
    )


@torch.no_grad()
def inference_p5(
    front_rgb: torch.Tensor,
    K_all: torch.Tensor,
    E_all: torch.Tensor,
    T_anchor_front: torch.Tensor,
    text_prompt: str,
    bundle: RayWanP5InferenceBundle,
    target_views: list[int] | tuple[int, ...] | None = None,
    num_steps: int = 40,
    guide_scale: float = 3.5,
    start_sigma: float = 1.0,
    shared_noise_alpha: float = 0.5,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    device = front_rgb.device
    views = canonical_p5_target_views(P5_TARGET_VIEWS if target_views is None else target_views)
    z_front = _encode_front(bundle.vae, front_rgb).to(device=device)
    streams = build_canonical_p5_streams(
        z_front,
        views,
        shared_noise_alpha=shared_noise_alpha,
        generator=generator,
    )
    z_streams = streams.z_streams
    z_front_batched = z_front.unsqueeze(0)
    latent_frames = z_streams.shape[3]
    h_tok = z_streams.shape[-2] // 2
    w_tok = z_streams.shape[-1] // 2
    plucker_streams = build_p5_plucker_streams(
        K_all.to(device),
        E_all.to(device),
        T_anchor_front.to(device),
        streams.stream_view_ids,
        latent_frames=latent_frames,
        h_tok=h_tok,
        w_tok=w_tok,
        dtype=z_streams.dtype,
    )
    T_anchor_front_batched = T_anchor_front.to(device=device, dtype=torch.float32).unsqueeze(0)

    text_emb, text_mask = bundle.text_encoder.encode_cached(text_prompt)
    null_emb, null_mask = bundle.text_encoder.null_cached()
    text_emb = _ensure_batched_text(text_emb, "text_emb").to(device=device)
    text_mask = _ensure_batched_mask(text_mask, "text_mask").to(device=device)
    null_emb = _ensure_batched_text(null_emb, "null_emb").to(device=device)
    null_mask = _ensure_batched_mask(null_mask, "null_mask").to(device=device)

    sigmas = sigmas_descending_from_start(bundle.scheduler, num_steps, start_sigma, device=device, dtype=z_streams.dtype)
    for sigma_value, sigma_next in zip(sigmas[:-1], sigmas[1:]):
        sigma = sigma_value.view(1)
        z_streams[:, FRONT_IDX] = z_front_batched
        v_cond = bundle.dit(
            z_streams,
            sigma,
            text_emb,
            text_mask,
            plucker_streams,
            streams.stream_view_ids,
            streams.stream_role_ids,
            T_anchor_front_batched,
        )
        v_uncond = bundle.dit(
            z_streams,
            sigma,
            null_emb,
            null_mask,
            plucker_streams,
            streams.stream_view_ids,
            streams.stream_role_ids,
            T_anchor_front_batched,
        )
        v_pred = v_uncond + guide_scale * (v_cond - v_uncond)
        z_streams = z_streams + (sigma_next - sigma_value).view(1, 1, 1, 1, 1, 1) * v_pred
        z_streams[:, FRONT_IDX] = z_front_batched

    bundle.last_front_preserved = bool(torch.equal(z_streams[:, FRONT_IDX], z_front_batched))
    return _decode_targets(bundle.vae, z_streams[0, 1:])


inference = inference_p5
