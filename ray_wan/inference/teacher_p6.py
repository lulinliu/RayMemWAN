from __future__ import annotations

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
from ray_wan.training.forward_ray_p5 import build_p5_dynamic_plucker_streams
from ray_wan.training.forward_ray_p6 import (
    FRONT_IDX,
    P6_NUM_STREAMS,
    P6_TARGET_STREAM_INDEX,
    P6_TARGET_VIEWS,
    p6_graph_layout,
)
from ray_wan.training.schedulers import FlowMatchScheduler


class TextEncoderLike(Protocol):
    def encode_cached(self, prompt: str) -> tuple[torch.Tensor, torch.Tensor]: ...
    def null_cached(self) -> tuple[torch.Tensor, torch.Tensor]: ...


@dataclass
class RayWanP6InferenceBundle:
    vae: object
    dit: torch.nn.Module
    text_encoder: TextEncoderLike
    scheduler: FlowMatchScheduler
    last_condition_preserved: bool = False


@dataclass(frozen=True)
class P6InferenceStreams:
    z_streams: torch.Tensor
    stream_view_ids: torch.Tensor
    stream_role_ids: torch.Tensor
    stream_available_mask: torch.Tensor


def _as_batched_latent(z: torch.Tensor, name: str) -> torch.Tensor:
    if z.ndim == 4:
        z_batched = z.unsqueeze(0)
    elif z.ndim == 5:
        z_batched = z
    else:
        raise ValueError(f"expected {name} shape (16,T,H,W) or (B,16,T,H,W), got {tuple(z.shape)}")
    if z_batched.shape[1] != 16:
        raise ValueError(f"expected {name} latent channel dim 16, got {tuple(z_batched.shape)}")
    return z_batched


def build_p6_inference_streams(
    z_front: torch.Tensor,
    target_view: int,
    condition_latents: dict[int, torch.Tensor] | None = None,
    target_noise: torch.Tensor | None = None,
    generator: torch.Generator | None = None,
) -> P6InferenceStreams:
    z_front_batched = _as_batched_latent(z_front, "z_front")
    layout = p6_graph_layout(target_view, device=z_front_batched.device)
    batch = z_front_batched.shape[0]
    z_streams = z_front_batched.new_zeros(batch, P6_NUM_STREAMS, *z_front_batched.shape[1:])
    z_streams[:, FRONT_IDX] = z_front_batched

    available = layout.stream_available_mask.clone()
    condition_latents = {} if condition_latents is None else condition_latents
    for stream_idx in range(1, P6_TARGET_STREAM_INDEX):
        view_id = int(layout.stream_view_ids[stream_idx].item())
        if not bool(layout.stream_available_mask[stream_idx].item()) or view_id not in condition_latents:
            available[stream_idx] = False
            continue
        z_cond = _as_batched_latent(condition_latents[view_id].to(device=z_front_batched.device), f"condition_latents[{view_id}]")
        if tuple(z_cond.shape) != tuple(z_front_batched.shape):
            raise ValueError(f"expected condition view {view_id} latent shape {tuple(z_front_batched.shape)}, got {tuple(z_cond.shape)}")
        z_streams[:, stream_idx] = z_cond

    target_shape = (batch, *z_front_batched.shape[1:])
    if target_noise is None:
        target_noise = torch.randn(
            target_shape,
            device=z_front_batched.device,
            dtype=z_front_batched.dtype,
            generator=generator,
        )
    if tuple(target_noise.shape) != target_shape:
        raise ValueError(f"expected target_noise shape {target_shape}, got {tuple(target_noise.shape)}")
    z_streams[:, P6_TARGET_STREAM_INDEX] = target_noise.to(device=z_front_batched.device, dtype=z_front_batched.dtype)
    return P6InferenceStreams(
        z_streams=z_streams,
        stream_view_ids=layout.stream_view_ids,
        stream_role_ids=layout.stream_role_ids,
        stream_available_mask=available,
    )


def build_p6_plucker_streams(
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


def _reset_condition_streams(z_streams: torch.Tensor, reference: torch.Tensor, available: torch.Tensor) -> None:
    for stream_idx in range(P6_TARGET_STREAM_INDEX):
        if bool(available[stream_idx].item()):
            z_streams[:, stream_idx] = reference[:, stream_idx]
        else:
            z_streams[:, stream_idx].zero_()


@torch.no_grad()
def inference_p6_single_target(
    z_front: torch.Tensor,
    K_all: torch.Tensor,
    E_all: torch.Tensor,
    T_anchor_front: torch.Tensor,
    text_prompt: str,
    bundle: RayWanP6InferenceBundle,
    target_view: int,
    condition_latents: dict[int, torch.Tensor] | None = None,
    num_steps: int = 40,
    guide_scale: float = 3.5,
    start_sigma: float = 1.0,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    device = z_front.device
    streams = build_p6_inference_streams(
        z_front,
        target_view,
        condition_latents=condition_latents,
        generator=generator,
    )
    z_streams = streams.z_streams
    condition_reference = z_streams[:, :P6_TARGET_STREAM_INDEX].clone()
    latent_frames = z_streams.shape[3]
    h_tok = z_streams.shape[-2] // 2
    w_tok = z_streams.shape[-1] // 2
    plucker_streams = build_p6_plucker_streams(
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
        _reset_condition_streams(z_streams, condition_reference, streams.stream_available_mask)
        v_cond = bundle.dit(
            z_streams,
            sigma,
            text_emb,
            text_mask,
            plucker_streams,
            streams.stream_view_ids,
            streams.stream_role_ids,
            T_anchor_front_batched,
            streams.stream_available_mask,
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
            streams.stream_available_mask,
        )
        v_pred = v_uncond + guide_scale * (v_cond - v_uncond)
        z_streams[:, P6_TARGET_STREAM_INDEX] = z_streams[:, P6_TARGET_STREAM_INDEX] + (
            sigma_next - sigma_value
        ).view(1, 1, 1, 1, 1) * v_pred[:, P6_TARGET_STREAM_INDEX]
        _reset_condition_streams(z_streams, condition_reference, streams.stream_available_mask)

    bundle.last_condition_preserved = bool(torch.equal(z_streams[:, :P6_TARGET_STREAM_INDEX], condition_reference))
    return z_streams[0, P6_TARGET_STREAM_INDEX]


@torch.no_grad()
def inference_p6(
    front_rgb: torch.Tensor,
    K_all: torch.Tensor,
    E_all: torch.Tensor,
    T_anchor_front: torch.Tensor,
    text_prompt: str,
    bundle: RayWanP6InferenceBundle,
    num_steps: int = 40,
    guide_scale: float = 3.5,
    start_sigma: float = 1.0,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    z_front = _encode_front(bundle.vae, front_rgb).to(device=front_rgb.device)
    generated: dict[int, torch.Tensor] = {}
    for target_view in P6_TARGET_VIEWS:
        generated[target_view] = inference_p6_single_target(
            z_front,
            K_all,
            E_all,
            T_anchor_front,
            text_prompt,
            bundle,
            target_view,
            condition_latents=generated,
            num_steps=num_steps,
            guide_scale=guide_scale,
            start_sigma=start_sigma,
            generator=generator,
        )
    targets = torch.stack([generated[view_id] for view_id in P6_TARGET_VIEWS], dim=0)
    return _decode_targets(bundle.vae, targets)


inference = inference_p6

