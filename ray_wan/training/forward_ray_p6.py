from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist

from ray_wan.data.transforms import se3_log_rotation_angle
from ray_wan.models.ray_wan_dit_p6_vace import RayWanDiTP6VACE
from ray_wan.training.forward_ray import RayTrainingComponents
from ray_wan.training.forward_ray_p3 import _prepare_z_all_for_p3, _resolve_batch_device
from ray_wan.training.forward_ray_p5 import (
    FRONT_IDX,
    P5_ROLE_CONDITION,
    P5_ROLE_TARGET,
    build_p5_dynamic_plucker_streams,
)
from ray_wan.training.forward_ray_wan21 import sample_sigma_unified
from ray_wan.training.schedulers import FlowMatchScheduler


P6_TARGET_VIEWS = (1, 2, 3, 4, 5)
P6_NUM_STREAMS = 4
P6_TARGET_STREAM_INDEX = 3
P6_ADJACENT_SLOTS = 2
P6_CAMERA_GRAPH: tuple[tuple[int, int], ...] = (
    (0, 1),
    (0, 2),
    (1, 3),
    (2, 4),
    (3, 5),
    (4, 5),
)


@dataclass(frozen=True)
class P6GraphLayout:
    target_view: int
    adjacent_views: tuple[int, ...]
    stream_view_ids: torch.Tensor
    stream_role_ids: torch.Tensor
    stream_available_mask: torch.Tensor


@dataclass
class P6StreamBatch:
    z_streams: torch.Tensor
    v_target: torch.Tensor
    target_clean: torch.Tensor
    target_noise: torch.Tensor
    layout: P6GraphLayout
    adjacent_condition_noise_sigma: torch.Tensor


@dataclass
class RayTrainingStepP6Output:
    loss: torch.Tensor
    metrics: dict[str, torch.Tensor | str | list[int] | float | int]
    sigma: torch.Tensor
    v_pred: torch.Tensor
    v_target: torch.Tensor


def canonical_p6_target_view(target_view: int | torch.Tensor | None = None) -> int:
    if target_view is None:
        raise ValueError("P6 target_view must be provided")
    view = int(target_view.item() if isinstance(target_view, torch.Tensor) else target_view)
    if view not in P6_TARGET_VIEWS:
        raise ValueError(f"P6 target view must be one of {P6_TARGET_VIEWS}, got {view}")
    return view


def p6_nonfront_neighbors(target_view: int) -> tuple[int, ...]:
    target = canonical_p6_target_view(target_view)
    neighbors: list[int] = []
    for src, dst in P6_CAMERA_GRAPH:
        if src == target and dst != FRONT_IDX:
            neighbors.append(dst)
        if dst == target and src != FRONT_IDX:
            neighbors.append(src)
    neighbors = sorted(set(neighbors))
    if len(neighbors) > P6_ADJACENT_SLOTS:
        raise ValueError(f"P6 supports at most {P6_ADJACENT_SLOTS} adjacent views, got {neighbors}")
    return tuple(neighbors)


def sample_p6_target_view(generator: torch.Generator | None = None) -> int:
    idx = int(torch.randint(len(P6_TARGET_VIEWS), (1,), generator=generator).item())
    return P6_TARGET_VIEWS[idx]


def broadcast_p6_target_view(target_view: int | None, device: torch.device) -> int:
    if not (dist.is_available() and dist.is_initialized()):
        if target_view is None:
            raise ValueError("target_view must be provided in single-process P6 target resolution")
        return canonical_p6_target_view(target_view)

    buffer = torch.zeros(1, dtype=torch.long, device=device)
    if dist.get_rank() == 0:
        if target_view is None:
            raise ValueError("rank 0 target_view must be provided for P6 broadcast")
        buffer[0] = canonical_p6_target_view(target_view)
    dist.broadcast(buffer, src=0)
    return canonical_p6_target_view(buffer[0])


def resolve_p6_target_view(device: torch.device) -> int:
    target_local = (
        sample_p6_target_view()
        if (not dist.is_available() or not dist.is_initialized() or dist.get_rank() == 0)
        else None
    )
    return broadcast_p6_target_view(target_local, device)


def p6_graph_layout(target_view: int, device: torch.device | str | None = None) -> P6GraphLayout:
    target = canonical_p6_target_view(target_view)
    adjacent = p6_nonfront_neighbors(target)
    slot_views = list(adjacent) + [FRONT_IDX] * (P6_ADJACENT_SLOTS - len(adjacent))
    available = [1, *([1] * len(adjacent)), *([0] * (P6_ADJACENT_SLOTS - len(adjacent))), 1]
    stream_view_ids = torch.tensor([FRONT_IDX, *slot_views, target], device=device, dtype=torch.long)
    stream_role_ids = torch.tensor(
        [P5_ROLE_CONDITION, P5_ROLE_CONDITION, P5_ROLE_CONDITION, P5_ROLE_TARGET],
        device=device,
        dtype=torch.long,
    )
    stream_available_mask = torch.tensor(available, device=device, dtype=torch.bool)
    return P6GraphLayout(
        target_view=target,
        adjacent_views=adjacent,
        stream_view_ids=stream_view_ids,
        stream_role_ids=stream_role_ids,
        stream_available_mask=stream_available_mask,
    )


def _sample_adjacent_condition_sigma(
    batch: int,
    device: torch.device,
    dtype: torch.dtype,
    noise_prob: float,
    noise_min: float,
    noise_max: float,
    available_adjacent: torch.Tensor,
) -> torch.Tensor:
    if not 0.0 <= float(noise_prob) <= 1.0:
        raise ValueError(f"expected adjacent_condition_noise_prob in [0, 1], got {noise_prob}")
    if noise_min < 0 or noise_max < noise_min:
        raise ValueError(f"expected 0 <= noise_min <= noise_max, got {noise_min}, {noise_max}")
    sigma = torch.zeros(batch, P6_ADJACENT_SLOTS, device=device, dtype=dtype)
    if noise_prob == 0.0 or noise_max == 0.0:
        return sigma
    apply = torch.rand(batch, P6_ADJACENT_SLOTS, device=device) < float(noise_prob)
    apply = apply & available_adjacent.view(1, P6_ADJACENT_SLOTS).to(device=device, dtype=torch.bool)
    sampled = noise_min + (noise_max - noise_min) * torch.rand(batch, P6_ADJACENT_SLOTS, device=device, dtype=dtype)
    return torch.where(apply, sampled, sigma)


def build_p6_streams_from_latents(
    z_all: torch.Tensor,
    sigma: torch.Tensor,
    target_view: int,
    adjacent_condition_noise_prob: float = 0.30,
    adjacent_condition_noise_min: float = 0.02,
    adjacent_condition_noise_max: float = 0.15,
    target_noise: torch.Tensor | None = None,
    adjacent_noise: torch.Tensor | None = None,
) -> P6StreamBatch:
    if z_all.ndim != 6 or z_all.shape[1] != 6 or z_all.shape[2] != 16:
        raise ValueError(f"expected z_all shape (B, 6, 16, T, H, W), got {tuple(z_all.shape)}")
    batch = z_all.shape[0]
    if sigma.shape != (batch,):
        raise ValueError(f"expected sigma shape ({batch},), got {tuple(sigma.shape)}")
    layout = p6_graph_layout(target_view, device=z_all.device)
    target_clean = z_all[:, layout.target_view : layout.target_view + 1]
    if target_noise is None:
        target_noise = torch.randn_like(target_clean)
    if tuple(target_noise.shape) != tuple(target_clean.shape):
        raise ValueError(f"expected target_noise shape {tuple(target_clean.shape)}, got {tuple(target_noise.shape)}")
    sigma_b = sigma.view(batch, 1, 1, 1, 1, 1).to(dtype=z_all.dtype)
    target_noisy = (1.0 - sigma_b) * target_clean + sigma_b * target_noise.to(device=z_all.device, dtype=z_all.dtype)
    v_target = target_noise.to(device=z_all.device, dtype=z_all.dtype) - target_clean

    z_streams = z_all.new_zeros(batch, P6_NUM_STREAMS, *z_all.shape[2:])
    z_streams[:, 0] = z_all[:, FRONT_IDX]
    available_adjacent = layout.stream_available_mask[1:3]
    adjacent_sigma = _sample_adjacent_condition_sigma(
        batch,
        z_all.device,
        z_all.dtype,
        adjacent_condition_noise_prob,
        adjacent_condition_noise_min,
        adjacent_condition_noise_max,
        available_adjacent,
    )
    if adjacent_noise is None:
        adjacent_noise = torch.randn(batch, P6_ADJACENT_SLOTS, *z_all.shape[2:], device=z_all.device, dtype=z_all.dtype)
    expected_adj_noise = (batch, P6_ADJACENT_SLOTS, *z_all.shape[2:])
    if tuple(adjacent_noise.shape) != expected_adj_noise:
        raise ValueError(f"expected adjacent_noise shape {expected_adj_noise}, got {tuple(adjacent_noise.shape)}")
    adjacent_noise = adjacent_noise.to(device=z_all.device, dtype=z_all.dtype)
    for slot_idx, view_id in enumerate(layout.stream_view_ids[1:3].detach().cpu().tolist(), start=1):
        if not bool(layout.stream_available_mask[slot_idx].item()):
            continue
        clean = z_all[:, int(view_id)]
        cond_sigma = adjacent_sigma[:, slot_idx - 1].view(batch, 1, 1, 1, 1)
        z_streams[:, slot_idx] = (1.0 - cond_sigma) * clean + cond_sigma * adjacent_noise[:, slot_idx - 1]
    z_streams[:, P6_TARGET_STREAM_INDEX] = target_noisy[:, 0]
    return P6StreamBatch(
        z_streams=z_streams,
        v_target=v_target,
        target_clean=target_clean,
        target_noise=target_noise,
        layout=layout,
        adjacent_condition_noise_sigma=adjacent_sigma,
    )


def training_step_ray_p6(
    batch: dict[str, Any],
    components: RayTrainingComponents,
    scheduler: FlowMatchScheduler,
    device: torch.device | str | None = None,
    target_view: int | None = None,
    adjacent_condition_noise_prob: float = 0.30,
    adjacent_condition_noise_min: float = 0.02,
    adjacent_condition_noise_max: float = 0.15,
) -> RayTrainingStepP6Output:
    resolved_device = _resolve_batch_device(batch, device)
    target = canonical_p6_target_view(target_view) if target_view is not None else resolve_p6_target_view(resolved_device)
    adjacent_views = list(p6_nonfront_neighbors(target))
    needed_views = sorted(set([target, *adjacent_views]))
    z_all = _prepare_z_all_for_p3(batch, components, resolved_device, needed_views)
    sigma = sample_sigma_unified(z_all.shape[0], scheduler, resolved_device).to(dtype=z_all.dtype)
    streams = build_p6_streams_from_latents(
        z_all,
        sigma,
        target,
        adjacent_condition_noise_prob=adjacent_condition_noise_prob,
        adjacent_condition_noise_min=adjacent_condition_noise_min,
        adjacent_condition_noise_max=adjacent_condition_noise_max,
    )

    if "T_anchor_front" not in batch:
        raise KeyError("P6 training requires batch['T_anchor_front']")
    K = batch["K"].to(device=resolved_device, dtype=torch.float32)
    E_rig = batch["E"].to(device=resolved_device, dtype=torch.float32)
    T_anchor_front = batch["T_anchor_front"].to(device=resolved_device, dtype=torch.float32)
    h_tok = z_all.shape[-2] // 2
    w_tok = z_all.shape[-1] // 2
    latent_frames = z_all.shape[3]
    with torch.no_grad():
        plucker = build_p5_dynamic_plucker_streams(
            K,
            E_rig,
            T_anchor_front,
            streams.layout.stream_view_ids,
            latent_frames=latent_frames,
            h_tok=h_tok,
            w_tok=w_tok,
            dtype=z_all.dtype,
        )

    dit = components.low_dit
    if dit is None:
        raise ValueError("P6 requires components.low_dit")
    v_pred = dit(
        streams.z_streams,
        sigma,
        batch["text_emb"].to(resolved_device),
        batch["text_mask"].to(resolved_device),
        plucker,
        streams.layout.stream_view_ids,
        streams.layout.stream_role_ids,
        T_anchor_front,
        streams.layout.stream_available_mask,
    )
    pred_target = v_pred[:, P6_TARGET_STREAM_INDEX : P6_TARGET_STREAM_INDEX + 1]
    loss = ((pred_target - streams.v_target) ** 2).mean()
    front_translation_norm = T_anchor_front[:, :latent_frames, :3, 3].norm(dim=-1)
    cond_sigma = streams.adjacent_condition_noise_sigma
    metrics: dict[str, torch.Tensor | str | list[int] | float | int] = {
        "loss": loss.detach(),
        "stage": "unified",
        "training_method": "p6_graph_single_target_completion",
        "target_view": int(target),
        "condition_view_ids": [int(item) for item in streams.layout.stream_view_ids[:3].detach().cpu().tolist()],
        "condition_available_mask": [int(item) for item in streams.layout.stream_available_mask[:3].detach().cpu().tolist()],
        "stream_view_ids": [int(item) for item in streams.layout.stream_view_ids.detach().cpu().tolist()],
        "stream_role_ids": [int(item) for item in streams.layout.stream_role_ids.detach().cpu().tolist()],
        "sigma_mean": sigma.detach().float().mean(),
        "sigma_min": sigma.detach().float().min(),
        "sigma_max": sigma.detach().float().max(),
        "adjacent_condition_noise_sigma_mean": cond_sigma.detach().float().mean(),
        "adjacent_condition_noise_sigma_max": cond_sigma.detach().float().max(),
        "front_translation_norm_mean": front_translation_norm.mean().detach(),
        "front_translation_norm_max": front_translation_norm.max().detach(),
        "front_rotation_angle_max": se3_log_rotation_angle(T_anchor_front[:, :latent_frames]).abs().max().detach(),
    }
    if isinstance(dit, RayWanDiTP6VACE):
        metrics["sync_temporal_window"] = int(dit.sync_temporal_window)
    else:
        sync_window = getattr(dit, "sync_temporal_window", None)
        if sync_window is not None:
            metrics["sync_temporal_window"] = int(sync_window)
    metrics[f"flow_view_{target}"] = loss.detach()
    return RayTrainingStepP6Output(loss=loss, metrics=metrics, sigma=sigma.detach(), v_pred=v_pred, v_target=streams.v_target)
