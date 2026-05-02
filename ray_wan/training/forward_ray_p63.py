from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from ray_wan.data.transforms import se3_log_rotation_angle
from ray_wan.models.ray_wan_dit_p61_vace import P61_TARGET_STREAM_INDEX
from ray_wan.models.ray_wan_dit_p63_vace import RayWanDiTP63VACE
from ray_wan.training.forward_ray import RayTrainingComponents
from ray_wan.training.forward_ray_p3 import _prepare_z_all_for_p3, _resolve_batch_device
from ray_wan.training.forward_ray_p5 import FRONT_IDX
from ray_wan.training.forward_ray_p61 import (
    P61_TARGET_VIEWS,
    build_p61_anchor_camera_transforms,
    build_p61_dynamic_plucker_streams,
    build_p61_streams_from_latents,
    canonical_p61_target_view,
    p61_graph_layout,
    resolve_p61_target_view,
)
from ray_wan.training.forward_ray_p62 import (
    build_p62_target_pose_features,
    build_p62_time_window_relative_pose_features,
)
from ray_wan.training.forward_ray_wan21 import sample_sigma_unified
from ray_wan.training.schedulers import FlowMatchScheduler


P63_TARGET_VIEWS = P61_TARGET_VIEWS


@dataclass
class RayTrainingStepP63Output:
    loss: torch.Tensor
    metrics: dict[str, torch.Tensor | str | list[int] | float | int]
    sigma: torch.Tensor
    v_pred: torch.Tensor
    v_target: torch.Tensor


def training_step_ray_p63(
    batch: dict[str, Any],
    components: RayTrainingComponents,
    scheduler: FlowMatchScheduler,
    device: torch.device | str | None = None,
    target_view: int | None = None,
    front_condition_noise_prob: float = 0.05,
    front_condition_noise_min: float = 0.005,
    front_condition_noise_max: float = 0.03,
    neighbor_condition_noise_prob: float = 0.30,
    neighbor_condition_noise_min: float = 0.02,
    neighbor_condition_noise_max: float = 0.15,
    rear_loss_weight: float = 1.0,
) -> RayTrainingStepP63Output:
    resolved_device = _resolve_batch_device(batch, device)
    target = canonical_p61_target_view(target_view) if target_view is not None else resolve_p61_target_view(resolved_device)
    layout = p61_graph_layout(target, device=resolved_device)
    needed_views = sorted(
        {
            target,
            *[
                int(view_id)
                for view_id, available in zip(layout.condition_view_ids.detach().cpu().tolist(), layout.condition_available_mask.detach().cpu().tolist())
                if bool(available) and int(view_id) != FRONT_IDX
            ],
        }
    )
    z_all = _prepare_z_all_for_p3(batch, components, resolved_device, needed_views)
    sigma = sample_sigma_unified(z_all.shape[0], scheduler, resolved_device).to(dtype=z_all.dtype)
    streams = build_p61_streams_from_latents(
        z_all,
        sigma,
        target,
        front_condition_noise_prob=front_condition_noise_prob,
        front_condition_noise_min=front_condition_noise_min,
        front_condition_noise_max=front_condition_noise_max,
        neighbor_condition_noise_prob=neighbor_condition_noise_prob,
        neighbor_condition_noise_min=neighbor_condition_noise_min,
        neighbor_condition_noise_max=neighbor_condition_noise_max,
    )
    if "T_anchor_front" not in batch:
        raise KeyError("P6.3 training requires batch['T_anchor_front']")
    K = batch["K"].to(device=resolved_device, dtype=torch.float32)
    E_rig = batch["E"].to(device=resolved_device, dtype=torch.float32)
    T_anchor_front = batch["T_anchor_front"].to(device=resolved_device, dtype=torch.float32)
    h_tok = z_all.shape[-2] // 2
    w_tok = z_all.shape[-1] // 2
    latent_frames = z_all.shape[3]
    with torch.no_grad():
        backbone_plucker = build_p61_dynamic_plucker_streams(
            K,
            E_rig,
            T_anchor_front,
            streams.layout.backbone_view_ids,
            latent_frames=latent_frames,
            h_tok=h_tok,
            w_tok=w_tok,
            dtype=z_all.dtype,
        )
        condition_plucker = build_p61_dynamic_plucker_streams(
            K,
            E_rig,
            T_anchor_front,
            streams.layout.condition_view_ids,
            latent_frames=latent_frames,
            h_tok=h_tok,
            w_tok=w_tok,
            dtype=z_all.dtype,
        )
        T_anchor_cam = build_p61_anchor_camera_transforms(E_rig, T_anchor_front)
        relative_pose_features = build_p62_time_window_relative_pose_features(
            T_anchor_cam,
            target,
            streams.layout.condition_view_ids,
            dtype=z_all.dtype,
        )
        target_pose_features = build_p62_target_pose_features(T_anchor_cam, target, dtype=z_all.dtype)

    dit = components.low_dit
    if dit is None:
        raise ValueError("P6.3 requires components.low_dit")
    v_pred = dit(
        streams.z_backbone,
        sigma,
        batch["text_emb"].to(resolved_device),
        batch["text_mask"].to(resolved_device),
        backbone_plucker,
        streams.layout.backbone_view_ids,
        streams.layout.backbone_role_ids,
        T_anchor_front,
        streams.condition_latents,
        condition_plucker,
        streams.layout.condition_view_ids,
        streams.layout.condition_type_ids,
        streams.layout.condition_available_mask,
        relative_pose_features,
        target_pose_features,
    )
    pred_target = v_pred[:, P61_TARGET_STREAM_INDEX : P61_TARGET_STREAM_INDEX + 1]
    unweighted_loss = ((pred_target - streams.v_target) ** 2).mean()
    target_loss_weight = float(rear_loss_weight) if int(target) == 5 else 1.0
    loss = unweighted_loss * target_loss_weight
    front_translation_norm = T_anchor_front[:, :latent_frames, :3, 3].norm(dim=-1)
    metrics: dict[str, torch.Tensor | str | list[int] | float | int] = {
        "loss": loss.detach(),
        "unweighted_loss": unweighted_loss.detach(),
        "target_loss_weight": target_loss_weight,
        "stage": "unified",
        "training_method": "p63_strong_geometry2_vace_graph_autoregressive_single_target",
        "target_view": int(target),
        "condition_view_ids": [int(item) for item in streams.layout.condition_view_ids.detach().cpu().tolist()],
        "condition_available_mask": [int(item) for item in streams.layout.condition_available_mask.detach().cpu().tolist()],
        "backbone_view_ids": [int(item) for item in streams.layout.backbone_view_ids.detach().cpu().tolist()],
        "sigma_mean": sigma.detach().float().mean(),
        "sigma_min": sigma.detach().float().min(),
        "sigma_max": sigma.detach().float().max(),
        "front_condition_noise_sigma_mean": streams.front_condition_noise_sigma.detach().float().mean(),
        "front_condition_noise_sigma_max": streams.front_condition_noise_sigma.detach().float().max(),
        "neighbor_condition_noise_sigma_mean": streams.neighbor_condition_noise_sigma.detach().float().mean(),
        "neighbor_condition_noise_sigma_max": streams.neighbor_condition_noise_sigma.detach().float().max(),
        "front_translation_norm_mean": front_translation_norm.mean().detach(),
        "front_translation_norm_max": front_translation_norm.max().detach(),
        "front_rotation_angle_max": se3_log_rotation_angle(T_anchor_front[:, :latent_frames]).abs().max().detach(),
        "front_vace_target_condition": 1,
    }
    if isinstance(dit, RayWanDiTP63VACE):
        metrics["sync_temporal_window"] = int(dit.sync_temporal_window)
        metrics["graph_gate_init_bias"] = float(dit.graph_gate_init_bias)
        metrics["geo_head_dim"] = int(dit.geo_head_dim)
        metrics["geo_projection_temperature"] = float(dit.geo_projection_temperature)
    else:
        sync_window = getattr(dit, "sync_temporal_window", None)
        if sync_window is not None:
            metrics["sync_temporal_window"] = int(sync_window)
    metrics[f"flow_view_{target}"] = unweighted_loss.detach()
    metrics[f"weighted_flow_view_{target}"] = loss.detach()
    return RayTrainingStepP63Output(loss=loss, metrics=metrics, sigma=sigma.detach(), v_pred=v_pred, v_target=streams.v_target)
