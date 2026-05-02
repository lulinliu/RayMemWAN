"""P6.5 model: P6.3 backbone with depth-warp condition.

Only one structural change vs P6.3:

  build_vace_context (target stream)
      reactive channel:  was = front_latent  (P6.2/P6.3)
                         now = warped_target_latent  (geometry-aligned via depth warp)
      mask:              was = ones           (P6.2/P6.3)
                         now = warped_target_visibility (1 where warp is valid, 0 in holes)

For target views with no overlap with the front camera (rear views, where the
warp produces an empty image), the model receives all-zero `reactive` with
all-zero `mask` — the VACE context is effectively the same as having no
condition for those tokens, and the model falls back on graph memory + pose
modulation as in P6.3.

P6.3's graph-memory ModuleList, target_pose_mlp, target_view_mod_embed, and
all other modules are inherited unchanged.
"""
from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn

from ray_wan.models.ray_wan_dit_p5_vace import P5_VACE_CONTEXT_CHANNELS
from ray_wan.models.ray_wan_dit_p61_vace import P61_BACKBONE_STREAMS, P61_TARGET_STREAM_INDEX
from ray_wan.models.ray_wan_dit_p63_vace import RayWanDiTP63VACE


class RayWanDiTP65VACE(RayWanDiTP63VACE):
    """P6.5 = P6.3 with depth-warp condition.

    The VACE backbone, graph memory, target pose modulation, and all geometry
    embeddings are inherited unchanged. Only `build_vace_context` is replaced
    so the target stream's reactive channel carries a geometry-aligned warp
    of the front view (when available) instead of the raw front latent.
    """

    def __init__(
        self,
        expert: nn.Module,
        dim: int | None = None,
        dim_attn: int = 2048,
        heads: int = 16,
        cross_view_blocks: Sequence[int] = (5, 11, 17, 23, 29, 35),
        sync_temporal_window: int = 2,
        condition_encoder_layers: int = 2,
        semantic_queries: int = 64,
        enable_motion_embedding: bool = True,
        graph_gate_init_bias: float = -1.4,
        geo_head_dim: int = 16,
        geo_projection_temperature: float = 4.0,
    ) -> None:
        super().__init__(
            expert,
            dim=dim,
            dim_attn=dim_attn,
            heads=heads,
            cross_view_blocks=cross_view_blocks,
            sync_temporal_window=sync_temporal_window,
            condition_encoder_layers=condition_encoder_layers,
            semantic_queries=semantic_queries,
            enable_motion_embedding=enable_motion_embedding,
            graph_gate_init_bias=graph_gate_init_bias,
            geo_head_dim=geo_head_dim,
            geo_projection_temperature=geo_projection_temperature,
        )

    def build_vace_context_p65(
        self,
        z_backbone: torch.Tensor,                     # (B, 2, 16, T, H, W)
        warped_target_latent: torch.Tensor,           # (B, 16, T, H, W) — warp into THIS target view
        warped_target_visibility: torch.Tensor,        # (B, 1, T, H, W) f16/f32 in [0, 1]
    ) -> torch.Tensor:
        """Override of P6.2/P6.3 VACE context: target reactive carries the
        geometry-aligned warp; mask reflects warp validity (1 in covered
        regions, 0 in holes). Front stream's inactive channel still carries
        the raw front latent.
        """
        if z_backbone.ndim != 6 or z_backbone.shape[1] != P61_BACKBONE_STREAMS or z_backbone.shape[2] != 16:
            raise ValueError(f"expected z_backbone shape (B,2,16,T,H,W), got {tuple(z_backbone.shape)}")
        batch, _, _, frames, height, width = z_backbone.shape
        if warped_target_latent.shape != (batch, 16, frames, height, width):
            raise ValueError(
                f"unexpected warped_target_latent shape {tuple(warped_target_latent.shape)}; "
                f"expected ({batch}, 16, {frames}, {height}, {width})"
            )
        if warped_target_visibility.shape != (batch, 1, frames, height, width):
            raise ValueError(
                f"unexpected warped_target_visibility shape {tuple(warped_target_visibility.shape)}; "
                f"expected ({batch}, 1, {frames}, {height}, {width})"
            )

        inactive = torch.zeros_like(z_backbone)
        reactive = torch.zeros_like(z_backbone)
        mask = torch.zeros(
            batch, P61_BACKBONE_STREAMS, 64, frames, height, width,
            device=z_backbone.device, dtype=z_backbone.dtype,
        )
        # front stream: inactive = front (so the front-stream backbone sees its own latent)
        inactive[:, 0] = z_backbone[:, 0]
        # target stream: reactive = warped front-to-target latent, mask = visibility
        reactive[:, P61_TARGET_STREAM_INDEX] = warped_target_latent.to(z_backbone.dtype)
        # broadcast 1-channel visibility across all 64 mask channels
        vis = warped_target_visibility.to(device=z_backbone.device, dtype=z_backbone.dtype)
        mask[:, P61_TARGET_STREAM_INDEX] = vis.expand(batch, 64, frames, height, width)
        return torch.cat([inactive, reactive, mask], dim=2)

    def forward(
        self,
        z_backbone: torch.Tensor,
        sigma: torch.Tensor,
        text_emb: torch.Tensor,
        text_mask: torch.Tensor,
        backbone_plucker: torch.Tensor,
        backbone_view_ids: torch.Tensor,
        backbone_role_ids: torch.Tensor,
        T_anchor_front: torch.Tensor,
        condition_latents: torch.Tensor,
        condition_plucker: torch.Tensor,
        condition_view_ids: torch.Tensor,
        condition_type_ids: torch.Tensor,
        condition_available_mask: torch.Tensor,
        relative_pose_features: torch.Tensor,
        target_pose_features: torch.Tensor,
        warped_target_latent: torch.Tensor,
        warped_target_visibility: torch.Tensor,
    ) -> torch.Tensor:
        """P6.5 forward — depth-warp condition is REQUIRED.

        Unlike P6.3, the target stream's reactive channel is NOT allowed to fall
        back to the raw front latent. The whole point of P6.5 is that the model
        sees a geometry-aligned target-view condition; if you don't have it,
        you should be running P6.3 instead.
        """
        if warped_target_latent is None or warped_target_visibility is None:
            raise ValueError(
                "P6.5 forward requires warped_target_latent and warped_target_visibility; "
                "no fallback to P6.3's reactive=front condition is provided."
            )
        vace_context = self.build_vace_context_p65(z_backbone, warped_target_latent, warped_target_visibility)
        return RayWanDiTP63VACE.forward(
            self,
            z_backbone=z_backbone,
            sigma=sigma,
            text_emb=text_emb,
            text_mask=text_mask,
            backbone_plucker=backbone_plucker,
            backbone_view_ids=backbone_view_ids,
            backbone_role_ids=backbone_role_ids,
            T_anchor_front=T_anchor_front,
            condition_latents=condition_latents,
            condition_plucker=condition_plucker,
            condition_view_ids=condition_view_ids,
            condition_type_ids=condition_type_ids,
            condition_available_mask=condition_available_mask,
            relative_pose_features=relative_pose_features,
            target_pose_features=target_pose_features,
            vace_context=vace_context,
        )
