from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from ray_wan.models.ray_adjacent_view_attention import DEFAULT_CAMERA_GRAPH
from ray_wan.models.ray_graph_condition_attention import RayGraphConditionAttention
from ray_wan.models.ray_wan_dit_p5_vace import (
    P5_ROLE_CONDITION,
    P5_ROLE_TARGET,
    P5_VACE_CONTEXT_CHANNELS,
    RayWanDiTP5VACE,
)


class RayWanDiTP6VACE(RayWanDiTP5VACE):
    """Wan2.1-VACE wrapper for fixed-slot graph-conditioned one-target completion."""

    def __init__(
        self,
        expert: nn.Module,
        dim: int | None = None,
        dim_attn: int = 2048,
        heads: int = 16,
        cross_view_blocks: Sequence[int] = (5, 11, 17, 23, 29, 35),
        sync_temporal_window: int = 2,
        camera_graph: tuple[tuple[int, int], ...] = DEFAULT_CAMERA_GRAPH,
        enable_motion_embedding: bool = True,
    ) -> None:
        super().__init__(
            expert,
            dim=dim,
            dim_attn=dim_attn,
            heads=heads,
            cross_view_blocks=cross_view_blocks,
            sync_temporal_window=sync_temporal_window,
            camera_graph=camera_graph,
            enable_adjacent_attention=False,
            enable_motion_embedding=enable_motion_embedding,
        )
        self.availability_embed = nn.Embedding(2, self.dim)
        nn.init.normal_(self.availability_embed.weight, std=0.02)
        self.graph_condition = nn.ModuleList(
            [
                RayGraphConditionAttention(
                    dim=self.dim,
                    heads=heads,
                    temporal_window=self.sync_temporal_window,
                )
                for _ in self.cross_view_blocks
            ]
        )

    def build_vace_context(
        self,
        z_streams: torch.Tensor,
        stream_role_ids: torch.Tensor,
        stream_available_mask: torch.Tensor,
    ) -> torch.Tensor:
        if z_streams.ndim != 6 or z_streams.shape[2] != 16:
            raise ValueError(f"expected z_streams shape (B, S, 16, T, H, W), got {tuple(z_streams.shape)}")
        batch, streams, _, frames, height, width = z_streams.shape
        if stream_role_ids.numel() != streams:
            raise ValueError(f"expected {streams} stream_role_ids, got {tuple(stream_role_ids.shape)}")
        if stream_available_mask.ndim != 1 or stream_available_mask.numel() != streams:
            raise ValueError(f"expected stream_available_mask shape ({streams},), got {tuple(stream_available_mask.shape)}")
        inactive = torch.zeros_like(z_streams)
        reactive = torch.zeros_like(z_streams)
        mask = torch.zeros(batch, streams, 64, frames, height, width, device=z_streams.device, dtype=z_streams.dtype)
        role_ids = [int(item) for item in stream_role_ids.detach().cpu().tolist()]
        available = [bool(item) for item in stream_available_mask.detach().cpu().tolist()]
        for stream_idx, (role_id, is_available) in enumerate(zip(role_ids, available)):
            if not is_available:
                continue
            if role_id == P5_ROLE_CONDITION:
                inactive[:, stream_idx] = z_streams[:, stream_idx]
            elif role_id == P5_ROLE_TARGET:
                mask[:, stream_idx] = 1.0
            else:
                raise ValueError(f"expected role id 0 or 1, got {role_id}")
        return torch.cat([inactive, reactive, mask], dim=2)

    def _condition_embedding(
        self,
        plucker: torch.Tensor,
        stream_view_ids: torch.Tensor,
        stream_role_ids: torch.Tensor,
        stream_available_mask: torch.Tensor,
        T_anchor_front: torch.Tensor,
        batch: int,
    ) -> torch.Tensor:
        cond = super()._condition_embedding(
            plucker,
            stream_view_ids,
            stream_role_ids,
            T_anchor_front,
            batch,
        )
        streams = plucker.shape[1]
        frames = plucker.shape[2]
        tokens = frames * plucker.shape[4] * plucker.shape[5]
        if stream_available_mask.ndim != 1 or stream_available_mask.numel() != streams:
            raise ValueError(f"expected stream_available_mask shape ({streams},), got {tuple(stream_available_mask.shape)}")
        available_ids = stream_available_mask.to(device=plucker.device, dtype=torch.long).clamp(0, 1)
        avail_emb = self.availability_embed(available_ids).view(1, streams, 1, self.dim)
        avail_emb = avail_emb.expand(batch, streams, tokens, self.dim).reshape(batch * streams, tokens, self.dim)
        return cond + avail_emb

    def forward(
        self,
        z_streams: torch.Tensor,
        sigma: torch.Tensor,
        text_emb: torch.Tensor,
        text_mask: torch.Tensor,
        plucker: torch.Tensor,
        stream_view_ids: torch.Tensor,
        stream_role_ids: torch.Tensor,
        T_anchor_front: torch.Tensor,
        stream_available_mask: torch.Tensor,
        vace_context: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del text_mask
        if z_streams.ndim != 6 or z_streams.shape[2] != 16:
            raise ValueError(f"expected z_streams shape (B, S, 16, T, H, W), got {tuple(z_streams.shape)}")
        batch, streams = z_streams.shape[:2]
        if streams != 4:
            raise ValueError(f"expected P6 fixed stream count 4, got {streams}")
        if stream_available_mask.ndim != 1 or stream_available_mask.numel() != streams:
            raise ValueError(f"expected stream_available_mask shape ({streams},), got {tuple(stream_available_mask.shape)}")
        if vace_context is None:
            vace_context = self.build_vace_context(z_streams, stream_role_ids, stream_available_mask)
        if vace_context.ndim != 6 or vace_context.shape[:2] != z_streams.shape[:2] or vace_context.shape[2] != P5_VACE_CONTEXT_CHANNELS:
            raise ValueError(f"expected P6 vace_context shape (B, 4, 96, T, H, W), got {tuple(vace_context.shape)}")

        hidden, grid_sizes, seq_lens = self._patchify_base(z_streams)
        cond_emb = self._condition_embedding(
            plucker.to(hidden.device, hidden.dtype),
            stream_view_ids.to(hidden.device),
            stream_role_ids.to(hidden.device),
            stream_available_mask.to(hidden.device),
            T_anchor_front.to(hidden.device),
            batch,
        )
        hidden = hidden + cond_emb
        vace_hidden = self._patchify_vace_context(vace_context.to(hidden.device, hidden.dtype)) + cond_emb
        hidden = self._ensure_reentrant_checkpoint_input(hidden)
        seq_len = hidden.shape[1]
        e, e0 = self._prepare_time(
            sigma.to(hidden.device, hidden.dtype),
            batch,
            streams,
            hidden.device,
            stream_role_ids.to(hidden.device),
        )
        context = self._prepare_context(text_emb.to(hidden.device, hidden.dtype), batch, streams)
        freqs = self.expert.freqs.to(hidden.device) if hasattr(self.expert, "freqs") else None
        autocast_enabled = hidden.device.type == "cuda"
        base_kwargs = {
            "e": e0,
            "seq_lens": seq_lens,
            "grid_sizes": grid_sizes,
            "freqs": freqs,
            "context": context,
            "context_lens": None,
        }
        with torch.amp.autocast(hidden.device.type, dtype=torch.bfloat16, enabled=autocast_enabled):
            hints = self._forward_vace_hints(vace_hidden, hidden, seq_len, base_kwargs)

        cva_idx = 0
        for block_idx, block in enumerate(self.expert.blocks):
            kwargs = dict(base_kwargs)
            kwargs["hints"] = hints
            kwargs["context_scale"] = 1.0
            with torch.amp.autocast(hidden.device.type, dtype=torch.bfloat16, enabled=autocast_enabled):
                if self.gradient_checkpointing and self.training:
                    hidden = checkpoint(lambda x, b=block, kw=kwargs: b(x, **kw), hidden, use_reentrant=self.use_reentrant)
                else:
                    hidden = block(hidden, **kwargs)
            if block_idx in self.cross_view_blocks:
                rays = plucker.to(hidden.device, hidden.dtype)
                with torch.amp.autocast(hidden.device.type, dtype=torch.bfloat16, enabled=autocast_enabled):
                    if self.gradient_checkpointing and self.training:
                        hidden = checkpoint(
                            lambda x, p, srid, avail, module=self.graph_condition[cva_idx]: x + module(x, p, srid, avail),
                            hidden,
                            rays,
                            stream_role_ids.to(hidden.device),
                            stream_available_mask.to(hidden.device),
                            use_reentrant=self.use_reentrant,
                        )
                    else:
                        hidden = hidden + self.graph_condition[cva_idx](
                            hidden,
                            rays,
                            stream_role_ids.to(hidden.device),
                            stream_available_mask.to(hidden.device),
                        )
                cva_idx += 1

        with torch.amp.autocast(hidden.device.type, dtype=torch.bfloat16, enabled=autocast_enabled):
            hidden = self.expert.head(hidden, e)
        outputs = self.expert.unpatchify(hidden, grid_sizes)
        return torch.stack(outputs, dim=0).reshape(batch, streams, *outputs[0].shape)

