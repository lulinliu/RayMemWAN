from __future__ import annotations

import torch
from torch import nn

from ray_wan.models.ray_sync_front_attention import _reshape_stream_tokens


class RayGraphConditionAttention(nn.Module):
    """Target-centric cross-attention from one target stream to available condition streams."""

    def __init__(self, dim: int, heads: int = 16, temporal_window: int = 2) -> None:
        super().__init__()
        if dim % heads != 0:
            raise ValueError(f"expected dim divisible by heads, got dim={dim}, heads={heads}")
        if temporal_window < 0:
            raise ValueError(f"expected temporal_window >= 0, got {temporal_window}")
        self.dim = int(dim)
        self.heads = int(heads)
        self.temporal_window = int(temporal_window)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.out = nn.Linear(dim, dim)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(
        self,
        hidden: torch.Tensor,
        plucker: torch.Tensor,
        stream_role_ids: torch.Tensor,
        stream_available_mask: torch.Tensor,
    ) -> torch.Tensor:
        stream_tokens, (batch, streams, frames, tokens_per_frame) = _reshape_stream_tokens(hidden, plucker)
        if stream_role_ids.numel() != streams:
            raise ValueError(f"expected {streams} stream_role_ids, got {tuple(stream_role_ids.shape)}")
        if stream_available_mask.ndim != 1 or stream_available_mask.numel() != streams:
            raise ValueError(f"expected stream_available_mask shape ({streams},), got {tuple(stream_available_mask.shape)}")

        roles = stream_role_ids.to(device=hidden.device)
        available = stream_available_mask.to(device=hidden.device, dtype=torch.bool)
        condition_indices = ((roles == 0) & available).nonzero(as_tuple=False).flatten().tolist()
        target_indices = ((roles == 1) & available).nonzero(as_tuple=False).flatten().tolist()
        if not condition_indices or not target_indices:
            return torch.zeros_like(hidden)

        delta = torch.zeros_like(stream_tokens)
        for frame_idx in range(frames):
            lo = max(0, frame_idx - self.temporal_window)
            hi = min(frames, frame_idx + self.temporal_window + 1)
            kv = stream_tokens[:, condition_indices, lo:hi].reshape(
                batch,
                len(condition_indices) * (hi - lo) * tokens_per_frame,
                self.dim,
            )
            for stream_idx in target_indices:
                q = stream_tokens[:, int(stream_idx), frame_idx]
                attended, _ = self.attn(q, kv, kv, need_weights=False)
                delta[:, int(stream_idx), frame_idx] = self.out(attended)
        return delta.reshape(batch * streams, frames * tokens_per_frame, self.dim)

