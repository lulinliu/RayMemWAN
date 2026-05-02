from __future__ import annotations

import torch

from ray_wan.models.ray_wan_dit import sinusoidal_embedding_1d
from ray_wan.models.ray_wan_dit_p3 import RayWanDiTP3


WAN21_I2V_CLIP_CONTEXT_TOKENS = 257
WAN21_I2V_CLIP_FEATURE_DIM = 1280


class RayWanDiTP3Wan21(RayWanDiTP3):
    """P3/P4 stream wrapper adapted to Wan2.1's per-sample time modulation."""

    def _prepare_time(
        self,
        sigma: torch.Tensor,
        batch: int,
        streams: int,
        seq_len: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del seq_len
        if sigma.shape != (batch,):
            raise ValueError(f"expected sigma shape ({batch},), got {tuple(sigma.shape)}")
        t_real = sigma / (5.0 - 4.0 * sigma)
        t_per_stream = t_real.unsqueeze(1).expand(batch, streams).clone()
        t_per_stream[:, 0] = 0
        self.last_t_per_stream = t_per_stream.detach().cpu()

        flat_t = t_per_stream.reshape(batch * streams).to(device)
        freq_dim = int(getattr(self.expert, "freq_dim", 256))
        autocast_enabled = device.type == "cuda"
        with torch.amp.autocast("cuda", dtype=torch.float32, enabled=autocast_enabled):
            e = self.expert.time_embedding(sinusoidal_embedding_1d(freq_dim, flat_t).float())
            e0 = self.expert.time_projection(e).unflatten(1, (6, self.dim))
        return e, e0

    def _prepare_context(self, text_emb: torch.Tensor, batch: int, streams: int) -> torch.Tensor:
        if text_emb.ndim != 3 or text_emb.shape[0] != batch or text_emb.shape[-1] != 4096:
            raise ValueError(f"expected text_emb shape (B, L, 4096), got {tuple(text_emb.shape)}")
        context = text_emb[:, None].expand(batch, streams, -1, -1).reshape(batch * streams, text_emb.shape[1], text_emb.shape[2])
        text_len = int(getattr(self.expert, "text_len", 512))
        if context.shape[1] < text_len:
            pad = context.new_zeros(context.shape[0], text_len - context.shape[1], context.shape[2])
            context = torch.cat([context, pad], dim=1)
        elif context.shape[1] > text_len:
            context = context[:, :text_len]
        text_context = self.expert.text_embedding(context)
        if not hasattr(self.expert, "img_emb"):
            return text_context
        clip_fea = torch.zeros(
            batch * streams,
            WAN21_I2V_CLIP_CONTEXT_TOKENS,
            WAN21_I2V_CLIP_FEATURE_DIM,
            device=text_emb.device,
            dtype=text_emb.dtype,
        )
        clip_context = self.expert.img_emb(clip_fea)
        return torch.cat([clip_context, text_context], dim=1)
