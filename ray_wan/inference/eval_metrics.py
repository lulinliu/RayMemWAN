from __future__ import annotations

import torch
import torch.nn.functional as F

from ray_wan.models.ray_cross_view_attention import GRAPH_EDGES


def compute_fvd(generated: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    try:
        from torchmetrics.video.fvd import FrechetVideoDistance
    except Exception as exc:
        raise ImportError("compute_fvd requires torchmetrics with video FVD support") from exc
    metric = FrechetVideoDistance(feature=2048).to(generated.device)
    metric.update(target, real=True)
    metric.update(generated, real=False)
    return metric.compute()


def compute_lpips(generated: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    try:
        import lpips
    except Exception as exc:
        raise ImportError("compute_lpips requires the lpips package") from exc
    net = lpips.LPIPS(net="alex").to(generated.device)
    g = generated.flatten(0, 1) if generated.ndim == 5 else generated
    t = target.flatten(0, 1) if target.ndim == 5 else target
    return net(g, t).mean()


def cross_view_consistency(hidden: torch.Tensor) -> dict[str, torch.Tensor]:
    if hidden.ndim != 4 or hidden.shape[1] != 6:
        raise ValueError(f"expected hidden shape (B, 6, S, C), got {tuple(hidden.shape)}")
    pooled = F.normalize(hidden.mean(dim=2), dim=-1, eps=1e-8)
    scores: dict[str, torch.Tensor] = {}
    edge_values: list[torch.Tensor] = []
    for src, dst in GRAPH_EDGES:
        value = (pooled[:, src] * pooled[:, dst]).sum(dim=-1).mean()
        scores[f"edge_{src}_{dst}"] = value
        edge_values.append(value)
    scores["edge_cosine_mean"] = torch.stack(edge_values).mean()
    return scores
