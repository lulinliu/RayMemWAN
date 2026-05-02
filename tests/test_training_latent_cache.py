from __future__ import annotations

import torch
from torch import nn


class ExplodingVAE:
    def encode(self, videos: list[torch.Tensor]) -> list[torch.Tensor]:
        raise AssertionError("cached latent training must not call VAE.encode")


class CachedTinyDiT(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(1))
        self.last_shape: tuple[int, ...] | None = None
        self.last_active_views: list[int] | None = None

    def forward(
        self,
        z_input: torch.Tensor,
        sigma: torch.Tensor,
        text_emb: torch.Tensor,
        text_mask: torch.Tensor,
        plucker: torch.Tensor,
        view_ids: torch.Tensor,
        training_mode: str = "standard",
        active_views: list[int] | None = None,
    ) -> torch.Tensor:
        del sigma, text_emb, text_mask, plucker, view_ids, training_mode
        self.last_shape = tuple(z_input.shape)
        self.last_active_views = active_views
        return z_input * 0.0 + self.weight.view(1, 1, 1, 1, 1, 1)


def _cached_batch() -> dict[str, torch.Tensor]:
    return {
        "z_all": torch.randn(1, 6, 16, 3, 4, 4, dtype=torch.bfloat16),
        "K": torch.eye(3).expand(1, 6, 3, 3).clone(),
        "E": torch.eye(4).expand(1, 6, 4, 4).clone(),
        "text_emb": torch.zeros(1, 4, 8),
        "text_mask": torch.ones(1, 4, dtype=torch.bool),
        "view_ids": torch.arange(6).view(1, 6),
    }


def test_training_step_uses_cached_z_all_without_vae_encode() -> None:
    from ray_wan.training.forward_ray import RayTrainingComponents, training_step_ray
    from ray_wan.training.schedulers import FlowMatchScheduler

    dit = CachedTinyDiT()
    out = training_step_ray(
        _cached_batch(),
        RayTrainingComponents(vae=ExplodingVAE(), low_dit=dit),
        FlowMatchScheduler(),
        stage="A.1",
    )

    assert torch.isfinite(out.loss)
    assert dit.last_shape == (1, 6, 16, 3, 4, 4)
    assert out.metrics["active_views"] == [0, 1, 2, 3, 4, 5]


def test_training_step_slices_cached_z_all_for_view_dropout() -> None:
    from ray_wan.training.forward_ray import RayTrainingComponents, training_step_ray
    from ray_wan.training.schedulers import FlowMatchScheduler

    torch.manual_seed(0)
    dit = CachedTinyDiT()
    out = training_step_ray(
        _cached_batch(),
        RayTrainingComponents(vae=ExplodingVAE(), low_dit=dit),
        FlowMatchScheduler(),
        stage="A.1",
        num_active_targets=3,
    )

    assert torch.isfinite(out.loss)
    assert dit.last_shape is not None and dit.last_shape[1] == 4
    assert out.metrics["active_views"][0] == 0
    assert len(out.metrics["active_views"]) == 4
    assert dit.last_active_views == out.metrics["active_views"]
