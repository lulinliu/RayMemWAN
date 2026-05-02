from __future__ import annotations

import torch


def test_plucker_mlp_shape_and_nonzero_initialization() -> None:
    from ray_wan.models.camera_embed import PluckerMLP

    module = PluckerMLP()
    plucker = torch.zeros(2, 6, 21, 6, 30, 52)
    out = module(plucker)

    assert out.shape == (2, 6, 21, 5120, 30, 52)
    assert torch.isfinite(out).all()
    assert module.fc1.weight.std().item() > 0.0
    assert module.fc2.weight.std().item() > 0.0
    assert not torch.equal(module.fc1.weight, torch.zeros_like(module.fc1.weight))
    assert not torch.equal(module.fc2.weight, torch.zeros_like(module.fc2.weight))


def test_cam_id_embed_shape_and_std() -> None:
    from ray_wan.models.camera_embed import CamIDEmbed

    module = CamIDEmbed()
    view_ids = torch.arange(6)
    out = module(view_ids)

    assert out.shape == (6, 5120)
    assert torch.isfinite(out).all()
    assert 0.015 < module.embedding.weight.std().item() < 0.025
