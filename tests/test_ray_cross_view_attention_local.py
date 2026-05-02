from __future__ import annotations

import torch


def test_cross_view_attention_forward_local_shape_and_zero_gate() -> None:
    from ray_wan.models.ray_cross_view_attention import RayCrossViewAttention

    module = RayCrossViewAttention(dim_in=32, dim_attn=16, heads=4)
    hidden_by_view = torch.randn(1, 6, 12, 32)
    plucker = torch.randn(1, 6, 3, 6, 2, 2)
    plucker[:, :, :, :3] = torch.nn.functional.normalize(plucker[:, :, :, :3], dim=3)

    out = module.forward_local(hidden_by_view, plucker, dst_view=2)

    assert out.shape == (1, 12, 32)
    assert torch.allclose(out, torch.zeros_like(out), atol=1e-6)
    assert module.alpha.shape == (1,)
    assert module.gate.shape == (1,)
