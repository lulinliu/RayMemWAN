from __future__ import annotations

import torch


def test_ray_cross_view_attention_shape_gate_zero_and_scalar_shapes() -> None:
    from ray_wan.models.ray_cross_view_attention import RayCrossViewAttention

    module = RayCrossViewAttention(dim_in=32, dim_attn=16, heads=4)
    hidden = torch.randn(6, 4, 32)
    plucker = torch.randn(1, 6, 1, 6, 2, 2)
    plucker[:, :, :, :3] = torch.nn.functional.normalize(plucker[:, :, :, :3], dim=3)

    out = module(hidden, plucker)

    assert out.shape == hidden.shape
    assert torch.allclose(out, torch.zeros_like(out), atol=1e-6)
    assert module.alpha.shape == (1,)
    assert module.gate.shape == (1,)


def test_ray_cross_view_attention_nonzero_gate_changes_output() -> None:
    from ray_wan.models.ray_cross_view_attention import RayCrossViewAttention

    torch.manual_seed(0)
    module = RayCrossViewAttention(dim_in=32, dim_attn=16, heads=4)
    module.gate.data.fill_(1.0)
    hidden = torch.randn(6, 4, 32)
    plucker = torch.randn(1, 6, 1, 6, 2, 2)
    plucker[:, :, :, :3] = torch.nn.functional.normalize(plucker[:, :, :, :3], dim=3)

    out = module(hidden, plucker)

    assert out.shape == hidden.shape
    assert torch.isfinite(out).all()
    assert out.abs().sum().item() > 0.0


def test_ray_cross_view_attention_uses_sdpa_and_matches_manual_attention() -> None:
    from ray_wan.models.ray_cross_view_attention import RayCrossViewAttention

    torch.manual_seed(1)
    module = RayCrossViewAttention(dim_in=32, dim_attn=16, heads=4)
    module.gate.data.fill_(1.0)
    hidden_by_view = torch.randn(1, 6, 4, 16)
    rays = torch.randn(1, 6, 4, 6)
    rays[..., :3] = torch.nn.functional.normalize(rays[..., :3], dim=-1)

    assert not hasattr(module, "query_chunk_tokens")

    out_sdpa = module._directed_message(hidden_by_view, rays, src_view=1, dst_view=0)

    q = module._split_heads(module.to_q(hidden_by_view[:, 0]))
    k = module._split_heads(module.to_k(hidden_by_view[:, 1]))
    v = module._split_heads(module.to_v(hidden_by_view[:, 1]))
    scale = q.shape[-1] ** -0.5
    ray_distance = module._pairwise_ray_distance(rays[:, 0], rays[:, 1])
    logits = torch.matmul(q, k.transpose(-2, -1)) * scale
    logits = logits - module.alpha.view(1, 1, 1, 1) * ray_distance[:, None]
    attn = torch.softmax(logits, dim=-1)
    manual = torch.matmul(attn, v).transpose(1, 2).reshape(1, 4, 16)
    manual = module.to_out(manual)

    assert torch.allclose(out_sdpa, manual, atol=1e-5, rtol=1e-5)
