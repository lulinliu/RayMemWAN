from __future__ import annotations

import torch


def test_view_parallel_context_maps_rank_to_camera() -> None:
    from ray_wan.training.view_parallel import build_view_parallel_context

    context = build_view_parallel_context(rank=8, world_size=12, local_rank=2, views_per_node=6)

    assert context.enabled
    assert context.view_id == 2
    assert context.view_name == "cross_right"
    assert context.data_parallel_rank == 1
    assert context.data_parallel_size == 2
    assert context.node_ranks == (6, 7, 8, 9, 10, 11)


def test_gather_view_tensor_preserves_local_gradient_without_dist() -> None:
    from ray_wan.training.view_parallel import gather_view_tensor

    local = torch.randn(1, 4, 8, requires_grad=True)
    gathered = gather_view_tensor(local, view_id=3, group=None, views_per_node=6)

    assert gathered.shape == (1, 6, 4, 8)
    gathered[:, 0].sum().backward(retain_graph=True)
    assert torch.equal(local.grad, torch.zeros_like(local))
    gathered[:, 3].sum().backward()
    assert torch.equal(local.grad, torch.ones_like(local))
