from __future__ import annotations

import math

import torch
from torch import nn


class MiniBlock(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, **_: object) -> torch.Tensor:
        return x + self.proj(self.norm(x))


class MiniHead(nn.Module):
    def __init__(self, dim: int, out_dim: int, patch_size: tuple[int, int, int]) -> None:
        super().__init__()
        self.out_dim = out_dim
        self.patch_size = patch_size
        self.proj = nn.Linear(dim, out_dim * math.prod(patch_size))

    def forward(self, x: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        del e
        return self.proj(x)


class MiniWanModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.model_type = "i2v"
        self.in_dim = 36
        self.dim = 128
        self.out_dim = 16
        self.freq_dim = 32
        self.text_len = 256
        self.patch_size = (1, 2, 2)
        self.num_heads = 4
        self.patch_embedding = nn.Conv3d(36, 128, kernel_size=self.patch_size, stride=self.patch_size)
        self.text_embedding = nn.Linear(4096, 128)
        self.time_embedding = nn.Sequential(nn.Linear(32, 128), nn.SiLU(), nn.Linear(128, 128))
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(128, 128 * 6))
        self.blocks = nn.ModuleList([MiniBlock(128) for _ in range(4)])
        self.head = MiniHead(128, 16, self.patch_size)
        self.freqs = torch.ones(1024, 16)

    def unpatchify(self, x: torch.Tensor, grid_sizes: torch.Tensor) -> list[torch.Tensor]:
        outputs: list[torch.Tensor] = []
        for tokens, grid in zip(x, grid_sizes.tolist()):
            f, h, w = grid
            u = tokens[: f * h * w].view(f, h, w, *self.patch_size, self.out_dim)
            u = torch.einsum("fhwpqrc->cfphqwr", u)
            outputs.append(u.reshape(self.out_dim, f, h * self.patch_size[1], w * self.patch_size[2]))
        return outputs


def test_ray_wan_dit_mock_cpu_forward_builds_36_channel_input() -> None:
    from ray_wan.models.ray_wan_dit import RayWanDiT

    torch.manual_seed(0)
    model = RayWanDiT(
        expert=MiniWanModel(),
        dim=128,
        dim_attn=32,
        heads=4,
        cross_view_blocks=(0, 1, 2, 3),
        blank_image_cond_latent=torch.zeros(16, 3, 4, 4),
    )

    z_input = torch.randn(1, 6, 16, 3, 4, 4)
    sigma = torch.tensor([0.5])
    text_emb = torch.randn(1, 256, 4096)
    text_mask = torch.ones(1, 256, dtype=torch.bool)
    plucker = torch.randn(1, 6, 3, 6, 2, 2)
    plucker[:, :, :, :3] = torch.nn.functional.normalize(plucker[:, :, :, :3], dim=3)

    out = model(z_input, sigma, text_emb, text_mask, plucker, torch.arange(6))

    assert out.shape == z_input.shape
    assert torch.isfinite(out).all()
    assert model.last_patch_input_shape == (6, 36, 3, 4, 4)
    assert model.last_t_per_view is not None
    assert torch.equal(model.last_t_per_view[:, 0], torch.zeros(1))


def test_ray_wan_dit_requires_blank_latent_for_targets() -> None:
    from ray_wan.models.ray_wan_dit import RayWanDiT

    try:
        RayWanDiT(expert=MiniWanModel(), dim=128, dim_attn=32, heads=4)
    except ValueError as exc:
        assert "blank_image_cond_latent" in str(exc)
    else:
        raise AssertionError("expected missing blank_image_cond_latent to raise")


def test_ray_wan_dit_mock_cpu_forward_single_view_builds_one_36_channel_input() -> None:
    from ray_wan.models.ray_wan_dit import RayWanDiT
    from ray_wan.training.view_parallel import gather_view_tensor

    torch.manual_seed(0)
    model = RayWanDiT(
        expert=MiniWanModel(),
        dim=128,
        dim_attn=32,
        heads=4,
        cross_view_blocks=(0, 1, 2, 3),
        blank_image_cond_latent=torch.zeros(16, 3, 4, 4),
    )

    z_input = torch.randn(1, 16, 3, 4, 4)
    sigma = torch.tensor([0.5])
    text_emb = torch.randn(1, 256, 4096)
    text_mask = torch.ones(1, 256, dtype=torch.bool)
    plucker = torch.randn(1, 6, 3, 6, 2, 2)
    plucker[:, :, :, :3] = torch.nn.functional.normalize(plucker[:, :, :, :3], dim=3)

    out = model.forward_single_view(
        z_input,
        sigma,
        text_emb,
        text_mask,
        plucker,
        view_id=2,
        hidden_gather=lambda hidden: gather_view_tensor(hidden, view_id=2, group=None, views_per_node=6),
    )

    assert out.shape == z_input.shape
    assert torch.isfinite(out).all()
    assert model.last_patch_input_shape == (1, 36, 3, 4, 4)


def test_ray_wan_dit_mock_cpu_svt_recompute_keeps_boundary_hidden_on_input_device() -> None:
    from ray_wan.models.ray_wan_dit import RayWanDiT

    torch.manual_seed(0)
    model = RayWanDiT(
        expert=MiniWanModel(),
        dim=128,
        dim_attn=32,
        heads=4,
        cross_view_blocks=(0, 1, 2, 3),
        blank_image_cond_latent=torch.zeros(16, 3, 4, 4),
    )
    model.enable_gradient_checkpointing(use_reentrant=True)

    z_input = torch.randn(1, 6, 16, 3, 4, 4, requires_grad=True)
    sigma = torch.tensor([0.5])
    text_emb = torch.randn(1, 256, 4096)
    text_mask = torch.ones(1, 256, dtype=torch.bool)
    plucker = torch.randn(1, 6, 3, 6, 2, 2)
    plucker[:, :, :, :3] = torch.nn.functional.normalize(plucker[:, :, :, :3], dim=3)

    out = model.forward_sequential_views_recompute(z_input, sigma, text_emb, text_mask, plucker, torch.arange(6))

    assert out.shape == z_input.shape
    assert torch.isfinite(out).all()
    assert model.last_svt_boundary_devices
    assert set(model.last_svt_boundary_devices) == {z_input.device.type}
    out[:, 1:].mean().backward()
    assert z_input.grad is not None


def test_ray_wan_dit_svt_recompute_uses_per_view_checkpoints_for_memory(monkeypatch) -> None:
    import ray_wan.models.ray_wan_dit as ray_wan_dit
    from ray_wan.models.ray_wan_dit import RayWanDiT

    checkpoint_calls = 0

    def counted_checkpoint(function, *args, **kwargs):
        nonlocal checkpoint_calls
        checkpoint_calls += 1
        return function(*args)

    monkeypatch.setattr(ray_wan_dit, "checkpoint", counted_checkpoint)
    model = RayWanDiT(
        expert=MiniWanModel(),
        dim=128,
        dim_attn=32,
        heads=4,
        cross_view_blocks=(0, 1, 2, 3),
        blank_image_cond_latent=torch.zeros(16, 3, 4, 4),
    )
    model.train()
    model.enable_gradient_checkpointing(use_reentrant=True)

    z_input = torch.randn(1, 6, 16, 3, 4, 4)
    sigma = torch.tensor([0.5])
    text_emb = torch.randn(1, 256, 4096)
    text_mask = torch.ones(1, 256, dtype=torch.bool)
    plucker = torch.randn(1, 6, 3, 6, 2, 2)
    plucker[:, :, :, :3] = torch.nn.functional.normalize(plucker[:, :, :, :3], dim=3)

    model.forward_sequential_views_recompute(z_input, sigma, text_emb, text_mask, plucker, torch.arange(6))

    assert checkpoint_calls == 48


def test_ray_wan_dit_svt_recompute_backpropagates_when_only_blocks_trainable() -> None:
    from ray_wan.models.ray_wan_dit import RayWanDiT

    torch.manual_seed(0)
    model = RayWanDiT(
        expert=MiniWanModel(),
        dim=128,
        dim_attn=32,
        heads=4,
        cross_view_blocks=(0, 1, 2, 3),
        blank_image_cond_latent=torch.zeros(16, 3, 4, 4),
    )
    for param in model.parameters():
        param.requires_grad = False
    for param in model.expert.blocks.parameters():
        param.requires_grad = True
    model.train()
    model.enable_gradient_checkpointing(use_reentrant=True)

    z_input = torch.randn(1, 6, 16, 3, 4, 4)
    sigma = torch.tensor([0.5])
    text_emb = torch.randn(1, 256, 4096)
    text_mask = torch.ones(1, 256, dtype=torch.bool)
    plucker = torch.randn(1, 6, 3, 6, 2, 2)
    plucker[:, :, :, :3] = torch.nn.functional.normalize(plucker[:, :, :, :3], dim=3)

    out = model.forward_sequential_views_recompute(z_input, sigma, text_emb, text_mask, plucker, torch.arange(6))
    out[:, 1:].mean().backward()

    block_grads = [param.grad for param in model.expert.blocks.parameters() if param.requires_grad]
    assert block_grads
    assert all(grad is not None for grad in block_grads)
