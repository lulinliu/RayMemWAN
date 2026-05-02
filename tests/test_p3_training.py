from __future__ import annotations

import math

import pytest
import torch
from torch import nn


def test_sample_p3_target_views_allows_front_and_rejects_other_counts() -> None:
    from ray_wan.training.forward_ray_p3 import sample_p3_target_views

    generator = torch.Generator().manual_seed(0)
    seen_front = False
    for _ in range(64):
        target_views = sample_p3_target_views(generator=generator)
        seen_front = seen_front or 0 in target_views
        assert len(target_views) == 3
        assert target_views == sorted(target_views)
        assert len(set(target_views)) == 3
        assert set(target_views).issubset(set(range(6)))
    assert seen_front
    with pytest.raises(ValueError, match="num_targets must be 3"):
        sample_p3_target_views(num_targets=2)


def test_broadcast_p3_target_views_single_process() -> None:
    from ray_wan.training.forward_ray_p3 import broadcast_p3_target_views

    assert broadcast_p3_target_views([0, 2, 5], torch.device("cpu")) == [0, 2, 5]


def test_build_p3_streams_from_latents_keeps_source_clean_and_target_front_noisy() -> None:
    from ray_wan.training.forward_ray_p3 import build_p3_streams_from_latents

    z_all = torch.arange(1 * 6 * 16 * 2 * 2 * 2, dtype=torch.float32).reshape(1, 6, 16, 2, 2, 2)
    noise = torch.ones(1, 3, 16, 2, 2, 2)
    sigma = torch.tensor([0.5])
    streams = build_p3_streams_from_latents(z_all, target_views=[0, 2, 5], sigma=sigma, noise=noise)

    assert streams.z_streams.shape == (1, 4, 16, 2, 2, 2)
    assert streams.v_target.shape == (1, 3, 16, 2, 2, 2)
    assert torch.equal(streams.z_streams[:, 0], z_all[:, 0])
    assert not torch.equal(streams.z_streams[:, 1], z_all[:, 0])
    assert streams.stream_view_ids.tolist() == [0, 0, 2, 5]
    assert streams.stream_role_ids.tolist() == [0, 1, 1, 1]
    expected_front_target = 0.5 * z_all[:, 0] + 0.5 * noise[:, 0]
    assert torch.equal(streams.z_streams[:, 1], expected_front_target)
    assert torch.equal(streams.target_local_indices, torch.tensor([1, 2, 3]))


def test_ray_cross_view_attention_p3_shape_and_scalar_parameter_dims() -> None:
    from ray_wan.models.ray_cross_view_attention_p3 import RayCrossViewAttentionP3

    torch.manual_seed(0)
    module = RayCrossViewAttentionP3(dim_in=32, dim_attn=16, heads=4)
    hidden = torch.randn(4, 5, 32)
    plucker = torch.randn(1, 4, 1, 6, 1, 5)
    plucker[:, :, :, :3] = torch.nn.functional.normalize(plucker[:, :, :, :3], dim=3)

    out = module(hidden, plucker)

    assert out.shape == hidden.shape
    assert torch.isfinite(out).all()
    assert module.alpha.shape == (1,)
    assert module.gate.shape == (1,)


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
        self.dim = 64
        self.out_dim = 16
        self.freq_dim = 32
        self.patch_size = (1, 2, 2)
        self.patch_embedding = nn.Conv3d(36, 64, kernel_size=self.patch_size, stride=self.patch_size)
        self.text_embedding = nn.Linear(4096, 64)
        self.time_embedding = nn.Sequential(nn.Linear(32, 64), nn.SiLU(), nn.Linear(64, 64))
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(64, 64 * 6))
        self.blocks = nn.ModuleList([MiniBlock(64) for _ in range(4)])
        self.head = MiniHead(64, 16, self.patch_size)
        self.freqs = torch.ones(1024, 16)

    def unpatchify(self, x: torch.Tensor, grid_sizes: torch.Tensor) -> list[torch.Tensor]:
        outputs: list[torch.Tensor] = []
        for tokens, grid in zip(x, grid_sizes.tolist()):
            f, h, w = grid
            u = tokens[: f * h * w].view(f, h, w, *self.patch_size, self.out_dim)
            u = torch.einsum("fhwpqrc->cfphqwr", u)
            outputs.append(u.reshape(self.out_dim, f, h * self.patch_size[1], w * self.patch_size[2]))
        return outputs


def test_ray_wan_dit_p3_mock_forward_backward() -> None:
    from ray_wan.models.ray_wan_dit_p3 import RayWanDiTP3

    torch.manual_seed(0)
    model = RayWanDiTP3(
        expert=MiniWanModel(),
        dim=64,
        dim_attn=16,
        heads=4,
        cross_view_blocks=(0, 1, 2, 3),
        blank_image_cond_latent=torch.zeros(16, 3, 4, 4),
    )
    z_streams = torch.randn(1, 4, 16, 3, 4, 4)
    sigma = torch.tensor([0.5])
    text_emb = torch.randn(1, 256, 4096)
    text_mask = torch.ones(1, 256, dtype=torch.bool)
    plucker = torch.randn(1, 4, 3, 6, 2, 2)
    plucker[:, :, :, :3] = torch.nn.functional.normalize(plucker[:, :, :, :3], dim=3)
    stream_view_ids = torch.tensor([0, 0, 2, 5])
    stream_role_ids = torch.tensor([0, 1, 1, 1])

    out = model(z_streams, sigma, text_emb, text_mask, plucker, stream_view_ids, stream_role_ids)
    out[:, 1:].mean().backward()

    assert out.shape == z_streams.shape
    assert torch.isfinite(out).all()
    assert model.last_patch_input_shape == (4, 36, 3, 4, 4)
    assert model.role_embed.weight.grad is not None


def test_train_ray_p3_import_does_not_mutate_v1_configs() -> None:
    import ray_wan.training.train_ray as train_ray

    before = set(train_ray.CONFIGS)
    import ray_wan.training.train_ray_p3 as train_ray_p3

    assert set(train_ray.CONFIGS) == before
    assert "stage_a41_p3" in train_ray_p3.CONFIGS


def test_train_ray_p3_enables_static_graph_for_ddp_wrapper() -> None:
    from ray_wan.training.train_ray_p3 import enable_p3_static_graph_for_ddp

    class DummyDDP:
        def __init__(self) -> None:
            self.called = False

        def _set_static_graph(self) -> None:
            self.called = True

    ddp = DummyDDP()
    enable_p3_static_graph_for_ddp(ddp)

    assert ddp.called
