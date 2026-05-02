from __future__ import annotations

import math
from pathlib import Path

import torch
from torch import nn


class MiniVaceBlock(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, c: torch.Tensor, x: torch.Tensor, **_: object) -> tuple[torch.Tensor, torch.Tensor]:
        c = c + self.proj(self.norm(c + x.to(dtype=c.dtype) * 0.01))
        return c, c * 0.05


class MiniBaseBlock(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.proj = nn.Linear(dim, dim)

    def forward(
        self,
        x: torch.Tensor,
        e: torch.Tensor,
        hints: list[torch.Tensor] | None = None,
        context_scale: float = 1.0,
        **_: object,
    ) -> torch.Tensor:
        assert e.shape == (x.shape[0], 6, x.shape[-1])
        y = x + e[:, 0].unsqueeze(1).to(dtype=x.dtype) * 0.01
        if hints:
            y = y + hints[0].to(dtype=x.dtype) * float(context_scale)
        return y + self.proj(self.norm(y))


class MiniHead(nn.Module):
    def __init__(self, dim: int, out_dim: int, patch_size: tuple[int, int, int]) -> None:
        super().__init__()
        self.out_dim = out_dim
        self.patch_size = patch_size
        self.proj = nn.Linear(dim, out_dim * math.prod(patch_size))

    def forward(self, x: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        assert e.shape == (x.shape[0], x.shape[-1])
        return self.proj(x + e.unsqueeze(1).to(dtype=x.dtype) * 0.01)


class MiniVaceModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.dim = 64
        self.out_dim = 16
        self.freq_dim = 32
        self.text_len = 512
        self.patch_size = (1, 2, 2)
        self.patch_embedding = nn.Conv3d(16, 64, kernel_size=self.patch_size, stride=self.patch_size)
        self.vace_patch_embedding = nn.Conv3d(96, 64, kernel_size=self.patch_size, stride=self.patch_size)
        self.text_embedding = nn.Linear(4096, 64)
        self.time_embedding = nn.Sequential(nn.Linear(32, 64), nn.SiLU(), nn.Linear(64, 64))
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(64, 64 * 6))
        self.vace_blocks = nn.ModuleList([MiniVaceBlock(64)])
        self.blocks = nn.ModuleList([MiniBaseBlock(64) for _ in range(2)])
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


def _mini_components():
    from ray_wan.models.ray_wan_dit_p5_vace import RayWanDiTP5VACE
    from ray_wan.training.forward_ray import RayTrainingComponents
    from ray_wan.training.train_ray_p5 import ray_shared_modules_p5

    model = RayWanDiTP5VACE(
        MiniVaceModel(),
        dim=64,
        dim_attn=16,
        heads=4,
        cross_view_blocks=(0, 1),
        sync_temporal_window=1,
    )
    return RayTrainingComponents(vae=None, low_dit=model, shared_modules=ray_shared_modules_p5(model)), model


def _zrot(theta: float) -> torch.Tensor:
    T = torch.eye(4)
    c = math.cos(theta)
    s = math.sin(theta)
    T[:3, :3] = torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    return T


def _p5_batch() -> dict[str, torch.Tensor]:
    z_all = torch.randn(1, 6, 16, 3, 4, 4)
    K = torch.eye(3).expand(1, 6, 3, 3).clone()
    K[..., 0, 0] = 16.0
    K[..., 1, 1] = 16.0
    E = torch.eye(4).expand(1, 6, 4, 4).clone()
    E[:, :, 0, 3] = torch.arange(6).float()
    T_anchor_front = torch.eye(4).expand(1, 3, 4, 4).clone()
    T_anchor_front[:, 1] = _zrot(0.03)
    T_anchor_front[:, 1, 0, 3] = 1.0
    T_anchor_front[:, 2] = _zrot(0.06)
    T_anchor_front[:, 2, 0, 3] = 2.0
    return {
        "z_all": z_all,
        "K": K,
        "E": E,
        "T_anchor_front": T_anchor_front,
        "text_emb": torch.randn(1, 256, 4096),
        "text_mask": torch.ones(1, 256, dtype=torch.bool),
    }


def test_build_p5_streams_uses_front_condition_and_all_nonfront_targets() -> None:
    from ray_wan.training.forward_ray_p5 import build_p5_streams_from_latents

    z_all = torch.arange(1 * 6 * 16 * 2 * 2 * 2, dtype=torch.float32).reshape(1, 6, 16, 2, 2, 2)
    private = torch.ones(1, 5, 16, 2, 2, 2)
    shared = torch.zeros(1, 1, 16, 2, 2, 2)
    sigma = torch.tensor([0.5])
    streams = build_p5_streams_from_latents(z_all, sigma, shared_noise_alpha=0.0, private_noise=private, shared_noise=shared)

    assert streams.z_streams.shape == (1, 6, 16, 2, 2, 2)
    assert torch.equal(streams.z_streams[:, 0], z_all[:, 0])
    assert streams.stream_view_ids.tolist() == [0, 1, 2, 3, 4, 5]
    assert streams.stream_role_ids.tolist() == [0, 1, 1, 1, 1, 1]
    assert streams.target_local_indices.tolist() == [1, 2, 3, 4, 5]
    assert torch.equal(streams.v_target, private - z_all[:, [1, 2, 3, 4, 5]])


def test_p5_shared_private_noise_can_be_fully_shared() -> None:
    from ray_wan.training.forward_ray_p5 import build_shared_private_noise

    target = torch.zeros(2, 5, 16, 1, 2, 2)
    private = torch.randn_like(target)
    shared = torch.randn(2, 1, 16, 1, 2, 2)
    noise = build_shared_private_noise(target, alpha=1.0, private_noise=private, shared_noise=shared)

    for view_idx in range(1, 5):
        assert torch.equal(noise[:, 0], noise[:, view_idx])


def test_p5_fixed_k_three_target_streams_keep_static_shape() -> None:
    from ray_wan.training.forward_ray_p5 import build_p5_streams_from_latents

    z_all = torch.randn(2, 6, 16, 3, 4, 4)
    sigma = torch.tensor([0.25, 0.75])
    streams = build_p5_streams_from_latents(z_all, sigma, target_views=[1, 3, 5])

    assert streams.z_streams.shape == (2, 4, 16, 3, 4, 4)
    assert streams.v_target.shape == (2, 3, 16, 3, 4, 4)
    assert streams.stream_view_ids.tolist() == [0, 1, 3, 5]
    assert streams.stream_role_ids.tolist() == [0, 1, 1, 1]


def test_p5_vace_context_uses_96_channels_and_masks_targets() -> None:
    _, model = _mini_components()
    z = torch.randn(1, 6, 16, 3, 4, 4)
    roles = torch.tensor([0, 1, 1, 1, 1, 1])

    context = model.build_vace_context(z, roles)

    assert context.shape == (1, 6, 96, 3, 4, 4)
    assert torch.equal(context[:, 0, :16], z[:, 0])
    assert torch.equal(context[:, 1:, :16], torch.zeros_like(context[:, 1:, :16]))
    assert torch.equal(context[:, 0, 32:], torch.zeros_like(context[:, 0, 32:]))
    assert torch.equal(context[:, 1:, 32:], torch.ones_like(context[:, 1:, 32:]))


def test_trajectory_vectors_from_anchor_front_records_per_frame_motion() -> None:
    from ray_wan.models.ray_wan_dit_p5_vace import trajectory_vectors_from_anchor_front

    T = torch.eye(4).expand(1, 3, 4, 4).clone()
    T[:, 1, 0, 3] = 2.0
    T[:, 2, 0, 3] = 5.0

    motion = trajectory_vectors_from_anchor_front(T, frames=3)

    assert torch.equal(motion[:, 0], torch.zeros_like(motion[:, 0]))
    assert torch.allclose(motion[0, 1, :3], torch.tensor([2.0, 0.0, 0.0]))
    assert torch.allclose(motion[0, 2, :3], torch.tensor([3.0, 0.0, 0.0]))


def test_training_step_ray_p5_runs_on_mock_vace() -> None:
    from ray_wan.training.forward_ray_p5 import training_step_ray_p5
    from ray_wan.training.schedulers import FlowMatchScheduler

    torch.manual_seed(0)
    components, model = _mini_components()
    result = training_step_ray_p5(_p5_batch(), components, FlowMatchScheduler(), device="cpu")
    result.loss.backward()

    assert result.v_pred.shape == (1, 6, 16, 3, 4, 4)
    assert result.v_target.shape == (1, 5, 16, 3, 4, 4)
    assert result.metrics["training_method"] == "p5_vace_sync_front_multiview_completion"
    assert result.metrics["target_views"] == [1, 2, 3, 4, 5]
    assert "front_translation_norm_max" in result.metrics
    assert model.plucker_mlp.fc1.weight.grad is not None
    assert model.role_embed.weight.grad is not None
    assert model.trajectory_mlp.net[-1].weight.grad is not None


def test_p5_checkpoint_uses_p5_lora_key(tmp_path: Path) -> None:
    from ray_wan.training.checkpoint_p5 import load_checkpoint_p5, save_checkpoint_p5

    components, _ = _mini_components()
    ckpt = save_checkpoint_p5(components, optimizer=None, step=3, output_dir=tmp_path)
    payload = load_checkpoint_p5(ckpt)

    assert (ckpt / "p5_lora.pt").exists()
    assert (ckpt / "shared_modules.pt").exists()
    assert not (ckpt / "single_lora.pt").exists()
    assert payload["metadata"]["checkpoint_format"] == "p5_vace_single_expert"
    assert "p5_lora" in payload
    assert "shared_modules" in payload


def test_train_ray_p5_imports_do_not_mutate_p3_p4_configs() -> None:
    import ray_wan.training.train_ray_p3 as train_ray_p3
    import ray_wan.training.train_ray_p4 as train_ray_p4

    before_p3 = set(train_ray_p3.CONFIGS)
    before_p4 = set(train_ray_p4.CONFIGS)
    import ray_wan.training.train_ray_p5 as train_ray_p5

    assert set(train_ray_p3.CONFIGS) == before_p3
    assert set(train_ray_p4.CONFIGS) == before_p4
    assert list(train_ray_p5.CONFIGS) == ["stage_a41_p5_vace"]
