from __future__ import annotations

import itertools
import os
import tempfile
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn


def test_sample_active_views_baseline_and_dropout() -> None:
    from ray_wan.training.forward_ray import sample_active_views

    assert sample_active_views(5) == [0, 1, 2, 3, 4, 5]
    active = sample_active_views(3, generator=torch.Generator().manual_seed(0))
    assert active[0] == 0
    assert len(active) == 4
    assert active[1:] == sorted(active[1:])
    assert set(active[1:]).issubset({1, 2, 3, 4, 5})
    assert len(set(active[1:])) == 3
    with pytest.raises(ValueError):
        sample_active_views(1)


def test_broadcast_active_views_single_process_and_baseline_short_circuit() -> None:
    from ray_wan.training.forward_ray import broadcast_active_views

    assert broadcast_active_views(None, 5, torch.device("cpu")) == [0, 1, 2, 3, 4, 5]
    assert broadcast_active_views([0, 2, 3, 5], 3, torch.device("cpu")) == [0, 2, 3, 5]


def _broadcast_worker(rank: int, world_size: int, init_file: str, queue: mp.Queue) -> None:
    from ray_wan.training.forward_ray import broadcast_active_views

    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=world_size)
    try:
        active = [0, 1, 3, 5] if rank == 0 else None
        result = broadcast_active_views(active, 3, torch.device("cpu"))
        queue.put(result)
    finally:
        dist.destroy_process_group()


def test_broadcast_active_views_ddp_default_group() -> None:
    if not dist.is_available():
        pytest.skip("torch.distributed is not available")
    ctx = mp.get_context("spawn")
    queue: mp.Queue = ctx.Queue()
    with tempfile.TemporaryDirectory() as tmpdir:
        init_file = str(Path(tmpdir) / "init")
        procs = [ctx.Process(target=_broadcast_worker, args=(rank, 2, init_file, queue)) for rank in range(2)]
        for proc in procs:
            proc.start()
        results = [queue.get(timeout=20) for _ in procs]
        for proc in procs:
            proc.join(timeout=20)
            assert proc.exitcode == 0
    assert results == [[0, 1, 3, 5], [0, 1, 3, 5]]


def test_all_pattern_p2_subsets_have_at_least_one_rig_edge() -> None:
    from ray_wan.models.ray_cross_view_attention import RayCrossViewAttention

    module = RayCrossViewAttention(dim_in=32, dim_attn=16, heads=4)
    for targets in itertools.combinations([1, 2, 3, 4, 5], 3):
        active = [0, *targets]
        assert module._active_directed_edges(active)


def test_ray_cross_view_attention_active_subset_shape_and_v1_exact() -> None:
    from ray_wan.models.ray_cross_view_attention import RayCrossViewAttention

    torch.manual_seed(0)
    module = RayCrossViewAttention(dim_in=32, dim_attn=16, heads=4)
    module.gate.data.fill_(1.0)
    hidden = torch.randn(6, 3, 32)
    plucker = torch.randn(1, 6, 1, 6, 1, 3)
    plucker[:, :, :, :3] = torch.nn.functional.normalize(plucker[:, :, :, :3], dim=3)

    legacy = module(hidden, plucker)
    explicit = module(hidden, plucker, active_views=[0, 1, 2, 3, 4, 5])
    assert torch.allclose(legacy, explicit, atol=0.0, rtol=0.0)

    active = [0, 1, 2, 3]
    out = module(hidden.reshape(1, 6, 3, 32)[:, active].reshape(4, 3, 32), plucker[:, active], active_views=active)
    assert out.shape == (4, 3, 32)
    assert torch.isfinite(out).all()


def test_ray_cross_view_attention_large_active_subset_shape() -> None:
    from ray_wan.models.ray_cross_view_attention import RayCrossViewAttention

    module = RayCrossViewAttention(dim_in=5120, dim_attn=2048, heads=16)
    hidden = torch.randn(4, 1, 5120)
    plucker = torch.randn(1, 4, 1, 6, 1, 1)
    plucker[:, :, :, :3] = torch.nn.functional.normalize(plucker[:, :, :, :3], dim=3)

    out = module(hidden, plucker, active_views=[0, 1, 2, 3])
    assert out.shape == hidden.shape
    assert torch.isfinite(out).all()


def test_ray_cross_view_attention_zero_edge_subset_returns_zero() -> None:
    from ray_wan.models.ray_cross_view_attention import RayCrossViewAttention

    module = RayCrossViewAttention(dim_in=32, dim_attn=16, heads=4)
    module.gate.data.fill_(1.0)
    module.proj_out.bias.data.fill_(1.0)
    hidden = torch.randn(2, 3, 32)
    plucker = torch.randn(1, 2, 1, 6, 1, 3)
    plucker[:, :, :, :3] = torch.nn.functional.normalize(plucker[:, :, :, :3], dim=3)

    out = module(hidden, plucker, active_views=[0, 5])
    local = module.forward_local(hidden.view(1, 2, 3, 32), plucker, dst_view=0, active_views=[0, 5])

    assert torch.equal(out, torch.zeros_like(out))
    assert torch.equal(local, torch.zeros_like(local))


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
        self.proj = nn.Linear(dim, out_dim * self.patch_size[0] * self.patch_size[1] * self.patch_size[2])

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


def test_ray_wan_dit_active_subset_forward() -> None:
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
    z_input = torch.randn(1, 4, 16, 3, 4, 4)
    sigma = torch.tensor([0.5])
    text_emb = torch.randn(1, 256, 4096)
    text_mask = torch.ones(1, 256, dtype=torch.bool)
    plucker = torch.randn(1, 4, 3, 6, 2, 2)
    plucker[:, :, :, :3] = torch.nn.functional.normalize(plucker[:, :, :, :3], dim=3)

    out = model(z_input, sigma, text_emb, text_mask, plucker, torch.tensor([0, 2, 3, 5]), active_views=[0, 2, 3, 5])

    assert out.shape == z_input.shape
    assert torch.isfinite(out).all()
    assert model.last_patch_input_shape == (4, 36, 3, 4, 4)


class TinyVAE:
    def encode(self, videos: list[torch.Tensor]) -> list[torch.Tensor]:
        return [torch.zeros(16, 3, 4, 4, dtype=videos[0].dtype) + video.mean() for video in videos]


class TinyDiT(nn.Module):
    def __init__(self, offset: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.tensor([offset]))
        self.calls = 0
        self.last_shape: tuple[int, ...] | None = None
        self.last_view_ids: list[int] | None = None
        self.last_active_views: list[int] | None = None

    def forward(
        self,
        z_input: torch.Tensor,
        sigma: torch.Tensor,
        text_emb: torch.Tensor,
        text_mask: torch.Tensor,
        plucker: torch.Tensor,
        view_ids: torch.Tensor | int,
        hidden_gather: object | None = None,
        training_mode: str = "standard",
        active_views: list[int] | None = None,
    ) -> torch.Tensor:
        del sigma, text_emb, text_mask, plucker, hidden_gather
        self.calls += 1
        self.last_shape = tuple(z_input.shape)
        self.last_active_views = active_views
        if isinstance(view_ids, torch.Tensor):
            self.last_view_ids = [int(item) for item in view_ids.detach().cpu().tolist()]
        else:
            self.last_view_ids = [view_ids]
        return z_input * 0.0 + self.weight.view(1, 1, 1, 1, 1, 1)


def _batch() -> dict[str, torch.Tensor]:
    return {
        "rgb": torch.zeros(1, 6, 5, 3, 8, 8),
        "K": torch.eye(3).expand(1, 6, 3, 3).clone(),
        "E": torch.eye(4).expand(1, 6, 4, 4).clone(),
        "text_emb": torch.zeros(1, 256, 4096),
        "text_mask": torch.ones(1, 256, dtype=torch.bool),
        "view_ids": torch.arange(6).view(1, 6),
    }


def test_svt_recompute_active_targets_five_matches_default_v1() -> None:
    from ray_wan.training.forward_ray import RayTrainingComponents, training_step_ray_svt_recompute
    from ray_wan.training.schedulers import FlowMatchScheduler

    torch.use_deterministic_algorithms(True)
    try:
        torch.manual_seed(123)
        components_a = RayTrainingComponents(vae=TinyVAE(), low_dit=TinyDiT(0.0))
        baseline = training_step_ray_svt_recompute(_batch(), components_a, FlowMatchScheduler(), stage="A.0")
        torch.manual_seed(123)
        components_b = RayTrainingComponents(vae=TinyVAE(), low_dit=TinyDiT(0.0))
        explicit = training_step_ray_svt_recompute(
            _batch(),
            components_b,
            FlowMatchScheduler(),
            stage="A.0",
            num_active_targets=5,
        )
    finally:
        torch.use_deterministic_algorithms(False)

    assert torch.equal(baseline.loss, explicit.loss)
    assert torch.equal(baseline.v_pred, explicit.v_pred)
    assert torch.equal(baseline.v_target, explicit.v_target)


def test_svt_recompute_active_targets_three_runs_and_logs_active_views() -> None:
    from ray_wan.training.forward_ray import RayTrainingComponents, training_step_ray_svt_recompute
    from ray_wan.training.schedulers import FlowMatchScheduler

    torch.manual_seed(0)
    dit = TinyDiT(0.0)
    out = training_step_ray_svt_recompute(
        _batch(),
        RayTrainingComponents(vae=TinyVAE(), low_dit=dit),
        FlowMatchScheduler(),
        stage="A.0",
        num_active_targets=3,
    )

    assert torch.isfinite(out.loss)
    assert out.metrics["active_views"][0] == 0
    assert len(out.metrics["active_views"]) == 4
    assert dit.last_shape is not None and dit.last_shape[1] == 4
    assert dit.last_active_views == out.metrics["active_views"]
    assert dit.last_view_ids == out.metrics["active_views"]


def test_standard_forward_active_targets_three_runs_one_multiview_forward() -> None:
    from ray_wan.training.forward_ray import RayTrainingComponents, training_step_ray
    from ray_wan.training.schedulers import FlowMatchScheduler

    torch.manual_seed(0)
    dit = TinyDiT(0.0)
    out = training_step_ray(
        _batch(),
        RayTrainingComponents(vae=TinyVAE(), low_dit=dit),
        FlowMatchScheduler(),
        stage="A.0",
        num_active_targets=3,
    )

    assert torch.isfinite(out.loss)
    assert dit.calls == 1
    assert out.metrics["active_views"][0] == 0
    assert len(out.metrics["active_views"]) == 4
    assert dit.last_shape is not None and dit.last_shape[1] == 4
    assert dit.last_active_views == out.metrics["active_views"]
    assert dit.last_view_ids == out.metrics["active_views"]


def test_view_parallel_rejects_view_dropout() -> None:
    from ray_wan.training.forward_ray import RayTrainingComponents, training_step_ray_view_parallel
    from ray_wan.training.schedulers import FlowMatchScheduler
    from ray_wan.training.view_parallel import build_view_parallel_context

    with pytest.raises(AssertionError):
        training_step_ray_view_parallel(
            _batch(),
            RayTrainingComponents(vae=TinyVAE(), low_dit=TinyDiT(0.0)),
            FlowMatchScheduler(),
            stage="A.0",
            view_context=build_view_parallel_context(rank=0, world_size=6, local_rank=0),
            num_active_targets=3,
        )
