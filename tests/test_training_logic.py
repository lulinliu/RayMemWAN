from __future__ import annotations

from pathlib import Path

import torch
from torch import nn


class TinyVAE:
    def encode(self, videos: list[torch.Tensor]) -> list[torch.Tensor]:
        return [torch.zeros(16, 3, 4, 4, dtype=videos[0].dtype) + video.mean() for video in videos]


class TinyDiT(nn.Module):
    def __init__(self, offset: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(offset))
        self.calls = 0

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
    ) -> torch.Tensor:
        if training_mode == "sequential_view_recompute":
            return self.forward_sequential_views_recompute(z_input, sigma, text_emb, text_mask, plucker, view_ids)
        if z_input.ndim == 5:
            if not isinstance(view_ids, int):
                raise AssertionError("single-view mock expects int view_id")
            return self.forward_single_view(z_input, sigma, text_emb, text_mask, plucker, view_ids, hidden_gather)
        del sigma, text_emb, text_mask, plucker, view_ids
        self.calls += 1
        return z_input * 0.0 + self.weight

    def forward_single_view(
        self,
        z_input: torch.Tensor,
        sigma: torch.Tensor,
        text_emb: torch.Tensor,
        text_mask: torch.Tensor,
        plucker: torch.Tensor,
        view_id: int,
        hidden_gather: object,
    ) -> torch.Tensor:
        del sigma, text_emb, text_mask, plucker, view_id, hidden_gather
        self.calls += 1
        return z_input * 0.0 + self.weight

    def forward_sequential_views_recompute(
        self,
        z_input: torch.Tensor,
        sigma: torch.Tensor,
        text_emb: torch.Tensor,
        text_mask: torch.Tensor,
        plucker: torch.Tensor,
        view_ids: torch.Tensor,
    ) -> torch.Tensor:
        del sigma, text_emb, text_mask, plucker, view_ids
        self.calls += 1
        return z_input * 0.0 + self.weight


def _batch() -> dict[str, torch.Tensor]:
    return {
        "rgb": torch.zeros(1, 6, 5, 3, 8, 8),
        "K": torch.eye(3).expand(1, 6, 3, 3).clone(),
        "E": torch.eye(4).expand(1, 6, 4, 4).clone(),
        "text_emb": torch.zeros(1, 256, 4096),
        "text_mask": torch.ones(1, 256, dtype=torch.bool),
        "view_ids": torch.arange(6).view(1, 6),
    }


def test_training_step_routes_stage_to_correct_expert_and_logs_per_view() -> None:
    from ray_wan.training.forward_ray import RayTrainingComponents, training_step_ray
    from ray_wan.training.schedulers import FlowMatchScheduler

    low = TinyDiT(0.0)
    high = TinyDiT(1.0)
    components = RayTrainingComponents(vae=TinyVAE(), low_dit=low, high_dit=high)

    out_a = training_step_ray(_batch(), components, FlowMatchScheduler(), stage="A.0")
    assert low.calls == 1
    assert high.calls == 0
    assert out_a.loss.ndim == 0
    for key in ("flow_cross_left", "flow_cross_right", "flow_rear_left", "flow_rear_right", "flow_rear_tele"):
        assert key in out_a.metrics
        assert out_a.metrics[key].requires_grad is False

    out_b = training_step_ray(_batch(), components, FlowMatchScheduler(), stage="B")
    assert high.calls == 1
    assert out_b.metrics["stage"] == "B"


def test_view_parallel_training_step_uses_local_view_and_zero_front_loss() -> None:
    from ray_wan.training.forward_ray import RayTrainingComponents, training_step_ray_view_parallel
    from ray_wan.training.schedulers import FlowMatchScheduler
    from ray_wan.training.view_parallel import build_view_parallel_context

    components = RayTrainingComponents(vae=TinyVAE(), low_dit=TinyDiT(0.0))
    target_context = build_view_parallel_context(rank=2, world_size=6, local_rank=2)
    target_out = training_step_ray_view_parallel(
        _batch(),
        components,
        FlowMatchScheduler(),
        stage="A.0",
        view_context=target_context,
    )

    assert components.low_dit.calls == 1
    assert target_out.loss.ndim == 0
    assert target_out.metrics["view_name"] == "cross_right"
    assert "flow_cross_right" in target_out.metrics

    front_context = build_view_parallel_context(rank=0, world_size=6, local_rank=0)
    front_out = training_step_ray_view_parallel(
        _batch(),
        components,
        FlowMatchScheduler(),
        stage="A.0",
        view_context=front_context,
    )
    assert torch.equal(front_out.loss, torch.zeros_like(front_out.loss))


def test_svt_recompute_training_step_uses_sequential_view_method() -> None:
    from ray_wan.training.forward_ray import RayTrainingComponents, training_step_ray_svt_recompute
    from ray_wan.training.schedulers import FlowMatchScheduler

    dit = TinyDiT(0.0)
    components = RayTrainingComponents(vae=TinyVAE(), low_dit=dit)
    out = training_step_ray_svt_recompute(_batch(), components, FlowMatchScheduler(), stage="A.0")

    assert dit.calls == 1
    assert out.loss.ndim == 0
    assert "flow_cross_left" in out.metrics
    assert out.metrics["training_method"] == "sequential_view_recompute"


def test_svt_recompute_training_step_uses_module_call_for_ddp_compatibility() -> None:
    from ray_wan.training.forward_ray import RayTrainingComponents, training_step_ray_svt_recompute
    from ray_wan.training.schedulers import FlowMatchScheduler

    class CallOnlyWrapper(nn.Module):
        def __init__(self, module: nn.Module) -> None:
            super().__init__()
            self.module = module

        def forward(self, *args: object, **kwargs: object) -> torch.Tensor:
            return self.module(*args, **kwargs)

    wrapped = CallOnlyWrapper(TinyDiT(0.0))
    components = RayTrainingComponents(vae=TinyVAE(), low_dit=wrapped)
    out = training_step_ray_svt_recompute(_batch(), components, FlowMatchScheduler(), stage="A.0")

    assert out.metrics["training_method"] == "sequential_view_recompute"
    assert wrapped.module.calls == 1


def test_svt_recompute_enables_ddp_static_graph_for_reentrant_checkpoints() -> None:
    from ray_wan.training.train_ray import maybe_enable_svt_static_graph

    class FakeDdp:
        def __init__(self) -> None:
            self.called = False

        def _set_static_graph(self) -> None:
            self.called = True

    ddp = FakeDdp()
    maybe_enable_svt_static_graph(ddp, training_mode="sequential_view_recompute")

    assert ddp.called


def test_svt_recompute_view_dropout_does_not_enable_ddp_static_graph() -> None:
    from ray_wan.training.train_ray import maybe_enable_svt_static_graph

    class FakeDdp:
        def __init__(self) -> None:
            self.called = False

        def _set_static_graph(self) -> None:
            self.called = True

    ddp = FakeDdp()
    maybe_enable_svt_static_graph(ddp, training_mode="sequential_view_recompute", num_active_targets=3)

    assert not ddp.called


def test_standard_ddp_enables_static_graph_for_reentrant_checkpoints() -> None:
    from ray_wan.training.train_ray import maybe_enable_svt_static_graph

    class FakeDdp:
        def __init__(self) -> None:
            self.called = False

        def _set_static_graph(self) -> None:
            self.called = True

    ddp = FakeDdp()
    maybe_enable_svt_static_graph(ddp, training_mode="standard", num_active_targets=3)

    assert ddp.called


def test_stage_b_shared_modules_are_frozen_without_resume() -> None:
    from ray_wan.training.train_ray import freeze_module

    shared = nn.ModuleDict({"shared": nn.Linear(2, 2)})
    freeze_module(shared)

    assert all(not param.requires_grad for param in shared.parameters())


def test_stage_aware_checkpoint_files(tmp_path: Path) -> None:
    from ray_wan.training.checkpoint import load_checkpoint, save_checkpoint
    from ray_wan.training.forward_ray import RayTrainingComponents

    low = TinyDiT(0.0)
    high = TinyDiT(1.0)
    shared = nn.ModuleDict({"shared": nn.Linear(2, 2)})
    components = RayTrainingComponents(vae=TinyVAE(), low_dit=low, high_dit=high, shared_modules=shared)
    optimizer = torch.optim.AdamW(list(low.parameters()) + list(high.parameters()) + list(shared.parameters()), lr=1e-3)

    save_checkpoint(components, optimizer, step=12, output_dir=tmp_path, stage="A.1")
    assert (tmp_path / "step_00000012" / "low_lora.pt").exists()
    assert (tmp_path / "step_00000012" / "shared_modules.pt").exists()
    assert not (tmp_path / "step_00000012" / "high_lora.pt").exists()

    save_checkpoint(components, optimizer, step=13, output_dir=tmp_path, stage="B")
    assert (tmp_path / "step_00000013" / "high_lora.pt").exists()
    assert not (tmp_path / "step_00000013" / "shared_modules.pt").exists()

    payload = load_checkpoint(tmp_path / "step_00000012")
    assert payload["metadata"]["stage"] == "A.1"
    assert payload["metadata"]["step"] == 12


def test_stage_configs_match_design() -> None:
    from ray_wan.configs.smoke import SMOKE_CONFIG
    from ray_wan.configs.smoke_49 import SMOKE_49_CONFIG
    from ray_wan.configs.smoke_a1 import SMOKE_A1_CONFIG
    from ray_wan.configs.smoke_61 import SMOKE_61_CONFIG
    from ray_wan.configs.stage_a49_12h import STAGE_A49_12H_CONFIG
    from ray_wan.configs.stage_a49_12h_warmup30 import STAGE_A49_12H_WARMUP30_CONFIG
    from ray_wan.configs.stage_a0 import STAGE_A0_CONFIG
    from ray_wan.configs.stage_a1 import STAGE_A1_CONFIG
    from ray_wan.configs.stage_b import STAGE_B_CONFIG

    assert STAGE_A0_CONFIG.data.clip_length == 33
    assert STAGE_A0_CONFIG.run.stage_a0_steps == 5_000
    assert STAGE_A1_CONFIG.data.clip_length == 81
    assert STAGE_A1_CONFIG.run.stage_a1_steps == 20_000
    assert STAGE_B_CONFIG.data.clip_length == 81
    assert STAGE_B_CONFIG.run.stage_b_steps == 5_000
    assert SMOKE_CONFIG.data.clip_length == 33
    assert SMOKE_CONFIG.run.stage_a0_steps == 10
    assert SMOKE_49_CONFIG.data.clip_length == 49
    assert SMOKE_49_CONFIG.run.stage_a1_steps == 10
    assert SMOKE_49_CONFIG.run.stage_b_steps == 10
    assert SMOKE_A1_CONFIG.data.clip_length == 81
    assert SMOKE_A1_CONFIG.run.stage_a1_steps == 10
    assert SMOKE_A1_CONFIG.run.stage_b_steps == 10
    assert SMOKE_61_CONFIG.data.clip_length == 61
    assert SMOKE_61_CONFIG.run.stage_a1_steps == 10
    assert SMOKE_61_CONFIG.run.stage_b_steps == 10
    assert STAGE_A49_12H_CONFIG.data.clip_length == 49
    assert STAGE_A49_12H_CONFIG.data.max_items is None
    assert STAGE_A49_12H_CONFIG.run.stage_a1_steps == 300
    assert STAGE_A49_12H_CONFIG.run.save_every == 50
    assert STAGE_A49_12H_WARMUP30_CONFIG.data.clip_length == 49
    assert STAGE_A49_12H_WARMUP30_CONFIG.run.stage_a1_steps == 300
    assert STAGE_A49_12H_WARMUP30_CONFIG.run.save_every == 50
    assert STAGE_A49_12H_WARMUP30_CONFIG.optim.warmup_steps == 30
