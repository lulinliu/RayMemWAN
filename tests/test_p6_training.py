from __future__ import annotations

from pathlib import Path

import torch

try:
    from test_p5_training import MiniVaceModel, _p5_batch
except ModuleNotFoundError:
    from tests.test_p5_training import MiniVaceModel, _p5_batch


def _mini_components_p6():
    from ray_wan.models.ray_wan_dit_p6_vace import RayWanDiTP6VACE
    from ray_wan.training.forward_ray import RayTrainingComponents
    from ray_wan.training.train_ray_p6 import ray_shared_modules_p6

    model = RayWanDiTP6VACE(
        MiniVaceModel(),
        dim=64,
        dim_attn=16,
        heads=4,
        cross_view_blocks=(0, 1),
        sync_temporal_window=1,
    )
    return RayTrainingComponents(vae=None, low_dit=model, shared_modules=ray_shared_modules_p6(model)), model


def test_p6_graph_layout_uses_fixed_slots() -> None:
    from ray_wan.training.forward_ray_p6 import p6_graph_layout

    cross_left = p6_graph_layout(1)
    rear = p6_graph_layout(5)

    assert cross_left.stream_view_ids.tolist() == [0, 3, 0, 1]
    assert cross_left.stream_role_ids.tolist() == [0, 0, 0, 1]
    assert cross_left.stream_available_mask.tolist() == [True, True, False, True]
    assert cross_left.adjacent_views == (3,)
    assert rear.stream_view_ids.tolist() == [0, 3, 4, 5]
    assert rear.stream_available_mask.tolist() == [True, True, True, True]
    assert rear.adjacent_views == (3, 4)


def test_p6_streams_keep_front_clean_and_light_noise_adjacent_without_dropout() -> None:
    from ray_wan.training.forward_ray_p6 import build_p6_streams_from_latents

    z_all = torch.arange(1 * 6 * 16 * 2 * 2 * 2, dtype=torch.float32).reshape(1, 6, 16, 2, 2, 2)
    sigma = torch.tensor([0.5])
    adjacent_noise = torch.zeros(1, 2, 16, 2, 2, 2)
    target_noise = torch.ones(1, 1, 16, 2, 2, 2)

    streams = build_p6_streams_from_latents(
        z_all,
        sigma,
        target_view=3,
        adjacent_condition_noise_prob=1.0,
        adjacent_condition_noise_min=0.1,
        adjacent_condition_noise_max=0.1,
        target_noise=target_noise,
        adjacent_noise=adjacent_noise,
    )

    assert streams.z_streams.shape == (1, 4, 16, 2, 2, 2)
    assert torch.equal(streams.z_streams[:, 0], z_all[:, 0])
    assert streams.layout.stream_view_ids.tolist() == [0, 1, 5, 3]
    assert streams.layout.stream_available_mask.tolist() == [True, True, True, True]
    assert torch.allclose(streams.z_streams[:, 1], z_all[:, 1] * 0.9)
    assert torch.allclose(streams.z_streams[:, 2], z_all[:, 5] * 0.9)
    assert torch.equal(streams.adjacent_condition_noise_sigma, torch.full((1, 2), 0.1))
    assert torch.equal(streams.v_target, target_noise - z_all[:, 3:4])


def test_p6_unavailable_adjacent_slot_is_structural_not_dropout() -> None:
    from ray_wan.training.forward_ray_p6 import build_p6_streams_from_latents

    z_all = torch.randn(2, 6, 16, 3, 4, 4)
    sigma = torch.tensor([0.25, 0.75])
    streams = build_p6_streams_from_latents(
        z_all,
        sigma,
        target_view=1,
        adjacent_condition_noise_prob=1.0,
        adjacent_condition_noise_min=0.1,
        adjacent_condition_noise_max=0.1,
    )

    assert streams.layout.stream_view_ids.tolist() == [0, 3, 0, 1]
    assert streams.layout.stream_available_mask.tolist() == [True, True, False, True]
    assert torch.equal(streams.z_streams[:, 2], torch.zeros_like(streams.z_streams[:, 2]))
    assert torch.equal(streams.adjacent_condition_noise_sigma[:, 1], torch.zeros(2))


def test_p6_vace_context_masks_only_available_target() -> None:
    _, model = _mini_components_p6()
    z = torch.randn(1, 4, 16, 3, 4, 4)
    roles = torch.tensor([0, 0, 0, 1])
    available = torch.tensor([1, 1, 0, 1], dtype=torch.bool)

    context = model.build_vace_context(z, roles, available)

    assert context.shape == (1, 4, 96, 3, 4, 4)
    assert torch.equal(context[:, 0, :16], z[:, 0])
    assert torch.equal(context[:, 1, :16], z[:, 1])
    assert torch.equal(context[:, 2, :16], torch.zeros_like(context[:, 2, :16]))
    assert torch.equal(context[:, 3, :16], torch.zeros_like(context[:, 3, :16]))
    assert torch.equal(context[:, 3, 32:], torch.ones_like(context[:, 3, 32:]))
    assert torch.equal(context[:, :3, 32:], torch.zeros_like(context[:, :3, 32:]))


def test_training_step_ray_p6_runs_on_mock_vace() -> None:
    from ray_wan.training.forward_ray_p6 import training_step_ray_p6
    from ray_wan.training.schedulers import FlowMatchScheduler

    torch.manual_seed(0)
    components, model = _mini_components_p6()
    result = training_step_ray_p6(
        _p5_batch(),
        components,
        FlowMatchScheduler(),
        device="cpu",
        target_view=3,
        adjacent_condition_noise_prob=1.0,
        adjacent_condition_noise_min=0.05,
        adjacent_condition_noise_max=0.05,
    )
    result.loss.backward()

    assert result.v_pred.shape == (1, 4, 16, 3, 4, 4)
    assert result.v_target.shape == (1, 1, 16, 3, 4, 4)
    assert result.metrics["training_method"] == "p6_graph_single_target_completion"
    assert result.metrics["target_view"] == 3
    assert result.metrics["condition_view_ids"] == [0, 1, 5]
    assert result.metrics["condition_available_mask"] == [1, 1, 1]
    assert model.plucker_mlp.fc1.weight.grad is not None
    assert model.availability_embed.weight.grad is not None
    assert model.trajectory_mlp.net[-1].weight.grad is not None


def test_p6_checkpoint_uses_p6_lora_key(tmp_path: Path) -> None:
    from ray_wan.training.checkpoint_p6 import load_checkpoint_p6, save_checkpoint_p6

    components, _ = _mini_components_p6()
    ckpt = save_checkpoint_p6(components, optimizer=None, step=3, output_dir=tmp_path)
    payload = load_checkpoint_p6(ckpt)

    assert (ckpt / "p6_lora.pt").exists()
    assert (ckpt / "shared_modules.pt").exists()
    assert not (ckpt / "p5_lora.pt").exists()
    assert payload["metadata"]["checkpoint_format"] == "p6_vace_graph_single_target"
    assert "p6_lora" in payload
    assert "shared_modules" in payload


def test_train_ray_p6_imports_do_not_mutate_p5_configs() -> None:
    import ray_wan.training.train_ray_p5 as train_ray_p5

    before_p5 = set(train_ray_p5.CONFIGS)
    import ray_wan.training.train_ray_p6 as train_ray_p6

    assert set(train_ray_p5.CONFIGS) == before_p5
    assert list(train_ray_p6.CONFIGS) == ["stage_a41_p6_vace"]

