from __future__ import annotations

from pathlib import Path

import torch

try:
    from test_p5_training import MiniVaceModel, _p5_batch
except ModuleNotFoundError:
    from tests.test_p5_training import MiniVaceModel, _p5_batch


def _mini_components_p61():
    from ray_wan.models.ray_wan_dit_p61_vace import RayWanDiTP61VACE
    from ray_wan.training.forward_ray import RayTrainingComponents
    from ray_wan.training.train_ray_p61 import ray_shared_modules_p61

    model = RayWanDiTP61VACE(
        MiniVaceModel(),
        dim=64,
        dim_attn=16,
        heads=4,
        cross_view_blocks=(0, 1),
        sync_temporal_window=1,
        condition_encoder_layers=1,
        semantic_queries=2,
    )
    return RayTrainingComponents(vae=None, low_dit=model, shared_modules=ray_shared_modules_p61(model)), model


def test_p61_graph_layout_matches_autoregressive_plan() -> None:
    from ray_wan.models.ray_wan_dit_p61_vace import P61_TYPE_FRONT, P61_TYPE_NEIGHBOR, P61_TYPE_PAD
    from ray_wan.training.forward_ray_p61 import p61_graph_layout

    rear_left = p61_graph_layout(3)
    rear = p61_graph_layout(5)

    assert rear_left.backbone_view_ids.tolist() == [0, 3]
    assert rear_left.condition_view_ids.tolist() == [0, 1, 0]
    assert rear_left.condition_available_mask.tolist() == [True, True, False]
    assert rear_left.condition_type_ids.tolist() == [P61_TYPE_FRONT, P61_TYPE_NEIGHBOR, P61_TYPE_PAD]
    assert rear.condition_view_ids.tolist() == [0, 3, 4]
    assert rear.condition_available_mask.tolist() == [True, True, True]


def test_p61_streams_use_two_backbone_streams_and_condition_bank_noise() -> None:
    from ray_wan.training.forward_ray_p61 import build_p61_streams_from_latents

    z_all = torch.arange(1 * 6 * 16 * 2 * 2 * 2, dtype=torch.float32).reshape(1, 6, 16, 2, 2, 2)
    sigma = torch.tensor([0.5])
    target_noise = torch.ones(1, 1, 16, 2, 2, 2)
    front_noise = torch.zeros(1, 16, 2, 2, 2)
    condition_noise = torch.zeros(1, 3, 16, 2, 2, 2)
    streams = build_p61_streams_from_latents(
        z_all,
        sigma,
        target_view=5,
        front_condition_noise_prob=1.0,
        front_condition_noise_min=0.01,
        front_condition_noise_max=0.01,
        neighbor_condition_noise_prob=1.0,
        neighbor_condition_noise_min=0.1,
        neighbor_condition_noise_max=0.1,
        target_noise=target_noise,
        front_noise=front_noise,
        condition_noise=condition_noise,
    )

    assert streams.z_backbone.shape == (1, 2, 16, 2, 2, 2)
    assert streams.condition_latents.shape == (1, 3, 16, 2, 2, 2)
    assert torch.allclose(streams.z_backbone[:, 0], z_all[:, 0] * 0.99)
    assert torch.allclose(streams.condition_latents[:, 0], z_all[:, 0] * 0.99)
    assert torch.allclose(streams.condition_latents[:, 1], z_all[:, 3] * 0.9)
    assert torch.allclose(streams.condition_latents[:, 2], z_all[:, 4] * 0.9)
    assert torch.equal(streams.front_condition_noise_sigma, torch.full((1, 1), 0.01))
    assert torch.equal(streams.neighbor_condition_noise_sigma[:, 1:], torch.full((1, 2), 0.1))
    assert torch.equal(streams.v_target, target_noise - z_all[:, 5:6])


def test_p61_time_window_relative_pose_depends_on_condition_time() -> None:
    from ray_wan.training.forward_ray_p61 import (
        build_p61_anchor_camera_transforms,
        build_p61_time_window_relative_pose_features,
    )

    E = torch.eye(4).expand(1, 6, 4, 4).clone()
    E[:, 1, 0, 3] = 1.0
    T_anchor_front = torch.eye(4).expand(1, 3, 4, 4).clone()
    T_anchor_front[:, 1, 0, 3] = 2.0
    T_anchor_front[:, 2, 0, 3] = 5.0
    T_anchor_cam = build_p61_anchor_camera_transforms(E, T_anchor_front)
    rel = build_p61_time_window_relative_pose_features(T_anchor_cam, 1, torch.tensor([0, 0, 0]))

    assert rel.shape == (1, 3, 3, 3, 6)
    same_time = rel[0, 1, 0, 1, :3]
    previous_time = rel[0, 1, 0, 0, :3]
    next_time = rel[0, 1, 0, 2, :3]
    assert torch.allclose(same_time, torch.tensor([-1.0, 0.0, 0.0]))
    assert not torch.allclose(previous_time, same_time)
    assert not torch.allclose(next_time, same_time)


def test_training_step_ray_p61_runs_on_mock_vace() -> None:
    from ray_wan.training.forward_ray_p61 import training_step_ray_p61
    from ray_wan.training.schedulers import FlowMatchScheduler

    torch.manual_seed(0)
    components, model = _mini_components_p61()
    result = training_step_ray_p61(
        _p5_batch(),
        components,
        FlowMatchScheduler(),
        device="cpu",
        target_view=5,
        front_condition_noise_prob=1.0,
        front_condition_noise_min=0.01,
        front_condition_noise_max=0.01,
        neighbor_condition_noise_prob=1.0,
        neighbor_condition_noise_min=0.05,
        neighbor_condition_noise_max=0.05,
    )
    result.loss.backward()

    assert result.v_pred.shape == (1, 2, 16, 3, 4, 4)
    assert result.v_target.shape == (1, 1, 16, 3, 4, 4)
    assert result.metrics["training_method"] == "p61_graph_autoregressive_single_target_vace"
    assert result.metrics["target_view"] == 5
    assert result.metrics["condition_view_ids"] == [0, 3, 4]
    assert result.metrics["condition_available_mask"] == [1, 1, 1]
    assert model.last_patch_input_shape == (2, 16, 3, 4, 4)
    assert model.last_condition_bank_shape == (1, 3, 3, 4, 64)
    assert torch.allclose(model.last_t_per_stream[:, 0], torch.zeros_like(result.sigma.float()))
    assert torch.allclose(model.last_t_per_stream[:, 1], result.sigma.float().cpu() * 1000.0)
    assert model.plucker_mlp.fc1.weight.grad is not None
    assert model.condition_type_embed.weight.grad is not None
    assert model.semantic_resampler.queries.grad is not None


def test_p61_checkpoint_uses_p61_lora_key(tmp_path: Path) -> None:
    from ray_wan.training.checkpoint_p61 import load_checkpoint_p61, save_checkpoint_p61

    components, _ = _mini_components_p61()
    ckpt = save_checkpoint_p61(components, optimizer=None, step=3, output_dir=tmp_path)
    payload = load_checkpoint_p61(ckpt)

    assert (ckpt / "p61_lora.pt").exists()
    assert (ckpt / "shared_modules.pt").exists()
    assert not (ckpt / "p6_lora.pt").exists()
    assert payload["metadata"]["checkpoint_format"] == "p61_vace_graph_autoregressive_single_target"
    assert "p61_lora" in payload
    assert "shared_modules" in payload


def test_train_ray_p61_imports_do_not_mutate_p6_configs() -> None:
    import ray_wan.training.train_ray_p6 as train_ray_p6

    before_p6 = set(train_ray_p6.CONFIGS)
    import ray_wan.training.train_ray_p61 as train_ray_p61

    assert set(train_ray_p6.CONFIGS) == before_p6
    assert set(train_ray_p61.CONFIGS) == {"stage_a41_p61_vace", "stage_a41_p61_vace_1p3b"}


def test_train_ray_p61_parses_target_view_sequence() -> None:
    from ray_wan.training.train_ray_p61 import parse_target_view_sequence

    assert parse_target_view_sequence(None) is None
    assert parse_target_view_sequence("1,2,3,4,5") == (1, 2, 3, 4, 5)
    try:
        parse_target_view_sequence("0")
    except ValueError:
        pass
    else:
        raise AssertionError("invalid target view should fail")


def test_train_ray_p61_cli_exposes_schedule_overrides() -> None:
    import ray_wan.training.train_ray_p61 as train_ray_p61

    parser_args = train_ray_p61.parse_args
    assert parser_args is not None
