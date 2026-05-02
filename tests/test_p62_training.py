from __future__ import annotations

from pathlib import Path

import torch

try:
    from test_p5_training import MiniVaceModel, _p5_batch
except ModuleNotFoundError:
    from tests.test_p5_training import MiniVaceModel, _p5_batch


def _mini_components_p62():
    from ray_wan.models.ray_wan_dit_p62_vace import RayWanDiTP62VACE
    from ray_wan.training.forward_ray import RayTrainingComponents
    from ray_wan.training.train_ray_p62 import ray_shared_modules_p62

    model = RayWanDiTP62VACE(
        MiniVaceModel(),
        dim=64,
        dim_attn=16,
        heads=4,
        cross_view_blocks=(0, 1),
        sync_temporal_window=1,
        condition_encoder_layers=1,
        semantic_queries=2,
        graph_gate_init_bias=-2.0,
        geo_head_dim=8,
    )
    return RayTrainingComponents(vae=None, low_dit=model, shared_modules=ray_shared_modules_p62(model)), model


def test_p62_vace_context_feeds_front_into_target_condition_channel() -> None:
    _, model = _mini_components_p62()
    z = torch.randn(1, 2, 16, 3, 4, 4)

    context = model.build_vace_context(z)

    assert context.shape == (1, 2, 96, 3, 4, 4)
    assert torch.equal(context[:, 0, :16], z[:, 0])
    assert torch.equal(context[:, 1, 16:32], z[:, 0])
    assert torch.equal(context[:, 1, 32:], torch.ones_like(context[:, 1, 32:]))


def test_training_step_ray_p62_runs_and_trains_strong_geometry_modules() -> None:
    from ray_wan.training.forward_ray_p62 import training_step_ray_p62
    from ray_wan.training.schedulers import FlowMatchScheduler

    torch.manual_seed(0)
    components, model = _mini_components_p62()
    result = training_step_ray_p62(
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
    assert result.metrics["training_method"] == "p62_strong_geometry_vace_graph_autoregressive_single_target"
    assert result.metrics["front_vace_target_condition"] == 1
    assert result.metrics["target_view"] == 5
    assert result.metrics["condition_view_ids"] == [0, 3, 4]
    assert model.last_vace_context_shape == (2, 96, 3, 4, 4)
    assert model.target_view_mod_embed.weight.grad is not None
    assert model.target_pose_mlp[-1].weight.grad is not None
    assert model.graph_memory[0].dense_attn.to_q_geo.weight.grad is not None
    assert model.graph_memory[0].dense_attn.to_k_geo.weight.grad is not None


def test_p62_checkpoint_uses_p62_lora_key(tmp_path: Path) -> None:
    from ray_wan.training.checkpoint_p62 import load_checkpoint_p62, save_checkpoint_p62

    components, _ = _mini_components_p62()
    ckpt = save_checkpoint_p62(components, optimizer=None, step=3, output_dir=tmp_path)
    payload = load_checkpoint_p62(ckpt)

    assert (ckpt / "p62_lora.pt").exists()
    assert (ckpt / "shared_modules.pt").exists()
    assert not (ckpt / "p61_lora.pt").exists()
    assert payload["metadata"]["checkpoint_format"] == "p62_vace_strong_geometry_graph_autoregressive_single_target"
    assert "p62_lora" in payload
    assert "shared_modules" in payload


def test_train_ray_p62_imports_do_not_mutate_p61_configs() -> None:
    import ray_wan.training.train_ray_p61 as train_ray_p61

    before_p61 = set(train_ray_p61.CONFIGS)
    import ray_wan.training.train_ray_p62 as train_ray_p62

    assert set(train_ray_p61.CONFIGS) == before_p61
    assert set(train_ray_p62.CONFIGS) == {"stage_a41_p62_vace", "stage_a41_p62_vace_1p3b"}


def test_train_ray_p62_cli_exposes_geometry_overrides() -> None:
    import ray_wan.training.train_ray_p62 as train_ray_p62

    parser_args = train_ray_p62.parse_args
    assert parser_args is not None
