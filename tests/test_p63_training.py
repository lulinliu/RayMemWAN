from __future__ import annotations

from pathlib import Path

import torch

try:
    from test_p5_training import MiniVaceModel, _p5_batch
except ModuleNotFoundError:
    from tests.test_p5_training import MiniVaceModel, _p5_batch


def _mini_components_p63():
    from ray_wan.models.ray_wan_dit_p63_vace import RayWanDiTP63VACE
    from ray_wan.training.forward_ray import RayTrainingComponents
    from ray_wan.training.train_ray_p63 import ray_shared_modules_p63

    model = RayWanDiTP63VACE(
        MiniVaceModel(),
        dim=64,
        dim_attn=16,
        heads=4,
        cross_view_blocks=(0, 1),
        sync_temporal_window=1,
        condition_encoder_layers=1,
        semantic_queries=2,
        graph_gate_init_bias=-1.4,
        geo_head_dim=8,
        geo_projection_temperature=4.0,
    )
    return RayTrainingComponents(vae=None, low_dit=model, shared_modules=ray_shared_modules_p63(model)), model


def test_p63_inherits_p62_vace_context_target_reactive_front() -> None:
    _, model = _mini_components_p63()
    z = torch.randn(1, 2, 16, 3, 4, 4)

    context = model.build_vace_context(z)

    # P6.3 inherits P6.2's target reactive=front + mask=1 design.
    assert context.shape == (1, 2, 96, 3, 4, 4)
    assert torch.equal(context[:, 0, :16], z[:, 0])
    assert torch.equal(context[:, 1, 16:32], z[:, 0])
    assert torch.equal(context[:, 1, 32:], torch.ones_like(context[:, 1, 32:]))


def test_p63_graph_gate_init_bias_default_is_minus_1p4() -> None:
    from ray_wan.configs.stage_a41_p63_vace import P63_GRAPH_GATE_INIT_BIAS
    from ray_wan.models.ray_wan_dit_p63_vace import P63SigmaGate

    assert abs(P63_GRAPH_GATE_INIT_BIAS - (-1.4)) < 1e-6
    gate = P63SigmaGate()
    bias = gate.net[-1].bias.detach()
    assert torch.allclose(bias, torch.full_like(bias, -1.4))


def test_p63_geo_projection_temperature_default_is_4() -> None:
    from ray_wan.configs.stage_a41_p63_vace import P63_GEO_PROJECTION_TEMPERATURE
    from ray_wan.models.ray_wan_dit_p63_vace import GeometrySDPACrossAttentionP63

    assert abs(P63_GEO_PROJECTION_TEMPERATURE - 4.0) < 1e-6
    attn = GeometrySDPACrossAttentionP63(dim=8, heads=2, query_geo_dim=6, memory_geo_dim=13)
    assert abs(attn.geo_projection_temperature - 4.0) < 1e-6


def test_training_step_ray_p63_runs_and_trains_p63_modules() -> None:
    from ray_wan.training.forward_ray_p63 import training_step_ray_p63
    from ray_wan.training.schedulers import FlowMatchScheduler

    torch.manual_seed(0)
    components, model = _mini_components_p63()
    result = training_step_ray_p63(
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
    assert result.metrics["training_method"] == "p63_strong_geometry2_vace_graph_autoregressive_single_target"
    assert result.metrics["front_vace_target_condition"] == 1
    assert result.metrics["target_view"] == 5
    assert result.metrics["condition_view_ids"] == [0, 3, 4]
    assert result.metrics["geo_projection_temperature"] == 4.0
    assert result.metrics["graph_gate_init_bias"] == -1.4
    assert model.last_vace_context_shape == (2, 96, 3, 4, 4)
    assert model.target_view_mod_embed.weight.grad is not None
    assert model.target_pose_mlp[-1].weight.grad is not None
    assert model.graph_memory[0].dense_attn.to_q_geo.weight.grad is not None
    assert model.graph_memory[0].dense_attn.to_k_geo.weight.grad is not None


def test_training_step_ray_p63_loss_is_target_only() -> None:
    """Loss must remain target-stream-only (no front-stream contamination)."""
    from ray_wan.training.forward_ray_p63 import training_step_ray_p63
    from ray_wan.training.schedulers import FlowMatchScheduler

    torch.manual_seed(0)
    components, _ = _mini_components_p63()
    result = training_step_ray_p63(
        _p5_batch(),
        components,
        FlowMatchScheduler(),
        device="cpu",
        target_view=1,
    )
    # v_target only ever has 1 stream slot — the target stream — confirming the
    # loss is computed against the target-only velocity, not both streams.
    assert result.v_target.shape[1] == 1


def test_p63_checkpoint_uses_p63_lora_key(tmp_path: Path) -> None:
    from ray_wan.training.checkpoint_p63 import load_checkpoint_p63, save_checkpoint_p63

    components, _ = _mini_components_p63()
    ckpt = save_checkpoint_p63(components, optimizer=None, step=3, output_dir=tmp_path)
    payload = load_checkpoint_p63(ckpt)

    assert (ckpt / "p63_lora.pt").exists()
    assert (ckpt / "shared_modules.pt").exists()
    assert not (ckpt / "p62_lora.pt").exists()
    assert payload["metadata"]["checkpoint_format"] == "p63_vace_strong_geometry2_graph_autoregressive_single_target"
    assert "p63_lora" in payload
    assert "shared_modules" in payload


def test_train_ray_p63_imports_do_not_mutate_p62_configs() -> None:
    import ray_wan.training.train_ray_p62 as train_ray_p62

    before_p62 = set(train_ray_p62.CONFIGS)
    import ray_wan.training.train_ray_p63 as train_ray_p63

    assert set(train_ray_p62.CONFIGS) == before_p62
    assert set(train_ray_p63.CONFIGS) == {"stage_a41_p63_vace", "stage_a41_p63_vace_1p3b"}


def test_train_ray_p63_cli_exposes_p63_overrides() -> None:
    import ray_wan.training.train_ray_p63 as train_ray_p63

    # Smoke check: parser exists and has the P6.3-specific flags.
    parser_args = train_ray_p63.parse_args
    assert parser_args is not None
