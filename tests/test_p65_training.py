from __future__ import annotations

from pathlib import Path

import torch

try:
    from test_p5_training import MiniVaceModel, _p5_batch
except ModuleNotFoundError:
    from tests.test_p5_training import MiniVaceModel, _p5_batch


def _mini_components_p65():
    from ray_wan.models.ray_wan_dit_p65_vace import RayWanDiTP65VACE
    from ray_wan.training.forward_ray import RayTrainingComponents
    from ray_wan.training.train_ray_p65 import ray_shared_modules_p65

    model = RayWanDiTP65VACE(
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
    return RayTrainingComponents(vae=None, low_dit=model, shared_modules=ray_shared_modules_p65(model)), model


def _p65_batch(target_view: int = 1):
    """Extend the P5 batch with the P6.5 sidecar fields (warped + visibility)."""
    batch = _p5_batch()
    # batch z_all is (B=1, 6, 16, T=3, H=4, W=4) — sidecar is (B, 5, 16, T, H, W)
    z_shape = batch["z_all"].shape  # (1, 6, 16, 3, 4, 4)
    B = z_shape[0]
    sidecar_shape = (B, 5, 16, z_shape[3], z_shape[4], z_shape[5])
    vis_shape = (B, 5, 1, z_shape[3], z_shape[4], z_shape[5])
    # for the test target view, fake a "warped front" = small noise; for the rest set zero
    torch.manual_seed(123)
    warped = torch.zeros(sidecar_shape, dtype=torch.bfloat16)
    vis = torch.zeros(vis_shape, dtype=torch.float16)
    # cross_left/cross_right slots get partial visibility; rear slots stay 0
    for slot in (0, 1):
        warped[:, slot] = torch.randn(z_shape[0], 16, z_shape[3], z_shape[4], z_shape[5], dtype=torch.float32).to(torch.bfloat16)
        vis[:, slot] = torch.full((z_shape[0], 1, z_shape[3], z_shape[4], z_shape[5]), 0.3, dtype=torch.float16)
    batch["warped_target_latents"] = warped
    batch["warped_target_visibility"] = vis
    batch["warped_target_visibility_pixel_pct"] = torch.tensor([0.3, 0.3, 0.0, 0.0, 0.0])
    return batch


def test_p65_vace_context_uses_warped_in_target_reactive_channel() -> None:
    _, model = _mini_components_p65()
    z = torch.randn(1, 2, 16, 3, 4, 4)
    warped = torch.randn(1, 16, 3, 4, 4)
    vis = torch.full((1, 1, 3, 4, 4), 0.5)

    ctx = model.build_vace_context_p65(z, warped, vis)

    # Context shape: (B=1, 2 streams, 16+16+64=96 channels, T, H, W)
    assert ctx.shape == (1, 2, 96, 3, 4, 4)
    # front stream's inactive channel = front latent
    assert torch.equal(ctx[:, 0, :16], z[:, 0])
    # target stream's reactive channel (offset 16:32) = warped latent
    assert torch.equal(ctx[:, 1, 16:32], warped.to(z.dtype))
    # mask channel (32:96) for target stream = visibility broadcast across 64 channels
    expected_mask = vis.to(z.dtype).expand(1, 64, 3, 4, 4)
    assert torch.equal(ctx[:, 1, 32:], expected_mask)


def test_p65_vace_context_zero_visibility_zeroes_mask() -> None:
    """For rear views (vis ≈ 0), the mask channel should be ~0 → VACE context contributes nothing through reactive, model relies on graph memory."""
    _, model = _mini_components_p65()
    z = torch.randn(1, 2, 16, 3, 4, 4)
    warped = torch.zeros(1, 16, 3, 4, 4)
    vis = torch.zeros(1, 1, 3, 4, 4)
    ctx = model.build_vace_context_p65(z, warped, vis)
    assert ctx[:, 1, 32:].abs().sum() == 0


def test_p65_forward_requires_warp_inputs() -> None:
    """P6.5 must NOT silently fall back to P6.3's reactive=front if warp inputs are missing."""
    import pytest
    components, model = _mini_components_p65()
    batch = _p65_batch(target_view=1)
    # synthesize the args to forward(...) without warp tensors
    z_backbone = torch.randn(1, 2, 16, 3, 4, 4)
    sigma = torch.tensor([0.5])
    text_emb = torch.randn(1, 4, 4096)
    text_mask = torch.ones(1, 4, dtype=torch.long)
    backbone_plucker = torch.randn(1, 2, 3, 6, 2, 2)
    backbone_view_ids = torch.tensor([0, 1])
    backbone_role_ids = torch.tensor([0, 1])
    T_anchor_front = torch.eye(4).expand(1, 3, 4, 4)
    condition_latents = torch.randn(1, 3, 16, 3, 4, 4)
    condition_plucker = torch.randn(1, 3, 3, 6, 2, 2)
    condition_view_ids = torch.tensor([0, 0, 0])
    condition_type_ids = torch.tensor([0, 2, 2])
    condition_available_mask = torch.tensor([True, False, False])
    relative_pose_features = torch.randn(1, 3, 3, 3, 6)
    target_pose_features = torch.randn(1, 3, 6)

    with pytest.raises(ValueError, match="P6.5 forward requires"):
        model(
            z_backbone, sigma, text_emb, text_mask,
            backbone_plucker, backbone_view_ids, backbone_role_ids, T_anchor_front,
            condition_latents, condition_plucker, condition_view_ids, condition_type_ids, condition_available_mask,
            relative_pose_features, target_pose_features,
            warped_target_latent=None,
            warped_target_visibility=None,
        )


def test_training_step_ray_p65_runs_for_cross_left() -> None:
    from ray_wan.training.forward_ray_p65 import training_step_ray_p65
    from ray_wan.training.schedulers import FlowMatchScheduler

    torch.manual_seed(0)
    components, model = _mini_components_p65()
    result = training_step_ray_p65(
        _p65_batch(target_view=1),
        components,
        FlowMatchScheduler(),
        device="cpu",
        target_view=1,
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
    assert result.metrics["training_method"] == "p65_depth_warp_condition_vace_graph_autoregressive_single_target"
    assert result.metrics["target_view"] == 1
    assert result.metrics["p65_warp_target_condition"] == 1
    assert result.metrics["front_vace_target_condition"] == 0
    assert "warp_visibility_mean" in result.metrics
    assert model.target_view_mod_embed.weight.grad is not None
    assert model.target_pose_mlp[-1].weight.grad is not None
    assert model.graph_memory[0].dense_attn.to_q_geo.weight.grad is not None


def test_training_step_ray_p65_runs_for_rear_view_with_zero_visibility() -> None:
    """Rear view (5) has 0% warp coverage; training should still work."""
    from ray_wan.training.forward_ray_p65 import training_step_ray_p65
    from ray_wan.training.schedulers import FlowMatchScheduler

    torch.manual_seed(0)
    components, model = _mini_components_p65()
    batch = _p65_batch()
    # Override: zero out ALL warp slots so even cross_left has no warp (simulating rear-only batch)
    batch["warped_target_latents"] = torch.zeros_like(batch["warped_target_latents"])
    batch["warped_target_visibility"] = torch.zeros_like(batch["warped_target_visibility"])
    result = training_step_ray_p65(
        batch, components, FlowMatchScheduler(), device="cpu", target_view=5,
    )
    result.loss.backward()
    assert result.metrics["target_view"] == 5
    assert torch.isfinite(result.loss).item()


def test_p65_checkpoint_uses_p65_lora_key(tmp_path: Path) -> None:
    from ray_wan.training.checkpoint_p65 import load_checkpoint_p65, save_checkpoint_p65
    components, _ = _mini_components_p65()
    ckpt = save_checkpoint_p65(components, optimizer=None, step=3, output_dir=tmp_path)
    payload = load_checkpoint_p65(ckpt)
    assert (ckpt / "p65_lora.pt").exists()
    assert (ckpt / "shared_modules.pt").exists()
    assert not (ckpt / "p63_lora.pt").exists()
    assert payload["metadata"]["checkpoint_format"].startswith("p65_")
    assert "p65_lora" in payload


def test_train_ray_p65_imports_do_not_mutate_p63_configs() -> None:
    import ray_wan.training.train_ray_p63 as train_ray_p63
    before = set(train_ray_p63.CONFIGS)
    import ray_wan.training.train_ray_p65 as train_ray_p65
    assert set(train_ray_p63.CONFIGS) == before
    assert set(train_ray_p65.CONFIGS) == {"stage_a41_p65_vace", "stage_a41_p65_vace_1p3b"}
