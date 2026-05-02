from __future__ import annotations

import math
import os

import torch


def test_default_config_encodes_design_hyperparameters() -> None:
    from ray_wan.configs.default import (
        MultiViewModelConfig,
        MultiViewOptimConfig,
        RunConfig,
    )

    model = MultiViewModelConfig()
    optim = MultiViewOptimConfig()
    run = RunConfig()

    assert model.resolution == (480, 832)
    assert model.fps == 16
    assert model.clip_length == 81
    assert model.warmup_clip_length == 33
    assert model.latent_channels == 16
    assert model.latent_frames == 21
    assert model.token_grid == (21, 30, 52)
    assert model.lora_rank == 32
    assert model.lora_alpha == 16
    assert model.cross_view_blocks == (7, 15, 23, 31)
    assert model.cross_view_dim_attn == 2048
    assert model.cross_view_heads == 16
    assert model.sigma_shift == 5.0
    assert model.moe_boundary_sigma == 0.900
    assert math.isclose(model.moe_boundary_t, 0.643)
    assert model.text_drop_prob == 0.10

    assert optim.new_module_lr == 1e-4
    assert optim.lora_lr == 2e-5
    assert optim.warmup_steps == 2000
    assert optim.cosine_min_lr_ratio == 0.1
    assert optim.betas == (0.9, 0.95)
    assert optim.grad_clip == 1.0
    assert optim.new_module_weight_decay == 0.1
    assert optim.lora_weight_decay == 0.0

    assert run.batch_size_per_gpu == 1
    assert run.stage_a0_steps == 5_000
    assert run.stage_a1_steps == 20_000
    assert run.stage_b_steps == 5_000
    assert run.save_every == 2_000


def test_ddp_contract_kwargs_are_fixed() -> None:
    from ray_wan.training.distributed import ddp_kwargs

    kwargs = ddp_kwargs(local_rank=3)

    assert kwargs["device_ids"] == [3]
    assert kwargs["output_device"] == 3
    assert kwargs["broadcast_buffers"] is False
    assert kwargs["find_unused_parameters"] is True
    assert kwargs["gradient_as_bucket_view"] is True
    assert kwargs["static_graph"] is False


def test_default_master_port_uses_slurm_job_id(monkeypatch) -> None:
    from ray_wan.training.distributed import default_master_port

    monkeypatch.setenv("SLURM_JOB_ID", "93041")

    assert default_master_port() == "53041"


def test_existing_master_port_is_preserved(monkeypatch) -> None:
    from ray_wan.training.distributed import ensure_master_port

    monkeypatch.setenv("MASTER_PORT", "23456")
    monkeypatch.setenv("SLURM_JOB_ID", "93041")

    ensure_master_port()

    assert os.environ["MASTER_PORT"] == "23456"


def test_flow_match_scheduler_mapping_and_inverse() -> None:
    from ray_wan.training.schedulers import FlowMatchScheduler

    scheduler = FlowMatchScheduler()
    t = torch.tensor([0.0, 0.643, 1.0])
    sigma = scheduler.sigmas_for(t)

    assert torch.allclose(sigma, torch.tensor([0.0, 0.900070, 1.0]), atol=1e-5)
    assert torch.allclose(scheduler.t_for_sigma(sigma), t, atol=1e-5)

    descending = scheduler.sigmas_descending(num_steps=5)
    assert descending.shape == (5,)
    assert torch.all(descending[:-1] >= descending[1:])
    assert torch.isclose(descending[0], torch.tensor(1.0))
    assert torch.isclose(descending[-1], torch.tensor(0.0))


def test_single_sigma_masked_flow_matching_behavior() -> None:
    from ray_wan.training.losses.masked_flow_match import (
        add_masked_flow_matching_noise,
        compute_masked_flow_matching_loss,
    )

    z_all = torch.zeros(2, 6, 16, 2, 3, 4)
    z_all[:, 0] = 7.0
    sigma = torch.tensor([0.0, 1.0])

    z_noisy, v_target = add_masked_flow_matching_noise(z_all, sigma, front_idx=0)

    assert torch.equal(z_noisy[:, 0], z_all[:, 0])
    assert torch.equal(v_target[:, 0], torch.zeros_like(v_target[:, 0]))
    assert torch.equal(z_noisy[0, 1:], z_all[0, 1:])
    assert torch.allclose(v_target[1, 1:], z_noisy[1, 1:])

    v_pred = v_target.clone()
    v_pred[:, 0] = 123.0
    assert compute_masked_flow_matching_loss(v_pred, v_target, front_idx=0).item() == 0.0

    v_pred[:, 1] += 1.0
    expected = (1.0 / 5.0)
    assert torch.isclose(
        compute_masked_flow_matching_loss(v_pred, v_target, front_idx=0),
        torch.tensor(expected),
    )


def test_stage_sigma_sampling_ranges() -> None:
    from ray_wan.training.losses.masked_flow_match import sample_sigma_for_stage

    device = torch.device("cpu")
    for stage in ("A.0", "A.1"):
        sigma = sample_sigma_for_stage(2048, stage, device)
        assert sigma.shape == (2048,)
        assert torch.all(sigma >= 0.0)
        assert torch.all(sigma < 0.9001)

    sigma_b = sample_sigma_for_stage(2048, "B", device)
    assert torch.all(sigma_b >= 0.8999)
    assert torch.all(sigma_b <= 1.0)
