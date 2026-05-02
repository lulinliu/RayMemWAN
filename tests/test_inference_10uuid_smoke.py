from __future__ import annotations

import torch


def test_sigmas_descending_from_start_clamps_to_a1_range() -> None:
    from ray_wan.inference.teacher import sigmas_descending_from_start
    from ray_wan.training.schedulers import FlowMatchScheduler

    sigmas = sigmas_descending_from_start(
        FlowMatchScheduler(),
        num_steps=5,
        start_sigma=0.9,
        device="cpu",
        dtype=torch.float32,
    )

    assert sigmas.shape == (5,)
    assert torch.all(sigmas[:-1] >= sigmas[1:])
    assert torch.isclose(sigmas[0], torch.tensor(0.9), atol=1e-6)
    assert torch.isclose(sigmas[-1], torch.tensor(0.0), atol=1e-6)


def test_select_evenly_spaced_indices_is_deterministic() -> None:
    from ray_wan.scripts.inference_10uuid_smoke import select_evenly_spaced_indices

    assert select_evenly_spaced_indices(total=100, count=1) == [0]
    assert select_evenly_spaced_indices(total=3, count=10) == [0, 1, 2]
    assert select_evenly_spaced_indices(total=10, count=10) == list(range(10))
    assert select_evenly_spaced_indices(total=100, count=10) == [0, 11, 22, 33, 44, 55, 66, 77, 88, 99]


def test_front_motion_score_detects_frozen_clip() -> None:
    from ray_wan.scripts.inference_10uuid_smoke import front_motion_score

    frozen = torch.zeros(4, 3, 8, 8)
    moving = frozen.clone()
    moving[1:] = 1.0

    assert front_motion_score(frozen) == 0.0
    assert front_motion_score(moving) > 0.0


def test_make_pair_grid_frame_shape() -> None:
    from ray_wan.scripts.inference_10uuid_smoke import make_pair_grid_frame

    front = torch.zeros(3, 12, 16)
    gt = torch.zeros(5, 3, 12, 16)
    pred = torch.zeros(5, 3, 12, 16)

    grid = make_pair_grid_frame(front, gt, pred)

    assert grid.shape == (3, 72, 32)
    assert grid.dtype == torch.uint8
