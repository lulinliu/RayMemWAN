from __future__ import annotations

import torch


def test_compute_plucker_rays_vehicle_frame_unit_dirs_and_zero_origin_moment() -> None:
    from ray_wan.models.plucker import compute_plucker_rays

    K = torch.eye(3).expand(1, 6, 3, 3).clone()
    K[..., 0, 0] = 16.0
    K[..., 1, 1] = 16.0
    E = torch.eye(4).expand(1, 6, 4, 4).clone()

    plucker = compute_plucker_rays(K, E, h_tok=2, w_tok=3)

    assert plucker.shape == (1, 6, 21, 6, 2, 3)
    dirs = plucker[:, :, :, :3]
    moment = plucker[:, :, :, 3:]
    assert torch.allclose(torch.linalg.vector_norm(dirs, dim=3), torch.ones(1, 6, 21, 2, 3), atol=1e-5)
    assert torch.allclose(moment, torch.zeros_like(moment), atol=1e-6)


def test_compute_plucker_rays_uses_vehicle_translation_without_time_pose() -> None:
    from ray_wan.models.plucker import compute_plucker_rays

    K = torch.eye(3).expand(1, 6, 3, 3).clone()
    K[..., 0, 0] = 16.0
    K[..., 1, 1] = 16.0
    E = torch.eye(4).expand(1, 6, 4, 4).clone()
    E[:, :, :3, 3] = torch.tensor([1.0, 2.0, 3.0])

    plucker = compute_plucker_rays(K, E, h_tok=2, w_tok=3)

    assert not torch.allclose(plucker[:, :, :, 3:], torch.zeros_like(plucker[:, :, :, 3:]))
    assert torch.allclose(plucker[:, :, 0], plucker[:, :, -1])


def test_compute_plucker_rays_rejects_wrong_shapes() -> None:
    from ray_wan.models.plucker import compute_plucker_rays

    K = torch.eye(3).expand(1, 6, 3, 3).clone()
    E = torch.eye(4).expand(1, 6, 4, 4).clone()

    try:
        compute_plucker_rays(K[:, :5], E)
    except ValueError as exc:
        assert "expected K shape (B, 6, 3, 3)" in str(exc)
    else:
        raise AssertionError("expected wrong K view count to raise")
