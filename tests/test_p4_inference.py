from __future__ import annotations

import pytest
import torch


try:
    from test_p3_inference import MockTextEncoder, MockVAE, RecordingDit
except ModuleNotFoundError:
    from tests.test_p3_inference import MockTextEncoder, MockVAE, RecordingDit


def _mock_bundle(z_front: torch.Tensor, dit: RecordingDit):
    from ray_wan.inference.teacher_p4 import RayWanP4InferenceBundle
    from ray_wan.training.schedulers import FlowMatchScheduler

    return RayWanP4InferenceBundle(
        vae=MockVAE(z_front),
        low_dit=dit,
        high_dit=None,
        text_encoder=MockTextEncoder(),
        scheduler=FlowMatchScheduler(),
    )


def _camera_inputs() -> tuple[torch.Tensor, torch.Tensor]:
    K = torch.eye(3).repeat(6, 1, 1)
    K[:, 0, 0] = 16.0
    K[:, 1, 1] = 16.0
    E = torch.eye(4).repeat(6, 1, 1)
    E[:, :3, 3] = torch.tensor([1.0, 2.0, 3.0])
    E[0, :3, 3] = 0.0
    return K, E


def test_inference_p4_requires_T_anchor_front() -> None:
    from ray_wan.inference.teacher_p4 import inference_p4

    z_front = torch.zeros(16, 2, 4, 4)
    bundle = _mock_bundle(z_front, RecordingDit())
    K_all, E_all = _camera_inputs()

    with pytest.raises(TypeError):
        inference_p4(torch.zeros(2, 3, 8, 8), K_all, E_all, "prompt", [1, 3, 5], bundle)  # type: ignore[arg-type]


def test_inference_p4_with_identity_T_anchor_matches_p3_geometry_close_enough() -> None:
    from ray_wan.inference.teacher_p3 import build_p3_plucker_streams
    from ray_wan.inference.teacher_p4 import build_p4_plucker_streams
    from ray_wan.models.plucker import PLUCKER_MOMENT_SCALE

    K_all, E_all = _camera_inputs()
    stream_view_ids = torch.tensor([0, 1, 3, 5])
    T_anchor_front = torch.eye(4).repeat(2, 1, 1)

    p3 = build_p3_plucker_streams(K_all, E_all, stream_view_ids, latent_frames=2)
    p4 = build_p4_plucker_streams(K_all, E_all, T_anchor_front, stream_view_ids, latent_frames=2)

    assert torch.allclose(p4[:, :, :, :3], p3[:, :, :, :3], atol=1e-4)
    assert torch.allclose(p4[:, :, :, 3:], p3[:, :, :, 3:] / PLUCKER_MOMENT_SCALE, atol=1e-4)


def test_inference_p4_source_front_stream_remains_preserved() -> None:
    from ray_wan.inference.teacher_p4 import inference_p4

    torch.manual_seed(0)
    z_front = torch.randn(16, 2, 4, 4)
    dit = RecordingDit(velocity=7.0)
    bundle = _mock_bundle(z_front, dit)
    K_all, E_all = _camera_inputs()
    T_anchor_front = torch.eye(4).repeat(2, 1, 1)

    inference_p4(
        torch.zeros(2, 3, 8, 8),
        K_all,
        E_all,
        T_anchor_front,
        "prompt",
        [1, 3, 5],
        bundle,
        num_steps=3,
        start_sigma=0.9,
    )

    assert bundle.last_front_preserved
    for call in dit.calls:
        assert torch.equal(call["z_streams"][:, 0], z_front.unsqueeze(0))


def test_inference_p4_cfg_calls_pass_identical_T_anchor_front() -> None:
    from ray_wan.inference.teacher_p4 import inference_p4

    torch.manual_seed(0)
    z_front = torch.zeros(16, 2, 4, 4)
    dit = RecordingDit(velocity=0.0)
    bundle = _mock_bundle(z_front, dit)
    K_all, E_all = _camera_inputs()
    T_anchor_front = torch.eye(4).repeat(2, 1, 1)
    T_anchor_front[1, 0, 3] = 2.0

    inference_p4(
        torch.zeros(2, 3, 8, 8),
        K_all,
        E_all,
        T_anchor_front,
        "prompt",
        [0, 2, 5],
        bundle,
        num_steps=1,
        start_sigma=0.9,
    )

    assert len(dit.calls) == 2
    cond, uncond = dit.calls
    assert torch.equal(cond["stream_view_ids"], torch.tensor([0, 0, 2, 5]))
    assert torch.equal(cond["stream_view_ids"], uncond["stream_view_ids"])
    assert torch.equal(cond["stream_role_ids"], torch.tensor([0, 1, 1, 1]))
    assert torch.equal(cond["stream_role_ids"], uncond["stream_role_ids"])
    assert cond["plucker"] is uncond["plucker"]
    assert torch.equal(cond["plucker"], uncond["plucker"])


def test_inference_p4_accepts_synthetic_T_anchor_front() -> None:
    from ray_wan.inference.teacher_p4 import inference_p4

    torch.manual_seed(0)
    z_front = torch.zeros(16, 2, 4, 4)
    dit = RecordingDit(velocity=0.0)
    bundle = _mock_bundle(z_front, dit)
    K_all, E_all = _camera_inputs()
    T_anchor_front = torch.eye(4).repeat(2, 1, 1)
    T_anchor_front[1, 0, 3] = 3.0

    pred = inference_p4(
        torch.zeros(2, 3, 8, 8),
        K_all,
        E_all,
        T_anchor_front,
        "prompt",
        [1, 3, 5],
        bundle,
        num_steps=1,
        start_sigma=0.9,
    )

    assert pred.shape == (3, 3, 2, 4, 4)
