from __future__ import annotations

import torch


try:
    from test_p3_inference import MockTextEncoder, MockVAE, RecordingDit
except ModuleNotFoundError:
    from tests.test_p3_inference import MockTextEncoder, MockVAE, RecordingDit


def _camera_inputs() -> tuple[torch.Tensor, torch.Tensor]:
    K = torch.eye(3).repeat(6, 1, 1)
    K[:, 0, 0] = 16.0
    K[:, 1, 1] = 16.0
    E = torch.eye(4).repeat(6, 1, 1)
    return K, E


def test_p3_wan21_inference_uses_single_dit_for_full_sigma() -> None:
    from ray_wan.inference.teacher_p3_wan21 import RayWanP3Wan21InferenceBundle, inference_p3_wan21
    from ray_wan.training.schedulers import FlowMatchScheduler

    z_front = torch.zeros(16, 2, 4, 4)
    dit = RecordingDit(velocity=0.0)
    bundle = RayWanP3Wan21InferenceBundle(
        vae=MockVAE(z_front),
        dit=dit,
        text_encoder=MockTextEncoder(),
        scheduler=FlowMatchScheduler(),
    )
    K_all, E_all = _camera_inputs()

    pred = inference_p3_wan21(
        torch.zeros(2, 3, 8, 8),
        K_all,
        E_all,
        "prompt",
        [1, 3, 5],
        bundle,
        num_steps=2,
        start_sigma=1.0,
    )

    assert pred.shape == (3, 3, 2, 4, 4)
    assert len(dit.calls) == 4
    assert bundle.last_front_preserved
    assert max(float(call["sigma"].item()) for call in dit.calls) == 1.0


def test_p4_wan21_inference_uses_single_dit_and_requires_pose() -> None:
    from ray_wan.inference.teacher_p4_wan21 import RayWanP4Wan21InferenceBundle, inference_p4_wan21
    from ray_wan.training.schedulers import FlowMatchScheduler

    z_front = torch.zeros(16, 2, 4, 4)
    dit = RecordingDit(velocity=0.0)
    bundle = RayWanP4Wan21InferenceBundle(
        vae=MockVAE(z_front),
        dit=dit,
        text_encoder=MockTextEncoder(),
        scheduler=FlowMatchScheduler(),
    )
    K_all, E_all = _camera_inputs()
    T_anchor_front = torch.eye(4).repeat(2, 1, 1)
    T_anchor_front[1, 0, 3] = 1.0

    pred = inference_p4_wan21(
        torch.zeros(2, 3, 8, 8),
        K_all,
        E_all,
        T_anchor_front,
        "prompt",
        [1, 3, 5],
        bundle,
        num_steps=2,
        start_sigma=1.0,
    )

    assert pred.shape == (3, 3, 2, 4, 4)
    assert len(dit.calls) == 4
    assert bundle.last_front_preserved
    assert max(float(call["sigma"].item()) for call in dit.calls) == 1.0
