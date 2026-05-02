from __future__ import annotations

import torch
from torch import nn


def test_canonical_p3_stream_construction_shape_and_ids() -> None:
    from ray_wan.inference.teacher_p3 import build_canonical_p3_streams

    z_front = torch.zeros(2, 16, 3, 4, 5)
    noise = torch.ones(2, 3, 16, 3, 4, 5)
    streams = build_canonical_p3_streams(z_front, [1, 3, 5], noise=noise)

    assert streams.z_streams.shape == (2, 4, 16, 3, 4, 5)
    assert streams.stream_view_ids.tolist() == [0, 1, 3, 5]
    assert streams.stream_role_ids.tolist() == [0, 1, 1, 1]
    assert torch.equal(streams.z_streams[:, 0], z_front)
    assert torch.equal(streams.z_streams[:, 1:], noise)


def test_canonical_p3_target_views_may_include_front() -> None:
    from ray_wan.inference.teacher_p3 import canonical_p3_stream_ids

    stream_view_ids, stream_role_ids = canonical_p3_stream_ids([0, 2, 5])

    assert stream_view_ids.tolist() == [0, 0, 2, 5]
    assert stream_role_ids.tolist() == [0, 1, 1, 1]


def test_p3_plucker_indexing_uses_global_view_ids(monkeypatch) -> None:
    import ray_wan.inference.teacher_p3 as teacher_p3

    def fake_compute_plucker_rays(K: torch.Tensor, E: torch.Tensor, h_tok: int, w_tok: int) -> torch.Tensor:
        del E, h_tok, w_tok
        plucker = torch.zeros(K.shape[0], 6, 4, 6, 2, 2)
        for view_id in range(6):
            plucker[:, view_id] = float(view_id)
        return plucker

    monkeypatch.setattr(teacher_p3, "compute_plucker_rays", fake_compute_plucker_rays)
    stream_view_ids = torch.tensor([0, 0, 2, 5])

    plucker = teacher_p3.build_p3_plucker_streams(
        torch.eye(3).repeat(6, 1, 1),
        torch.eye(4).repeat(6, 1, 1),
        stream_view_ids,
        latent_frames=3,
    )

    assert plucker.shape == (1, 4, 3, 6, 2, 2)
    assert torch.equal(plucker[:, 0], torch.zeros_like(plucker[:, 0]))
    assert torch.equal(plucker[:, 1], torch.zeros_like(plucker[:, 1]))
    assert torch.equal(plucker[:, 2], torch.full_like(plucker[:, 2], 2.0))
    assert torch.equal(plucker[:, 3], torch.full_like(plucker[:, 3], 5.0))


class MockVAE:
    def __init__(self, z_front: torch.Tensor) -> None:
        self.z_front = z_front
        self.encoded_inputs: list[torch.Tensor] = []

    def encode(self, videos: list[torch.Tensor]) -> list[torch.Tensor]:
        self.encoded_inputs.extend(video.detach().clone() for video in videos)
        return [self.z_front.clone() for _ in videos]

    def decode(self, latents: list[torch.Tensor]) -> list[torch.Tensor]:
        return [latent[:3].detach().clone() for latent in latents]


class MockTextEncoder:
    def encode_cached(self, prompt: str) -> tuple[torch.Tensor, torch.Tensor]:
        del prompt
        return torch.ones(1, 4, 4096), torch.ones(1, 4, dtype=torch.bool)

    def null_cached(self) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.zeros(1, 4, 4096), torch.ones(1, 4, dtype=torch.bool)


class RecordingDit(nn.Module):
    def __init__(self, velocity: float = 1.0) -> None:
        super().__init__()
        self.velocity = velocity
        self.calls: list[dict[str, object]] = []

    def forward(
        self,
        z_streams: torch.Tensor,
        sigma: torch.Tensor,
        text_emb: torch.Tensor,
        text_mask: torch.Tensor,
        plucker: torch.Tensor,
        stream_view_ids: torch.Tensor,
        stream_role_ids: torch.Tensor,
    ) -> torch.Tensor:
        self.calls.append(
            {
                "z_streams": z_streams.detach().clone(),
                "sigma": sigma.detach().clone(),
                "text_emb": text_emb,
                "text_mask": text_mask,
                "plucker": plucker,
                "stream_view_ids": stream_view_ids,
                "stream_role_ids": stream_role_ids,
            }
        )
        return torch.full_like(z_streams, self.velocity)


def _mock_bundle(z_front: torch.Tensor, dit: RecordingDit):
    from ray_wan.inference.teacher_p3 import RayWanP3InferenceBundle
    from ray_wan.training.schedulers import FlowMatchScheduler

    return RayWanP3InferenceBundle(
        vae=MockVAE(z_front),
        low_dit=dit,
        high_dit=None,
        text_encoder=MockTextEncoder(),
        scheduler=FlowMatchScheduler(),
    )


def _camera_inputs() -> tuple[torch.Tensor, torch.Tensor]:
    return torch.eye(3).repeat(6, 1, 1), torch.eye(4).repeat(6, 1, 1)


def test_p3_source_front_stream_remains_preserved_after_mock_denoise() -> None:
    from ray_wan.inference.teacher_p3 import inference_p3

    torch.manual_seed(0)
    z_front = torch.randn(16, 2, 4, 4)
    dit = RecordingDit(velocity=7.0)
    bundle = _mock_bundle(z_front, dit)
    K_all, E_all = _camera_inputs()

    inference_p3(
        torch.zeros(2, 3, 8, 8),
        K_all,
        E_all,
        "prompt",
        [1, 3, 5],
        bundle,
        num_steps=3,
        start_sigma=0.9,
    )

    assert bundle.last_front_preserved
    for call in dit.calls:
        assert torch.equal(call["z_streams"][:, 0], z_front.unsqueeze(0))


def test_p3_cfg_calls_cond_and_uncond_with_identical_stream_ids_and_plucker() -> None:
    from ray_wan.inference.teacher_p3 import inference_p3

    torch.manual_seed(0)
    z_front = torch.zeros(16, 2, 4, 4)
    dit = RecordingDit(velocity=0.0)
    bundle = _mock_bundle(z_front, dit)
    K_all, E_all = _camera_inputs()

    inference_p3(
        torch.zeros(2, 3, 8, 8),
        K_all,
        E_all,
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


def test_p3_inference_output_shape_is_canonical_three_targets() -> None:
    from ray_wan.inference.teacher_p3 import inference_p3

    torch.manual_seed(0)
    z_front = torch.zeros(16, 2, 4, 4)
    dit = RecordingDit(velocity=0.0)
    bundle = _mock_bundle(z_front, dit)
    K_all, E_all = _camera_inputs()

    pred = inference_p3(
        torch.zeros(2, 3, 8, 8),
        K_all,
        E_all,
        "prompt",
        [1, 3, 5],
        bundle,
        num_steps=1,
        start_sigma=0.9,
    )

    assert pred.shape == (3, 3, 2, 4, 4)
