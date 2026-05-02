from __future__ import annotations

import torch
from torch import nn


try:
    from test_p3_inference import MockTextEncoder, MockVAE
except ModuleNotFoundError:
    from tests.test_p3_inference import MockTextEncoder, MockVAE


class RecordingP5Dit(nn.Module):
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
        T_anchor_front: torch.Tensor,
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
                "T_anchor_front": T_anchor_front,
            }
        )
        return torch.full_like(z_streams, self.velocity)


def _mock_bundle(z_front: torch.Tensor, dit: RecordingP5Dit):
    from ray_wan.inference.teacher_p5 import RayWanP5InferenceBundle
    from ray_wan.training.schedulers import FlowMatchScheduler

    return RayWanP5InferenceBundle(
        vae=MockVAE(z_front),
        dit=dit,
        text_encoder=MockTextEncoder(),
        scheduler=FlowMatchScheduler(),
    )


def _camera_inputs() -> tuple[torch.Tensor, torch.Tensor]:
    K = torch.eye(3).repeat(6, 1, 1)
    K[:, 0, 0] = 16.0
    K[:, 1, 1] = 16.0
    E = torch.eye(4).repeat(6, 1, 1)
    E[:, 0, 3] = torch.arange(6).float()
    return K, E


def test_canonical_p5_stream_construction_uses_five_targets() -> None:
    from ray_wan.inference.teacher_p5 import build_canonical_p5_streams

    z_front = torch.zeros(2, 16, 3, 4, 5)
    private = torch.ones(2, 5, 16, 3, 4, 5)
    shared = torch.zeros(2, 1, 16, 3, 4, 5)
    streams = build_canonical_p5_streams(
        z_front,
        [1, 2, 3, 4, 5],
        shared_noise_alpha=0.0,
        private_noise=private,
        shared_noise=shared,
    )

    assert streams.z_streams.shape == (2, 6, 16, 3, 4, 5)
    assert streams.stream_view_ids.tolist() == [0, 1, 2, 3, 4, 5]
    assert streams.stream_role_ids.tolist() == [0, 1, 1, 1, 1, 1]
    assert torch.equal(streams.z_streams[:, 0], z_front)
    assert torch.equal(streams.z_streams[:, 1:], private)


def test_p5_plucker_streams_use_dynamic_pose_and_global_view_ids() -> None:
    from ray_wan.inference.teacher_p5 import build_p5_plucker_streams

    K_all, E_all = _camera_inputs()
    T_anchor_front = torch.eye(4).repeat(2, 1, 1)
    T_anchor_front[1, 0, 3] = 2.0
    stream_view_ids = torch.tensor([0, 1, 2, 3, 4, 5])

    plucker = build_p5_plucker_streams(K_all, E_all, T_anchor_front, stream_view_ids, latent_frames=2, h_tok=2, w_tok=2)

    assert plucker.shape == (1, 6, 2, 6, 2, 2)
    assert torch.isfinite(plucker).all()
    assert not torch.equal(plucker[:, 0, 0], plucker[:, 0, 1])


def test_inference_p5_source_front_stream_remains_preserved() -> None:
    from ray_wan.inference.teacher_p5 import inference_p5

    torch.manual_seed(0)
    z_front = torch.randn(16, 2, 4, 4)
    dit = RecordingP5Dit(velocity=7.0)
    bundle = _mock_bundle(z_front, dit)
    K_all, E_all = _camera_inputs()
    T_anchor_front = torch.eye(4).repeat(2, 1, 1)

    inference_p5(
        torch.zeros(2, 3, 8, 8),
        K_all,
        E_all,
        T_anchor_front,
        "prompt",
        bundle,
        num_steps=3,
        start_sigma=1.0,
    )

    assert bundle.last_front_preserved
    for call in dit.calls:
        assert torch.equal(call["z_streams"][:, 0], z_front.unsqueeze(0))


def test_inference_p5_cfg_calls_pass_identical_pose_and_stream_ids() -> None:
    from ray_wan.inference.teacher_p5 import inference_p5

    torch.manual_seed(0)
    z_front = torch.zeros(16, 2, 4, 4)
    dit = RecordingP5Dit(velocity=0.0)
    bundle = _mock_bundle(z_front, dit)
    K_all, E_all = _camera_inputs()
    T_anchor_front = torch.eye(4).repeat(2, 1, 1)
    T_anchor_front[1, 0, 3] = 2.0

    inference_p5(
        torch.zeros(2, 3, 8, 8),
        K_all,
        E_all,
        T_anchor_front,
        "prompt",
        bundle,
        num_steps=1,
        start_sigma=1.0,
    )

    assert len(dit.calls) == 2
    cond, uncond = dit.calls
    assert torch.equal(cond["stream_view_ids"], torch.tensor([0, 1, 2, 3, 4, 5]))
    assert torch.equal(cond["stream_view_ids"], uncond["stream_view_ids"])
    assert torch.equal(cond["stream_role_ids"], torch.tensor([0, 1, 1, 1, 1, 1]))
    assert torch.equal(cond["stream_role_ids"], uncond["stream_role_ids"])
    assert cond["plucker"] is uncond["plucker"]
    assert cond["T_anchor_front"] is uncond["T_anchor_front"]
    assert torch.equal(cond["T_anchor_front"], T_anchor_front.unsqueeze(0))


def test_inference_p5_output_shape_is_five_targets() -> None:
    from ray_wan.inference.teacher_p5 import inference_p5

    torch.manual_seed(0)
    z_front = torch.zeros(16, 2, 4, 4)
    dit = RecordingP5Dit(velocity=0.0)
    bundle = _mock_bundle(z_front, dit)
    K_all, E_all = _camera_inputs()
    T_anchor_front = torch.eye(4).repeat(2, 1, 1)

    pred = inference_p5(
        torch.zeros(2, 3, 8, 8),
        K_all,
        E_all,
        T_anchor_front,
        "prompt",
        bundle,
        num_steps=1,
        start_sigma=1.0,
    )

    assert pred.shape == (5, 3, 2, 4, 4)
