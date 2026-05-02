from __future__ import annotations

import torch
from torch import nn

try:
    from test_p3_inference import MockTextEncoder, MockVAE
except ModuleNotFoundError:
    from tests.test_p3_inference import MockTextEncoder, MockVAE


class RecordingP6Dit(nn.Module):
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
        stream_available_mask: torch.Tensor,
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
                "stream_available_mask": stream_available_mask,
            }
        )
        return torch.full_like(z_streams, self.velocity)


def _mock_bundle(z_front: torch.Tensor, dit: RecordingP6Dit):
    from ray_wan.inference.teacher_p6 import RayWanP6InferenceBundle
    from ray_wan.training.schedulers import FlowMatchScheduler

    return RayWanP6InferenceBundle(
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


def test_p6_inference_streams_are_fixed_slots_with_missing_neighbor_unavailable() -> None:
    from ray_wan.inference.teacher_p6 import build_p6_inference_streams

    z_front = torch.zeros(16, 3, 4, 4)
    target_noise = torch.ones(1, 16, 3, 4, 4)
    streams = build_p6_inference_streams(z_front, target_view=1, target_noise=target_noise)

    assert streams.z_streams.shape == (1, 4, 16, 3, 4, 4)
    assert streams.stream_view_ids.tolist() == [0, 3, 0, 1]
    assert streams.stream_role_ids.tolist() == [0, 0, 0, 1]
    assert streams.stream_available_mask.tolist() == [True, False, False, True]
    assert torch.equal(streams.z_streams[:, 0], z_front.unsqueeze(0))
    assert torch.equal(streams.z_streams[:, 1], torch.zeros_like(streams.z_streams[:, 1]))
    assert torch.equal(streams.z_streams[:, 3], target_noise)


def test_p6_inference_uses_generated_adjacent_condition_when_available() -> None:
    from ray_wan.inference.teacher_p6 import build_p6_inference_streams

    z_front = torch.zeros(16, 3, 4, 4)
    z_rear_left = torch.full((16, 3, 4, 4), 3.0)
    streams = build_p6_inference_streams(
        z_front,
        target_view=5,
        condition_latents={3: z_rear_left},
        target_noise=torch.ones(1, 16, 3, 4, 4),
    )

    assert streams.stream_view_ids.tolist() == [0, 3, 4, 5]
    assert streams.stream_available_mask.tolist() == [True, True, False, True]
    assert torch.equal(streams.z_streams[:, 1], z_rear_left.unsqueeze(0))
    assert torch.equal(streams.z_streams[:, 2], torch.zeros_like(streams.z_streams[:, 2]))


def test_inference_p6_single_target_preserves_condition_slots_and_cfg_inputs() -> None:
    from ray_wan.inference.teacher_p6 import inference_p6_single_target

    torch.manual_seed(0)
    z_front = torch.randn(16, 2, 4, 4)
    z_rear_left = torch.randn(16, 2, 4, 4)
    dit = RecordingP6Dit(velocity=0.0)
    bundle = _mock_bundle(z_front, dit)
    K_all, E_all = _camera_inputs()
    T_anchor_front = torch.eye(4).repeat(2, 1, 1)

    target = inference_p6_single_target(
        z_front,
        K_all,
        E_all,
        T_anchor_front,
        "prompt",
        bundle,
        target_view=5,
        condition_latents={3: z_rear_left},
        num_steps=1,
    )

    assert target.shape == (16, 2, 4, 4)
    assert bundle.last_condition_preserved
    assert len(dit.calls) == 2
    cond, uncond = dit.calls
    assert torch.equal(cond["stream_view_ids"], torch.tensor([0, 3, 4, 5]))
    assert torch.equal(cond["stream_available_mask"], torch.tensor([True, True, False, True]))
    assert torch.equal(cond["stream_available_mask"], uncond["stream_available_mask"])
    assert torch.equal(cond["z_streams"][:, 0], z_front.unsqueeze(0))
    assert torch.equal(cond["z_streams"][:, 1], z_rear_left.unsqueeze(0))
    assert torch.equal(cond["z_streams"][:, 2], torch.zeros_like(cond["z_streams"][:, 2]))


def test_inference_p6_full_graph_output_shape_is_five_targets() -> None:
    from ray_wan.inference.teacher_p6 import inference_p6

    torch.manual_seed(0)
    z_front = torch.zeros(16, 2, 4, 4)
    dit = RecordingP6Dit(velocity=0.0)
    bundle = _mock_bundle(z_front, dit)
    K_all, E_all = _camera_inputs()
    T_anchor_front = torch.eye(4).repeat(2, 1, 1)

    pred = inference_p6(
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
    assert len(dit.calls) == 10

