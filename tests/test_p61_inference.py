from __future__ import annotations

import torch
from torch import nn

try:
    from test_p3_inference import MockTextEncoder, MockVAE
except ModuleNotFoundError:
    from tests.test_p3_inference import MockTextEncoder, MockVAE


class RecordingP61Dit(nn.Module):
    def __init__(self, velocity: float = 0.0) -> None:
        super().__init__()
        self.velocity = velocity
        self.calls: list[dict[str, object]] = []

    def forward(
        self,
        z_backbone: torch.Tensor,
        sigma: torch.Tensor,
        text_emb: torch.Tensor,
        text_mask: torch.Tensor,
        backbone_plucker: torch.Tensor,
        backbone_view_ids: torch.Tensor,
        backbone_role_ids: torch.Tensor,
        T_anchor_front: torch.Tensor,
        condition_latents: torch.Tensor,
        condition_plucker: torch.Tensor,
        condition_view_ids: torch.Tensor,
        condition_type_ids: torch.Tensor,
        condition_available_mask: torch.Tensor,
        relative_pose_features: torch.Tensor,
    ) -> torch.Tensor:
        self.calls.append(
            {
                "z_backbone": z_backbone.detach().clone(),
                "sigma": sigma.detach().clone(),
                "text_emb": text_emb,
                "text_mask": text_mask,
                "backbone_plucker": backbone_plucker,
                "backbone_view_ids": backbone_view_ids,
                "backbone_role_ids": backbone_role_ids,
                "T_anchor_front": T_anchor_front,
                "condition_latents": condition_latents.detach().clone(),
                "condition_plucker": condition_plucker,
                "condition_view_ids": condition_view_ids,
                "condition_type_ids": condition_type_ids,
                "condition_available_mask": condition_available_mask,
                "relative_pose_features": relative_pose_features,
            }
        )
        return torch.full_like(z_backbone, self.velocity)


def _mock_bundle(z_front: torch.Tensor, dit: RecordingP61Dit):
    from ray_wan.inference.teacher_p61 import RayWanP61InferenceBundle
    from ray_wan.training.schedulers import FlowMatchScheduler

    return RayWanP61InferenceBundle(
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


def test_p61_inference_inputs_use_two_backbone_streams_and_condition_bank() -> None:
    from ray_wan.inference.teacher_p61 import build_p61_inference_inputs

    z_front = torch.zeros(16, 3, 4, 4)
    z_cross_left = torch.full((16, 3, 4, 4), 3.0)
    target_noise = torch.ones(1, 16, 3, 4, 4)
    inputs = build_p61_inference_inputs(
        z_front,
        target_view=3,
        condition_latents_by_view={1: z_cross_left},
        target_noise=target_noise,
    )

    assert inputs.z_backbone.shape == (1, 2, 16, 3, 4, 4)
    assert inputs.condition_latents.shape == (1, 3, 16, 3, 4, 4)
    assert inputs.backbone_view_ids.tolist() == [0, 3]
    assert inputs.condition_view_ids.tolist() == [0, 1, 0]
    assert inputs.condition_available_mask.tolist() == [True, True, False]
    assert torch.equal(inputs.z_backbone[:, 0], z_front.unsqueeze(0))
    assert torch.equal(inputs.z_backbone[:, 1], target_noise)
    assert torch.equal(inputs.condition_latents[:, 1], z_cross_left.unsqueeze(0))


def test_inference_p61_single_target_passes_time_window_relative_pose() -> None:
    from ray_wan.inference.teacher_p61 import inference_p61_single_target

    torch.manual_seed(0)
    z_front = torch.randn(16, 2, 4, 4)
    z_rear_left = torch.randn(16, 2, 4, 4)
    dit = RecordingP61Dit(velocity=0.0)
    bundle = _mock_bundle(z_front, dit)
    K_all, E_all = _camera_inputs()
    T_anchor_front = torch.eye(4).repeat(2, 1, 1)
    T_anchor_front[1, 0, 3] = 2.0

    target = inference_p61_single_target(
        z_front,
        K_all,
        E_all,
        T_anchor_front,
        "prompt",
        bundle,
        target_view=5,
        condition_latents_by_view={3: z_rear_left},
        num_steps=1,
        start_sigma=1.0,
    )

    assert target.shape == (16, 2, 4, 4)
    assert bundle.last_condition_preserved
    assert len(dit.calls) == 2
    cond, uncond = dit.calls
    assert torch.equal(cond["backbone_view_ids"], torch.tensor([0, 5]))
    assert torch.equal(cond["condition_view_ids"], torch.tensor([0, 3, 4]))
    assert torch.equal(cond["condition_available_mask"], torch.tensor([True, True, False]))
    assert cond["relative_pose_features"].shape == (1, 2, 3, 2, 6)
    assert cond["relative_pose_features"] is uncond["relative_pose_features"]
    assert torch.equal(cond["z_backbone"][:, 0], z_front.unsqueeze(0))
    assert torch.equal(cond["condition_latents"][:, 1], z_rear_left.unsqueeze(0))


def test_inference_p61_full_graph_output_shape_is_five_targets() -> None:
    from ray_wan.inference.teacher_p61 import inference_p61

    torch.manual_seed(0)
    z_front = torch.zeros(16, 2, 4, 4)
    dit = RecordingP61Dit(velocity=0.0)
    bundle = _mock_bundle(z_front, dit)
    K_all, E_all = _camera_inputs()
    T_anchor_front = torch.eye(4).repeat(2, 1, 1)

    pred = inference_p61(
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
    rear_call = dit.calls[-2]
    assert torch.equal(rear_call["condition_view_ids"], torch.tensor([0, 3, 4]))
    assert torch.equal(rear_call["condition_available_mask"], torch.tensor([True, True, True]))

