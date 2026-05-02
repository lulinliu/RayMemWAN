from __future__ import annotations

import torch
from torch import nn

try:
    from test_p3_inference import MockTextEncoder, MockVAE
except ModuleNotFoundError:
    from tests.test_p3_inference import MockTextEncoder, MockVAE


class RecordingP63Dit(nn.Module):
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
        target_pose_features: torch.Tensor,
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
                "target_pose_features": target_pose_features,
            }
        )
        return torch.full_like(z_backbone, self.velocity)


def _mock_bundle(z_front: torch.Tensor, dit: RecordingP63Dit):
    from ray_wan.inference.teacher_p63 import RayWanP63InferenceBundle
    from ray_wan.training.schedulers import FlowMatchScheduler

    return RayWanP63InferenceBundle(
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


def test_inference_p63_single_target_passes_target_pose_features() -> None:
    from ray_wan.inference.teacher_p63 import inference_p63_single_target

    torch.manual_seed(0)
    z_front = torch.randn(16, 2, 4, 4)
    z_rear_left = torch.randn(16, 2, 4, 4)
    dit = RecordingP63Dit(velocity=0.0)
    bundle = _mock_bundle(z_front, dit)
    K_all, E_all = _camera_inputs()
    T_anchor_front = torch.eye(4).repeat(2, 1, 1)
    T_anchor_front[1, 0, 3] = 2.0

    target = inference_p63_single_target(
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
    # cond + uncond per step.
    assert len(dit.calls) == 2
    cond, uncond = dit.calls
    assert torch.equal(cond["backbone_view_ids"], torch.tensor([0, 5]))
    assert torch.equal(cond["condition_view_ids"], torch.tensor([0, 3, 4]))
    assert torch.equal(cond["condition_available_mask"], torch.tensor([True, True, False]))
    assert cond["relative_pose_features"].shape == (1, 2, 3, 2, 6)
    assert cond["target_pose_features"].shape == (1, 2, 6)
    assert cond["target_pose_features"] is uncond["target_pose_features"]
    assert torch.equal(cond["z_backbone"][:, 0], z_front.unsqueeze(0))
    assert torch.equal(cond["condition_latents"][:, 1], z_rear_left.unsqueeze(0))


def test_inference_p63_full_graph_output_shape_is_five_targets() -> None:
    from ray_wan.inference.teacher_p63 import inference_p63

    torch.manual_seed(0)
    z_front = torch.zeros(16, 2, 4, 4)
    dit = RecordingP63Dit(velocity=0.0)
    bundle = _mock_bundle(z_front, dit)
    K_all, E_all = _camera_inputs()
    T_anchor_front = torch.eye(4).repeat(2, 1, 1)

    pred = inference_p63(
        torch.zeros(2, 3, 8, 8),
        K_all,
        E_all,
        T_anchor_front,
        "prompt",
        bundle,
        num_steps=1,
        start_sigma=1.0,
    )

    # 5 targets * 2 calls (cond/uncond) per step = 10.
    assert pred.shape == (5, 3, 2, 4, 4)
    assert len(dit.calls) == 10
    rear_call = dit.calls[-2]
    assert torch.equal(rear_call["condition_view_ids"], torch.tensor([0, 3, 4]))
    assert torch.equal(rear_call["condition_available_mask"], torch.tensor([True, True, True]))
    assert rear_call["target_pose_features"].shape == (1, 2, 6)
