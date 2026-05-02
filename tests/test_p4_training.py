from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
import pytest
import torch


def _write_pose_table(uuid_dir: Path) -> None:
    uuid = uuid_dir.name
    pose_dir = uuid_dir / "labels" / "egomotion"
    pose_dir.mkdir(parents=True)
    timestamps = list(range(-10_000, 3_000_001, 10_000))
    table = pd.DataFrame(
        {
            "timestamp": timestamps,
            "qx": [0.0] * len(timestamps),
            "qy": [0.0] * len(timestamps),
            "qz": [0.0] * len(timestamps),
            "qw": [1.0] * len(timestamps),
            "x": [float(item) / 1_000_000.0 for item in timestamps],
            "y": [0.0] * len(timestamps),
            "z": [0.0] * len(timestamps),
        }
    )
    table.to_parquet(pose_dir / f"{uuid}.egomotion.parquet")


def _zrot(theta: float) -> torch.Tensor:
    T = torch.eye(4)
    c = math.cos(theta)
    s = math.sin(theta)
    T[:3, :3] = torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    return T


def test_compute_T_anchor_front_anchors_first_frame_to_identity(tmp_path: Path) -> None:
    from ray_wan.data.transforms import compute_T_anchor_front_for_clip

    uuid_dir = tmp_path / "uuid-a"
    _write_pose_table(uuid_dir)
    target_timestamps = [idx * 62_500 for idx in range(41)]
    rig = torch.eye(4).repeat(6, 1, 1)

    T_anchor_front = compute_T_anchor_front_for_clip(uuid_dir, target_timestamps, rig, t_lat=11)

    assert T_anchor_front.shape == (11, 4, 4)
    assert torch.linalg.vector_norm(T_anchor_front[0] - torch.eye(4)).item() < 1e-6
    assert T_anchor_front[1, 0, 3] > 0


def test_latent_center_rgb_index_matches_stride_4_table() -> None:
    from ray_wan.data.transforms import latent_center_rgb_index

    expected = [0.0, 2.5, 6.5, 10.5, 14.5, 18.5, 22.5, 26.5, 30.5, 34.5, 38.5]
    actual = [latent_center_rgb_index(idx, 4) for idx in range(11)]

    assert actual == expected


def test_compute_plucker_rays_dynamic_recovers_static_when_T_anchor_is_identity() -> None:
    from ray_wan.models.plucker import PLUCKER_MOMENT_SCALE, compute_plucker_rays

    K = torch.eye(3).expand(1, 6, 3, 3).clone()
    K[..., 0, 0] = 16.0
    K[..., 1, 1] = 16.0
    E = torch.eye(4).expand(1, 6, 4, 4).clone()
    E[:, :, :3, 3] = torch.tensor([1.0, 2.0, 3.0])
    E_dynamic = E[:, None].expand(-1, 3, -1, -1, -1).contiguous()

    static = compute_plucker_rays(K, E, h_tok=2, w_tok=3)[:, :, :3]
    dynamic = compute_plucker_rays(K, E_dynamic, h_tok=2, w_tok=3)

    assert torch.allclose(dynamic[:, :, :, :3], static[:, :, :, :3], atol=1e-6)
    assert torch.allclose(dynamic[:, :, :, 3:], static[:, :, :, 3:] / PLUCKER_MOMENT_SCALE, atol=1e-6)


def test_se3_inverse_round_trip() -> None:
    from ray_wan.data.transforms import se3_from_quat_xyz_pose, se3_inverse

    torch.manual_seed(0)
    for _ in range(8):
        quat = torch.randn(4, dtype=torch.float64)
        xyz = torch.randn(3, dtype=torch.float64) * 100.0
        T = torch.from_numpy(se3_from_quat_xyz_pose(quat, xyz))
        eye = se3_inverse(T) @ T
        assert torch.allclose(eye, torch.eye(4, dtype=torch.float64), atol=1e-8)


def _mini_components():
    try:
        from test_p3_training import MiniWanModel
    except ModuleNotFoundError:
        from tests.test_p3_training import MiniWanModel

    from ray_wan.models.ray_wan_dit_p3 import RayWanDiTP3
    from ray_wan.training.forward_ray import RayTrainingComponents

    model = RayWanDiTP3(
        expert=MiniWanModel(),
        dim=64,
        dim_attn=16,
        heads=4,
        cross_view_blocks=(0, 1, 2, 3),
        blank_image_cond_latent=torch.zeros(16, 3, 4, 4),
    )
    return RayTrainingComponents(vae=None, low_dit=model), model


def _p4_batch() -> dict[str, torch.Tensor]:
    z_all = torch.randn(1, 6, 16, 3, 4, 4)
    K = torch.eye(3).expand(1, 6, 3, 3).clone()
    K[..., 0, 0] = 16.0
    K[..., 1, 1] = 16.0
    E = torch.eye(4).expand(1, 6, 4, 4).clone()
    E[:, :, :3, 3] = torch.tensor([0.0, 1.0, 2.0])
    T_anchor_front = torch.eye(4).expand(1, 3, 4, 4).clone()
    T_anchor_front[:, 1] = _zrot(0.05)
    T_anchor_front[:, 1, 0, 3] = 1.0
    T_anchor_front[:, 2] = _zrot(0.10)
    T_anchor_front[:, 2, 0, 3] = 2.0
    return {
        "z_all": z_all,
        "K": K,
        "E": E,
        "T_anchor_front": T_anchor_front,
        "text_emb": torch.randn(1, 256, 4096),
        "text_mask": torch.ones(1, 256, dtype=torch.bool),
    }


def test_training_step_ray_p4_runs_on_mock() -> None:
    from ray_wan.training.forward_ray_p4 import training_step_ray_p4
    from ray_wan.training.schedulers import FlowMatchScheduler

    torch.manual_seed(0)
    components, model = _mini_components()
    result = training_step_ray_p4(_p4_batch(), components, FlowMatchScheduler(), stage="A.1", device="cpu")
    result.loss.backward()

    assert result.v_pred.shape == (1, 4, 16, 3, 4, 4)
    assert torch.isfinite(result.v_pred).all()
    assert model.plucker_mlp.fc1.weight.grad is not None


def test_front_pose_log_fields_present() -> None:
    from ray_wan.training.forward_ray_p4 import training_step_ray_p4
    from ray_wan.training.schedulers import FlowMatchScheduler

    torch.manual_seed(0)
    components, _ = _mini_components()
    result = training_step_ray_p4(_p4_batch(), components, FlowMatchScheduler(), stage="A.1", device="cpu")

    value = result.metrics["front_translation_norm_mean"]
    assert isinstance(value, torch.Tensor)
    assert torch.isfinite(value)
    assert float(value.item()) > 0.0
    assert result.metrics["training_method"] == "p4_front_pose_anchor"


def test_train_ray_p4_does_not_mutate_p3_configs() -> None:
    import ray_wan.training.train_ray_p3 as train_ray_p3

    before = set(train_ray_p3.CONFIGS)
    import ray_wan.training.train_ray_p4 as train_ray_p4

    assert set(train_ray_p3.CONFIGS) == before
    assert list(train_ray_p4.CONFIGS) == ["stage_a41_p4"]
