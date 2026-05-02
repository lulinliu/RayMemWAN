"""Tests for P6.5 v1 (adjacent / temporal-lookback warp) sidecar + dataset merge."""
from __future__ import annotations

from pathlib import Path

import pytest
import torch

from ray_wan.data.latent_cache_dataset import RayLatentCacheDataConfig
from ray_wan.data.p65_warp_dataset import RayLatentCacheDatasetP65


def _write_minimal_sidecars(tmp_path: Path):
    """Construct synthetic z_all + p4 + p65 + p65adj sidecar files for one clip,
    so we can drive RayLatentCacheDatasetP65.__getitem__ end-to-end without depending
    on the latent cache pipeline."""
    cache_root = tmp_path / "cache"
    per_uuid = cache_root / "per_uuid" / "uuid0"
    per_uuid.mkdir(parents=True)

    main = {
        "cache_version": "vtest",
        "uuid": "uuid0",
        "clip_id": 0,
        "sensor_order": ["camera_front_wide_120fov_undistorted",
                         "camera_cross_left_120fov_undistorted",
                         "camera_cross_right_120fov_undistorted",
                         "camera_rear_left_70fov_undistorted",
                         "camera_rear_right_70fov_undistorted",
                         "camera_rear_tele_30fov_undistorted"],
        "data_root": "ignored",
        "clip_length": 41,
        "front_stride": 4,
        "output_size": (480, 832),
        "vae_name": "Wan2_1_VAE",
        "vae_input_range": "normalized_minus_one_one",
        "z_all": torch.zeros(6, 16, 11, 60, 104, dtype=torch.bfloat16),
        "K": torch.eye(3).repeat(6, 1, 1),
        "E": torch.eye(4).repeat(6, 1, 1),
        "target_timestamps": torch.zeros(41, dtype=torch.long),
        "frame_indices": {n: torch.zeros(41, dtype=torch.long) for n in main_sensor_order()},
        "timestamp_error": {n: torch.zeros(41, dtype=torch.long) for n in main_sensor_order()},
        "clip_start_frame": 0,
        "front_indices": torch.zeros(41, dtype=torch.long),
    }
    torch.save(main, per_uuid / "clip_000000.pt")

    p4 = {"T_anchor_front": torch.eye(4).repeat(11, 1, 1)}
    torch.save(p4, per_uuid / "clip_000000_p4.pt")

    # text-emb cache: write a "null" embedding the dataset can fall back to under text_drop_prob=1
    text_root = tmp_path / "text_emb"
    text_root.mkdir(parents=True)
    torch.save({"text_emb": torch.zeros(2, 4096), "text_mask": torch.ones(2, dtype=torch.long)},
                text_root / "null.pt")
    return cache_root, text_root, per_uuid


def main_sensor_order():
    return ["camera_front_wide_120fov_undistorted",
            "camera_cross_left_120fov_undistorted",
            "camera_cross_right_120fov_undistorted",
            "camera_rear_left_70fov_undistorted",
            "camera_rear_right_70fov_undistorted",
            "camera_rear_tele_30fov_undistorted"]


def _write_p65_v0(per_uuid: Path,
                   v0_warped: torch.Tensor, v0_vis: torch.Tensor):
    side = {
        "warped_target_latents":    v0_warped.to(torch.bfloat16),
        "warped_target_visibility": v0_vis.to(torch.float16),
        "warped_target_visibility_pixel_pct": v0_vis.float().mean(dim=(1, 2, 3, 4)),
        "splat_radius": 1, "depth_source": "test",
        "target_view_ids": [1, 2, 3, 4, 5],
        "uuid": "uuid0", "clip_id": 0, "p65_sidecar_version": "test",
    }
    torch.save(side, per_uuid / "clip_000000_p65.pt")


def _write_p65adj(per_uuid: Path,
                   adj_warped: torch.Tensor, adj_vis: torch.Tensor):
    side = {
        "adjacent_warped_target_latents":    adj_warped.to(torch.bfloat16),
        "adjacent_warped_target_visibility": adj_vis.to(torch.float16),
        "adjacent_warped_target_visibility_pixel_pct": adj_vis.float().mean(dim=(1, 2, 3, 4)),
        "adjacent_lookback_offset_per_slot": torch.tensor([0, 0, 4, 4, 6], dtype=torch.long),
        "splat_radius": 1, "depth_source": "test",
        "target_view_ids": [1, 2, 3, 4, 5],
        "uuid": "uuid0", "clip_id": 0, "p65adj_sidecar_version": "test",
    }
    torch.save(side, per_uuid / "clip_000000_p65adj.pt")


def _make_dataset(cache_root, text_root, require_p65adj_sidecar: bool):
    cfg = RayLatentCacheDataConfig(
        latent_cache_root=cache_root,
        text_emb_cache_root=text_root,
        cache_version="vtest",
        text_drop_prob=1.0,         # always pull the synthetic null
        max_items=None,
    )
    return RayLatentCacheDatasetP65(
        cfg, require_p4_sidecar=True,
        restrict_to_existing_sidecars=False,
        require_p65adj_sidecar=require_p65adj_sidecar,
    )


def test_p65adj_disabled_passes_through_v0(tmp_path: Path):
    cache_root, text_root, per_uuid = _write_minimal_sidecars(tmp_path)
    v0_warped = torch.randn(5, 16, 11, 60, 104)
    v0_vis    = torch.full((5, 1, 11, 60, 104), 0.3)
    _write_p65_v0(per_uuid, v0_warped, v0_vis)

    ds = _make_dataset(cache_root, text_root, require_p65adj_sidecar=False)
    item = ds[0]
    assert torch.allclose(item["warped_target_latents"].float(), v0_warped, atol=2e-2)
    assert torch.allclose(item["warped_target_visibility"].float(), v0_vis, atol=2e-3)


def test_p65adj_enabled_requires_adj_sidecar(tmp_path: Path):
    cache_root, text_root, per_uuid = _write_minimal_sidecars(tmp_path)
    _write_p65_v0(per_uuid, torch.zeros(5, 16, 11, 60, 104), torch.zeros(5, 1, 11, 60, 104))
    # NO adj sidecar -> getitem should raise
    ds = _make_dataset(cache_root, text_root, require_p65adj_sidecar=True)
    with pytest.raises(FileNotFoundError, match="adjacent"):
        _ = ds[0]


def test_p65adj_visibility_max_merge_picks_per_token_winner(tmp_path: Path):
    cache_root, text_root, per_uuid = _write_minimal_sidecars(tmp_path)
    # Build deliberate per-token contrast:
    #   v0 vis = 0.3 everywhere on cross slots (0,1), 0 on rear slots (2,3,4)
    #   v1 vis = 0 everywhere on cross slots, 0.4 on rear slots
    # → cross slots should pass through v0 latent; rear slots should pass through v1 latent
    v0_warped = torch.full((5, 16, 11, 60, 104), 1.0)
    v0_vis    = torch.zeros(5, 1, 11, 60, 104)
    v0_vis[:2] = 0.3
    adj_warped = torch.full((5, 16, 11, 60, 104), -2.0)
    adj_vis    = torch.zeros(5, 1, 11, 60, 104)
    adj_vis[2:] = 0.4
    _write_p65_v0(per_uuid, v0_warped, v0_vis)
    _write_p65adj(per_uuid, adj_warped, adj_vis)

    ds = _make_dataset(cache_root, text_root, require_p65adj_sidecar=True)
    item = ds[0]
    merged = item["warped_target_latents"].float()
    merged_vis = item["warped_target_visibility"].float()
    # Slot 0 and 1 (cross): v0 wins (vis 0.3 > 0.0) → 1.0
    assert torch.allclose(merged[0], torch.full_like(merged[0], 1.0), atol=2e-2)
    assert torch.allclose(merged[1], torch.full_like(merged[1], 1.0), atol=2e-2)
    # Slot 2,3,4 (rear): adj wins (vis 0.4 > 0.0) → -2.0
    for slot in (2, 3, 4):
        assert torch.allclose(merged[slot], torch.full_like(merged[slot], -2.0), atol=2e-2)
    # vis is per-token max
    assert torch.allclose(merged_vis[:2], torch.full_like(merged_vis[:2], 0.3), atol=2e-3)
    assert torch.allclose(merged_vis[2:], torch.full_like(merged_vis[2:], 0.4), atol=2e-3)


def test_p65adj_diagnostic_pcts_are_recorded(tmp_path: Path):
    cache_root, text_root, per_uuid = _write_minimal_sidecars(tmp_path)
    v0_vis = torch.zeros(5, 1, 11, 60, 104); v0_vis[:2] = 0.25
    adj_vis = torch.zeros(5, 1, 11, 60, 104); adj_vis[2:] = 0.35
    _write_p65_v0(per_uuid, torch.zeros(5, 16, 11, 60, 104), v0_vis)
    _write_p65adj(per_uuid, torch.zeros(5, 16, 11, 60, 104), adj_vis)
    ds = _make_dataset(cache_root, text_root, require_p65adj_sidecar=True)
    item = ds[0]
    v0_pct = item["warped_target_v0_visibility_pixel_pct"]
    adj_pct = item["warped_target_adj_visibility_pixel_pct"]
    assert torch.allclose(v0_pct[:2], torch.tensor([0.25, 0.25]), atol=1e-3)
    assert torch.allclose(v0_pct[2:], torch.tensor([0.0, 0.0, 0.0]), atol=1e-3)
    assert torch.allclose(adj_pct[:2], torch.tensor([0.0, 0.0]), atol=1e-3)
    assert torch.allclose(adj_pct[2:], torch.tensor([0.35, 0.35, 0.35]), atol=1e-3)
