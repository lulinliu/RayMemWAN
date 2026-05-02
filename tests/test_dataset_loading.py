from __future__ import annotations

from pathlib import Path

import torch

from ray_wan.data.rig_parquet import SENSOR_ORDER, build_6cam_metadata, read_timestamps
from ray_wan.data.transforms import nearest_indices


DATA_ROOT = Path("/scratch/project/prj-02-phai-lab/lulin/longtail/data_ft/by_uuid")


def _first_uuid_dir() -> Path:
    uuid_dirs = sorted(path for path in DATA_ROOT.iterdir() if path.is_dir())
    assert uuid_dirs, f"expected at least one UUID directory under {DATA_ROOT}"
    return uuid_dirs[0]


def test_dataset_loads_one_uuid_with_synced_six_cam_clip(tmp_path: Path) -> None:
    from ray_wan.data.multiview_dataset import RayMultiViewDataConfig, RaySixCamDataset

    uuid_dir = _first_uuid_dir()
    uuid = uuid_dir.name
    cache_root = tmp_path / "text_cache"
    per_uuid = cache_root / "per_uuid"
    per_uuid.mkdir(parents=True)
    torch.save(
        {
            "text_emb": torch.zeros(256, 4096, dtype=torch.bfloat16),
            "text_mask": torch.ones(256, dtype=torch.bool),
        },
        per_uuid / f"{uuid}.pt",
    )
    torch.save(
        {
            "text_emb": torch.ones(256, 4096, dtype=torch.bfloat16),
            "text_mask": torch.ones(256, dtype=torch.bool),
        },
        cache_root / "null.pt",
    )

    metadata = build_6cam_metadata(uuid_dir)
    assert tuple(metadata.camera_video_paths) == SENSOR_ORDER
    assert tuple(metadata.camera_timestamp_paths) == SENSOR_ORDER
    for sensor_name in SENSOR_ORDER:
        assert metadata.camera_video_paths[sensor_name].exists()
        assert metadata.camera_timestamp_paths[sensor_name].exists()
    assert "camera_front_tele_30fov_undistorted" not in metadata.camera_video_paths
    assert metadata.intrinsics_path.exists()
    assert metadata.extrinsics_path.exists()

    cfg = RayMultiViewDataConfig(
        data_root=DATA_ROOT,
        text_emb_cache_root=cache_root,
        clip_length=5,
        text_drop_prob=0.0,
        max_items=1,
    )
    dataset = RaySixCamDataset(cfg)
    sample = dataset[0]

    assert sample["uuid"] == uuid
    assert sample["rgb"].shape == (6, 5, 3, 480, 832)
    assert sample["rgb"].dtype == torch.float32
    assert sample["K"].shape == (6, 3, 3)
    assert sample["E"].shape == (6, 4, 4)
    assert sample["text_emb"].shape == (256, 4096)
    assert sample["text_mask"].shape == (256,)
    assert torch.equal(sample["view_ids"], torch.arange(6))
    assert torch.isfinite(sample["K"]).all()
    assert torch.isfinite(sample["E"]).all()
    assert torch.all(sample["K"][:, 0, 0] > 0)
    assert torch.allclose(sample["E"][:, 3], torch.tensor([0.0, 0.0, 0.0, 1.0]).expand(6, 4))

    front_ts = read_timestamps(metadata.camera_timestamp_paths[SENSOR_ORDER[0]])
    target_ts = sample["target_timestamps"].tolist()
    assert len(target_ts) == 5
    assert all(target_ts[idx] < target_ts[idx + 1] for idx in range(4))
    assert target_ts[1] - target_ts[0] == 1_000_000 // 16

    for sensor_name in SENSOR_ORDER:
        cam_ts = read_timestamps(metadata.camera_timestamp_paths[sensor_name])
        expected = nearest_indices(cam_ts, target_ts)
        assert torch.equal(sample["frame_indices"][sensor_name], torch.tensor(expected, dtype=torch.long))
    assert sample["clip_start_frame"].item() >= 0


def test_ray_six_cam_collate_preserves_batch_shapes(tmp_path: Path) -> None:
    from ray_wan.data.multiview_dataset import ray_six_cam_collate

    item = {
        "uuid": "abc",
        "rgb": torch.zeros(6, 2, 3, 4, 5),
        "K": torch.zeros(6, 3, 3),
        "E": torch.zeros(6, 4, 4),
        "text_emb": torch.zeros(256, 4096),
        "text_mask": torch.ones(256, dtype=torch.bool),
        "view_ids": torch.arange(6),
        "clip_start_frame": torch.tensor(0),
        "target_timestamps": torch.arange(2),
        "frame_indices": {sensor: torch.arange(2) for sensor in SENSOR_ORDER},
    }

    batch = ray_six_cam_collate([item, item])
    assert batch["uuid"] == ["abc", "abc"]
    assert batch["rgb"].shape == (2, 6, 2, 3, 4, 5)
    assert batch["K"].shape == (2, 6, 3, 3)
    assert batch["E"].shape == (2, 6, 4, 4)
    assert batch["text_emb"].shape == (2, 256, 4096)
    assert batch["frame_indices"][SENSOR_ORDER[0]].shape == (2, 2)


def test_ray_six_cam_collate_pads_variable_text_lengths() -> None:
    from ray_wan.data.multiview_dataset import ray_six_cam_collate

    item_a = {
        "uuid": "abc",
        "rgb": torch.zeros(6, 2, 3, 4, 5),
        "K": torch.zeros(6, 3, 3),
        "E": torch.zeros(6, 4, 4),
        "text_emb": torch.ones(4, 8),
        "text_mask": torch.ones(4, dtype=torch.bool),
        "view_ids": torch.arange(6),
        "clip_start_frame": torch.tensor(0),
        "target_timestamps": torch.arange(2),
        "frame_indices": {sensor: torch.arange(2) for sensor in SENSOR_ORDER},
    }
    item_b = dict(item_a)
    item_b["text_emb"] = torch.full((2, 8), 2.0)
    item_b["text_mask"] = torch.ones(2, dtype=torch.bool)

    batch = ray_six_cam_collate([item_a, item_b])

    assert batch["text_emb"].shape == (2, 4, 8)
    assert batch["text_mask"].shape == (2, 4)
    assert torch.equal(batch["text_mask"][1], torch.tensor([True, True, False, False]))
    assert batch["text_emb"][1, 2:].abs().sum().item() == 0


def test_stage_a49_dataset_uses_video_frames_not_repeated_last_frame() -> None:
    from ray_wan.configs.stage_a49_12h import STAGE_A49_12H_CONFIG
    from ray_wan.data.multiview_dataset import RayMultiViewDataConfig, RaySixCamDataset

    data_cfg = STAGE_A49_12H_CONFIG.data
    dataset = RaySixCamDataset(
        RayMultiViewDataConfig(
            data_root=data_cfg.data_root,
            text_emb_cache_root=data_cfg.text_emb_cache_root,
            uuid_allowlist_json=data_cfg.uuid_allowlist_json,
            clip_length=data_cfg.clip_length,
            output_size=data_cfg.output_size,
            target_fps=data_cfg.target_fps,
            clip_anchor_seconds=data_cfg.clip_anchor_seconds,
            clip_jitter_seconds=data_cfg.clip_jitter_seconds,
            use_undistorted_simplecalib=data_cfg.use_undistorted_simplecalib,
            use_offline_extrinsics=data_cfg.use_offline_extrinsics,
            text_drop_prob=0.0,
            max_items=1,
            num_workers=0,
        )
    )
    sample = dataset[0]

    for sensor_name in SENSOR_ORDER:
        frame_indices = sample["frame_indices"][sensor_name]
        assert frame_indices.unique().numel() >= 40
        assert int((frame_indices[1:] == frame_indices[:-1]).sum().item()) <= 2
