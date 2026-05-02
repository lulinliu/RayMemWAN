from __future__ import annotations

import json
from pathlib import Path

import torch

from ray_wan.data.rig_parquet import SENSOR_ORDER


def _write_text_cache(root: Path, uuid: str) -> None:
    (root / "per_uuid").mkdir(parents=True)
    torch.save(
        {"text_emb": torch.ones(4, 8), "text_mask": torch.ones(4, dtype=torch.bool)},
        root / "per_uuid" / f"{uuid}.pt",
    )
    torch.save(
        {"text_emb": torch.zeros(4, 8), "text_mask": torch.ones(4, dtype=torch.bool)},
        root / "null.pt",
    )


def _write_cache_payload(root: Path, uuid: str = "uuid-a") -> Path:
    clip_path = root / "per_uuid" / uuid / "clip_000000.pt"
    clip_path.parent.mkdir(parents=True)
    payload = {
        "cache_version": "latent_t41_stride4_v1",
        "uuid": uuid,
        "clip_id": 0,
        "clip_start_frame": 12,
        "z_all": torch.randn(6, 16, 11, 60, 104, dtype=torch.bfloat16),
        "K": torch.eye(3).expand(6, 3, 3).clone(),
        "E": torch.eye(4).expand(6, 4, 4).clone(),
        "target_timestamps": torch.arange(41, dtype=torch.long),
        "frame_indices": {sensor: torch.arange(41, dtype=torch.long) for sensor in SENSOR_ORDER},
        "timestamp_error": {sensor: torch.zeros(41, dtype=torch.long) for sensor in SENSOR_ORDER},
    }
    torch.save(payload, clip_path)
    with (root / "index.jsonl").open("w") as handle:
        handle.write(json.dumps({"path": str(clip_path.relative_to(root)), "uuid": uuid, "clip_id": 0}) + "\n")
    return clip_path


def test_latent_cache_dataset_loads_z_all_and_text(tmp_path: Path) -> None:
    from ray_wan.data.latent_cache_dataset import RayLatentCacheDataConfig, RayLatentCacheDataset

    cache_root = tmp_path / "cache"
    text_root = tmp_path / "text_cache"
    _write_text_cache(text_root, "uuid-a")
    _write_cache_payload(cache_root)

    dataset = RayLatentCacheDataset(
        RayLatentCacheDataConfig(
            latent_cache_root=cache_root,
            text_emb_cache_root=text_root,
            text_drop_prob=0.0,
        )
    )
    item = dataset[0]

    assert len(dataset) == 1
    assert item["uuid"] == "uuid-a"
    assert item["z_all"].shape == (6, 16, 11, 60, 104)
    assert item["K"].shape == (6, 3, 3)
    assert item["E"].shape == (6, 4, 4)
    assert item["text_emb"].sum().item() == 32.0
    assert item["view_ids"].tolist() == [0, 1, 2, 3, 4, 5]
    assert item["frame_indices"][SENSOR_ORDER[0]].shape == (41,)


def test_latent_cache_collate_batches_items(tmp_path: Path) -> None:
    from ray_wan.data.latent_cache_dataset import RayLatentCacheDataConfig, RayLatentCacheDataset, ray_latent_cache_collate

    cache_root = tmp_path / "cache"
    text_root = tmp_path / "text_cache"
    _write_text_cache(text_root, "uuid-a")
    _write_cache_payload(cache_root)
    dataset = RayLatentCacheDataset(
        RayLatentCacheDataConfig(
            latent_cache_root=cache_root,
            text_emb_cache_root=text_root,
            text_drop_prob=0.0,
        )
    )

    batch = ray_latent_cache_collate([dataset[0], dataset[0]])

    assert batch["z_all"].shape == (2, 6, 16, 11, 60, 104)
    assert batch["text_emb"].shape == (2, 4, 8)
    assert batch["view_ids"].shape == (2, 6)
    assert batch["timestamp_error"][SENSOR_ORDER[-1]].shape == (2, 41)


def test_latent_cache_collate_pads_variable_text_lengths(tmp_path: Path) -> None:
    from ray_wan.data.latent_cache_dataset import RayLatentCacheDataConfig, RayLatentCacheDataset, ray_latent_cache_collate

    cache_root = tmp_path / "cache"
    text_root = tmp_path / "text_cache"
    _write_text_cache(text_root, "uuid-a")
    _write_cache_payload(cache_root)
    dataset = RayLatentCacheDataset(
        RayLatentCacheDataConfig(
            latent_cache_root=cache_root,
            text_emb_cache_root=text_root,
            text_drop_prob=0.0,
        )
    )
    item_a = dataset[0]
    item_b = dict(item_a)
    item_b["text_emb"] = torch.full((2, 8), 2.0)
    item_b["text_mask"] = torch.ones(2, dtype=torch.bool)

    batch = ray_latent_cache_collate([item_a, item_b])

    assert batch["text_emb"].shape == (2, 4, 8)
    assert batch["text_mask"].shape == (2, 4)
    assert torch.equal(batch["text_mask"][0], torch.tensor([True, True, True, True]))
    assert torch.equal(batch["text_mask"][1], torch.tensor([True, True, False, False]))
    assert batch["text_emb"][1, 2:].abs().sum().item() == 0
