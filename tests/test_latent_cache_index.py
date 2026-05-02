from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest


def test_select_three_stride4_starts_uses_three_spaced_windows() -> None:
    from ray_wan.data.latent_cache_index import select_three_stride4_starts

    starts = select_three_stride4_starts(num_front_frames=561, clip_length=41, stride=4)

    assert starts == [0, 100, 200]


def test_select_three_stride4_starts_rejects_short_video() -> None:
    from ray_wan.data.latent_cache_index import select_three_stride4_starts

    with pytest.raises(ValueError, match="not enough front frames"):
        select_three_stride4_starts(num_front_frames=160, clip_length=41, stride=4)


def _write_timestamp_file(path: Path, timestamps: list[int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"timestamp": timestamps}).to_parquet(path)


def test_build_stride4_alignment_uses_front_timestamps_and_nearest_per_sensor(tmp_path: Path) -> None:
    from ray_wan.data.latent_cache_index import build_stride4_alignment
    from ray_wan.data.rig_parquet import SENSOR_ORDER, SixCamMetadata

    camera_timestamp_paths: dict[str, Path] = {}
    camera_video_paths: dict[str, Path] = {}
    for sensor_idx, sensor_name in enumerate(SENSOR_ORDER):
        path = tmp_path / sensor_name / "timestamps.parquet"
        if sensor_idx == 0:
            timestamps = [idx * 100 for idx in range(300)]
        else:
            timestamps = [idx * 100 + 60 + sensor_idx for idx in range(300)]
        _write_timestamp_file(path, timestamps)
        camera_timestamp_paths[sensor_name] = path
        camera_video_paths[sensor_name] = tmp_path / sensor_name / "video.mp4"

    metadata = SixCamMetadata(
        uuid="uuid",
        uuid_dir=tmp_path,
        rig_root=tmp_path,
        camera_root=tmp_path,
        intrinsics_path=tmp_path / "intrinsics.parquet",
        extrinsics_path=tmp_path / "extrinsics.parquet",
        caption_path=tmp_path / "caption.txt",
        camera_video_paths=camera_video_paths,
        camera_timestamp_paths=camera_timestamp_paths,
    )

    alignment = build_stride4_alignment(metadata, start=10, clip_length=5, stride=4)

    assert alignment.front_indices.tolist() == [10, 14, 18, 22, 26]
    assert alignment.target_timestamps.tolist() == [1000, 1400, 1800, 2200, 2600]
    assert set(alignment.frame_indices) == set(SENSOR_ORDER)
    assert set(alignment.timestamp_error) == set(SENSOR_ORDER)
    assert alignment.frame_indices[SENSOR_ORDER[0]].tolist() == [10, 14, 18, 22, 26]
    assert alignment.frame_indices[SENSOR_ORDER[1]].tolist() != [10, 14, 18, 22, 26]
    assert alignment.timestamp_error[SENSOR_ORDER[1]].shape == (5,)


def test_build_stride4_alignment_rejects_out_of_range_start(tmp_path: Path) -> None:
    from ray_wan.data.latent_cache_index import build_stride4_alignment
    from ray_wan.data.rig_parquet import SENSOR_ORDER, SixCamMetadata

    camera_timestamp_paths: dict[str, Path] = {}
    camera_video_paths: dict[str, Path] = {}
    for sensor_name in SENSOR_ORDER:
        path = tmp_path / sensor_name / "timestamps.parquet"
        _write_timestamp_file(path, [idx for idx in range(20)])
        camera_timestamp_paths[sensor_name] = path
        camera_video_paths[sensor_name] = tmp_path / sensor_name / "video.mp4"

    metadata = SixCamMetadata(
        uuid="uuid",
        uuid_dir=tmp_path,
        rig_root=tmp_path,
        camera_root=tmp_path,
        intrinsics_path=tmp_path / "intrinsics.parquet",
        extrinsics_path=tmp_path / "extrinsics.parquet",
        caption_path=tmp_path / "caption.txt",
        camera_video_paths=camera_video_paths,
        camera_timestamp_paths=camera_timestamp_paths,
    )

    with pytest.raises(ValueError, match="front stride indices exceed"):
        build_stride4_alignment(metadata, start=10, clip_length=5, stride=4)
