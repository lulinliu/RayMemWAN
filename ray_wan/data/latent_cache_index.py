from __future__ import annotations

from dataclasses import dataclass

import torch

from ray_wan.data.rig_parquet import SENSOR_ORDER, SixCamMetadata, read_timestamps
from ray_wan.data.transforms import nearest_indices


@dataclass(frozen=True)
class Stride4Alignment:
    front_indices: torch.Tensor
    target_timestamps: torch.Tensor
    frame_indices: dict[str, torch.Tensor]
    timestamp_error: dict[str, torch.Tensor]


def select_three_stride4_starts(
    num_front_frames: int,
    clip_length: int = 41,
    stride: int = 4,
) -> list[int]:
    if num_front_frames <= 0:
        raise ValueError(f"expected num_front_frames > 0, got {num_front_frames}")
    if clip_length <= 0:
        raise ValueError(f"expected clip_length > 0, got {clip_length}")
    if stride <= 0:
        raise ValueError(f"expected stride > 0, got {stride}")
    span = (clip_length - 1) * stride
    max_start = num_front_frames - span - 1
    if max_start < 0:
        raise ValueError(
            f"not enough front frames for clip_length={clip_length}, stride={stride}: "
            f"need at least {span + 1}, got {num_front_frames}"
        )

    candidates = [
        0,
        round(max_start * 0.25),
        round(max_start * 0.50),
        round(max_start * 0.75),
        max_start,
    ]
    starts: list[int] = []
    for candidate in candidates:
        value = int(max(0, min(max_start, candidate)))
        if value not in starts:
            starts.append(value)
        if len(starts) == 3:
            break
    if len(starts) < 3:
        raise ValueError(
            f"could not select 3 unique stride starts for num_front_frames={num_front_frames}, "
            f"clip_length={clip_length}, stride={stride}"
        )
    return starts


def build_stride4_alignment(
    metadata: SixCamMetadata,
    start: int,
    clip_length: int = 41,
    stride: int = 4,
) -> Stride4Alignment:
    if start < 0:
        raise ValueError(f"expected start >= 0, got {start}")
    if clip_length <= 0:
        raise ValueError(f"expected clip_length > 0, got {clip_length}")
    if stride <= 0:
        raise ValueError(f"expected stride > 0, got {stride}")

    front_ts = read_timestamps(metadata.camera_timestamp_paths[SENSOR_ORDER[0]])
    front_indices = torch.arange(clip_length, dtype=torch.long) * stride + int(start)
    if int(front_indices[-1]) >= len(front_ts):
        raise ValueError(
            f"front stride indices exceed timestamp length for {metadata.uuid}: "
            f"last index {int(front_indices[-1])}, num timestamps {len(front_ts)}"
        )
    target_timestamps = torch.tensor([front_ts[int(idx)] for idx in front_indices.tolist()], dtype=torch.long)

    frame_indices: dict[str, torch.Tensor] = {}
    timestamp_error: dict[str, torch.Tensor] = {}
    target_list = [int(item) for item in target_timestamps.tolist()]
    for sensor_name in SENSOR_ORDER:
        sensor_ts = read_timestamps(metadata.camera_timestamp_paths[sensor_name])
        indices = nearest_indices(sensor_ts, target_list)
        chosen = torch.tensor([sensor_ts[int(idx)] for idx in indices], dtype=torch.long)
        frame_indices[sensor_name] = torch.tensor(indices, dtype=torch.long)
        timestamp_error[sensor_name] = (chosen - target_timestamps).abs()

    return Stride4Alignment(
        front_indices=front_indices,
        target_timestamps=target_timestamps,
        frame_indices=frame_indices,
        timestamp_error=timestamp_error,
    )
