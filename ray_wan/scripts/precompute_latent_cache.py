from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import pandas as pd
import torch

from ray_wan.data.latent_cache_index import Stride4Alignment, build_stride4_alignment, select_three_stride4_starts
from ray_wan.data.rig_parquet import (
    SENSOR_ORDER,
    build_6cam_metadata,
    discover_uuid_dirs,
    read_timestamps,
    validate_6cam_metadata,
)
from ray_wan.data.transforms import quat_xyz_to_se3, scale_intrinsics
from ray_wan.data.video_io import load_rgb_clip
from ray_wan.models.wan_vae import load_wan21_vae, normalize_rgb_for_wan_vae


def _json_default(value: object) -> object:
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"cannot JSON serialize {type(value).__name__}")


def _append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        handle.write(json.dumps(payload, sort_keys=True, default=_json_default) + "\n")


def encode_rgb_views_with_vae(
    vae: object,
    rgb_views: torch.Tensor,
    device: torch.device,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    if rgb_views.shape[:2] != (len(SENSOR_ORDER), 41) or rgb_views.shape[2] != 3:
        raise ValueError(f"expected rgb_views shape (6, 41, 3, H, W), got {tuple(rgb_views.shape)}")
    z_views: list[torch.Tensor] = []
    for view_idx in range(len(SENSOR_ORDER)):
        video = normalize_rgb_for_wan_vae(
            rgb_views[view_idx].permute(1, 0, 2, 3).contiguous(),
            source_range="raw_0_255",
        ).to(device=device)
        encoded = vae.encode([video])[0].detach().to("cpu", dtype=dtype)
        z_views.append(encoded)
    z_all = torch.stack(z_views, dim=0)
    expected = (len(SENSOR_ORDER), 16, 11, 60, 104)
    if tuple(z_all.shape) != expected:
        raise ValueError(f"expected cached z_all shape {expected}, got {tuple(z_all.shape)}")
    return z_all


def load_aligned_rgb(metadata, alignment: Stride4Alignment, output_size: tuple[int, int]) -> torch.Tensor:
    rgb_views: list[torch.Tensor] = []
    for sensor_name in SENSOR_ORDER:
        indices = [int(item) for item in alignment.frame_indices[sensor_name].tolist()]
        rgb_views.append(load_rgb_clip(metadata.camera_video_paths[sensor_name], indices, output_size=output_size))
    return torch.stack(rgb_views, dim=0)


def build_cache_payload(
    *,
    uuid: str,
    data_root: Path,
    clip_id: int,
    clip_start_frame: int,
    alignment: Stride4Alignment,
    z_all: torch.Tensor,
    K: torch.Tensor,
    E: torch.Tensor,
    output_size: tuple[int, int],
    cache_version: str,
    front_stride: int,
) -> dict[str, Any]:
    return {
        "cache_version": cache_version,
        "uuid": uuid,
        "clip_id": int(clip_id),
        "sensor_order": list(SENSOR_ORDER),
        "data_root": str(data_root),
        "clip_length": 41,
        "front_stride": int(front_stride),
        "output_size": tuple(output_size),
        "vae_name": "Wan2_1_VAE",
        "vae_input_range": "normalized_minus_one_one",
        "z_all": z_all,
        "K": K.to(dtype=torch.float32),
        "E": E.to(dtype=torch.float32),
        "target_timestamps": alignment.target_timestamps,
        "frame_indices": alignment.frame_indices,
        "timestamp_error": alignment.timestamp_error,
        "clip_start_frame": int(clip_start_frame),
        "front_indices": alignment.front_indices,
    }


def save_cache_payload(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    tmp_path.rename(path)


def _select_uuid_dirs(data_root: Path, shard_index: int, shard_count: int, max_uuids: int | None) -> list[Path]:
    if shard_count <= 0:
        raise ValueError(f"expected shard_count > 0, got {shard_count}")
    if shard_index < 0 or shard_index >= shard_count:
        raise ValueError(f"expected shard_index in [0, {shard_count}), got {shard_index}")
    uuid_dirs = discover_uuid_dirs(data_root)
    uuid_dirs = [path for idx, path in enumerate(uuid_dirs) if idx % shard_count == shard_index]
    if max_uuids is not None:
        uuid_dirs = uuid_dirs[:max_uuids]
    return uuid_dirs


def precompute_cache(args: argparse.Namespace) -> dict[str, Any]:
    output_size = tuple(int(item) for item in args.output_size)
    if output_size != (480, 832):
        raise ValueError(f"Ray_WAN latent cache v1 expects output_size (480, 832), got {output_size}")
    if args.clip_length != 41:
        raise ValueError(f"Ray_WAN latent cache v1 expects clip_length 41, got {args.clip_length}")

    device = torch.device(args.device)
    vae = load_wan21_vae(args.vae_path, dtype=torch.bfloat16, device=device)
    args.output_root.mkdir(parents=True, exist_ok=True)
    index_path = args.output_root / ("index.jsonl" if args.shard_count == 1 else f"shards/index_{args.shard_index:04d}.jsonl")
    failed_path = args.output_root / ("failed.jsonl" if args.shard_count == 1 else f"shards/failed_{args.shard_index:04d}.jsonl")
    if args.overwrite:
        for path in (index_path, failed_path):
            if path.exists():
                path.unlink()

    uuid_dirs = _select_uuid_dirs(args.data_root, args.shard_index, args.shard_count, args.max_uuids)
    started = time.time()
    samples = 0
    failures = 0
    timestamp_error_sum: dict[str, int] = {name: 0 for name in SENSOR_ORDER}
    timestamp_error_count: dict[str, int] = {name: 0 for name in SENSOR_ORDER}

    for uuid_dir in uuid_dirs:
        try:
            metadata = build_6cam_metadata(uuid_dir)
            validate_6cam_metadata(metadata)
            front_ts = read_timestamps(metadata.camera_timestamp_paths[SENSOR_ORDER[0]])
            starts = select_three_stride4_starts(
                len(front_ts),
                clip_length=args.clip_length,
                stride=args.front_stride,
            )[: args.clips_per_uuid]
            K = scale_intrinsics(pd.read_parquet(metadata.intrinsics_path), output_size=output_size)
            E = quat_xyz_to_se3(pd.read_parquet(metadata.extrinsics_path))
            for clip_id, start in enumerate(starts):
                out_rel = Path("per_uuid") / metadata.uuid / f"clip_{clip_id:06d}.pt"
                out_path = args.output_root / out_rel
                if out_path.exists() and not args.overwrite:
                    _append_jsonl(
                        index_path,
                        {
                            "path": str(out_rel),
                            "uuid": metadata.uuid,
                            "clip_id": clip_id,
                            "clip_start_frame": start,
                            "num_frames": args.clip_length,
                            "status": "exists",
                        },
                    )
                    samples += 1
                    continue
                alignment = build_stride4_alignment(metadata, start=start, clip_length=args.clip_length, stride=args.front_stride)
                rgb_views = load_aligned_rgb(metadata, alignment, output_size=output_size)
                z_all = encode_rgb_views_with_vae(vae, rgb_views, device=device, dtype=torch.bfloat16)
                payload = build_cache_payload(
                    uuid=metadata.uuid,
                    data_root=args.data_root,
                    clip_id=clip_id,
                    clip_start_frame=start,
                    alignment=alignment,
                    z_all=z_all,
                    K=K,
                    E=E,
                    output_size=output_size,
                    cache_version=args.cache_version,
                    front_stride=args.front_stride,
                )
                save_cache_payload(out_path, payload)
                for sensor_name, error in alignment.timestamp_error.items():
                    timestamp_error_sum[sensor_name] += int(error.sum().item())
                    timestamp_error_count[sensor_name] += int(error.numel())
                _append_jsonl(
                    index_path,
                    {
                        "path": str(out_rel),
                        "uuid": metadata.uuid,
                        "clip_id": clip_id,
                        "clip_start_frame": start,
                        "num_frames": args.clip_length,
                        "z_shape": list(z_all.shape),
                    },
                )
                samples += 1
        except Exception as exc:
            failures += 1
            _append_jsonl(failed_path, {"uuid": uuid_dir.name, "error": repr(exc)})
            if not args.keep_going:
                raise

    stats = {
        "cache_version": args.cache_version,
        "data_root": str(args.data_root),
        "output_root": str(args.output_root),
        "uuid_dirs": len(uuid_dirs),
        "samples": samples,
        "failures": failures,
        "elapsed_sec": time.time() - started,
        "mean_timestamp_error": {
            sensor: (
                timestamp_error_sum[sensor] / timestamp_error_count[sensor]
                if timestamp_error_count[sensor] > 0
                else None
            )
            for sensor in SENSOR_ORDER
        },
        "index_path": str(index_path),
        "failed_path": str(failed_path),
    }
    stats_path = args.output_root / ("stats.json" if args.shard_count == 1 else f"shards/stats_{args.shard_index:04d}.json")
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    stats_path.write_text(json.dumps(stats, indent=2, sort_keys=True) + "\n")
    return stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--vae-path", type=Path, default=None)
    parser.add_argument("--cache-version", default="latent_t41_stride4_v1")
    parser.add_argument("--clip-length", type=int, default=41)
    parser.add_argument("--front-stride", type=int, default=4)
    parser.add_argument("--clips-per-uuid", type=int, default=3)
    parser.add_argument("--output-size", type=int, nargs=2, default=(480, 832), metavar=("H", "W"))
    parser.add_argument("--max-uuids", type=int, default=None)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--keep-going", action="store_true")
    return parser.parse_args()


def main() -> None:
    stats = precompute_cache(parse_args())
    print(json.dumps(stats, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
