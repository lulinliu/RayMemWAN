from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from ray_wan.data.rig_parquet import SENSOR_ORDER, build_6cam_metadata, validate_6cam_metadata
from ray_wan.data.video_io import load_rgb_clip
from ray_wan.models.wan_vae import load_wan21_vae
from ray_wan.scripts.inference_10uuid_smoke import _draw_label, _to_uint8, write_mp4_or_frames, write_png
from ray_wan.training.train_ray import CONFIGS


def _resolve_cache_path(cache_root: Path, cache_path: Path | None) -> Path:
    if cache_path is not None:
        return cache_path
    index_path = cache_root / "index.jsonl"
    if not index_path.exists():
        files = sorted((cache_root / "per_uuid").glob("*/clip_*.pt"))
        if not files:
            raise FileNotFoundError(f"no cache payloads found under {cache_root}")
        return files[0]
    with index_path.open() as handle:
        for line in handle:
            if line.strip():
                return cache_root / json.loads(line)["path"]
    raise FileNotFoundError(f"empty cache index at {index_path}")


def _stats(tensor: torch.Tensor) -> dict[str, Any]:
    x = tensor.detach().float().cpu()
    return {
        "shape": list(x.shape),
        "dtype": str(tensor.dtype),
        "min": float(x.min()),
        "max": float(x.max()),
        "mean": float(x.mean()),
        "std": float(x.std()),
    }


@torch.no_grad()
def decode_cached_latents(vae: object, z_all: torch.Tensor, device: torch.device) -> torch.Tensor:
    decoded_views = []
    for view_idx in range(z_all.shape[0]):
        decoded = vae.decode([z_all[view_idx].to(device)])[0].detach().cpu()
        decoded_views.append(decoded.permute(1, 0, 2, 3).contiguous())
    return torch.stack(decoded_views, dim=0)


def make_raw_decode_grid(raw_views: torch.Tensor, decoded_views: torch.Tensor) -> torch.Tensor:
    raw_u8 = _to_uint8(raw_views)
    decoded_u8 = _to_uint8(decoded_views)
    rows = []
    for view_idx, sensor_name in enumerate(SENSOR_ORDER):
        raw = _draw_label(raw_u8[view_idx], f"RAW {sensor_name}")
        decoded = _draw_label(decoded_u8[view_idx], f"CACHED-DECODE {sensor_name}")
        rows.append(torch.cat([raw, decoded], dim=2))
    return torch.cat(rows, dim=1)


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="stage_a41_latent_cache_vdrop")
    parser.add_argument("--cache-root", type=Path, default=None)
    parser.add_argument("--cache-path", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/latent_cache_visual_check"))
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("visualize_latent_cache requested cuda but no CUDA GPU is available")

    config = CONFIGS[args.config]
    cache_root = args.cache_root or config.latent_cache.latent_cache_root
    if cache_root is None:
        raise ValueError("cache root must be provided by config or --cache-root")
    cache_path = _resolve_cache_path(cache_root, args.cache_path)
    payload = torch.load(cache_path, map_location="cpu", weights_only=True)

    data_root = Path(payload["data_root"])
    uuid = str(payload["uuid"])
    metadata = build_6cam_metadata(data_root / uuid)
    validate_6cam_metadata(metadata)

    raw_views = []
    frame_indices = payload["frame_indices"]
    for sensor_name in SENSOR_ORDER:
        raw_views.append(
            load_rgb_clip(
                metadata.camera_video_paths[sensor_name],
                [int(item) for item in frame_indices[sensor_name].tolist()],
                tuple(payload["output_size"]),
            )
        )
    raw = torch.stack(raw_views, dim=0)

    device = torch.device(args.device)
    vae = load_wan21_vae(config.checkpoints.vae_path, dtype=torch.bfloat16, device=device)
    decoded = decode_cached_latents(vae, payload["z_all"].to(dtype=torch.bfloat16), device)

    out_dir = args.output_dir / uuid / f"clip_{int(payload['clip_id']):06d}"
    out_dir.mkdir(parents=True, exist_ok=True)
    fps = int(config.data.target_fps)
    for view_idx, sensor_name in enumerate(SENSOR_ORDER):
        write_mp4_or_frames(out_dir / f"raw_{view_idx}_{sensor_name}.mp4", raw[view_idx], fps=fps)
        write_mp4_or_frames(out_dir / f"cached_decode_{view_idx}_{sensor_name}.mp4", decoded[view_idx], fps=fps)

    mid = raw.shape[1] // 2
    grid = make_raw_decode_grid(raw[:, mid], decoded[:, mid])
    write_png(out_dir / "midframe_raw_vs_cached_decode_grid.png", grid)

    stats = {
        "cache_path": str(cache_path),
        "output_dir": str(out_dir),
        "uuid": uuid,
        "clip_id": int(payload["clip_id"]),
        "raw": _stats(raw),
        "z_all": _stats(payload["z_all"]),
        "decoded": _stats(decoded),
        "timestamp_error_abs_ns_max": {
            sensor_name: int(payload["timestamp_error"][sensor_name].abs().max().item()) for sensor_name in SENSOR_ORDER
        },
        "timestamp_error_abs_ns_mean": {
            sensor_name: float(payload["timestamp_error"][sensor_name].abs().float().mean().item()) for sensor_name in SENSOR_ORDER
        },
    }
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2, sort_keys=True) + "\n")
    print(json.dumps(stats, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
