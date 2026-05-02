from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from ray_wan.data.latent_cache_dataset import _read_index_entries
from ray_wan.data.transforms import compute_T_anchor_front_for_clip


def _append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        handle.write(json.dumps(payload, sort_keys=True) + "\n")


def _sidecar_path(cache_path: Path) -> Path:
    return cache_path.with_name(f"{cache_path.stem}_p4{cache_path.suffix}")


def _save_sidecar(path: Path, tensor: torch.Tensor) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save({"T_anchor_front": tensor}, tmp_path)
    tmp_path.rename(path)


def _selected_uuids(entries: list[dict[str, Any]], shard_index: int, shard_count: int, max_uuids: int | None) -> set[str]:
    if shard_count <= 0:
        raise ValueError(f"expected shard_count > 0, got {shard_count}")
    if shard_index < 0 or shard_index >= shard_count:
        raise ValueError(f"expected shard_index in [0, {shard_count}), got {shard_index}")
    uuids = sorted({str(entry.get("uuid", Path(entry["path"]).parent.name)) for entry in entries})
    uuids = [uuid for idx, uuid in enumerate(uuids) if idx % shard_count == shard_index]
    if max_uuids is not None:
        uuids = uuids[:max_uuids]
    return set(uuids)


def precompute_p4_sidecars(args: argparse.Namespace) -> dict[str, int]:
    entries = _read_index_entries(args.latent_cache_root)
    selected = _selected_uuids(entries, args.shard_index, args.shard_count, args.max_uuids)
    log_path = args.latent_cache_root / "p4_sidecar_index.jsonl"
    counts = {"written": 0, "skipped": 0, "failed": 0}

    for entry in entries:
        rel_path = Path(entry["path"])
        uuid = str(entry.get("uuid", rel_path.parent.name))
        if uuid not in selected:
            continue
        cache_path = args.latent_cache_root / rel_path
        sidecar_path = _sidecar_path(cache_path)
        clip_id = int(entry.get("clip_id", -1))
        if sidecar_path.exists() and not args.overwrite:
            _append_jsonl(log_path, {"path": str(sidecar_path), "uuid": uuid, "clip_id": clip_id, "status": "skipped"})
            counts["skipped"] += 1
            continue
        try:
            payload = torch.load(cache_path, map_location="cpu", weights_only=True, mmap=True)
            clip_id = int(payload.get("clip_id", clip_id))
            target_timestamps = [int(item) for item in payload["target_timestamps"].detach().cpu().tolist()]
            z_shape = entry.get("z_shape")
            t_lat = int(z_shape[2]) if z_shape is not None else (len(target_timestamps) - 1) // 4 + 1
            tensor = compute_T_anchor_front_for_clip(
                args.data_root / uuid,
                target_timestamps,
                payload["E"],
                t_lat=t_lat,
                vae_temporal_stride=4,
            )
            _save_sidecar(sidecar_path, tensor)
            _append_jsonl(log_path, {"path": str(sidecar_path), "uuid": uuid, "clip_id": clip_id, "status": "written"})
            counts["written"] += 1
        except Exception as exc:
            _append_jsonl(
                log_path,
                {"path": str(sidecar_path), "uuid": uuid, "clip_id": clip_id, "status": f"failed: {exc!r}"},
            )
            counts["failed"] += 1
            if not args.keep_going:
                raise
    return counts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--latent-cache-root", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--max-uuids", type=int, default=None)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--keep-going", action="store_true")
    return parser.parse_args()


def main() -> None:
    counts = precompute_p4_sidecars(parse_args())
    print(json.dumps(counts, sort_keys=True))


if __name__ == "__main__":
    main()
