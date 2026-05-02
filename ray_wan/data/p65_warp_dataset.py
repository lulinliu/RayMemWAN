"""P6.5 dataset wrapper: existing latent cache + P4 sidecar + P6.5 warp sidecars.

Loads from disk per-clip:
  clip_<id>.pt           z_all (6,16,11,60,104), K, E, frame_indices, ...
  clip_<id>_p4.pt        T_anchor_front (11,4,4)
  clip_<id>_p65.pt       warped_target_latents (5,16,11,60,104) bf16,
                         warped_target_visibility (5,1,11,60,104) f16,    [v0: same-time warp]
                         warped_target_visibility_pixel_pct (5,) f32
  clip_<id>_p65adj.pt    adjacent_warped_target_latents (5,16,11,60,104) bf16,    [v1: temporal lookback]
                         adjacent_warped_target_visibility (5,1,11,60,104) f16,
                         adjacent_warped_target_visibility_pixel_pct (5,) f32

If `require_p65adj_sidecar=True`, the dataset performs a per-token visibility-max
merge between the v0 same-time warp and the v1 temporal-lookback warp:

    use_adj = (vis_adj > vis_v0)
    merged_warped = where(use_adj, warped_adj, warped_v0)
    merged_vis    = max(vis_v0, vis_adj)

For target views 1 and 2 (cross_left, cross_right), v1 is all zeros so the
merge passes through v0. For target views 3, 4, 5 (rear_left, rear_right,
rear_tele), v0 is all zeros so the merge passes through v1.

P3/P4/P6.1/P6.2/P6.3 datasets are NOT modified — this file only ADDS a
subclass + collate that include the P6.5 fields. Model class also unchanged:
the merge happens at dataset time, so the model receives a single
`warped_target_latents` / `warped_target_visibility` per batch regardless of
which sidecar(s) contributed.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from ray_wan.data.latent_cache_dataset import RayLatentCacheDataset, ray_latent_cache_collate


class RayLatentCacheDatasetP65(RayLatentCacheDataset):
    """Same as the existing latent dataset but additionally requires + loads the P6.5 warp sidecar(s).

    Args:
      require_p4_sidecar: required for T_anchor_front; default True.
      restrict_to_existing_sidecars: drop entries that don't yet have clip_<id>_p65.pt
        (and, if `require_p65adj_sidecar`, also clip_<id>_p65adj.pt).
      require_p65adj_sidecar: P6.5 v1 mode — also load the temporal-lookback
        sidecar `clip_<id>_p65adj.pt` and merge with v0 via visibility-max.
    """

    def __init__(self, config, require_p4_sidecar: bool = True,
                 restrict_to_existing_sidecars: bool = False,
                 require_p65adj_sidecar: bool = False) -> None:
        super().__init__(config, require_p4_sidecar=require_p4_sidecar)
        self.require_p65adj_sidecar = bool(require_p65adj_sidecar)
        if restrict_to_existing_sidecars:
            kept = []
            for entry in self.entries:
                rel = Path(entry["path"])
                cache_path = config.latent_cache_root / rel
                v0 = cache_path.with_name(f"{cache_path.stem}_p65{cache_path.suffix}")
                if not v0.exists():
                    continue
                if self.require_p65adj_sidecar:
                    v1 = cache_path.with_name(f"{cache_path.stem}_p65adj{cache_path.suffix}")
                    if not v1.exists():
                        continue
                kept.append(entry)
            if not kept:
                raise FileNotFoundError(
                    f"restrict_to_existing_sidecars=True but no usable sidecars found under {config.latent_cache_root}"
                )
            self.entries = kept

    def _p65_sidecar_path(self, idx: int) -> Path:
        rel_path = Path(self.entries[idx]["path"])
        cache_path = self.config.latent_cache_root / rel_path
        return cache_path.with_name(f"{cache_path.stem}_p65{cache_path.suffix}")

    def _p65adj_sidecar_path(self, idx: int) -> Path:
        rel_path = Path(self.entries[idx]["path"])
        cache_path = self.config.latent_cache_root / rel_path
        return cache_path.with_name(f"{cache_path.stem}_p65adj{cache_path.suffix}")

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item = super().__getitem__(idx)
        sidecar_path = self._p65_sidecar_path(idx)
        if not sidecar_path.exists():
            raise FileNotFoundError(f"P6.5 sidecar missing: {sidecar_path}")
        sidecar = torch.load(sidecar_path, map_location="cpu", weights_only=True)
        warped = sidecar["warped_target_latents"]
        vis = sidecar["warped_target_visibility"]
        vis_pct = sidecar["warped_target_visibility_pixel_pct"]
        if warped.shape != (5, 16, 11, 60, 104):
            raise ValueError(f"unexpected warped_target_latents shape {tuple(warped.shape)} at {sidecar_path}")
        if vis.shape != (5, 1, 11, 60, 104):
            raise ValueError(f"unexpected warped_target_visibility shape {tuple(vis.shape)} at {sidecar_path}")
        if vis_pct.shape != (5,):
            raise ValueError(f"unexpected warped_target_visibility_pixel_pct shape {tuple(vis_pct.shape)} at {sidecar_path}")

        if self.require_p65adj_sidecar:
            adj_path = self._p65adj_sidecar_path(idx)
            if not adj_path.exists():
                raise FileNotFoundError(f"P6.5 adjacent (v1) sidecar missing: {adj_path}")
            adj = torch.load(adj_path, map_location="cpu", weights_only=True)
            warped_adj = adj["adjacent_warped_target_latents"]                # (5, 16, 11, 60, 104)
            vis_adj    = adj["adjacent_warped_target_visibility"]              # (5, 1, 11, 60, 104)
            vis_adj_pct = adj["adjacent_warped_target_visibility_pixel_pct"]
            if warped_adj.shape != warped.shape:
                raise ValueError(f"adjacent warped shape {tuple(warped_adj.shape)} != v0 shape {tuple(warped.shape)} at {adj_path}")
            if vis_adj.shape != vis.shape:
                raise ValueError(f"adjacent visibility shape {tuple(vis_adj.shape)} != v0 shape {tuple(vis.shape)} at {adj_path}")
            # visibility-max merge: per-token, pick the source with larger visibility.
            # work in float32 for stable comparison, then cast back.
            vis_v0_f  = vis.float()
            vis_adj_f = vis_adj.float()
            use_adj = (vis_adj_f > vis_v0_f)                                  # (5, 1, 11, 60, 104) bool
            # broadcast to (5, 16, 11, 60, 104) for warped tensor
            use_adj_warp = use_adj.expand_as(warped)
            warped_merged = torch.where(use_adj_warp, warped_adj.to(warped.dtype), warped.to(warped.dtype))
            vis_merged    = torch.maximum(vis_v0_f, vis_adj_f).to(vis.dtype)
            warped = warped_merged
            vis    = vis_merged
            # element-wise max of pixel pcts (per-target visibility summary)
            vis_pct = torch.maximum(vis_pct.float(), vis_adj_pct.float()).to(vis_pct.dtype)
            item["warped_target_v0_visibility_pixel_pct"] = sidecar["warped_target_visibility_pixel_pct"].to(torch.float32)
            item["warped_target_adj_visibility_pixel_pct"] = vis_adj_pct.to(torch.float32)

        item["warped_target_latents"] = warped.to(dtype=torch.bfloat16)
        item["warped_target_visibility"] = vis.to(dtype=torch.float16)
        item["warped_target_visibility_pixel_pct"] = vis_pct.to(dtype=torch.float32)
        return item


def ray_latent_cache_collate_p65(items: list[dict[str, Any]]) -> dict[str, Any]:
    batch = ray_latent_cache_collate(items)
    if "warped_target_latents" not in items[0]:
        return batch
    batch["warped_target_latents"] = torch.stack([it["warped_target_latents"] for it in items], dim=0)
    batch["warped_target_visibility"] = torch.stack([it["warped_target_visibility"] for it in items], dim=0)
    batch["warped_target_visibility_pixel_pct"] = torch.stack([it["warped_target_visibility_pixel_pct"] for it in items], dim=0)
    return batch
