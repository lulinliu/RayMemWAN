from __future__ import annotations

from dataclasses import replace

from ray_wan.configs.default import REPO_ROOT, LatentCacheConfig
from ray_wan.configs.stage_a41_12h_warmup30_vdrop import STAGE_A41_12H_WARMUP30_VDROP_CONFIG


STAGE_A41_LATENT_CACHE_VDROP_CONFIG = replace(
    STAGE_A41_12H_WARMUP30_VDROP_CONFIG,
    latent_cache=replace(
        LatentCacheConfig(),
        use_latent_cache=True,
        latent_cache_root=REPO_ROOT / "cache" / "latent_t41_stride4_v1",
    ),
)
