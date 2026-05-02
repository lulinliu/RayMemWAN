from __future__ import annotations

from dataclasses import replace


def test_latent_cache_defaults_are_off() -> None:
    from ray_wan.configs.default import TrainConfig

    cfg = TrainConfig()

    assert cfg.latent_cache.use_latent_cache is False
    assert cfg.latent_cache.latent_cache_root is None
    assert cfg.latent_cache.cache_version == "latent_t41_stride4_v1"
    assert cfg.latent_cache.clip_length == 41
    assert cfg.latent_cache.front_stride == 4
    assert cfg.latent_cache.clips_per_uuid == 3


def test_latent_cache_config_can_be_replaced() -> None:
    from ray_wan.configs.default import LatentCacheConfig, TrainConfig

    cfg = replace(
        TrainConfig(),
        latent_cache=replace(LatentCacheConfig(), use_latent_cache=True),
    )

    assert cfg.latent_cache.use_latent_cache is True


def test_stage_a41_latent_cache_config_is_registered() -> None:
    from ray_wan.training.train_ray import CONFIGS

    cfg = CONFIGS["stage_a41_latent_cache_vdrop"]

    assert cfg.latent_cache.use_latent_cache is True
    assert cfg.latent_cache.latent_cache_root is not None
    assert cfg.latent_cache.latent_cache_root.name == "latent_t41_stride4_v1"
    assert cfg.data.clip_length == 41
    assert cfg.model.view_dropout_active_targets == 3
