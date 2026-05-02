from __future__ import annotations

from dataclasses import replace

from ray_wan.configs.default import DataConfig, RunConfig, TrainConfig


STAGE_B_CONFIG = replace(
    TrainConfig(),
    data=replace(DataConfig(), clip_length=81),
    run=replace(RunConfig(), stage_b_steps=5_000),
)
