from __future__ import annotations

from dataclasses import replace

from ray_wan.configs.stage_a41_p3 import STAGE_A41_P3_CONFIG


STAGE_A41_P3_WAN21_CONFIG = replace(
    STAGE_A41_P3_CONFIG,
    run=replace(STAGE_A41_P3_CONFIG.run, train_log_name="train_log_p3_wan21.jsonl"),
)
