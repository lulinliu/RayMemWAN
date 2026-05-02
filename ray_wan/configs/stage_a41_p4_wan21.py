from __future__ import annotations

from dataclasses import replace

from ray_wan.configs.stage_a41_p4 import STAGE_A41_P4_CONFIG


STAGE_A41_P4_WAN21_CONFIG = replace(
    STAGE_A41_P4_CONFIG,
    run=replace(STAGE_A41_P4_CONFIG.run, train_log_name="train_log_p4_wan21.jsonl"),
)
