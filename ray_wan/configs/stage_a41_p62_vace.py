from __future__ import annotations

from dataclasses import replace

from ray_wan.configs.stage_a41_p61_vace import STAGE_A41_P61_VACE_1P3B_CONFIG, STAGE_A41_P61_VACE_CONFIG


STAGE_A41_P62_VACE_CONFIG = replace(
    STAGE_A41_P61_VACE_CONFIG,
    run=replace(STAGE_A41_P61_VACE_CONFIG.run, train_log_name="train_log_p62.jsonl"),
)

STAGE_A41_P62_VACE_1P3B_CONFIG = replace(
    STAGE_A41_P61_VACE_1P3B_CONFIG,
    run=replace(STAGE_A41_P61_VACE_1P3B_CONFIG.run, train_log_name="train_log_p62_1p3b.jsonl"),
)

P62_GRAPH_GATE_INIT_BIAS = -2.0
P62_GEO_HEAD_DIM = 16
