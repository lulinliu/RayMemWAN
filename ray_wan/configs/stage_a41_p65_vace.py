from __future__ import annotations

from dataclasses import replace

from ray_wan.configs.stage_a41_p61_vace import STAGE_A41_P61_VACE_1P3B_CONFIG, STAGE_A41_P61_VACE_CONFIG


STAGE_A41_P65_VACE_CONFIG = replace(
    STAGE_A41_P61_VACE_CONFIG,
    run=replace(STAGE_A41_P61_VACE_CONFIG.run, train_log_name="train_log_p65.jsonl"),
)

STAGE_A41_P65_VACE_1P3B_CONFIG = replace(
    STAGE_A41_P61_VACE_1P3B_CONFIG,
    run=replace(STAGE_A41_P61_VACE_1P3B_CONFIG.run, train_log_name="train_log_p65_1p3b.jsonl"),
)

# Inherit P6.3's stable defaults: gates open enough at init, geo projection
# stronger than P6.2. P6.5 is an additive change to the *condition input*, not
# to the model's geometry-attention internals — the design assumption is that
# a geometry-correct condition is a stronger lever than tuning the embedding
# pathway again. So we keep the same gate/temperature defaults as P6.3.
P65_GRAPH_GATE_INIT_BIAS = -1.4
P65_GEO_HEAD_DIM = 16
P65_GEO_PROJECTION_TEMPERATURE = 4.0

# Target views with meaningful front-warp coverage. From the dry-run:
#   cross_left  ~29% pixel visibility
#   cross_right ~29%
#   rear_left, rear_right, rear_tele all 0% (no overlap with front)
# For rear views we fall back to P6.3-style reactive=front so we don't poison
# them with all-black warped images.
P65_WARP_TARGET_VIEW_IDS = (1, 2)
