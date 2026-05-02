from __future__ import annotations

from dataclasses import replace

from ray_wan.configs.stage_a41_p61_vace import STAGE_A41_P61_VACE_1P3B_CONFIG, STAGE_A41_P61_VACE_CONFIG


STAGE_A41_P63_VACE_CONFIG = replace(
    STAGE_A41_P61_VACE_CONFIG,
    run=replace(STAGE_A41_P61_VACE_CONFIG.run, train_log_name="train_log_p63.jsonl"),
)

STAGE_A41_P63_VACE_1P3B_CONFIG = replace(
    STAGE_A41_P61_VACE_1P3B_CONFIG,
    run=replace(STAGE_A41_P61_VACE_1P3B_CONFIG.run, train_log_name="train_log_p63_1p3b.jsonl"),
)

# P6.3 raises the graph-memory gate init bias from P6.2's -2.0 (sigmoid 0.119)
# to -1.4 (sigmoid 0.20). The step_500 -> step_1000 ablation showed P6.2 gates
# frozen within bf16 quantization (Δ < 0.001 vs threshold 0.02), so the path
# was contributing the same amount it did at init. Raising init bias gives
# graph memory a measurable contribution from step 0.
P63_GRAPH_GATE_INIT_BIAS = -1.4

# Same as P6.2.
P63_GEO_HEAD_DIM = 16

# P6.3 halves the geometry-feature pre-tanh temperature from P6.2's 8.0 to 4.0.
# The ablation showed graph_delta_to_target_ratio was identical (≈0.052) across
# correct / zero / front / swap geometry modes, i.e. the geometry SDPA branch
# was not differentiating modes — geometry features were being saturated by
# tanh(x/8) before they could move attention. Halving the temperature doubles
# the pre-tanh signal magnitude.
P63_GEO_PROJECTION_TEMPERATURE = 4.0
