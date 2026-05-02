# Ray_WAN P6.3 — Strong-Geometry-2 Experiment Log (2026-05-01)

## Motivation

P6.2 step_500 inference produced clean driving-prior video but did not produce the
correct target-camera viewpoints (looked like Wan/VACE chase-camera continuation,
not the rig's cross_left / cross_right / rear cameras).

The user designed a 4-mode geometry ablation to determine, before changing the
architecture again, **whether geometry conditioning is actually being used** by
the trained P6.2 weights — and how that situation evolves between step_500 and
step_1000.

## Source ablation jobs (P6.2)

Both ran the parallel 4-mode ablation script
`ray_wan/scripts/inference_p62_geometry_ablation.py` with seed 20260430,
40 denoising steps, guide_scale 3.5, shared_noise_alpha 0.5, single uuid.

| job   | checkpoint           | output dir                                                               | state    | elapsed |
|-------|----------------------|--------------------------------------------------------------------------|----------|---------|
| 121148| `120929/step_00000500` | `outputs/inference_p62_geometry_ablation_parallel_121148/`               | COMPLETED 0:0 | 00:42:33 |
| 121175| `120929/step_00001000` | `outputs/inference_p62_geometry_ablation_parallel_step1000_run120929/`   | COMPLETED 0:0 | 00:42:31 |

Each holds 4 mode subdirs (`mode_correct/correct/`,
`mode_zero_geometry/zero_geometry/`, `mode_front_geometry/front_geometry/`,
`mode_swap_rear_cross_left/swap_rear_cross_left/`) with
`pred_view_{1..5}.mp4`, `comparison_grid.mp4`, and
`geometry_debug_records.json` (400 records each = 40 steps × CFG-cond + CFG-uncond × 5 target views).

## Aggregated metrics

### Target pose modulation norm

`target_pose_mod_norm` (Frobenius norm of the per-batch AdaLN modulation
contributed by `target_pose_mlp + target_view_mod_embed`).

| step    | mode                  | min   | mean  | max   |
|---------|-----------------------|-------|-------|-------|
| step_500  | correct                | 2.954 | 3.020 | 3.100 |
| step_500  | zero_geometry          | 2.657 | 2.690 | 2.754 |
| step_500  | front_geometry         | 2.766 | 2.766 | 2.766 |
| step_500  | swap_rear_cross_left   | 2.954 | 3.049 | 3.100 |
| step_1000 | correct                | 3.759 | 3.828 | 3.901 |
| step_1000 | zero_geometry          | 3.292 | 3.328 | 3.393 |
| step_1000 | front_geometry         | 3.444 | 3.444 | 3.444 |
| step_1000 | swap_rear_cross_left   | 3.788 | 3.857 | 3.901 |

Observations:
- ALIVE: pose modulation norm is well above the "alive" threshold (1.0) at both steps.
- GROWING: +27 % from step_500 → step_1000 (3.020 → 3.828 in correct mode).
- correct ≈ swap_rear_cross_left (3.020 vs 3.049): swapping the rear target's
  pose with the cross_left target only changes the *direction* of the per-target
  pose vector, not its magnitude. Per-frame range under correct is only ±2.5 %
  around the mean — time-pooling in `_target_pose_modulation` collapses
  per-frame ego-motion variation almost completely.
- front_geometry has zero spread (min == mean == max) because all 5 targets
  receive the same front-camera pose.

### Graph-memory gate (g_sem, g_dense) per cross-view block

Across all 4 modes, both steps, and all 6 cross-view blocks (b4, b9, b14, b19,
b24, b29), the gates are essentially **stuck at sigmoid(-2)≈0.119**:

```
b4:0.119(0.119) b9:0.119(0.119) b14:0.118(0.118) b19:0.119(0.119) b24:0.119(0.119) b29:0.119(0.119)
```

Maximum observed deviation is 0.001 (block 14 dropped from 0.119 to 0.118).
This is **far below** the 0.02 "moving" threshold — the gate either has not
learned anything yet, or its movements are below the bf16 quantization grain
(nearest representable values around 0.119 are 0.117 and 0.121).

### graph_delta_to_target_ratio per cross-view block

mean / max per block, averaged over the 400 ablation records:

| step    | mode                  | b4               | b9               | b14              | b19              | b24              | b29              |
|---------|-----------------------|------------------|------------------|------------------|------------------|------------------|------------------|
| step_500  | correct              | 0.0519/0.0584   | 0.0427/0.0536   | 0.0438/0.0583   | 0.0361/0.0414   | 0.0477/0.0536   | 0.0218/0.0452   |
| step_500  | zero_geometry        | 0.0526/0.0599   | 0.0432/0.0557   | 0.0445/0.0607   | 0.0363/0.0420   | 0.0479/0.0552   | 0.0218/0.0461   |
| step_500  | front_geometry       | 0.0521/0.0556   | 0.0430/0.0506   | 0.0442/0.0543   | 0.0360/0.0396   | 0.0486/0.0511   | 0.0223/0.0463   |
| step_500  | swap_rear_cross_left | 0.0521/0.0584   | 0.0429/0.0536   | 0.0443/0.0583   | 0.0364/0.0414   | 0.0483/0.0536   | 0.0215/0.0452   |
| step_1000 | correct              | 0.0523/0.0579   | 0.0436/0.0535   | 0.0437/0.0582   | 0.0364/0.0417   | 0.0466/0.0519   | 0.0221/0.0459   |
| step_1000 | zero_geometry        | 0.0528/0.0583   | 0.0438/0.0541   | 0.0437/0.0592   | 0.0362/0.0419   | 0.0464/0.0529   | 0.0221/0.0468   |
| step_1000 | front_geometry       | 0.0527/0.0557   | 0.0442/0.0523   | 0.0442/0.0555   | 0.0362/0.0397   | 0.0472/0.0515   | 0.0226/0.0475   |
| step_1000 | swap_rear_cross_left | 0.0525/0.0579   | 0.0439/0.0535   | 0.0442/0.0582   | 0.0367/0.0417   | 0.0470/0.0519   | 0.0219/0.0459   |

Key observation: the delta-to-target ratio is **essentially identical across all
4 geometry modes** at every block (e.g. block 4 step_500: 0.0519, 0.0526,
0.0521, 0.0521 → spread ≈ 0.0007 ≈ 1.3 %). Graph memory is contributing ~5 % of
the target hidden norm at the first cross-view block, but its contribution does
not change when we lie about geometry. The geometry-aware SDPA branch is
ingesting Plücker / relative-pose / temporal-offset features but they are being
saturated by `tanh(x/8)` and the small `geo_logit_scale` (≤4) — they don't move
the attention pattern enough to differentiate modes.

### Frame-level pixel L1 vs `correct` mode

Mean L1 (0..255) over frames {0, T/2, T-1} of each `pred_view_v.mp4`:

```
=== step_500 ===                              === step_1000 ===
view  vs_zero  vs_front  vs_swap              view  vs_zero  vs_front  vs_swap
1     17.2     37.1      0.0                  1     13.4     32.1      0.0
2     32.4     48.4      0.0                  2     28.0     34.4      0.0
3     24.9     45.7      0.0                  3     31.6     46.6      0.0
4     28.4     48.5      0.0                  4     49.8     39.5      0.0
5     15.7     46.8      37.5                 5     19.6     40.6      36.2
```

- `swap_rear_cross_left` only swaps view 5's geometry, so views 1–4 are
  byte-identical to `correct` (L1 = 0.0). View 5 changes by ~37 L1, confirming
  the pose modulation **does** affect the rear prediction when its target pose
  is replaced by cross_left's pose.
- `front_geometry` (all targets get front camera's pose / Plücker) produces the
  largest divergence (32–48 L1, ~13–19 % of pixel range). Geometry is having a
  measurable effect on output — but the result is still a Wan-style driving
  video, not the actual rig camera.
- `zero_geometry` (Plücker zero, relative-pose zero, target-pose zero)
  diverges 13–50 L1 — confirming the model uses both Plücker embedding and
  pose modulation.

## Diagnosis (ultra-think)

The ablation tells us three concrete things, in order of evidential strength:

1. **The graph-memory gates are frozen at init.** No movement across 1000
   steps. This is the strongest signal — the path most directly responsible for
   "let neighbor views inform target view" is contributing the same amount it
   did at step 0. → Justifies raising the gate's init bias so the path is
   already producing measurable signal at step 0.

2. **The geometry attention branch is mode-blind.** The attention pattern over
   condition memory is the same regardless of whether we feed correct, swapped,
   front, or zero geometry. The geometry features go in but get squashed by
   `tanh(x/8)` and a small learned scale. → Justifies a stronger raw geometry
   signal: cut projection_temperature in half (8 → 4), doubling the pre-tanh
   geometry magnitude.

3. **The other two paths are *alive* but weak.**
   - Pose modulation has norm 3 → 3.8 (alive, growing 27 %), with per-frame
     spread only ±2.5 % (time-pooling crushes ego-motion frame variation).
   - The front-VACE reactive channel does dominate, but `front_geometry` mode
     still produces 32–48 L1 differences from `correct`, which means front prior
     is *not* fully overriding — geometry has measurable effect.
   - These are **P6.4 candidates** if P6.3 is not enough, but ablation does not
     mandate them now (per the brief's strict per-metric thresholds).

## P6.3 design

P6.3 is a **purely additive** layer on top of P6.2. P3 / P4 / P6.1 / P6.2
source files are not modified. P6.3 introduces:

| intervention | change | metric that justifies it |
|--------------|--------|--------------------------|
| (ii) gate init | `init_bias = -2.0 → -1.4`, sigmoid 0.119 → 0.20 | gates frozen ≤0.001 across 500→1000 |
| (iii) geo proj | `geo_projection_temperature = 8.0 → 4.0` (clamp upper unchanged at 4.0) | delta-to-target ratio identical across all 4 geometry modes |

Not enabled (P6.4 candidates):
- (i) Per-frame target-pose modulation. Pose mod is alive (norm 3.8) and
  growing (+27 %); per-frame variance is small (±2.5 %) but the strict
  threshold "alive: > 1.0 OR not growing" is not triggered.
- (iv) Sigma-conditional attenuation of the front VACE reactive mask. Frame L1
  shows correct vs front_geometry differs by 32–48 (~13–19 %), so front prior
  is not exclusively dominating; the brief's "correct ≈ front_geometry"
  trigger is not met.

LR cap held: `new_module_lr=1e-5`, `lora_lr=1e-5`, `grad_clip=0.5`,
`flow_shift=3.0`, `warmup_steps=500`. Earlier `3e-5` runs blew up at step ~20.

## P6.3 file inventory

- `ray_wan/configs/stage_a41_p63_vace.py`
- `ray_wan/models/ray_wan_dit_p63_vace.py`
- `ray_wan/training/forward_ray_p63.py`
- `ray_wan/training/train_ray_p63.py`
- `ray_wan/training/checkpoint_p63.py`
- `ray_wan/inference/teacher_p63.py`
- `ray_wan/scripts/inference_p63_smoke.py`
- `slurm/stage_a41_p63_vace_1p3b_lcache_2gpu_smoke.sbatch`
- `slurm/stage_a41_p63_vace_1p3b_lcache_2gpu_5k_w500.sbatch`
- `slurm/stage_a41_p63_vace_1p3b_lcache_2gpu_20k_w500.sbatch`
- `tests/test_p63_training.py`
- `tests/test_p63_inference.py`

## Smoke result

| job   | name                    | nodes | gpus       | steps | state    | elapsed   |
|-------|-------------------------|-------|------------|-------|----------|-----------|
| 121375| raywan-p63-1p3b-smoke2g | 1     | 2 × H200   | 200   | COMPLETED 0:0 | 00:20:16 |

Output: `outputs/stage_a41_p63_vace_1p3b_lcache_2g_smoke_121375/`
Checkpoints saved at step_00000050 / 100 / 150 / 200.
`nonfinite_grad_rank*.jsonl` files do **not** exist → no non-finite gradients
across the 200-step run.

Train log spot checks (`train_log_p63_1p3b.jsonl`):

```
step=1   target_view=1 loss=0.426 grad_norm=10.06 sigma_mean=0.24
step=2   target_view=2 loss=0.248 grad_norm=4.59  sigma_mean=0.61
step=3   target_view=3 loss=0.259 grad_norm=12.56 sigma_mean=0.64
…
step=196 target_view=1 loss=0.100 grad_norm=1.31  sigma_mean=0.63
step=197 target_view=2 loss=0.252 grad_norm=15.75 sigma_mean=0.98
step=198 target_view=3 loss=0.193 grad_norm=2.02  sigma_mean=0.94
step=199 target_view=4 loss=0.103 grad_norm=1.17  sigma_mean=0.50
step=200 target_view=5 loss=0.073 grad_norm=0.84  sigma_mean=0.87
```

Loss is decreasing (mean roughly 0.4 → 0.15 over 200 steps with σ-dependent
noise), grad norms are finite throughout (clipped to 0.5 by the trainer), and
the view cycle 1→2→3→4→5 is exercised. P6.3 trains stably at the same
`new_module_lr=lora_lr=1e-5`, `grad_clip=0.5`, `flow_shift=3.0` settings as
P6.2's stable runs.

## Final job submissions

| job   | name                  | nodes | gpus     | steps  | output dir |
|-------|-----------------------|-------|----------|--------|------------|
| 121503| raywan-p63-1p3b-2g-5k  | 1    | 2 × H200 | 5 000  | `outputs/stage_a41_p63_vace_1p3b_lcache_2g_5k_w500_adamw_shift3_lr1e5_lora1e5_gc05_121503/` |
| 121504| raywan-p63-1p3b-2g-20k | 1    | 2 × H200 | 20 000 | `outputs/stage_a41_p63_vace_1p3b_lcache_2g_20k_w500_adamw_shift3_lr1e5_lora1e5_gc05_121504/` |

Both submitted with: `new_module_lr=1e-5`, `lora_lr=1e-5`, `grad_clip=0.5`,
`flow_shift=3.0`, `warmup_steps=500`, `save_every=500`,
`graph_gate_init_bias=-1.4`, `geo_projection_temperature=4.0`,
`geo_head_dim=16`, `rear_loss_weight=0.5`,
`front_condition_noise_prob=0.05`, `neighbor_condition_noise_prob=0.3`,
`semantic_queries=64`. Both currently `PD (Priority)` in `def` partition.

## Prediction

The two enabled interventions target the **two routes by which a target view
should differ from the front anchor**: (a) graph memory raised gate
(sigmoid 0.119 → 0.20) means by step ~500 the cross_view delta should be
~70 % larger than P6.2's, giving neighbor-view information a real chance to
shape detail in cross_left/cross_right and to propagate through the
autoregressive graph into rear_left/rear_right/rear; (b) halving the geometry
projection temperature (8 → 4) doubles the pre-tanh signal magnitude in the
geometry-aware SDPA, so swapping or zeroing target geometry should now produce
a meaningfully different attention distribution rather than the
mode-indistinguishable ~0.052 delta-to-target ratio observed in P6.2. **For
multi-view consistency**: front-VACE reactive anchoring (inherited from P6.2
unchanged) plus per-target pose modulation (alive at norm ~3.8 in P6.2) plus
the now-stronger graph memory should keep all five generated views grounded in
the same scene content while differentiating viewpoint. **For temporal
consistency**: the time-window relative-pose features (3-frame window) and
correlated shared/private noise (`shared_noise_alpha=0.5`) keep frame-to-frame
target latents close even as the geometry-aware attention gets stronger.

If P6.3 still does not break the front-prior dominance, the next iteration
(P6.4) is already justified: enable (i) per-frame target-pose modulation
(remove the time-pooling mean in `_target_pose_modulation`) and/or
(iv) sigma-conditional attenuation of the front-VACE reactive mask
(`mask *= clamp(sigma/0.3, 0, 1)`) so geometry-aware paths can claim detail
at low noise.

## P6.3 ablation result on step_3500 (job 122716)

P6.3 5k run (121503) at step_3500 (75% trained); 4-mode geometry ablation,
same uuid + seed (20260430), num_steps=40, guide_scale=3.5 as P6.2 ablations.

### Pose modulation norm

| step                  | correct        | zero  | front | swap  |
|-----------------------|----------------|-------|-------|-------|
| P6.2 step_500          | 3.02           | 2.69  | 2.77  | 3.05  |
| P6.2 step_1000         | 3.83           | 3.33  | 3.44  | 3.86  |
| **P6.3 step_3500**    | **4.60**       | 4.04  | 4.20  | 4.59  |

→ pose modulation continues to grow (+22 % from P6.2 step_1000); intervention (i)
not needed.

### Gates (g_sem / g_dense), per cross-view block

| step                  | gates              | comment |
|-----------------------|--------------------|---------|
| P6.2 step_500/1000     | 0.119 (init -2.0)  | frozen at init |
| **P6.3 step_3500**    | **0.197 (init -1.4)** | **moved by < 0.001 from new init** — still frozen |

→ Intervention (ii) raised the operating point mechanically (0.119 → 0.197),
but the gate's *trainable* part still hasn't moved. Graph memory contributes
more, but it's because we forced the bias up — not because the model learned to
use it.

### graph_delta_to_target_ratio (block 4 mean / max)

| step                  | correct       | zero          | front         | swap          | mode spread |
|-----------------------|---------------|---------------|---------------|---------------|-------------|
| P6.2 step_500          | 0.0519/0.0584 | 0.0526/0.0599 | 0.0521/0.0556 | 0.0521/0.0584 | 1.3 % |
| P6.2 step_1000         | 0.0523/0.0579 | 0.0528/0.0583 | 0.0527/0.0557 | 0.0525/0.0579 | 0.9 % |
| **P6.3 step_3500**    | **0.0790/0.0875** | **0.0794/0.0869** | **0.0796/0.0843** | **0.0783/0.0843** | **1.7 %** |

→ Delta magnitude scaled +52 % (matches the 0.197/0.119 = 1.66 gate-ratio
prediction), but **the spread between geometry modes did not improve**.
Geometry SDPA is still mode-blind. Intervention (iii) (geo temperature 8 → 4)
did not achieve mode discrimination.

### Frame L1 vs `correct` mode (mean over frames {0,T/2,T-1}, 0..255)

| step       | view | vs_zero | vs_front | vs_swap |
|------------|------|---------|----------|---------|
| P6.2 step_1000 | 1 | 13.4 | 32.1 | 0.0  |
| P6.2 step_1000 | 5 | 19.6 | 40.6 | 36.2 |
| **P6.3 step_3500** | 1 | 19.5 | **41.5** | 0.0  |
| **P6.3 step_3500** | 5 | 14.0 | 39.6 | **30.5** |

Decisive metric was view 5 vs_swap (only place geometry mismatch can affect
the rear prediction). P6.2 = 36.2; P6.3 = **30.5** — *smaller*, not larger.
Geometry no more discriminative than P6.2.

Visual: `outputs/inference_p63_geometry_ablation_parallel_step3500_run121503/visual_compare_p62_vs_p63.png`
(4 rows × 2 cols: P6.2/P6.3-correct/P6.3-swap/P6.3-front × view_1/view_5).

### Conclusion

**P6.3 partly works mechanically but does NOT solve the multi-view problem.**
- Gates are mechanically pushed higher (0.119 → 0.197) so graph memory
  contributes ~50 % more delta — but this is a forced-bias effect, not
  learning. The trainable part of the gate has not moved.
- Geometry SDPA is still mode-blind. Halving the projection temperature 8 → 4
  was not sufficient — the attention pattern still does not respond to
  swapped/zero/front geometry.
- Decisive view 5 vs_swap L1 went *down* (36.2 → 30.5), the opposite of what
  P6.3 was supposed to do.

This confirms the diagnosis from the user's earlier message: cross-attn
embedding-style geometry conditioning (Plücker + pose features) is too weak.
The model's MSE objective allows it to ignore geometry and produce a generic
driving video, because that has comparable loss to a "geometrically correct
but wrong content" output.

### Next: P6.5 plan (recorded; do NOT submit without user authorization)

P6.4 (per-frame pose mod, sigma-conditional front mask) is *not* worth
attempting — both are still embedding-style conditioning, just stronger
versions of P6.3. The decisive failure mode (mode-blind attention) requires a
different inductive bias.

P6.5 is a different architecture: **make geometry a pixel-space input rather
than an embedding**. Specifically:
1. Use the existing cached DepthCrafter (`data_ft/by_uuid/<uuid>/depthcrafter_cache/fullseq_h_384_w_672/front_depth.pt`,
   8131/8299 UUID coverage) for front-view depth.
2. Forward-warp `front RGB` into each target view's image plane using
   `depth + K_front + E_front + K_target + E_target`. Result is a geometry-
   correct but partially-occluded image of what the target camera should see.
3. Replace the P6.2/P6.3 VACE reactive channel content from
   `front_latent` with `warped_front_to_target_latent` (encoded by the same
   Wan VAE). The VACE mask becomes the visibility mask (0 in occluded
   regions, 1 in visible regions).
4. The model's task changes from "generate target view from pose embedding"
   to "inpaint occluded pixels in a geometry-correct warped image". Geometry
   is *guaranteed* to be used because it defines the input pixels.
5. Cross_left / cross_right benefit most (large overlap with front 120° wide
   view); rear views still rely on graph memory + temporal extrapolation.

Optional add: cycle consistency loss (L1 on
`reverse_warp(predicted_target) ≈ front` in the front-visible overlap),
weight 0.1, deferred until P6.5_v1 is validated.

LR cap unchanged: `new_module_lr=lora_lr=1e-5`, `grad_clip=0.5`.

## Loop end (P6.3 ablation phase)

Loop terminated cleanly after P6.3 ablation analysis on 2026-05-01. P6.3
training jobs (5k 121503, 20k 121504) continue running but are no longer
expected to deliver multi-view consistency without P6.5 changes.

---

# P6.5 — Depth-Warp Conditioning (started 2026-05-01)

## Motivation

P6.3 ablation proved geometry conditioning via Plücker + pose embeddings is
mode-blind: even at step_3500, swapping/zeroing/replacing target geometry did
not produce different attention patterns and barely changed video output.
P6.5 stops asking the model to learn geometry and instead **provides a
geometry-correct image as the condition** by warping the front view into each
target view via depth + extrinsics. The model's task downgrades from "render
new view from pose embedding" to "inpaint occluded pixels in a geometrically
correct warped image".

## Sanity check on 1 clip (pre-production)

Used DepthCrafter cache (already exists for 8131/8299 UUIDs at
`data_ft/by_uuid/<uuid>/depthcrafter_cache/fullseq_h_384_w_672/front_depth.pt`)
+ existing latent cache `K`/`E` to forward-warp front into target views.

Verified 2 SE(3) conventions; only `T_front_to_target = inv(E[target]) @ E[front]`
(with `E` = camera-to-rig) gives a low warp-vs-GT L1 in the visible region:

| convention | view 1 (cross_left) | view 2 (cross_right) |
|------------|----------------------|------------------------|
| `inv(E[target]) @ E[front]` (correct) | vis=21.8% **L1=22.0** | vis=21.1% **L1=25.3** |
| `E[target] @ inv(E[front])` (wrong)   | vis=34.0% L1=32.9 | vis=44.9% L1=37.4 |

Outputs in `outputs/p65_sanity_check_clip0/`:
- `00_front_input.png`, `01_front_depth_vis.png`
- `diag_view_{1,2}_E_is_camera_to_rig.png` — 5-pane: FRONT | WARPED | GT | OVERLAY | |WARP-GT|
- `gpu_3x3_splat_view1_t20.png` — 3x3 splat upgrade (vis 21.8% → 29.8%, L1 22.0 → 21.4)

Conclusion: **alignment correct, depth scale OK** (DepthCrafter values are
roughly metric, median 15.5 m). Forward splat coverage stays around 30 %
because the holes are real disocclusions / out-of-FOV regions — not single-
pixel sparsity. Visibility mask handles this in training (model knows where
condition is reliable vs. where it must inpaint).

## Production sidecar — 10-clip dry run (job 122941, 1 H200)

`ray_wan/scripts/build_p65_warp_sidecar.py` + `slurm/build_p65_warp_sidecar.sbatch`,
`splat_radius=1` (3x3).

Each `clip_<id>_p65.pt` contains:

| key | shape | dtype | meaning |
|-----|-------|-------|---------|
| `warped_target_latents` | (5, 16, 11, 60, 104) | bfloat16 | Wan-VAE encoded warped front→target RGB per target view 1..5 |
| `warped_target_visibility` | (5, 1, 11, 60, 104) | float16 | latent-resolution visibility (bilinear-downsample then per-Wan-temporal-chunk max) |
| `warped_target_visibility_pixel_pct` | (5,) | float32 | mean pixel-level visibility per target |
| `splat_radius`, `depth_source`, `target_view_ids`, `uuid`, `clip_id`, `p65_sidecar_version` | scalars | — | metadata |

Manifest: `outputs/p65_sidecar_dryrun_10clip.jsonl` (10 entries):

```
mean elapsed_sec ≈ 8.0 (range 7.5–14.2; first clip is slow due to VAE/depth load)
mean size_mb ≈ 11.13 per clip
vis_pct per target = [29.5, 28.5, 0.0, 0.0, 0.0] %  (cross_left, cross_right, rear*3)
```

Shape verification (loaded `clip_000000_p65.pt`):

```
warped_target_latents[0] shape (16, 11, 60, 104) IDENTICAL to z_all[1] (cross_left GT)
→ temporally aligned: same 11 latent frames from same Wan-VAE compression of same 41 RGB frames
→ spatially aligned: 8x downsample of 480x832 RGB shared with existing latent cache
→ channel aligned: Wan VAE 16 channels
→ dtype aligned: bfloat16
warped_target_visibility[0] shape (1, 11, 60, 104) — latent-aligned
warped[0] value range: [-2.98, 2.86] ≈ comparable scale to GT z_all[1] [-3.20, 3.95]
```

**Extrapolation to full dataset:**

| metric | value |
|--------|-------|
| total clips (8131 UUIDs × 3 clips/UUID) | 24,393 |
| serial cost (8.0 s/clip) | ~54 h on 1 H200 |
| total disk (24,393 × 11.13 MB) | ~270 GB |
| baseline existing latent cache | 307 GB |
| roughly doubles disk usage of latent cache | yes |

**GO/NO-GO**: GO. Per-clip cost 8 s < 15 s threshold. Total disk 270 GB < 1 TB threshold.

## Full-dataset sidecar — array job 122971 (8 shards × H200, --time 8h)

User authorized full-dataset submission immediately after dry-run results.
Submitted as `slurm/build_p65_warp_sidecar_array.sbatch` with `--array=0-7`,
each shard taking every 8th UUID (`--uuid-stride 8 --uuid-offset
$SLURM_ARRAY_TASK_ID`).

Per-shard expected: 8131/8 ≈ 1016 UUIDs × 3 clips × 8 s ≈ 6.8 h (under 8 h
limit). Total wallclock with 8 GPUs in parallel ≈ 7 h.

Per-shard manifests: `outputs/p65_sidecar_manifest_122971/shard_<0..7>.jsonl`.
Per-shard logs: `logs/build_p65_warp_sidecar_array_122971_<0..7>.{out,err}`.

The script is resumable — if interrupted, re-running skips clips whose
sidecar already exists.

## Next (after sidecar build completes)

P6.5 model code (CPU work, can start in parallel with sidecar build):

```
ray_wan/configs/stage_a41_p65_vace.py
ray_wan/data/p65_warp_dataset.py        # joins existing cache + p65 sidecar
ray_wan/models/ray_wan_dit_p65_vace.py  # subclass P6.3, override build_vace_context
ray_wan/training/forward_ray_p65.py
ray_wan/training/train_ray_p65.py
ray_wan/training/checkpoint_p65.py
ray_wan/inference/teacher_p65.py
ray_wan/scripts/inference_p65_smoke.py
slurm/stage_a41_p65_vace_1p3b_lcache_2gpu_{smoke,5k_w500,20k_w500}.sbatch
tests/test_p65_warping.py, tests/test_p65_training.py, tests/test_p65_inference.py
```

Core model change: in `RayWanDiTP65VACE.build_vace_context`, for the target
stream and target_view ∈ {1, 2}, set `reactive[target_stream] =
warped_target_latent` and `mask[target_stream] = warped_target_visibility`.
For target_view ∈ {3, 4, 5} (rear views with 0% front overlap), the warp is
all-zero and the visibility mask is also all-zero, so the VACE context for
those targets effectively contributes nothing through the reactive channel —
the model falls back on graph memory + pose modulation as in P6.3.

## P6.5 sidecar + model status (in-progress, 2026-05-01)

### Sidecar build (job array 122971)

8 shards × H200, --time 8h each, started ~12:30 local. As of latest check
(~1h elapsed): **3,067 / 24,393 clips = 12.5 %, 0 failures**.

Per-shard health:

```
shard 0  (dgx066, 1h elapsed)  ~470 clips
shard 1  (dgx015,   58m)        ~430 clips
shard 2  (dgx076,   58m)        ~410 clips
shard 3  (dgx076,   58m)        ~400 clips
shard 4  (dgx077,   52m)        ~340 clips
shard 5  (dgx006,   51m)        ~330 clips
shard 6  (dgx006,   51m)        ~330 clips
shard 7  (dgx077,   51m)        ~360 clips
```

Steady-state ~6.5 s/clip. ETA for full dataset: ~6 h additional wall.

### Model code (complete, all tests green)

Added (purely additive — no P3/P4/P6.1/P6.2/P6.3 source modified):

| File | Purpose |
|------|---------|
| `ray_wan/configs/stage_a41_p65_vace.py` | constants: `P65_GRAPH_GATE_INIT_BIAS=-1.4`, `P65_GEO_PROJECTION_TEMPERATURE=4.0`, `P65_WARP_TARGET_VIEW_IDS=(1,2)` |
| `ray_wan/data/p65_warp_dataset.py` | `RayLatentCacheDatasetP65` subclass + `ray_latent_cache_collate_p65` |
| `ray_wan/models/ray_wan_dit_p65_vace.py` | `RayWanDiTP65VACE(RayWanDiTP63VACE)` — overrides `build_vace_context` to feed warped latent + visibility |
| `ray_wan/training/forward_ray_p65.py` | `training_step_ray_p65` — slices `warped_target_latents[batch, slot, ...]` for the chosen target_view |
| `ray_wan/training/train_ray_p65.py` | trainer entrypoint mirroring P6.3, swaps in P6.5 dataset/model/checkpoint |
| `ray_wan/training/checkpoint_p65.py` | writes `p65_lora.pt` + `shared_modules.pt` |
| `slurm/stage_a41_p65_vace_1p3b_lcache_2gpu_smoke.sbatch` | 50 steps, save_every 50, 30 min budget |
| `slurm/stage_a41_p65_vace_1p3b_lcache_2gpu_5k_w500.sbatch` | 5 000 steps, lr 1e-5 |
| `slurm/stage_a41_p65_vace_1p3b_lcache_2gpu_20k_w500.sbatch` | 20 000 steps, lr 1e-5 |
| `tests/test_p65_warping.py` | 4 tests: SE3 round-trip, identity warp, translation shift, output shapes |
| `tests/test_p65_training.py` | 6 tests: VACE context layout, zero-vis fallback, training step (cross_left + rear with zero vis), checkpoint format, no P6.3 mutation |

### Test results

```
tests/test_p65_warping.py + tests/test_p65_training.py  → 10 passed
tests/test_p62_*.py + tests/test_p63_*.py               → 17 passed (no regression)
```

### Summary

P6.5 implementation complete; gate-blocked on sidecar build (~6 h ETA). Will
submit P6.5 smoke (50 steps, 30 min) once sidecar reaches a UUID set that
covers the dataset's full distribution. Smoke success → submit 5k + 20k.
LR cap kept at 1e-5 / 1e-5; same as P6.3 stable defaults.

---

# P6.5 v1 — Final Status (2026-05-01, autonomous loop delivered)

P6.5 was extended to v1 because v0 alone has 0% rear-view warp coverage
(physically: front camera looking forward cannot see what's behind ego at the
same time). v1 adds a second *temporal-lookback* warp source per rear view:
because the car is driving forward, the area now BEHIND ego at frame t was IN
FRONT of ego at some earlier frame t' = t - K_view. Per-target offsets are
fixed at K = (0, 0, 4, 4, 6) for (cross_l, cross_r, rear_l, rear_r, rear_tele).

## Pipeline summary

```
Sidecar v0 (same-time warp, all 5 targets)
  job 122971 (8 H200 shards × 8h)
  24,383 / 24,393 clips OK, 0 fails
  cross_left/cross_right ~28-30% pixel visibility
  rear_left/rear_right/rear_tele 0% (expected)

Sidecar v1 (temporal-lookback warp, only fills slots 2,3,4 — rear)
  job 123547 (8 H200 shards × ~3.5h)
  24,388 / 24,393 clips OK, 0 fails
  rear_left/rear_right/rear_tele ~10-25% per clip (varies with ego speed)

Dataset visibility-max merge (in p65_warp_dataset.py)
  use_adj = (vis_v1 > vis_v0)
  merged_warped = where(use_adj, warped_v1, warped_v0)
  merged_vis    = max(vis_v0, vis_v1)
  → cross slots use v0, rear slots use v1, no model code change

Tests: 32/32 green (P6.2: 7 + P6.3: 10 + P6.5 v0: 10 + P6.5 v1: 4 + P6.5 warping: 1)

Smoke 123791 → FAILED at step 1 with KeyError on warped_target_latents
  ROOT CAUSE: train_ray_p65 was using build_dataloader (stock collate which
  strips warped_target_latents) instead of build_dataloader_p65.
  FIX: explicit build_dataloader_p65 wired in.
Smoke 123858 (after fix) → COMPLETED 0:0 in 7m15s
  - loss: 0.71 → 0.20 over 50 steps
  - 0 nonfinite_grad_rank*.jsonl
  - grad_norm: 4-44 mean, all finite (clipped to 0.5)
  - warp_visibility_mean per target view (logged in metrics):
      target=1 cross_left:  0.27-0.30
      target=2 cross_right: 0.27-0.30
      target=3 rear_left:   0.17-0.18
      target=4 rear_right:  0.18
      target=5 rear_tele:   0.07 (low but > 0; some clips have low ego speed)
  - step_time_sec ~5.78s — same as P6.3, no regression
```

## Final training jobs

### Round 1 — 124183 + 124184 (FAILED at step 30)

```
Smoke (123858) used --restrict-to-existing-sidecars; smoke OK.
5k (124183) and 20k (124184) sbatch did NOT have that flag.
Dataset hit one of the 10 clips without a v0 sidecar:
  cache/latent_t41_stride4_v1/per_uuid/d2a2eb90-975e-4f43-b100-698585fddf2f/clip_000001_p65.pt missing
  → FileNotFoundError → DDP rank 0 crashed → rank 1 hung on broadcast → SIGABRT
Both jobs reported ~30 logged steps (ran for 4-5 min before hitting the bad clip).
0 nonfinite_grad files — this was a system error, not training instability.
```

Fix: added `--restrict-to-existing-sidecars` to 5k + 20k sbatch (mirrors smoke).

### Round 2 — 125727 + 125728 (currently queued)

| job | name | nodes | gpus | steps | output dir |
|-----|------|-------|------|-------|------------|
| **125727** | raywan-p65-1p3b-2g-5k  | 1 | 2 × H200 | 5 000 | `outputs/stage_a41_p65_vace_1p3b_lcache_2g_5k_w500_..._125727/` |
| **125728** | raywan-p65-1p3b-2g-20k | 1 | 2 × H200 | 20 000 | `outputs/stage_a41_p65_vace_1p3b_lcache_2g_20k_w500_..._125728/` |

Both submitted with REQUIRE_P65ADJ_SIDECAR=1, `--require-p65adj-sidecar`,
and `--restrict-to-existing-sidecars` so the dataset only iterates over
clips that have BOTH a v0 (`clip_<id>_p65.pt`) and v1 (`clip_<id>_p65adj.pt`)
sidecar on disk. Effective dataset size ≈ 24,378 clips (out of 24,393
expected — 15 dropped due to one or the other missing).

LR / grad clip / warmup all locked at P6.3 stable values:
`new_module_lr=1e-5, lora_lr=1e-5, grad_clip=0.5, flow_shift=3.0, warmup=500`.

## Prediction (why P6.5 v1 should give correct multi-view + temporal consistency)

Cross views (target = 1, 2): the same-time depth-warp from v0 sidecar provides
~30 % geometry-correct pixels in the target view's reactive channel; the
target-stream backbone now has a sharp signal at those tokens that DIRECTLY
encodes the cross_left / cross_right viewpoint, eliminating the P6.2/P6.3
failure mode where reactive=front made the model output front-look-alike video.
The remaining ~70 % is inpainting under VACE prior, which Wan2.1-VACE is well
suited for (it was pretrained on video inpainting tasks).

Rear views (target = 3, 4, 5): the temporal-lookback warp from v1 sidecar
provides 10–25 % geometry-correct pixels per clip — meaningfully > 0 and
sourced from genuine ego-shifted front frames, so the reactive channel now
contains real rear-direction content rather than VAE-encoded black. This is
the lower bound; if it's not enough, two natural follow-ups exist (P6.5 v2):
(a) add a second adjacent slot per rear view with a different K offset to
catch low-ego-speed clips, or (b) run DepthCrafter on cross_left/cross_right
videos and add a third warp source for rear views.

Temporal consistency: visibility-max merge is per-token static within a clip
(same merge result regardless of denoising step), so the reactive condition
varies smoothly across the 11 latent frames. The same-time and temporal-
lookback warps are both produced from temporally-coherent DepthCrafter depth
(DepthCrafter is video-optimized for temporal stability), so frame-to-frame
warping artifacts are minimal.

This is the first P6.x version where ALL FIVE target views have non-trivial
geometry-correct reactive content. If results don't match the user's
motivation, the next iteration is structural (auxiliary cycle-consistency
loss in `forward_ray_p65.py` or running depth on more views), not parameter
tuning.

## Loop end

P6.5 v1 final-deliverable loop terminated cleanly on 2026-05-01.
Both 5k (124183) and 20k (124184) training jobs queued. No further wakeups.

---

## P6.3 step_5000 ablation (job 122993, COMPLETED 0:0 in 43 min)

P6.3 5k training run (121503) finished cleanly; ran the same 4-mode
geometry ablation on the final checkpoint. Same uuid + seed (20260430), 40
denoising steps, guide_scale 3.5 — directly comparable to step_500 / step_1000
/ step_3500.

### 4-timepoint comparison

Pose modulation norm (correct mode):

| step | pose_mod_norm (mean) | Δ vs prev |
|------|----------------------|------------|
| P6.2 step_500   | 3.02 | — |
| P6.2 step_1000  | 3.83 | +0.81 |
| P6.3 step_3500  | 4.60 | +0.77 (over 2500 steps, mostly from new gate init) |
| **P6.3 step_5000** | **4.59** | **−0.01 (FROZEN)** |

Gate state (g_sem, all blocks):

| step | gate value | comment |
|------|-----------|---------|
| P6.2 step_500/1000  | 0.119 | sigmoid(-2.0), frozen at init |
| P6.3 step_3500/5000 | 0.197 | sigmoid(-1.4), frozen at new init — **trainable part still hasn't moved** |

graph_delta_to_target_ratio @ block 4:

| step | correct | zero | front | swap | spread |
|------|---------|------|-------|------|--------|
| P6.2 step_1000  | 0.0523 | 0.0528 | 0.0527 | 0.0525 | 0.9 % |
| P6.3 step_3500  | 0.0790 | 0.0794 | 0.0796 | 0.0783 | 1.7 % |
| **P6.3 step_5000** | **0.0793** | **0.0796** | **0.0799** | **0.0786** | **1.6 %** |

→ delta magnitude jumped 0.052 → 0.079 (+52 %) at step_3500 from raised gate
init; over the next 1500 steps it moved +0.0003. Mode spread stayed ~1.6 %
(still mode-blind).

Frame L1 vs `correct` mode (mean over frames {0, T/2, T-1}):

| step | view 1 vs_front | view 5 vs_swap (decisive) |
|------|-----------------|----------------------------|
| P6.2 step_500   | 37.1 | 37.5 |
| P6.2 step_1000  | 32.1 | 36.2 |
| P6.3 step_3500  | 41.5 | 30.5 |
| **P6.3 step_5000** | **40.1** | **30.7** |

### Conclusion

**P6.3 has plateaued. No qualitative geometry-discrimination improvement
between step_3500 and step_5000.** The forced gate-init change (intervention
ii) gave a one-shot mechanical boost but the gate's trainable weights still
have not learned to move, and the geometry SDPA branch (intervention iii)
still cannot distinguish swapped/zero/front geometry from correct.

This confirms the diagnosis from the previous section: cross-attn embedding-
style geometry conditioning is fundamentally too weak — the model's MSE
objective allows it to ignore geometry. **P6.5 (depth-warp condition) is
the right path** — it doesn't ask the model to learn geometry, it provides
geometry-aligned pixels as input.

### Visual

Labeled 4-row × 4-col grid (rows: 4 timepoints × cols: 4 target views,
mid-frame each, dark label bar top-left of each cell):

`outputs/inference_p63_geometry_ablation_parallel_step5000_run121503/labeled_compare_p62_500_p62_1000_p63_3500_p63_5000.png`

Rows top→bottom: P6.2 step_500, P6.2 step_1000, P6.3 step_3500, P6.3 step_5000.
Cols left→right: pred_view_1 (cross_left), pred_view_2 (cross_right),
pred_view_3 (rear_left), pred_view_5 (rear_tele).

If the 4 rows look qualitatively similar within each column → confirms the
metric story: training longer doesn't unlock the camera-pose lever.

## P6.5 sidecar progress checkpoint

At step_5000-ablation log time (~13:40 local):

| metric | value |
|--------|-------|
| 122971 array status | 8/8 shards RUNNING (~1h 8min – 1h 18min elapsed) |
| total clips done | **4,038 / 24,393 = 16.6 %** |
| failures | **0** |
| current rate | ~50 clips/min across 8 shards |
| ETA | ~6 hours additional wall |

Once sidecar covers ≥ a UUID set the smoke loader hits, P6.5 smoke (job
spec ready in `slurm/stage_a41_p65_vace_1p3b_lcache_2gpu_smoke.sbatch`) will
be submitted by a later loop iteration.


## P6.5 v1 training monitor checkpoint (2026-05-02 13:59 CDT)

Verification routine run from
`/scratch/project/prj-02-phai-lab/lulin/longtail/Ray_WAN`.

| job | sacct state | squeue state | elapsed | note |
|-----|-------------|--------------|---------|------|
| 125727 | PENDING | PD / Priority | 00:00:00 | P6.5 v1 5k, not started yet |
| 125728 | PENDING | PD / Priority | 00:00:00 | P6.5 v1 20k, not started yet |

Because neither job has started, no fresh output directories, P6.5 train
JSONL logs, stderr files, or `nonfinite_grad*` markers exist yet for
125727/125728. Current action: wait for scheduling; rerun the same monitor
routine after either job transitions to RUNNING.

## RayWAN queue start estimate checkpoint (2026-05-02 17:01 CDT)

`squeue --start` reported the following estimated start times for the active
RayWAN pending jobs. Times are Slurm/cluster local time (CDT) and may move as
backfill and priority change.

| job | name | nodes | estimated start | note |
|-----|------|-------|-----------------|------|
| 125875 | raywan-p65-1g-5k | 1 | 2026-05-02 19:27:00 | scheduled node hint: dgx049 |
| 125727 | raywan-p65-1p3b-2g-5k | 1 | 2026-05-02 19:37:58 | scheduled node hint: dgx021 |
| 125768 | raywan-p65-overfit-cl | 1 | 2026-05-03 19:04:47 | `SCHEDNODES=(null)` |
| 125769 | raywan-p65-overfit-cr | 1 | 2026-05-03 19:04:47 | `SCHEDNODES=(null)` |
| 125770 | raywan-p65-overfit-cb | 1 | 2026-05-03 19:04:47 | `SCHEDNODES=(null)` |
| 125876 | raywan-p65-1g-20k | 1 | 2026-05-03 19:04:47 | `SCHEDNODES=(null)` |
| 125877 | raywan-p65-1g-of-cl | 1 | 2026-05-03 19:04:47 | `SCHEDNODES=(null)` |
| 125878 | raywan-p65-1g-of-cr | 1 | 2026-05-03 19:04:47 | `SCHEDNODES=(null)` |
| 125879 | raywan-p65-1g-of-cb | 1 | 2026-05-03 19:04:47 | `SCHEDNODES=(null)` |
| 125813 | raywan-p65-2n1g-5k | 2 | 2026-05-03 20:19:18 | `SCHEDNODES=(null)` |
| 125814 | raywan-p65-2n1g-20k | 2 | 2026-05-03 20:19:18 | `SCHEDNODES=(null)` |
| 125815 | raywan-p65-2n1g-of-cl | 2 | 2026-05-03 20:19:18 | `SCHEDNODES=(null)` |
| 125816 | raywan-p65-2n1g-of-cr | 2 | 2026-05-03 20:19:18 | `SCHEDNODES=(null)` |
| 125817 | raywan-p65-2n1g-of-cb | 2 | 2026-05-03 20:19:18 | `SCHEDNODES=(null)` |

## RayWAN priority diagnosis checkpoint (2026-05-02 17:20 CDT)

Current RayWAN pending jobs are waiting for `Reason=Priority`, not a script
error. Representative `sprio` decomposition for job 125727:

| component | value |
|-----------|-------|
| total priority | 2595 |
| QOS | 2400 |
| fairshare | 152 |
| age | 41 |
| jobsize | 3 |
| site | 0 |

`sshare -u zzh021015_tamu.edu -l` shows the effective fairshare is currently
low:

| scope | fairshare / LevelFS |
|-------|---------------------|
| account `prj-02-phai-lab` | FairShare 0.196118 |
| user `zzh021015_tamu.edu` | FairShare 0.015152, LevelFS 1.105335 |

There are ~95 pending `def` jobs with priority higher than 2595, and ~71 of
those are immediately blocked for `Reason=Priority`. Around the RayWAN
priority band, jobs ahead include multiple 1-3 node jobs at priority
2601-3186. Conclusion: queue delay is mainly scheduler priority/fairshare and
resource packing, not a RayWAN job bug. 1-GPU RayWAN jobs are more likely to
backfill earlier than 2-GPU or 2-node jobs.

Scheduler config snapshot:

| setting | value |
|---------|-------|
| `PriorityType` | `priority/multifactor` |
| `SchedulerType` | `sched/backfill` |
| `PriorityWeightFairShare` | 10000 |
| `PriorityWeightQOS` | 3000 |
| `PriorityWeightAge` | 2000 |
| `PriorityWeightJobSize` | 500 |
| `PriorityDecayHalfLife` | 7 days |
| `PriorityMaxAge` | 7 days |

Allowed QOS for `zzh021015_tamu.edu` under `prj-02-phai-lab`:
`high, low, scavenger, standard` (`top` exists on the cluster but is not in
the user's allowed QOS set). `high` is already the best available QOS.

Important packing issue found: P6.5 sbatch files do not set `--mem`, and this
cluster's `def` partition has `DefMemPerNode=UNLIMITED`. As a result, pending
RayWAN jobs request effectively the full node memory:

| job shape | current requested memory |
|-----------|--------------------------|
| 1 node / 1 GPU | `mem=1857527M` |
| 1 node / 2 GPU | `mem=1857527M` |
| 2 node / 1 GPU per node | `mem=3715054M` total |

Completed smoke/failed setup runs only showed ~15-17 GB CPU RSS in the Python
step, so future sbatch files should set an explicit conservative CPU memory
request (for example `--mem=128G` or `--mem=256G`) to improve backfill/resource
packing. This does not affect H200 GPU memory.

## P6.5 v1 five-job supervisor checkpoint (2026-05-02 14:47 CDT)

The active P6.5 v1 queue now includes the two production runs plus three
diagnostic overfit probes. All five sbatch files were checked against the
submitted job names and default arguments.

| job | type | target_view | max_items | steps | diagnostic meaning | expected output dir |
|-----|------|-------------|-----------|-------|--------------------|---------------------|
| 125727 | full 5k training | 1..5 cycle | full sidecar-filtered set (~24,378 clips) | 5,000 | Main production 5k | `outputs/stage_a41_p65_vace_1p3b_lcache_2g_5k_w500_adamw_shift3_lr1e5_lora1e5_gc05_125727/` |
| 125728 | full 20k training | 1..5 cycle | full sidecar-filtered set (~24,378 clips) | 20,000 | Main production 20k | `outputs/stage_a41_p65_vace_1p3b_lcache_2g_20k_w500_adamw_shift3_lr1e5_lora1e5_gc05_125728/` |
| 125768 | overfit cross_left | 1 only | 8 clips | 3,000 | Can P6.5 eat the cross_left ~30% warp signal? | `outputs/stage_a41_p65_overfit_cross_left_125768/` |
| 125769 | overfit cross_right | 2 only | 8 clips | 3,000 | Mirror probe: confirms cross_right also works | `outputs/stage_a41_p65_overfit_cross_right_125769/` |
| 125770 | overfit cross_both | 1,2 alternating | 16 clips | 3,000 | Can both cross views converge together? | `outputs/stage_a41_p65_overfit_cross_both_125770/` |

Queue snapshot:

| job | sacct state | squeue state | elapsed | timelimit | reason | current finding |
|-----|-------------|--------------|---------|-----------|--------|-----------------|
| 125727 | PENDING | PD | 00:00:00 | 10:00:00 | Priority | Not started; no log/output dir yet |
| 125728 | PENDING | PD | 00:00:00 | 2-00:00:00 | Priority | Not started; no log/output dir yet |
| 125768 | PENDING | PD | 00:00:00 | 06:00:00 | Priority | Not started; no log/output dir yet |
| 125769 | PENDING | PD | 00:00:00 | 06:00:00 | Priority | Not started; no log/output dir yet |
| 125770 | PENDING | PD | 00:00:00 | 06:00:00 | Priority | Not started; no log/output dir yet |

Supervision checklist once any job transitions to RUNNING:

- Confirm the matching stdout/stderr files appear under `logs/*_<job>.out`
  and `logs/*_<job>.err`.
- Confirm the output dir appears and `train_log_p65_1p3b.jsonl` begins
  advancing.
- Watch for `nonfinite_grad_rank*.jsonl`; any such file is a red-alert
  instability marker.
- For 125768/125769/125770, inspect loss over the first few hundred steps:
  the intended diagnostic signal is fast overfit collapse on the tiny 8/16
  clip set. A high/noisy plateau would mean P6.5 is still not consuming the
  cross-view warp signal.
- For 125727/125728, spot-check early rows for finite `loss`, finite
  `grad_norm`, nonzero `warp_visibility_mean`, and target-view cycling 1..5.

Operational monitor:

- Script: `slurm/monitor_p65_v1_jobs.sh`
- Log: `logs/p65_v1_job_monitor_20260502_125727_125728_125768_125769_125770.log`
- PID file: `logs/p65_v1_job_monitor_20260502_125727_125728_125768_125769_125770.pid`
- Cadence: every 10 minutes until all five jobs leave live Slurm states.

## P6.5 v1 2n1g duplicate queue (2026-05-02 14:59 CDT)

Per user request, submitted a second copy of the same five P6.5 v1 jobs using
2 nodes × 1 H200 per node. The original 1 node × 2 H200 jobs
(125727/125728/125768/125769/125770) were not cancelled.

Command-line sbatch overrides used for all five duplicate jobs:
`--nodes=2 --ntasks-per-node=1 --gres=gpu:H200:1 --cpus-per-task=8`.
Total GPU count remains 2; the difference is cross-node DDP rather than
same-node 2-GPU DDP.

| new job | duplicate of | name | nodes | gpus | target_view | max_items | steps | state at submit | start prediction |
|---------|--------------|------|-------|------|-------------|-----------|-------|-----------------|------------------|
| 125813 | 125727 | raywan-p65-2n1g-5k | 2 | 1 × H200 per node = 2 total | 1..5 cycle | full sidecar-filtered set | 5,000 | PENDING / Priority | 2026-05-03 20:19:18 CDT |
| 125814 | 125728 | raywan-p65-2n1g-20k | 2 | 1 × H200 per node = 2 total | 1..5 cycle | full sidecar-filtered set | 20,000 | PENDING / Priority | 2026-05-03 20:19:18 CDT |
| 125815 | 125768 | raywan-p65-2n1g-of-cl | 2 | 1 × H200 per node = 2 total | 1 only | 8 clips | 3,000 | PENDING / Priority | 2026-05-03 20:19:18 CDT |
| 125816 | 125769 | raywan-p65-2n1g-of-cr | 2 | 1 × H200 per node = 2 total | 2 only | 8 clips | 3,000 | PENDING / Priority | 2026-05-03 20:19:18 CDT |
| 125817 | 125770 | raywan-p65-2n1g-of-cb | 2 | 1 × H200 per node = 2 total | 1,2 alternating | 16 clips | 3,000 | PENDING / Priority | 2026-05-03 20:19:18 CDT |

Pre-submit `sbatch --test-only` predicted ~2026-05-04 11:06 CDT on
`dgx[039,054]`; after actual submission, `squeue --start` settled to
2026-05-03 20:19:18 CDT for all five 2n1g jobs, but without locked nodes yet.

Note: the stdout/stderr file names include `2n1g`, but the underlying sbatch
scripts still generate training output dirs with their original `2g` prefix and
the new job ID suffix. Use the job ID suffix as the source of truth.

2n1g operational monitor:

- Script: `slurm/monitor_p65_v1_2n1g_jobs.sh`
- Log: `logs/p65_v1_2n1g_job_monitor_20260502_125813_125814_125815_125816_125817.log`
- PID file: `logs/p65_v1_2n1g_job_monitor_20260502_125813_125814_125815_125816_125817.pid`
- Cadence: every 10 minutes until all five 2n1g jobs leave live Slurm states.

## P6.5 v1 1g duplicate queue (2026-05-02 15:43 CDT)

Per user request, submitted a third copy of the same five P6.5 v1 jobs using
1 node × 1 H200 total. The previous 1n2g and 2n1g queues were not cancelled.

Command-line sbatch overrides used for all five single-GPU duplicate jobs:
`--nodes=1 --ntasks-per-node=1 --gres=gpu:H200:1 --cpus-per-task=8`.
This runs world_size=1 (no DDP all-reduce), so it is mainly a scheduling
fallback / diagnostic lane rather than a throughput-improving lane.

| new job | duplicate of | name | nodes | gpus | target_view | max_items | steps | state at submit | start prediction |
|---------|--------------|------|-------|------|-------------|-----------|-------|-----------------|------------------|
| 125875 | 125727 | raywan-p65-1g-5k | 1 | 1 × H200 total | 1..5 cycle | full sidecar-filtered set | 5,000 | PENDING / Priority | 2026-05-03 19:04:47 CDT |
| 125876 | 125728 | raywan-p65-1g-20k | 1 | 1 × H200 total | 1..5 cycle | full sidecar-filtered set | 20,000 | PENDING / Priority | 2026-05-03 19:04:47 CDT |
| 125877 | 125768 | raywan-p65-1g-of-cl | 1 | 1 × H200 total | 1 only | 8 clips | 3,000 | PENDING / Priority | 2026-05-03 19:04:47 CDT |
| 125878 | 125769 | raywan-p65-1g-of-cr | 1 | 1 × H200 total | 2 only | 8 clips | 3,000 | PENDING / Priority | 2026-05-03 19:04:47 CDT |
| 125879 | 125770 | raywan-p65-1g-of-cb | 1 | 1 × H200 total | 1,2 alternating | 16 clips | 3,000 | PENDING / Priority | 2026-05-03 19:04:47 CDT |

Pre-submit `sbatch --test-only` predicted ~2026-05-04 16:48 CDT on `dgx047`;
after actual submission, `squeue --start` settled to 2026-05-03 19:04:47 CDT
for all five single-GPU jobs, but without locked nodes yet.

Note: stdout/stderr file names include `1g`, but the underlying sbatch scripts
still generate training output dirs with their original `2g` prefix and the
new job ID suffix. Use the job ID suffix as the source of truth.

1g operational monitor:

- Script: `slurm/monitor_p65_v1_1g_jobs.sh`
- Log: `logs/p65_v1_1g_job_monitor_20260502_125875_125876_125877_125878_125879.log`
- PID file: `logs/p65_v1_1g_job_monitor_20260502_125875_125876_125877_125878_125879.pid`
- Cadence: every 10 minutes until all five 1g jobs leave live Slurm states.

## P6.5 v1 submitted-job memory optimization (2026-05-02 17:28 CDT)

Checked all submitted `zzh021015_tamu.edu` R/PD jobs. Almost all pending jobs
without explicit `--mem` were requesting full DGX node memory because
`DefMemPerNode=UNLIMITED` on the partition. Running job 116044 was not
modified.

Safe change applied only to pending RayWAN P6.5 jobs, because recent P6.5
smoke/setup runs showed Python-step CPU RSS around 15-17 GB while the jobs
were requesting 1.85 TB per node.

Command applied in-place via `scontrol update ... MinMemoryNode=262144`:

| jobs | before | after |
|------|--------|-------|
| 125727/125728 | `mem=1857527M,node=1` | `mem=256G,node=1` |
| 125768/125769/125770 | `mem=1857527M,node=1` | `mem=256G,node=1` |
| 125875/125876/125877/125878/125879 | `mem=1857527M,node=1` | `mem=256G,node=1` |
| 125813/125814/125815/125816/125817 | `mem=3715054M,node=2` | `mem=512G,node=2` |

No `scancel` or resubmit was used, so accumulated age priority was preserved.
After update, `squeue --start` gave early locked-node estimates for:

| job | estimated start |
|-----|-----------------|
| 125768 | 2026-05-03 00:42:20 CDT on dgx071 |
| 125877 | 2026-05-03 00:52:00 CDT on dgx049 |

Other P6.5 jobs remained priority-gated around 2026-05-03 19:04/20:19 CDT.

Future P6.5 sbatch files were also updated to include `#SBATCH --mem=256G`:
the P6.5 smoke, 5k, 20k, three overfit scripts, and P6.5 sidecar builder
scripts. Non-RayWAN pending jobs were inspected but not changed because there
was not enough task-specific CPU-memory evidence to guarantee no impact.
