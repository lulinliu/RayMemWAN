# Ray_WAN P1 → P6.5 Design Evolution Summary

Date: 2026-05-01

This document compresses the design history and observed failures of every Ray_WAN
training family that has been tried. For each version it lists:

- **Goal / what changed**
- **Architecture (one paragraph)**
- **Evidence** (training run paths, ablation paths, key visual artifacts)
- **What was wrong with it + the diagnosed reason**

The end goal is unchanged across all versions: given a synchronized front-view video,
generate the five missing rig-camera videos (cross_left, cross_right, rear_left,
rear_right, rear_tele) at the same timestamps, with both **multi-view** consistency
(same scene seen from different cameras) and **temporal** consistency.

---

## Quick lineage

```
P1/V1  → flat 6-stream baseline, view dropout
   │
P2/V2  → tweak loss / scheduling on the same 6-stream backbone
   │
P3     → 4-stream camera-conditioned (1 source front + 3 random target views), Wan2.1-I2V backbone
   │
P4     → P3 + per-frame T_anchor_front trajectory conditioning (motion-aware)
   │
P5     → switch backbone to Wan2.1-VACE; multi-target then graph-conditioned
   │
P6     → 4-stream VACE graph (front + 2 adjacent + 1 target) — too memory heavy
   │
P6.1   → 2-stream VACE backbone + 3-slot external condition bank + graph memory attention
   │
P6.2   → "strong geometry": target stream's reactive VACE channel = front, geometry-aware SDPA,
         pose modulation in AdaLN, raised graph-gate init
   │
P6.3   → P6.2 + raise graph gate init bias, halve geometry SDPA temperature
   │
P6.5   → swap embedding-style geometry for pixel-space geometry: forward-warp front into target
         view using DepthCrafter depth + rig calib, feed warped latent + visibility mask
         into the VACE reactive channel
```

P6.4 was deferred (per-frame pose modulation, sigma-conditional front mask attenuation)
because the P6.3 ablation showed both proposed P6.4 changes were *still* embedding-style
and would not fix the root cause.

---

## P1 / V1 — Wan2.2-I2V-A14B + 6-stream NVS + view dropout

### Goal (per `docs/DESIGN.md`)
Front-conditioned multi-view NVS for a 6-camera driving rig. Given a complete
front-view video, generate the same-time-same-scene videos for the other 5
cameras. **Not** future prediction. **Not** image-to-video.

### Architecture (`docs/DESIGN.md`)

**Backbone:** Wan2.2-I2V-A14B (MoE, 2 × 14B experts, low/high noise split at
σ_boundary=0.9). Trained with LoRA only — frozen backbone + ~205 M trainable.

**Stream layout (V1.0):**
```
6 streams (one per rig camera), all denoised together
front (view 0): clean, σ=0, t=0, loss=0  ← native I2V image cond path
view 1..5: noisy targets, single-σ flow matching
```
Front condition uses Wan I2V's native 36-channel input:
```
ch[0:16]   = noisy latent x
ch[16:20]  = mask (4 channels, marks anchor frames)
ch[20:36]  = image_cond_latent (VAE encode of conditioning video)
```
Front view fills all 81 frames as the image-cond latent, mask=1 throughout.

**Cross-view attention:** 4 blocks @ dim=2048 / heads=16, gated init (small std
gaussian + learnable scalar gate, init 0). Builds on a **6-edge rig adjacency
graph** so each view only attends to its neighbors.

**Camera conditioning:** Plücker rays computed in *vehicle frame*, time-invariant
(rationale: front video already carries all temporal info). Token-level adders:
- `PluckerMLP(plucker)` → added to hidden
- `CamIDEmbed(view_id)` → added to hidden

**Loss:** Single-σ masked flow matching. All 5 target views share one σ per step
(the "single-σ" choice — vs BEV_WAN's per-view σ).

**View dropout (V1.1):** at training time, randomly drop k of the 5 target views
(k uniform over a configurable range). Forces the model to predict missing
views from any subset of others. Comes with a "num_active_targets" param;
view-parallel training always uses 5 (cannot drop in that mode per the assert
in [forward_ray.py:263](ray_wan/training/forward_ray.py#L263)).

### Evidence
Training runs:
- `outputs/stage_a0_*view_dropout_standard_*` (1 / 2 / 6 GPU smokes)
- `outputs/stage_a0_*svt_recompute*` (memory variants)
- `outputs/stage_a41_*view_dropout_standard*` and
  `outputs/stage_a41_2gpu_view_dropout_standard_node_broadcast_*`
  (the 41-frame production runs)

### Problem & reason
- **Memory:** 6 full streams at 41 frames × 480p latent didn't fit ergonomically
  on 1 H200 even with LoRA-only training; needed 2-/6-GPU view-parallel
  sharding before any conditioning experiments could even start.
- **Time-invariant Plücker (the silent killer):** rays computed once per clip
  in vehicle frame, broadcast across `LATENT_TIME=21`. With ego motion ignored,
  the cross-view attention bias `attn_mask = -alpha * line_distance(q_ray,
  k_ray)` collapsed to "what would the geometry look like if the car never
  moved". For any clip with non-trivial driving motion, the cross-time
  cross-view geometry — exactly the signal a multi-view model needs — was
  silently broken.
- **No per-stream camera identity beyond an ID:** plain ID embedding was a soft
  hint, not a constraint. The model could learn to treat the 6 streams as
  interchangeable channels (worked for static scenes, failed otherwise).
- **Cross-view attention zero-init + Plücker zero-init:** the diag10 ablation
  in BEV_WAN showed cross-view attention contributed only +3.6% over a no-CVA
  baseline. Same pathology transferred to V1.

→ Decision: keep the backbone, but redesign conditioning + stream layout. **P3
becomes the first redesign that breaks V1's stream contract.**

---

## P2 / V2 — V1 + SVT activation recompute, scheduler tuning

### Goal
Make V1 actually fit memory budget with full-bf16 attention so we can do real
training runs. Try sigma-shift / sample-shift sweeps, SVT (Sparse Video
Transformer) recompute style activation checkpointing.

### Architecture
Same as V1, but:
- Activation recompute on cross-view attention layers (saves ≈ 20-30 % of peak
  memory at the cost of ~10 % step time)
- Sigma-shift sweeps (5.0 was Wan default; tried 3.0 / 7.0 / 10.0)
- Larger global batch (`stage_a49_32gpu_*`)

### Evidence
- `outputs/stage_a49_1gpu_svt_recompute*`, `stage_a49_1gpu_svt_recompute_sdpa_*`
- `outputs/stage_a49_2node_2gpu_*sdpa*`, `stage_a49_32gpu_12h_sdpa_*`

### Problem & reason
V2 fixed memory but **did not address the V1 conditioning gap**. Time-invariant
Plücker, ID-only stream identity, no per-frame ego motion — all unchanged. The
loss decreased a bit faster (better memory budget allowed bigger batches), but
the same "interchangeable channel" prior remained. Cross-view-attention
contribution stayed weak.

→ Decision: stop scaling V1/V2; the problem is the *conditioning*, not the
recompute strategy. P3 is born.

---

## P3 — 4-stream camera-conditioned, Wan2.1-I2V backbone

### Goal
Break V1's stream contract: stop denoising all 6 views simultaneously. Make
front a **fixed clean source**, sample exactly 3 target views as noisy streams.
Add per-stream camera conditioning so each stream knows *which* camera it is.

### Architecture (spec [`2026-04-29-ray-wan-p3-inference-design.md`](2026-04-29-ray-wan-p3-inference-design.md))

**Backbone:** switched to **Wan2.1-I2V** (low/high noise experts) — V1 used
Wan2.2-I2V-A14B; P3 found the simpler Wan2.1 family sufficient for the
conditioning experiment and easier to LoRA-tune.

**Stream layout (P3.0):**
```
stream 0: source front, clean latent, role=source, view_id=0, timestep=0
stream 1: target noisy latent, role=target, view_id=random target ∈ {0..5}
stream 2: target noisy latent, role=target, view_id=random target ∈ {0..5}
stream 3: target noisy latent, role=target, view_id=random target ∈ {0..5}
```
Three target views sampled **with replacement from all 6 cameras** — front
itself can appear as a generated target while existing as the clean source on
stream 0. Cross-view attention: complete bidirectional attention across the
4 active streams.

**Per-stream conditioning** (the key V1 → P3 change):
```python
hidden += PluckerMLP(plucker_for_stream_camera)
hidden += CamIDEmbed(global_view_id)        # 0..5, NOT local 0..3
hidden += RoleEmbed(source_or_target)       # 0 or 1
```
The role embedding distinguishes "I am the clean front condition" from "I am a
noisy target", which V1 lacked. Plücker still computed in **rig frame** (no ego
motion in P3 — that's P4's job).

**Inference contract:** canonical mode is exactly 3 targets. Source-front
preservation enforced at every denoising step:
```python
for sigma, sigma_next in schedule:
    z_streams[:, 0] = z_front  # force clean
    v_cond   = dit(z_streams, sigma, ...)
    v_uncond = dit(z_streams, sigma, null, ...)
    v = v_uncond + guide_scale * (v_cond - v_uncond)
    z_streams = z_streams + (sigma_next - sigma) * v
    z_streams[:, 0] = z_front  # force again
```

**Sigma policy:** if only low-noise expert trained, default `start_sigma=0.9`
(within training range); reserve `start_sigma=1.0` for runs that have both
experts.

### Evidence

Training:
- `outputs/stage_a41_p3_lcache_vanilla_2g_4k_w200_111601` (4 k step vanilla, 2-GPU)
- `outputs/stage_a41_p3_lcache_vanilla_32g_4k_w200_111600` (32-GPU rerun)
- `outputs/stage_a41_p3_lcache_b_2g_2k_w100_from900_118281` (high-expert resume from step 900)
- `outputs/stage_a41_p3_lcache_b_2g_900_w50_from900_118282`
- `outputs/stage_a41_p3_lcache_b_smoke_from_900_116754` (smoke)
- `outputs/stage_a41_p3_wan21_lcache_2g_smoke_*` (Wan2.1 backbone validation)

Inference:
- `outputs/inference_p3_smoke_110811`, `_110833`, `_116255`
- `outputs/inference_p3_frozen_high_base_900_118244`, `_118348`, `_118354`
- `outputs/inference_p3_frozen_high_base_900_firstframe_118461`

### Problem & reason
- **Plücker / cam_id / role still as token-level addends.** Same pathology as
  V1's PluckerMLP path — adders can be ignored by self-attention. At inference,
  swapping view IDs in the canonical 3-target mode produced barely-different
  outputs. (This is the *seed* of the mode-blind ablation pattern that recurs
  all the way to P6.3.)
- **No ego motion.** Plücker is computed from rig calibration only, so the
  model treats the rig as if the car never moves. For 2.5 s clips at highway
  speed (≈ 30 m/s), the front camera's anchor-frame translation can reach 75 m,
  making the static-rig assumption silently wrong.
- **3 noisy targets in parallel still memory-heavy.** Couldn't realistically
  scale beyond 2-GPU per node.
- **All-target mode (1 source + 5 targets) is OOD.** P3 trained on 4 streams,
  so generating all 5 in one pass at inference time changes the stream count
  the model has never seen. Workable but distribution-mismatched.

→ Two diagnoses: (a) need per-frame pose to capture ego motion → **P4**; (b)
need a different conditioning channel that cannot be ignored by attention →
**P5/VACE**. These are pursued in parallel.

---

## P4 — P3 + per-frame front-camera pose (single new tensor)

### Goal
Inject ego motion into P3 with **the smallest possible API surface**. Exactly
one new datum per clip:
```
T_anchor_front: (T_lat, 4, 4) SE(3)
    front camera's pose at each latent frame, in clip-anchor frame
    T_anchor_front[0] == I  by construction
```
The other 5 cameras' per-frame anchor-frame poses are derived by **one matrix
multiply** with rig calibration, never stored:
```
E_front_cam_i := se3_inverse(E_rig_front) @ E_rig_cam_i           # static, (6, 4, 4)
E_anchor_cam_i(t) := T_anchor_front(t) @ E_front_cam_i             # dynamic, (T_lat, 6, 4, 4)
```
**P4 is a conditioning upgrade only.** No new learnable modules. P3 checkpoints
warm-start P4 — `state_dict` is identical.

### Architecture (spec [`2026-04-29-ray-wan-p4-front-pose-design.md`](2026-04-29-ray-wan-p4-front-pose-design.md))

**Stream contract:** unchanged from P3 (1 source + 3 noisy targets).

**`compute_plucker_rays` becomes ndim-overloaded:**
- `E.ndim == 4` → legacy static rig path (P3 / V1 callers unchanged)
- `E.ndim == 5` → new dynamic path consuming `E_anchor_cam(t)` per latent
  frame; the previously hard-coded `LATENT_TIME=21` constant is removed from
  this path

**Plücker moment scaling (only numerical change in P4):**
At highway speeds + 2.5 s clip, the front-cam translation in anchor frame can
hit ~75 m. Plücker moments `cross(origin, dir)` then jump 25× vs. P3 (where
origin was just a 0.5–3 m rig offset). To keep `PluckerMLP` (init Normal(0,
0.02²)) numerically safe in bf16:
```python
PLUCKER_MOMENT_SCALE = 50.0  # meters
moment = cross(origin, dirs) / PLUCKER_MOMENT_SCALE
```

**Sidecar pipeline:** new file `clip_<id>_p4.pt` with **only** `T_anchor_front`.
- Egomotion @ 100 Hz (`labels/egomotion/<uuid>.egomotion.parquet`) → SLERP /
  linear-interpolate to latent center timestamps → compose with static rig →
  re-anchor at clip's t=0 → `T_anchor_front[0] = I` (force exact identity to
  absorb numerical drift).
- Latent-time mapping: `latent_idx=0` ↔ RGB[0]; `latent_idx=i` (i ≥ 1) ↔
  center of RGB[4i-3..4i] window. So 11 latent frames ↔ 41 RGB frames at
  stride 4.

**Phase-0 health check:** `inspect_p4_front_pose_health.py` verifies for every
UUID that `T_anchor_front[0] ≈ I` (residual < 1e-5), each rotation block is
orthogonal (residual < 1e-4), `front_translation_norm_p99 < 100 m`, and
frame-to-frame jump p99 < 5 m. Sets the recommended `PLUCKER_MOMENT_SCALE`
based on observed p99.

**Per-step health metrics in training log:**
```
front_translation_norm_mean, _max
front_rotation_angle_max  (SO(3) log magnitude)
training_method = "p4_front_pose_anchor"
```

### Why no time-alignment penalty?

An earlier sketch suggested adding `-beta * |t_q - t_k|` to the cross-view
attention bias. **Wrong for driving multi-view:** as the front camera moves,
the geometrically correct cross-view correspondence is *cross-time* — a static
world point slides through different camera frusta over the clip. Penalizing
time-mismatched matches would suppress exactly the most informative signal P4
unlocks. Bias formula stays as P3.

### Evidence
- Training: `outputs/stage_a41_p4_lcache_vanilla_2g_4k_w200_111891`,
  `stage_a41_p4_lcache_vanilla_2g_900_w50_111892`,
  `stage_a41_p4_lcache_b_2g_2k_w100_from900_118284`,
  `stage_a41_p4_lcache_b_2g_900_w50_from900_118285`
- Smokes: `outputs/stage_a41_p4_lcache_smoke_1g_repeat_*` (six iterations)
- Inference:
  - `outputs/inference_p4_after_1g_repeat_*`
  - `outputs/inference_p4_smoke_116353`
  - `outputs/inference_p4_frozen_high_base_900_*`
  - `outputs/inference_p4_frozen_high_base_900_firstframe_118462`

### Problem & reason
- **Ego-motion injection helped numerically** — `front_translation_norm_max`
  was non-zero, attention bias was now using true 3D ray distance, training
  metrics looked healthier than P3.
- **But the central problem persisted:** "different rig views look different
  from front." Per-frame ego motion fixed *cross-time* geometry inside the
  attention bias, but the conditioning channel into the model (Plücker as a
  token addend) was still soft. View-ID swapping ablations still gave nearly
  identical outputs.
- **Memory ceiling unchanged:** still 4 full streams; couldn't add richer
  conditioning without OOM.
- **Diagnosis upgraded:** the bottleneck isn't "do we know where the camera
  is" — it's "is the model *forced* to use that knowledge". Soft additive
  embeddings are insufficient. Need (a) a backbone with a native conditioning
  channel that can carry richer signal (→ Wan2.1-VACE has it), and (b) ideally
  fewer parallel target streams to free memory budget for the new condition.

→ This split into **P5 (VACE backbone, multi-target)** and then quickly **P5
graph (single target)** when 4 VACE streams turned out infeasible.

---

## P5 — VACE backbone (multi-target → graph)

### Goal
Switch to Wan2.1-VACE (which has a built-in conditioning channel) and reduce the
target-stream count from 3 to 1 to fit memory.

### Architecture
Two specs were written:
- [`2026-04-30-ray-wan-p5-vace-design.md`](2026-04-30-ray-wan-p5-vace-design.md)
  (multi-target VACE, K=3 noisy targets)
- [`2026-04-30-ray-wan-p5-graph-single-target-design.md`](2026-04-30-ray-wan-p5-graph-single-target-design.md)
  (graph-conditioned single-target — replaced the multi-target version)

The graph version: at training/inference time the model sees front + 1 target. Adjacent
views (e.g. for rear, the cross-views) feed in as **additional condition streams**.

### Evidence
- `outputs/stage_a41_p5_vace_lcache_*g_smoke_*` (multiple smoke runs at 1- and 2-GPU)

### Problem & reason
- Even single-target with several condition streams crashed at full batch on H200 —
  multi-target K=3 was 4 full streams (≈140 GB). Graph version with full condition
  streams was still 4 streams.
- → Need a 2-stream backbone with **external** memory for adjacent-view information,
  not full VACE streams.

---

## P6 — VACE Graph 4-stream

### Goal
Lock the graph to a fixed 4-stream layout for stable DDP shapes.

### Architecture (spec [`2026-04-30-ray-wan-p6-graph-single-target-design.md`](2026-04-30-ray-wan-p6-graph-single-target-design.md))
```
stream 0: front condition (always clean)
stream 1: adjacent condition A (PAD if not in graph)
stream 2: adjacent condition B (PAD if not in graph)
stream 3: target noisy
```
All four streams go through the full VACE backbone.

### Evidence
- `outputs/stage_a41_p6_vace_lcache_1g_smoke_118789`,
  `stage_a41_p6_vace_lcache_2g_smoke_118788`

### Problem & reason
- Memory: 4 full VACE streams at 41 frames × 480 P latent overflowed H200 even at
  bs=1.
- → Need an architecture where adjacent views enter through a **smaller channel**
  than full VACE streams.

---

## P6.1 — 2-stream VACE + 3-slot external condition bank

### Goal
Cut backbone to 2 streams (front + target), add a **separate** condition bank for
adjacent views.

### Architecture (spec [`2026-04-30-ray-wan-p61-graph-autoregressive-single-target-vace.md`](2026-04-30-ray-wan-p61-graph-autoregressive-single-target-vace.md))
- Backbone: 2 streams (front + 1 target).
- Condition bank: 3 slots (front + up to 2 adjacent neighbors), patchified separately,
  pooled, and accessed via cross-attention from the target stream at fixed cross-view
  block indices.
- Per-target graph layout fixed:
  ```
  cross_left  → [front, PAD, PAD]
  cross_right → [front, PAD, PAD]
  rear_left   → [front, cross_left, PAD]
  rear_right  → [front, cross_right, PAD]
  rear        → [front, rear_left, rear_right]
  ```
- Geometry conditioning: per-token Plücker MLP + cam_id_embed + role_embed;
  per-frame relative-pose features into a graph-memory cross-attention path.
- Loss: target-stream only.

### Evidence
- Training: `outputs/stage_a41_p61_vace_1p3b_lcache_2g_5k_w500_*`,
  `stage_a41_p61_vace_1p3b_lcache_2g_20k_w500_*`
- Notable failure: `120451` (`lr3e5_lora1e5`) blew up at step 20 on non-finite gradient.
- Inference: `outputs/inference_p61_1p3b_5k_*`, `inference_p61_geometry_ablation_step1000_*`

### Problem & reason
- Memory finally fit. Loss decreased smoothly.
- But the ablation results foreshadowed P6.2/P6.3 problems: graph-memory gates were
  initialized at sigmoid(-4) ≈ 0.018 (essentially "off"), and stayed there. Geometry
  conditioning never measurably affected the attention pattern.
- Higher LR (3e-5) blew up at step 20 — gradient norm explosion. Settled on 1e-5.
- → Architecture worked, but **geometry signal was too weak**. P6.2 added "strong-geometry"
  to fix this.

---

## P6.2 — Strong-Geometry-1

### Goal
Make geometry impossible to ignore, in 4 ways simultaneously.

### Architecture (spec [`2026-04-30-ray-wan-p62-agent-guide.md`](2026-04-30-ray-wan-p62-agent-guide.md))
Inheritance: `RayWanDiTP62VACE(RayWanDiTP61VACE)`. Adds:

1. **Front in target's VACE reactive channel**
   `build_vace_context` puts the *clean* front latent into the target stream's
   reactive channel with mask=1. Target stream now sees front through the native
   VACE conditioning path, not just through external graph memory.

2. **GeometrySDPACrossAttention**
   Replaces P6.1's plain SDPA inside graph memory. Concatenates per-head Plücker /
   relative-pose / temporal-offset projections to Q and K with `tanh(x/8)` and a
   learned scale clamped to [0, 4].

3. **Larger graph-gate init bias**
   `-4.0 → -2.0` (sigmoid 0.018 → 0.119) so graph memory contributes from step 0.

4. **Target-pose AdaLN modulation**
   Pool `target_pose_features (B,T,6)` over time, project to AdaLN modulation, add
   to target stream's `e0`. Plus a `target_view_mod_embed` view-id embedding.

LR cap: `new_module_lr = lora_lr = 1e-5`, `grad_clip = 0.5`.

### Evidence

#### Training
- 5k: `outputs/stage_a41_p62_vace_1p3b_lcache_2g_5k_w500_adamw_shift3_lr1e5_lora1e5_gc05_120929/`
- 20k: `outputs/stage_a41_p62_vace_1p3b_lcache_2g_20k_w500_adamw_shift3_lr1e5_lora1e5_gc05_120930/`
- Failed run at `lr3e5`: blew up at step 20 (`120450`, `120451`)

#### Ablations (4-mode geometry counterfactual)

`outputs/inference_p62_geometry_ablation_parallel_121148/` (step_500)
`outputs/inference_p62_geometry_ablation_parallel_step1000_run120929/` (step_1000)

Critical metrics (block 4 of 6 cross-view blocks):

| step    | gate (g_sem≈g_dense) | graph_delta_to_target_ratio (correct/zero/front/swap) | spread |
|---------|-----------------------|--------------------------------------------------------|--------|
| step_500 | **0.119 (init, frozen)** | 0.0519 / 0.0526 / 0.0521 / 0.0521 | 1.3 % |
| step_1000 | **0.119 (frozen)**    | 0.0523 / 0.0528 / 0.0527 / 0.0525 | 0.9 % |

Frame-level L1 vs `correct` (mean over t={0,T/2,T-1}, 0..255):

| view | vs_zero | vs_front | vs_swap |
|------|---------|----------|---------|
| 1 (cross_left)  step_1000 | 13.4 | 32.1 | 0.0 |
| 5 (rear)        step_1000 | 19.6 | 40.6 | **36.2** |

#### Visual evidence
- `outputs/inference_p62_geometry_ablation_parallel_121148/mode_*/{mode}/comparison_grid.mp4`
- `outputs/inference_p62_geometry_ablation_parallel_step1000_run120929/mode_*/{mode}/comparison_grid.mp4`
- `outputs/inference_p62_1p3b_120929_step500_40steps_20260501_014846/comparison_grid.mp4`

User assessment of step_500 visual:
> "比 vanilla base 好很多，但还不是对的 multi-view generation … 视频能生成清晰 road scene
> … rear/cross camera 的真实几何偏转没有学出来"

### Problem & reason
- Loss drops, training stable.
- But **graph-memory gates are stuck at sigmoid(-2)≈0.119** even after 1000 steps —
  the `g_sem`/`g_dense` change between step 500 and step 1000 is < 0.001, far below
  the 0.02 "moving" threshold.
- **Graph delta is mode-blind**: with correct/zero/swapped/front geometry the
  target-delta-to-target-hidden ratio is identical (~0.052). Geometry features are
  being ingested, but `tanh(x/8) + scale ≤ 4` saturates them so hard that the
  attention pattern doesn't differentiate modes.
- Pose modulation IS alive (norm 3.0 → 3.8, +27 %) and growing, but per-frame
  variation is only ±2.5 % because of the `mean(dim=time)` pooling — ego motion
  is averaged out.
- → P6.3 attempts to address two of these specifically (gate stuck + geometry
  saturation).

---

## P6.3 — Strong-Geometry-2 (gate + temperature)

### Goal
Two minimal, metric-justified changes to fix exactly the two failures from P6.2's
ablation.

### Architecture (spec [`2026-05-01-ray-wan-p63-experiment-log.md`](2026-05-01-ray-wan-p63-experiment-log.md))
P6.5 inherits from `RayWanDiTP62VACE`. Two changes:

| intervention | change | metric that justified it |
|--------------|--------|--------------------------|
| (ii) `P63SigmaGate` init bias  | `-2.0 → -1.4`  (sigmoid 0.119 → 0.20) | gates frozen ≤0.001 across 500→1000 |
| (iii) geo projection temp     | `8.0 → 4.0`                      | delta-to-target ratio identical across 4 modes |

NOT enabled (deferred to P6.4 or later):
- (i) per-frame target-pose modulation (pose mod is alive, threshold not triggered)
- (iv) sigma-conditional front-VACE mask attenuation (front prior not strictly dominating)

LR cap held: `1e-5 / 1e-5 / grad_clip 0.5`.

### Evidence

#### Training
- 5k: `outputs/stage_a41_p63_vace_1p3b_lcache_2g_5k_w500_adamw_shift3_lr1e5_lora1e5_gc05_121503/`
  (COMPLETED step 5000)
- 20k: `outputs/stage_a41_p63_vace_1p3b_lcache_2g_20k_w500_adamw_shift3_lr1e5_lora1e5_gc05_121504/`
  (RUNNING, ~25 % at time of writing)
- 200-step smoke: `outputs/stage_a41_p63_vace_1p3b_lcache_2g_smoke_121375/` (no nonfinite, loss 0.43→0.07)

#### Ablation: P6.3 step_3500 (job 122716)

`outputs/inference_p63_geometry_ablation_parallel_step3500_run121503/`

| metric | P6.2 step_1000 | P6.3 step_3500 | delta |
|--------|-----------------|-----------------|-------|
| target_pose_mod_norm (correct) | 3.83 | **4.60** | +20 % |
| gate g_sem/g_dense (b4–b29) | 0.119 (frozen, init -2) | **0.197** (almost frozen at new init -1.4) | mech +65 % |
| graph_delta_to_target_ratio (correct, b4) | 0.052 | **0.079** | +52 % (matches gate ratio) |
| graph_delta spread across modes (b4) | 0.9 % | **1.7 %** | unchanged (still mode-blind) |
| view 5 vs swap_rear_cross_left L1 (decisive metric) | **36.2** | **30.5** | **WORSE** |

#### Visual evidence
`outputs/inference_p63_geometry_ablation_parallel_step3500_run121503/visual_compare_p62_vs_p63.png`
4 rows × 2 cols (each row: pred_view_1 / pred_view_5):
```
row 1: P6.2 step_1000 correct
row 2: P6.3 step_3500 correct
row 3: P6.3 step_3500 swap_rear_cross_left
row 4: P6.3 step_3500 front_geometry
```

### Problem & reason
- **P6.3 partly works mechanically but does NOT solve the multi-view problem.**
- Forced gate higher (0.119 → 0.197) → graph contributes ~50 % more delta. But
  the *trainable* part of the gate barely moved from the new init (Δ ≈ 0.001).
  Graph memory contributes more by construction, not because the model learned.
- Geometry SDPA is **still mode-blind** even with temperature halved. Spread across
  4 geometry modes barely grew (0.9 % → 1.7 %).
- The **decisive metric** — view 5 swap_rear_cross_left L1 — went the wrong way
  (36.2 → 30.5). Geometry is no more discriminative than P6.2 was.
- → Embedding-style geometry conditioning has hit its ceiling. Need a different
  inductive bias: make geometry an **input pixel** rather than an embedding.

---

## P6.5 — Depth-Warp Conditioning

### Goal
Stop asking the model to learn camera-pose-driven view synthesis from embeddings.
Pre-bake the geometry: forward-warp the front RGB into each target camera using
DepthCrafter depth + rig calibration, and feed the **warped image latent** + a
**visibility mask** as the VACE condition.

The model's task downgrades from
> "look at front + Plücker, then render this target view"

to
> "look at this geometry-correct image-with-holes for the target view, inpaint the holes."

### Architecture
Building on P6.3 (no source mutations). Only the VACE reactive channel and mask change:

P6.2/P6.3:
```
reactive[target_stream] = front_latent
mask[target_stream]      = ones
```

P6.5:
```
reactive[target_stream] = warped_target_latent[target_view]   # if available (cross_left/right)
mask[target_stream]      = warped_target_visibility[target_view]
```
For rear views (3, 4, 5) where front-cam has 0 % overlap, fall back to P6.3
behavior (reactive=front, mask=1) — depth-warp can only solve cross-view.

#### Sidecar pipeline (offline, one-time)

```
front RGB (T=41, 480, 832)  +  DepthCrafter front_depth (T=41, 384, 672)
                            +  K (6,3,3), E (6,4,4) from existing latent cache
                            ↓
[depth resized to 480x832]
                            ↓
forward-splat warp (3x3 splat, z-buffer; OpenCV camera convention, E is camera-to-rig)
                            ↓
warped_target_RGB (5, T=41, 3, 480, 832) uint8  +  visibility (5, T=41, 1, 480, 832) f32
                            ↓
Wan VAE encode 5 times
                            ↓
warped_target_latents (5, 16, 11, 60, 104) bf16  ← shape-identical to existing z_all[v]
warped_target_visibility (5, 1, 11, 60, 104)  f16  ← latent-aligned
saved to clip_<id>_p65.pt next to existing clip_<id>.pt
```

### Evidence

#### Sanity check (1 clip, RGB-space + 5 outputs)

`outputs/p65_sanity_check_clip0/`

Two SE(3) conventions tested; only one gives low warp-vs-GT L1:

| convention | view 1 (cross_left) | view 2 (cross_right) |
|------------|----------------------|------------------------|
| `inv(E[target]) @ E[front]` (correct) | vis=21.8% **L1=22.0** | vis=21.1% **L1=25.3** |
| `E[target] @ inv(E[front])` (wrong)   | vis=34.0% L1=32.9 | vis=44.9% L1=37.4 |

Visual diagnostics:
- `00_front_input.png` — input front RGB
- `01_front_depth_vis.png` — DepthCrafter depth (0–40 m clamp visualized 0–255)
- `diag_view_{1,2}_E_is_camera_to_rig.png` — 5-pane FRONT|WARPED|GT|OVERLAY|DIFF
- `gpu_3x3_splat_view1_t20.png` — production 3×3 splat (vis 22 % → 30 %, L1 22 → 21)
- `gpu_5x5_splat_view1_t20.png` — 5×5 splat for comparison (no improvement)

#### 10-clip dry-run

Job 122941 (1 H200, 1m42s).
Manifest: `outputs/p65_sidecar_dryrun_10clip.jsonl` (10 entries):

| metric | value |
|--------|-------|
| mean elapsed_sec | 8.0 (steady-state ~7.7) |
| mean size_mb | 11.13 |
| visibility per target | cross_left 28-30 %, cross_right 28-30 %, rear *3 = 0 % (expected) |
| extrapolation: 24,393 clips × 7.7 s | ~52 h serial, 7 h on 8-shard array |
| extrapolation: 270 GB sidecar | matches budget |

#### Full-dataset sidecar build (job array 122971, 8 × H200, --time 8h)

**Status as of last check: 1568 / ~24,000 clips done (6.5 %), all 8 shards RUNNING, 0 failures.**
Manifests: `outputs/p65_sidecar_manifest_122971/shard_<0..7>.jsonl`

#### Shape verification
A loaded `clip_000000_p65.pt`:
```
warped_target_latents:                 (5, 16, 11, 60, 104) bf16   # same shape as z_all[v]
warped_target_visibility:              (5,  1, 11, 60, 104) f16    # latent-aligned
warped_target_visibility_pixel_pct:    (5,) f32 = [29.8, 29.5, 0.0, 0.0, 0.0] %
splat_radius=1, depth_source=depthcrafter_fullseq_h_384_w_672, target_view_ids=[1..5]
```
Temporal alignment: same 11 latent frames as existing `z_all`, encoded by Wan VAE
from the same 41 RGB frames at the same `front_indices`.
Spatial alignment: 60×104 latent (8× downsample of shared 480×832 RGB).

### Problem & reason (predicted; not yet measured)
- This is the version designed to fix the root cause exposed by P6.3's ablation
  ("embedding geometry is too weak"). The model sees a geometry-correct image of
  what cross_left should look like, modulo holes; it cannot ignore the geometry
  because it IS the input.
- Open risks for P6.5 (will be measured post-training):
  - DepthCrafter depth has ~10–20 % errors on textureless / reflective surfaces
    → warped image will be misaligned in those regions; inpainting must absorb it
  - Cross-view exposure differences are not corrected → warped pixel values won't
    match GT exactly, but the **structure** is correct
  - Rear views (3,4,5) — no front overlap, so this design does NOT help them.
    Falls back to P6.3 mechanism for rear; will need separate treatment (e.g.
    temporal lookback `front_{t−Δt}` warp into rear).

---

## Cross-version comparison: did geometry control the output?

The decisive measurement is whether **same uuid + same seed + 4 different
geometry inputs** produces 4 different videos. Frame-level L1 vs `correct` mode
on the cross_left rear:

| version, step | view 1 vs front_geom | view 5 vs swap_rear_cross_left | gate state | delta-spread across modes |
|---------------|----------------------|----------------------------------|-----------|---------------------------|
| P6.2 step_500  | 37.1 | **37.5** | 0.119 frozen | 1.3 % |
| P6.2 step_1000 | 32.1 | **36.2** | 0.119 frozen | 0.9 % |
| P6.3 step_3500 | 41.5 | **30.5** | 0.197 (init -1.4, ~frozen) | 1.7 % |

The `view 5 vs swap` column is the decisive one — only swap mode changes view 5's
geometry. Going up = more sensitive to geometry; going down = less. P6.3 made it
*worse*, confirming embedding-style conditioning has plateaued.

P6.5's equivalent column will be measured after training (cannot ablate yet —
sidecar build still in progress, model code not yet trained).

---

## Lessons / things that recur

1. **Loss dropping ≠ task working.** P6.2 / P6.3 loss curves look healthy but the
   geometry signal is dead. Always run a counterfactual ablation, not just train
   loss.
2. **Embedding-style conditioning is a soft hint.** Plücker/cam_id/role/relative-pose,
   when added to tokens, can be *ignored* by self-attention. The model's
   easy path is to learn "generate plausible driving video", which has comparable
   loss to "generate the actual rig view".
3. **Soft gates initialized near zero stay near zero.** P6.1 (init -4) and P6.2
   (init -2) both showed effectively-zero training gradient on the gate.
4. **Saturation kills geometric resolution.** P6.2's `tanh(geo / 8)` flattens any
   geometry contrast; P6.3 halved it (still saturated for typical magnitudes).
5. **LR > 1e-5 explodes the geometry-aware modules** (3e-5 ran fine at step 19 then
   diverged at step 20). Stable training requires `1e-5 / 1e-5 / grad_clip 0.5`.
6. **Memory budget shapes architecture.** P6 → P6.1 was forced by H200 OOM, not
   pure design choice. 2-stream backbone + external memory is now the durable
   shape.
7. **Geometry must enter as data, not as label.** This is the P6.5 thesis: an
   image warped via depth + pose is *unfakeable* — the model sees the answer in
   pixels, not as a parameter to interpret.

---

## Outstanding work

1. **Finish P6.5 sidecar build** (job 122971, ~7 h ETA on full dataset).
2. **Write P6.5 model code** (CPU work, parallel with sidecar):
   `ray_wan/configs/stage_a41_p65_vace.py`, `data/p65_warp_dataset.py`,
   `models/ray_wan_dit_p65_vace.py`, `training/{forward_ray, train_ray, checkpoint}_p65.py`,
   `inference/teacher_p65.py`, `scripts/inference_p65_smoke.py`,
   `slurm/stage_a41_p65_*_{smoke,5k_w500,20k_w500}.sbatch`,
   `tests/test_p65_{warping, training, inference}.py`.
3. **2-GPU smoke** (≤200 steps) to verify training stability.
4. **5k + 20k production** at lr 1e-5.
5. **Geometry ablation on P6.5** (4-mode + the new "shuffle warped condition"
   mode that swaps the warped image between views to confirm the model is
   actually using it).
6. **Rear-view treatment** (deferred): current P6.5 handles only cross_left/right;
   rear is a separate problem requiring temporal lookback or independent VAE
   encoding of past front frames warped into current rear view.

---

## File index for evidence

| Type | Path |
|------|------|
| Latent cache | `cache/latent_t41_stride4_v1/per_uuid/<uuid>/clip_<id>.pt` |
| P4 sidecar (T_anchor_front) | `cache/latent_t41_stride4_v1/per_uuid/<uuid>/clip_<id>_p4.pt` |
| P6.5 sidecar (warped + visibility) | `cache/latent_t41_stride4_v1/per_uuid/<uuid>/clip_<id>_p65.pt` |
| DepthCrafter depth (read-only, pre-existing) | `data_ft/by_uuid/<uuid>/depthcrafter_cache/fullseq_h_384_w_672/front_depth.pt` |
| Rig RGB (read-only) | `data_ft/by_uuid/<uuid>/all_views_undistorted_simplecalib/camera/<sensor>/<uuid>.<sensor>.mp4` |
| P6.2 step_500 ablation | `outputs/inference_p62_geometry_ablation_parallel_121148/` |
| P6.2 step_1000 ablation | `outputs/inference_p62_geometry_ablation_parallel_step1000_run120929/` |
| P6.3 step_3500 ablation | `outputs/inference_p63_geometry_ablation_parallel_step3500_run121503/` |
| P6.3 visual comparison | `outputs/inference_p63_geometry_ablation_parallel_step3500_run121503/visual_compare_p62_vs_p63.png` |
| P6.5 sanity check 1 clip | `outputs/p65_sanity_check_clip0/` |
| P6.5 dry-run manifest | `outputs/p65_sidecar_dryrun_10clip.jsonl` |
| P6.5 production manifests | `outputs/p65_sidecar_manifest_122971/shard_<0..7>.jsonl` |
| P6.3 ablation log + P6.5 design notes | `docs/superpowers/specs/2026-05-01-ray-wan-p63-experiment-log.md` |
