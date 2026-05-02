# Ray_WAN P6.2 Agent Guide: Strong-Geometry VACE Graph Autoregressive Single-Target Generation

This document is an agent handoff guide for understanding and extending P6.2. It is not a
replacement for code review. When behavior matters, read the implementation files named below.

## Project Motivation

Ray_WAN studies front-conditioned synchronized multi-view video generation for a fixed driving
camera rig.

The core task is:

```text
Given:
  synchronized front-view video over t = 1...T
  calibrated 6-camera rig intrinsics/extrinsics
  per-frame front camera trajectory in the anchor frame

Generate:
  synchronized target-view videos for the same t = 1...T
```

This is not future prediction. It is synchronized missing-view completion / novel-view synthesis
over time:

```text
front_{1:T} -> {cross_left_{1:T}, cross_right_{1:T}, rear_left_{1:T}, rear_right_{1:T}, rear_{1:T}}
```

The central research question is whether a strong video diffusion prior can learn to render the
same driving scene from other fixed rig cameras when the front video is observed, and whether
camera geometry can make the model produce actual view changes instead of simply continuing to
generate front-looking video.

P6.2 is the current Wan2.1-VACE 1.3B implementation line for this problem. It exists because earlier
P6/P6.1 variants showed that:

1. Four full VACE streams were too memory-heavy.
2. A two-stream front+target backbone is tractable.
3. Geometry injected only as token embeddings can be too weak.
4. Target view identity and pose must affect denoising, not just local graph memory.
5. The target should directly see clean front latent through VACE context, not only through external
   graph attention.

## High-Level P6.2 Definition

P6.2 trains one unified model that denoises one target view at a time:

```text
M_theta(
  noisy target latent,
  clean or lightly noised front latent,
  optional neighbor condition latents,
  target camera geometry,
  condition camera geometry,
  text embedding
) -> target velocity prediction
```

The same model is used for all target views:

```text
target view in {1, 2, 3, 4, 5}
```

where view `0` is the front camera.

P6.2 inference is graph-autoregressive:

```text
1. cross_left  <- front
2. cross_right <- front
3. rear_left   <- front + generated cross_left
4. rear_right  <- front + generated cross_right
5. rear        <- front + generated rear_left + generated rear_right
```

Training uses GT neighbors as condition latents, with light corruption on non-front neighbors to
reduce train/inference mismatch. Inference uses already generated neighbor latents directly.

## Key Implementation Files

Training:

```text
ray_wan/training/train_ray_p62.py
ray_wan/training/forward_ray_p62.py
ray_wan/training/checkpoint_p62.py
ray_wan/configs/stage_a41_p62_vace.py
```

Model:

```text
ray_wan/models/ray_wan_dit_p62_vace.py
ray_wan/models/ray_wan_dit_p61_vace.py        # inherited condition-bank machinery
ray_wan/models/wan21_vace_backbone.py
ray_wan/models/wan21_vace_lora.py
```

Inference:

```text
ray_wan/inference/teacher_p62.py
ray_wan/scripts/inference_p62_smoke.py
```

Dataset / geometry dependencies:

```text
ray_wan/training/train_ray_p4.py              # build_dataset_p4, requires P4 sidecars
ray_wan/data/latent_cache_dataset.py          # loads z_all and T_anchor_front sidecar
ray_wan/training/forward_ray_p61.py           # graph layout, Plucker, relative pose helpers
ray_wan/models/plucker.py                     # dynamic Plucker rays
```

Tests:

```text
tests/test_p62_training.py
tests/test_p62_inference.py
```

Slurm:

```text
slurm/stage_a41_p62_vace_1p3b_lcache_2gpu_coverage.sbatch
slurm/stage_a41_p62_vace_1p3b_lcache_2gpu_5k_w500.sbatch
slurm/stage_a41_p62_vace_1p3b_lcache_2gpu_20k_w500.sbatch
slurm/inference_p62_1p3b_latest_1gpu.sbatch
```

## Inputs and Shapes

P6.2 formal training currently uses latent cache:

```text
cache/latent_t41_stride4_v1
```

One collated training batch contains:

```text
z_all:          (B, 6, 16, T_lat, H_lat, W_lat)
K:              (B, 6, 3, 3)
E:              (B, 6, 4, 4)
T_anchor_front: (B, T_lat, 4, 4)
text_emb:       (B, L, 4096)
text_mask:      (B, L)
```

`z_all` is already VAE latent, so formal P6.2 jobs do not re-encode RGB during training.

`T_anchor_front` is the only dynamic trajectory tensor that crosses the dataset boundary. It is
computed by the P4 sidecar pipeline from per-frame front camera pose. Egomotion is a dataset
implementation detail and must not leak into P6.2 training/inference/model APIs.

## Graph Layout

The target graph is inherited from P6.1:

```text
target=1 cross_left:  condition slots = [front, PAD, PAD]
target=2 cross_right: condition slots = [front, PAD, PAD]
target=3 rear_left:   condition slots = [front, cross_left, PAD]
target=4 rear_right:  condition slots = [front, cross_right, PAD]
target=5 rear:        condition slots = [front, rear_left, rear_right]
```

The fixed graph gives stable shapes:

```text
backbone streams: 2
condition slots:  3
```

This avoids dynamic view counts in DDP.

## Training Pipeline

The entrypoint is `run_training_p62` in `ray_wan/training/train_ray_p62.py`.

### 1. Build Components

`build_components_p62` loads:

```text
Wan2.1 VAE
Wan2.1-VACE expert
LoRA-injected VACE expert
RayWanDiTP62VACE wrapper
```

P6.2 currently uses the 1.3B VACE config for smoke/formal jobs:

```text
--config stage_a41_p62_vace_1p3b
--wan21-vace-dir checkpoints/Wan2.1-VACE-1.3B
```

The wrapper trains:

```text
LoRA parameters on Wan2.1-VACE
Plucker MLP
camera/view embeddings
role/type/availability embeddings
trajectory MLP
condition encoder
semantic resampler
graph memory attention
target pose MLP
target view modulation embedding
```

Most base Wan2.1-VACE parameters stay frozen.

### 2. Build Dataset

P6.2 reuses `build_dataset_p4(config)`, so latent-cache training requires P4 sidecars:

```text
RayLatentCacheDataset(..., require_p4_sidecar=True)
```

If `clip_<id>_p4.pt` is missing, dataset loading raises `FileNotFoundError`.

### 3. Select Target View

For coverage smoke, the target can be forced by:

```text
--target-view-sequence 1,2,3,4,5
```

For formal training, target view is sampled uniformly on rank 0 and broadcast to all ranks. This is
important for DDP shape/path consistency.

### 4. Prepare Streams

`training_step_ray_p62` calls `build_p61_streams_from_latents`.

It creates:

```text
z_backbone:       (B, 2, 16, T_lat, H_lat, W_lat)
condition_latents:(B, 3, 16, T_lat, H_lat, W_lat)
v_target:         (B, 1, 16, T_lat, H_lat, W_lat)
```

The two backbone streams are:

```text
stream 0 = front condition
stream 1 = noisy target
```

The target is flow-matching noised:

```text
z_target_sigma = (1 - sigma) * z_target_clean + sigma * epsilon
v_target       = epsilon - z_target_clean
```

Front condition noise:

```text
95% clean
5% very light noise, sigma in [0.005, 0.03]
```

Neighbor condition noise:

```text
70% clean
30% light/mid noise, sigma in [0.02, 0.15]
```

No neighbor dropout is used in P6.2. PAD only comes from graph topology.

### 5. Build Dynamic Camera Geometry

P6.2 computes per-target dynamic geometry from:

```text
K
E
T_anchor_front
```

Helpers are inherited from P6.1:

```text
build_p61_anchor_camera_transforms
build_p61_dynamic_plucker_streams
build_p61_time_window_relative_pose_features
```

P6.2 adds:

```text
build_p62_target_pose_features
```

The geometry tensors passed to the model are:

```text
backbone_plucker:        (B, 2, T_lat, 6, H_tok, W_tok)
condition_plucker:       (B, 3, T_lat, 6, H_tok, W_tok)
relative_pose_features:  (B, T_lat, 3, T_lat, 6)
target_pose_features:    (B, T_lat, 6)
```

`relative_pose_features[:, target_t, slot, cond_t]` contains the relative transform from target
camera at time `target_t` to condition camera at time `cond_t`, represented as translation plus
SO(3) log vector.

The graph attention only reads a local temporal window:

```text
target_t -> condition_{t-2:t+2}
```

with default `sync_temporal_window = 2`.

### 6. P6.2 Model Forward

The model class is `RayWanDiTP62VACE`.

P6.2 inherits P6.1 condition bank machinery, then strengthens geometry in four ways.

#### 6.1 Direct Front VACE Context Into Target Stream

P6.2 overrides `build_vace_context`.

For the two backbone streams:

```text
front stream:
  inactive channel = front latent

target stream:
  reactive channel = front latent
  mask             = 1
```

This means the target stream sees clean front latent through the native VACE condition path, not
only through external graph memory.

#### 6.2 Condition Bank

The three condition slots are patchified separately and enriched with:

```text
condition latent patch embedding
condition Plucker embedding
condition view embedding
condition type embedding: front / neighbor / PAD
availability embedding
ego-motion / trajectory embedding
```

Then:

```text
condition adapter blocks
-> dense memory:    (B, 3, T_lat, N_tokens, D)
-> semantic memory: (B, 3, T_lat, M_queries, D)
```

Default semantic queries:

```text
M_queries = 64
```

#### 6.3 Geometry-Aware SDPA

P6.2 replaces P6.1 plain graph cross-attention with `GeometrySDPACrossAttention`.

The target hidden tokens produce normal Q. The condition memories produce normal K/V. In parallel,
P6.2 projects geometric descriptors into a small per-head geometry branch:

```text
query_geo  = target Plucker ray
memory_geo = condition Plucker ray + relative pose + temporal offset
```

Then it concatenates learned geometry Q/K features into attention Q/K before calling:

```text
torch.nn.functional.scaled_dot_product_attention
```

The current implementation also bounds geometry inputs/projections:

```text
nan_to_num
clamp to [-256, 256]
tanh projection / temperature
```

This prevents rare large pose/ray values from producing non-finite gradients.

#### 6.4 Larger Initial Graph Gate

P6.1 initialized graph gates near `sigmoid(-4) ~= 0.018`.

P6.2 uses:

```text
graph_gate_init_bias = -2.0
sigmoid(-2) ~= 0.119
```

The goal is for graph memory to have a visible effect early, while still not overwhelming the
pretrained VACE backbone.

#### 6.5 Target Pose / Target View Denoising Modulation

P6.2 computes:

```text
target_pose_features: (B, T_lat, 6)
```

It averages across time and injects this, plus target view id, into the Wan time/AdaLN modulation
path for the target stream only. This makes the velocity head globally target-view-aware, not just
locally geometry-aware inside graph attention.

### 7. Loss

The DiT predicts both streams, but the loss only uses target stream:

```text
pred_target = v_pred[:, P61_TARGET_STREAM_INDEX : P61_TARGET_STREAM_INDEX + 1]
loss = mean((pred_target - v_target)^2)
```

No loss is applied to the front condition stream.

### 8. Optimizer and Scheduler

P6.2 uses `P61HybridOptimizer`:

```text
new modules: torch.optim.AdamW
LoRA:        torch.optim.AdamW
```

Current stable formal defaults in P6.2 slurm scripts:

```text
flow shift        = 3.0
new_module_lr     = 1e-5
lora_lr           = 1e-5
grad_clip         = 0.5
warmup_steps      = 500 for 5k/20k
save_every        = 500
```

The earlier `new_module_lr = 3e-5` formal jobs reached step 20 and failed on non-finite gradient
norm. P6.2 now includes non-finite gradient diagnostics in `train_ray_p62.py`.

If gradients become non-finite, the trainer writes:

```text
<output_dir>/nonfinite_grad_rank<rank>.jsonl
```

with the first bad parameter names, shapes, dtypes, and finite gradient maxima.

## Inference Pipeline

The inference implementation is in:

```text
ray_wan/inference/teacher_p62.py
```

The smoke CLI is:

```text
ray_wan/scripts/inference_p62_smoke.py
```

### 1. Inputs

`inference_p62` takes:

```text
front_rgb:       (T_rgb, 3, H, W) or dataset-compatible front tensor
K_all:           (6, 3, 3)
E_all:           (6, 4, 4)
T_anchor_front:  (T_lat, 4, 4)
text_prompt:     str
bundle:          RayWanP62InferenceBundle
```

The caller supplies all camera geometry and trajectory. P6.2 inference does not read egomotion or
data files internally.

### 2. Encode Front

`front_rgb` is VAE encoded once:

```text
z_front: (16, T_lat, H_lat, W_lat)
```

All target views are sampled in latent space.

### 3. Shared-Private Initial Noise

P6.2 pre-samples correlated initial noises:

```text
epsilon_v = alpha * epsilon_shared + sqrt(1 - alpha^2) * epsilon_private_v
```

Default:

```text
shared_noise_alpha = 0.5
```

This is intended to improve cross-view appearance consistency.

### 4. Graph-Autoregressive Sampling

The model samples target views in fixed graph order:

```text
for target_view in [1, 2, 3, 4, 5]:
    generated[target_view] = inference_p62_single_target(
        z_front,
        K_all,
        E_all,
        T_anchor_front,
        target_view=target_view,
        condition_latents_by_view=generated,
        target_noise=target_noises[target_view],
    )
```

Generated neighbor latents are reused directly as later condition latents. They do not need to be
decoded and re-encoded.

### 5. Single-Target Denoising

Each target is denoised with classifier-free guidance:

```text
v_pred = v_uncond + guide_scale * (v_cond - v_uncond)
z_target = z_target + (sigma_next - sigma) * v_pred_target
```

At every denoising step, front and condition latents are reset to their reference values:

```text
front condition is preserved
neighbor conditions are preserved
only target stream updates
```

The smoke script writes `summary.json` with `condition_preserved`.

### 6. Geometry Counterfactual Modes

The P61/P62 inference helpers support geometry override modes for debugging:

```text
correct
zero_plucker
swap_target_view
front_geometry_all_targets
```

Use these to test whether geometry affects the generated outputs. If all modes produce nearly the
same video, geometry is not being used strongly enough.

## Important Invariants

1. P6.2 must stay additive. Do not change P3/P4/P61 behavior unless explicitly requested.
2. P6.2 uses `RayWanDiTP62VACE`, not a modified P61 class in place.
3. The full VACE backbone receives exactly two streams: front and one target.
4. Adjacent/neighborhood views enter only through the condition bank, not as full VACE streams.
5. Target stream directly receives front latent through P6.2 VACE context.
6. Dynamic geometry is required: `T_anchor_front` must be present.
7. No public P6.2 training/inference/model API should expose egomotion.
8. Timestamps are microseconds in the data pipeline. Do not introduce nanosecond assumptions.
9. Loss applies only to the target stream.
10. DDP target view must be synchronized across ranks.
11. Condition slots are fixed at 3 and backbone streams fixed at 2.
12. PAD slots should be masked via `condition_available_mask`.

## Useful Commands

Run P62 tests:

```bash
cd /scratch/project/prj-02-phai-lab/lulin/longtail/Ray_WAN
/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python \
  -m pytest tests/test_p62_training.py tests/test_p62_inference.py -q
```

Check P62 jobs:

```bash
squeue -j <job_ids> -o "%.18i %.9P %.32j %.8u %.2t %.12M %.6D %R"
sacct -j <job_ids> --format=JobID,JobName%32,State,Elapsed,Start,End,NodeList%16 -P
```

Tail training:

```bash
tail -n 20 outputs/<p62_run>/train_log_p62_1p3b.jsonl
tail -n 80 logs/<p62_job>.err
```

Run smoke inference from a ready checkpoint:

```bash
/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python \
  -m ray_wan.scripts.inference_p62_smoke \
  --config stage_a41_p62_vace_1p3b \
  --checkpoint-dir outputs/<p62_run>/step_00000500 \
  --output-dir outputs/inference_p62_<name> \
  --wan21-vace-dir checkpoints/Wan2.1-VACE-1.3B \
  --num-steps 10 \
  --start-sigma 1.0 \
  --guide-scale 3.5 \
  --device cuda
```

## What To Inspect When Results Look Front-Looking

If generated target views still look like front continuation, inspect:

1. Geometry counterfactual inference differences:
   - correct geometry
   - zero Plucker
   - swapped target id / geometry
   - front geometry for all targets
2. `condition_preserved` in inference summary.
3. P6.2 debug records if enabled:
   - `graph_delta_to_target_ratio`
   - `g_sem_mean`
   - `g_dense_mean`
   - `backbone_plucker_emb_norm`
   - `condition_plucker_emb_norm`
   - `target_pose_mod_norm`
4. Non-finite gradient diagnostic files:
   - `nonfinite_grad_rank*.jsonl`
5. Whether target pose modulation is loaded in checkpoint:
   - `shared_modules.pt` must include `target_pose_mlp` and `target_view_mod_embed`.
6. Whether inference uses correct `T_anchor_front`, `K`, and `E` from the dataset sample.

## Agent Prompt

Use this prompt when asking another coding agent to understand or modify P6.2:

```text
You are working in /scratch/project/prj-02-phai-lab/lulin/longtail/Ray_WAN.

Read this document first:
docs/superpowers/specs/2026-04-30-ray-wan-p62-agent-guide.md

Then read these implementation files:
ray_wan/training/train_ray_p62.py
ray_wan/training/forward_ray_p62.py
ray_wan/models/ray_wan_dit_p62_vace.py
ray_wan/inference/teacher_p62.py
ray_wan/scripts/inference_p62_smoke.py
ray_wan/training/forward_ray_p61.py
ray_wan/models/ray_wan_dit_p61_vace.py

Project motivation:
Ray_WAN P6.2 is a front-conditioned synchronized multi-view driving video generation system.
It is not future prediction. Given a synchronized front video, calibrated rig cameras, and
per-frame front pose, it generates the five missing target camera videos at the same timestamps.

P6.2 design summary:
- one unified model generates one target view at a time;
- graph-autoregressive order is cross_left, cross_right, rear_left, rear_right, rear;
- full Wan2.1-VACE backbone sees only two streams: front and target;
- adjacent/generated neighbors enter only through a 3-slot condition bank;
- target stream directly sees clean front latent through VACE context;
- geometry enters via Plucker embeddings, time-window relative pose, geometry-aware SDPA,
  and target pose/view modulation;
- training loss is only on target stream;
- P6.2 should not mutate P3/P4/P61 behavior.

Before changing code, explain which file you will touch and why. After changing code, run:
/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python -m pytest \
  tests/test_p62_training.py tests/test_p62_inference.py -q

If training/inference quality is being debugged, check geometry counterfactuals and graph debug
metrics before proposing architecture changes.
```

