# Ray_WAN P3 Source-Front Random Targets Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add an isolated P3 training path where a clean source-front video conditions generation of any 3 randomly sampled camera targets, including front itself, without affecting existing V1/P2 training jobs.

**Architecture:** P3 keeps one shared Wan2.2 DiT and processes four streams per sample: one `source_front` condition stream and three `target` streams. Views are stacked on the view/batch dimension, not concatenated on channels; CVA temporarily restores the stream dimension and applies a complete bidirectional graph with Plucker-distance bias for multi-view consistency.

**Tech Stack:** PyTorch, Wan2.2-I2V-A14B frozen experts, Ray_WAN VAE/LoRA/backbone loaders, DDP with global broadcast for sampled targets, Slurm smoke validation.

---

## Non-Interference Contract

P3 is additive. Do not modify these existing V1/P2 files:

- `ray_wan/training/train_ray.py`
- `ray_wan/training/forward_ray.py`
- `ray_wan/models/ray_wan_dit.py`
- `ray_wan/models/ray_cross_view_attention.py`
- existing stage configs or sbatch files

P3 creates new files:

- `ray_wan/models/ray_cross_view_attention_p3.py`
- `ray_wan/models/ray_wan_dit_p3.py`
- `ray_wan/training/forward_ray_p3.py`
- `ray_wan/training/train_ray_p3.py`
- `ray_wan/configs/stage_a41_p3.py`
- `tests/test_p3_training.py`
- `slurm/stage_a41_p3_2gpu_smoke.sbatch`

Current production/smoke jobs continue to import the original entrypoints. P3 jobs use `python -m ray_wan.training.train_ray_p3`.

## P3 Stream Semantics

Every training step samples exactly 3 target views from all six camera IDs:

```python
target_views = sorted(random.sample([0, 1, 2, 3, 4, 5], k=3))
```

Rank 0 samples and broadcasts a fixed-size `LongTensor(3)` to all DDP ranks with `dist.broadcast(..., src=0)` on the global default process group.

The DiT receives four streams:

```text
stream 0: source_front
stream 1: target_views[0]
stream 2: target_views[1]
stream 3: target_views[2]
```

`source_front`:

```text
global_view_id = 0
role_id = 0  # source
z_input = clean front latent
mask = ones
image_cond_latent = front latent
timestep = 0
loss = 0
```

Each target:

```text
global_view_id = sampled target camera id
role_id = 1  # target
z_input = (1 - sigma) * z_target + sigma * eps
mask = zeros
image_cond_latent = blank gray latent
timestep = sigma
loss = MSE(v_pred, eps - z_target)
```

If `target_views` contains `0`, both `source_front` and `target_front` exist. They share camera ID and Plucker rays but have different role embeddings and different noisy/condition states.

## Tensor Layout

P3 does not concatenate views on channel dimension. The 36-channel Wan I2V contract stays unchanged:

```text
channel [0:16]   noisy latent x
channel [16:20]  mask
channel [20:36]  image_cond_latent
```

P3 patch input:

```text
z_streams     (B, 4, 16, T', H', W')
patch_input   (B, 4, 36, T', H', W')
flat          (B*4, 36, T', H', W')
hidden        (B*4, S, 5120)
hidden_view   (B, 4, S, 5120) only inside CVA
```

Each token receives:

```text
hidden += PluckerMLP(ray_6d) + CamIDEmbed(global_view_id) + RoleEmbed(role_id)
```

`RoleEmbed` has shape `(2, 5120)` with std `0.02`; scalar trainable parameters remain 1-D or larger.

## P3 Cross-View Attention

P3 CVA uses a complete bidirectional graph over the four active streams:

```text
source_front <-> target_a
source_front <-> target_b
source_front <-> target_c
target_a     <-> target_b
target_a     <-> target_c
target_b     <-> target_c
```

For every directed message, destination tokens query source tokens. Attention uses additive Plucker-distance bias:

```text
attn_mask = -alpha * pairwise_ray_distance(dst_ray, src_ray)
```

`alpha = nn.Parameter(torch.ones(1))` and `gate = nn.Parameter(torch.zeros(1))`.

The CVA contribution is:

```text
hidden_v = hidden_v + tanh(gate) * mean(messages_to_v)
```

The complete graph avoids disconnected random target subsets and gives every generated view direct access to source-front and the other generated views.

## Training Objective

P3 uses the same flow-matching convention as V1:

```text
z_sigma = (1 - sigma) * z_clean + sigma * eps
v_target = eps - z_clean
loss = mean MSE over target streams only
```

The source stream is present for conditioning/CVA but never contributes to loss.

Stage A.1 uses the low-noise expert. Stage B can later reuse the same P3 path with the high-noise expert after Stage A.1 P3 looks visually sane.

## Tasks

### Task 1: Tests First

**Files:**
- Create: `tests/test_p3_training.py`

- [ ] Add tests for `sample_p3_target_views`: length 3, unique IDs, IDs in `[0, 5]`, allows `0`, rejects unsupported target count.
- [ ] Add tests for DDP-free `broadcast_p3_target_views`: returns input unchanged when distributed is not initialized.
- [ ] Add tests for `build_p3_streams_from_latents`: produces `(B, 4, 16, T, H, W)`, source stream is clean front, target role IDs are `[1,1,1]`, front target is noisy when sampled.
- [ ] Add tests for `RayCrossViewAttentionP3`: full 4-stream forward returns finite `(B*4, S, D)` output and has 1-D scalar params.
- [ ] Add a mini mocked `RayWanDiTP3` forward/backward test using a tiny backbone to avoid real 14B checkpoints.
- [ ] Add a non-interference assertion that importing `ray_wan.training.train_ray_p3` does not mutate `ray_wan.training.train_ray.CONFIGS`.

### Task 2: P3 CVA

**Files:**
- Create: `ray_wan/models/ray_cross_view_attention_p3.py`

- [ ] Implement complete bidirectional stream graph for any `num_streams >= 2`.
- [ ] Reuse SDPA with Plucker-distance additive mask.
- [ ] Keep `alpha` and `gate` as shape `(1,)` parameters.
- [ ] Return gated residual contribution only; caller adds residual.

### Task 3: P3 DiT Wrapper

**Files:**
- Create: `ray_wan/models/ray_wan_dit_p3.py`

- [ ] Implement `RoleEmbed`.
- [ ] Implement 36-channel patch input construction with stream 0 as source and streams 1..3 as targets.
- [ ] Flatten streams to `(B*4, 36, T', H', W')`.
- [ ] Add Plucker, camera ID, and role embeddings to every token.
- [ ] Insert `RayCrossViewAttentionP3` after blocks `{7, 15, 23, 31}`.
- [ ] Preserve `enable_gradient_checkpointing(use_reentrant=True)`.

### Task 4: P3 Training Step

**Files:**
- Create: `ray_wan/training/forward_ray_p3.py`

- [ ] Implement `sample_p3_target_views(num_targets=3)`.
- [ ] Implement `broadcast_p3_target_views(...)` with default process group.
- [ ] Implement latent stream construction from cached `z_all` or online VAE `rgb`.
- [ ] Compute Plucker for `source_front + target_views`.
- [ ] Compute target-only flow matching loss.
- [ ] Log `target_views`, `stream_view_ids`, and `stream_role_ids`.

### Task 5: P3 Training Entrypoint

**Files:**
- Create: `ray_wan/training/train_ray_p3.py`
- Create: `ray_wan/configs/stage_a41_p3.py`

- [ ] Reuse V1 dataset/dataloader/build loaders where safe by importing helpers, not mutating them.
- [ ] Build low/high experts with `RayWanDiTP3`.
- [ ] Use existing optimizer/scheduler classes.
- [ ] Wrap DDP with existing `wrap_ddp`; keep existing DDP contract.
- [ ] Write rank-0 JSONL with active target views each step.
- [ ] Save checkpoints with existing checkpoint helper.

### Task 6: Smoke Sbatch

**Files:**
- Create: `slurm/stage_a41_p3_2gpu_smoke.sbatch`

- [ ] 2 GPUs, 20 minutes, no overlap with existing output dirs.
- [ ] Stage A.1, T=41, `num_steps=10`, `num_workers=0`.
- [ ] Use `RAY_WAN_NODE_BROADCAST_LOAD=1`.
- [ ] Output to `outputs/stage_a41_p3_2gpu_smoke_${SLURM_JOB_ID}`.

### Task 7: Verification

- [ ] Run unit tests with `/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python -m pytest tests/test_p3_training.py -q`.
- [ ] Submit at most one P3 smoke sbatch.
- [ ] Wait for smoke completion or report queued job ID if not started within a reasonable time.
- [ ] Verify log entries have finite loss and varying `target_views`.

## Acceptance Criteria

- Existing V1/P2 files remain untouched.
- P3 tests pass.
- P3 1/2 GPU smoke starts or is submitted with unique output directory.
- No 0-D trainable parameters.
- No production jobs are cancelled or modified.
