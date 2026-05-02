# Ray_WAN P5: Graph-Conditioned Single-Target Multi-View Completion

Date: 2026-04-30

This document defines the revised P5 training and inference plan. The goal is to keep the
original synchronized front-conditioned multi-view completion objective, but avoid the
memory-heavy multi-target DiT pass by generating one target view at a time while conditioning
on front and optional adjacent views.

## Core Task

Given a synchronized front-view video:

```text
front_{1:T}
```

generate synchronized target-view videos:

```text
cross_left_{1:T}
cross_right_{1:T}
rear_left_{1:T}
rear_right_{1:T}
rear_{1:T}
```

P5 is not future prediction. Every generated target view is aligned to the same wall-clock
time span as the front video.

## Key Design Change

The previous multi-target P5 shape was:

```text
front clean + K noisy targets
```

For `K=3`, this creates four full Wan/VACE streams and exceeds 140GB H200 memory at 41 frames
and 480P latent resolution.

The revised P5 shape is:

```text
condition streams:
  front clean, always present
  optional adjacent condition views

target stream:
  exactly one noisy target view
```

Only one target view is denoised per forward pass. This keeps the learning objective clear and
reduces the number of full-resolution streams in the DiT.

## Camera Graph

Use the fixed rig graph:

```text
front <-> cross_left
front <-> cross_right
cross_left <-> rear_left
cross_right <-> rear_right
rear_left <-> rear
rear_right <-> rear
```

The target is sampled from non-front views:

```text
target_view in {cross_left, cross_right, rear_left, rear_right, rear}
```

Candidate adjacent condition views are the graph neighbors of the target, plus front. Front is
always included even if it is not a direct graph neighbor of a rear view.

Examples:

```text
target = cross_left
conditions = front

target = rear_left
conditions = front + optional(cross_left, rear)

target = rear
conditions = front + optional(rear_left, rear_right)
```

## Unified Training Distribution

Stage 1 and Stage 2 are merged into one training distribution.

Each training step:

```text
1. Sample one non-front target view.
2. Include front as a clean condition stream.
3. Find the target view's adjacent graph neighbors.
4. Sample 0, 1, or 2 adjacent condition views from those neighbors.
5. Apply optional light noise to adjacent condition views.
6. Add flow-matching noise only to the target view.
7. Run Wan2.1-VACE + P5 graph attention.
8. Compute loss only on the target view.
```

This teaches one model to handle:

```text
front -> target
front + one neighbor -> target
front + two neighbors -> target
```

The model sees the same condition availability patterns that inference will use.

## Condition Noise Policy

Front condition is always clean:

```text
z_front_condition = z_front
front_condition_mask = available
front_loss_weight = 0
```

Adjacent conditions are never randomly dropped. If a target view has adjacent graph neighbors,
those adjacent condition views are always included. They may be lightly corrupted:

```text
with probability p_noise:
  adjacent condition = (1 - sigma_cond) * z_adjacent + sigma_cond * eps

otherwise:
  adjacent condition = z_adjacent
```

Recommended initial values:

```text
p_noise = 0.30
sigma_cond sampled from [0.02, 0.15]
```

The purpose is to reduce the training/inference gap. During training, adjacent conditions are
ground-truth latents; during inference, adjacent conditions may be generated latents.

Front must not be noised by this policy. Front is the stable anchor. Unavailable adjacent slots
may still exist for fixed-shape batching when the target camera has fewer than two non-front
neighbors, but this is graph structure, not random dropout.

## Fixed Shape And Masks

The implementation should use fixed condition slots rather than dynamic per-rank shapes.

Recommended stream layout:

```text
stream 0: front condition
stream 1: adjacent condition slot A
stream 2: adjacent condition slot B
stream 3: target noisy stream
```

Unavailable adjacent slots are zero-filled and marked unavailable with masks. Slots are unavailable
only when the camera graph does not provide that many adjacent non-front condition views:

```text
condition_available = [1, 0/1, 0/1]
target_mask = 1 only for target stream
```

The target view, adjacent view IDs, and availability masks must be sampled on rank 0 and
broadcast to all ranks. DDP ranks must never independently choose target/condition layouts.

## Geometry Is Mandatory

P5 must not rely on RGB latents alone. Every stream receives explicit camera geometry.

The public batch boundary remains:

```text
z_all: B x 6 x 16 x T_lat x H_lat x W_lat
K: B x 6 x 3 x 3
E: B x 6 x 4 x 4
T_anchor_front: B x T_lat x 4 x 4
text_emb / text_mask
```

No raw egomotion is exposed to training or inference. `T_anchor_front` is the only per-frame
trajectory tensor crossing the dataset boundary.

For each camera stream, compute its per-frame anchor-frame camera transform:

```text
E_front_cam = inverse(E_front) @ E_cam
E_anchor_cam[t] = T_anchor_front[t] @ E_front_cam
```

Then compute dynamic Plucker rays:

```text
rays = compute_plucker_rays(K, E_anchor_cam)
```

Each token receives:

```text
token =
  Wan/VACE patch token
  + view embedding
  + role embedding
  + availability embedding
  + dynamic Plucker ray embedding
  + front trajectory embedding
```

This is the spatial-temporal geometry signal. The model must know not only what RGB content is
visible, but also which camera each stream represents, where that camera is relative to the
front anchor at each latent frame, and which ray each token corresponds to.

## VACE Context

Use VACE-style context channels for all fixed streams:

```text
vace_context = concat(inactive_latent, reactive_latent, latent_mask)
```

Front condition:

```text
inactive_latent = z_front
reactive_latent = 0
latent_mask = 0
available = 1
```

Available adjacent condition:

```text
inactive_latent = z_adjacent_condition
reactive_latent = 0
latent_mask = 0
available = 1
```

Unavailable adjacent condition:

```text
inactive_latent = 0
reactive_latent = 0
latent_mask = 0
available = 0
```

Target stream:

```text
inactive_latent = 0
reactive_latent = 0
latent_mask = 1
available = 1
```

The denoising input `x` contains clean condition latents in condition slots and the noisy target
latent in the target slot.

## Attention Layout

Base Wan/VACE self-attention remains per stream. Additional P5 graph attention is target-centric:

```text
Q = target tokens
K,V = available condition tokens
```

Use synchronized temporal windows:

```text
target[t] attends to condition[t - w : t + w]
```

Initial default:

```text
w = 2 latent frames
```

The target attends to:

```text
front condition
available adjacent conditions
```

Condition streams are read-only in P5 graph attention. They are not updated by the target.

## Training Loss

Only the target stream contributes to the flow-matching loss:

```text
z_target_sigma = (1 - sigma) * z_target + sigma * eps
v_target = eps - z_target
L = mean(||v_pred_target - v_target||^2)
```

Condition streams have zero loss.

Metrics should include:

```text
loss
target_view
condition_view_ids
condition_available_mask
adjacent_condition_noise_sigma_mean
front_translation_norm_mean/max
front_rotation_angle_max
training_method = "p5_graph_single_target_completion"
```

## Inference Plan

Inference starts with only front available:

```text
available = {front}
```

Generate views in graph order:

```text
1. front -> cross_left
2. front -> cross_right
3. front + cross_left -> rear_left
4. front + cross_right -> rear_right
5. front + rear_left + rear_right -> rear
```

Generated views become optional adjacent conditions for later target views. The same fixed-slot
mask mechanism is used:

```text
front slot: clean front
adjacent slots: generated or unavailable
target slot: current noisy target
```

The model can also run front-only for any target view by marking adjacent slots unavailable.

## Expected Benefits

Compared with multi-target P5:

```text
lower peak VRAM
clearer one-target denoising objective
rank-synchronized fixed shapes
explicit camera geometry
natural autoregressive graph inference
```

The cost is that full multi-view consistency is no longer solved in one joint denoising pass.
If needed, a later refinement stage can jointly polish all generated views.

## Non-Goals

Do not:

```text
crop frames or latents to make the smoke pass
drop camera intrinsics/extrinsics
let each rank sample its own target/condition graph
train only from RGB without Plucker rays and camera pose
expose raw egomotion to training/inference APIs
```
