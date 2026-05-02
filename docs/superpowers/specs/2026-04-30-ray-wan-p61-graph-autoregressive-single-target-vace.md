# Ray_WAN P6.1: Graph-Guided Autoregressive Single-Target VACE

Date: 2026-04-30

This document defines P6.1, the memory-aware version of graph-guided autoregressive
single-target generation. P6.1 replaces the P6 four-full-stream VACE pass with a two-stream
VACE backbone plus an external graph condition bank.

P6.1 is additive. It must not mutate P3, P4, P5, or the current P6 entrypoints unless a later
implementation spec explicitly says so.

## Core Definition

P6.1 uses one unified model to generate one target camera at a time:

```text
M_theta(
  front latent,
  target noisy latent,
  condition bank latents,
  target camera geometry,
  condition camera geometry
) -> target velocity
```

The same model generates:

```text
cross_left
cross_right
rear_left
rear_right
rear
```

This is synchronized missing-view completion, not future prediction.

## Inference Graph

Use this fixed graph order:

| Step | Target        | Condition Views                  |
| ---- | ------------- | -------------------------------- |
| 1    | `cross_left`  | `front`                          |
| 2    | `cross_right` | `front`                          |
| 3    | `rear_left`   | `front + cross_left`             |
| 4    | `rear_right`  | `front + cross_right`            |
| 5    | `rear`        | `front + rear_left + rear_right` |

Generated neighbor latents should be reused directly as later condition latents. Do not decode
and re-encode unless a separate visualization or post-processing step explicitly needs RGB.

## Fixed Interface

The model always receives:

```text
target slot: 1
condition slots: 3
```

The logical condition layout is:

```text
cond0 = front
cond1 = neighbor A or PAD
cond2 = neighbor B or PAD
target = current target view
```

Examples:

```text
target = cross_left
cond0 = front
cond1 = PAD
cond2 = PAD

target = rear_left
cond0 = front
cond1 = cross_left
cond2 = PAD

target = rear
cond0 = front
cond1 = rear_left
cond2 = rear_right
```

The fixed interface prevents per-rank dynamic graph shapes:

```text
target_latent: B x 16 x T_lat x H_lat x W_lat
condition_latents: B x 3 x 16 x T_lat x H_lat x W_lat
condition_available_mask: 3
target_view_id: scalar
condition_view_ids: 3
```

Rank 0 samples the target view during training and broadcasts it to all ranks. Every rank derives
the same condition slots from the graph.

## Main Memory Decision

Only two streams enter the full Wan2.1-VACE backbone:

```text
stream 0: front condition stream
stream 1: target noisy stream
```

Adjacent condition views do not run through the full VACE/Wan backbone. They enter an external
condition bank and are used as cross-attention K/V memory.

This is the key memory fix versus P6:

```text
P6:   front + adjacent A + adjacent B + target = 4 full VACE streams
P6.1: front + target = 2 full VACE streams
      adjacent views = external condition memory
```

## VACE Context

VACE context is built only for the two backbone streams.

Front stream:

```text
inactive_latent = z_front_condition
reactive_latent = 0
latent_mask = 0
```

Target stream:

```text
inactive_latent = 0
reactive_latent = 0
latent_mask = 1
```

The target denoising input is:

```text
z_target_sigma = (1 - sigma) * z_target + sigma * eps_target
```

The target stream is the only stream with training loss.

## Condition Noise Policy

### Front Condition

Front is the stable observed anchor:

```text
95% clean
5% very light noise
```

Initial front corruption range:

```text
sigma_front_cond ~ Uniform(0.005, 0.03)
```

This should be applied rarely and lightly. The front view must remain the most reliable condition.

### Neighbor Conditions

Neighbor conditions are never randomly dropped. PAD exists only when the graph does not provide
that neighbor.

Available neighbor conditions are clean or lightly noised:

```text
z_neighbor_condition = (1 - sigma_neighbor) * z_neighbor + sigma_neighbor * eps
```

Initial neighbor corruption range:

```text
sigma_neighbor_cond ~ Uniform(0.02, 0.15)
```

The purpose is to reduce the train/inference gap because inference neighbors are generated
latents, not ground-truth latents.

## Camera Geometry Boundary

The public batch boundary remains P4/P5 style:

```text
z_all: B x 6 x 16 x T_lat x H_lat x W_lat
K: B x 6 x 3 x 3
E: B x 6 x 4 x 4
T_anchor_front: B x T_lat x 4 x 4
text_emb / text_mask
```

No raw egomotion or vehicle-frame tensor is exposed to training or inference APIs.

Per camera and latent frame:

```text
T_anchor_cam[v, t] = T_anchor_front[t] @ inverse(E_front) @ E_cam[v]
```

Dynamic Plucker rays are computed for target, front, and condition bank views:

```text
rays[v, t] = compute_plucker_rays(K[v], T_anchor_cam[v, t])
```

P6.1 must not rely on RGB/latent appearance alone. View IDs, Plucker rays, relative camera pose,
and trajectory embeddings are mandatory conditioning signals.

## Time-Window Relative Pose

This is required.

For target view `y` at latent frame `t`, and condition view `c` at latent frame `tau`, compute:

```text
T_rel[y,t,c,tau] = inverse(T_anchor_cam[y,t]) @ T_anchor_cam[c,tau]
```

The attention window is:

```text
tau in [t - k, t + k]
k = 2
```

Same-time relative pose mostly captures fixed rig extrinsics. Time-window relative pose also
captures ego-motion displacement when `tau != t`, which is important for disocclusion and for
preventing the model from solving the problem with RGB correlations alone.

Encode `T_rel` with a relative-pose MLP. A practical input representation is:

```text
translation: 3
rotation log vector: 3
optional flattened rotation residual or distance scalars
```

The relative-pose embedding should be injected into condition memory and/or cross-attention bias.

## Target Stream Embedding

The target stream is:

```text
h_y =
  patch_embed(z_target_sigma)
  + target_view_embedding
  + target_Plucker_embedding
  + target_role_embedding
  + target_noise/time embedding
  + ego_motion_embedding
```

The target stream runs through the Wan2.1-VACE backbone self-attention and FFN stack.

## Front Backbone Stream Embedding

The front backbone stream is:

```text
h_front =
  patch_embed(z_front_condition)
  + front_view_embedding
  + front_Plucker_embedding
  + condition_role_embedding
  + condition_type_embedding(front_observed)
  + ego_motion_embedding
```

The front stream provides a clean anchor inside the VACE backbone.

## External Condition Bank

The condition bank has three fixed slots:

```text
cond0 = front
cond1 = neighbor A or PAD
cond2 = neighbor B or PAD
```

Each condition token starts as:

```text
h_c =
  condition_patch_embed(z_c)
  + condition_view_embedding
  + condition_Plucker_embedding
  + condition_type_embedding
  + availability_embedding
  + ego_motion_embedding
```

Condition types:

```text
front_observed
neighbor_condition
PAD
```

PAD slots are masked out of attention.

## Condition Bank Encoder

Condition bank tokens should not be raw patch embeddings. Use a light condition encoder:

```text
condition tokens
  -> 2-4 lightweight adapter/transformer blocks
  -> dense memory
  -> Perceiver-style resampler
  -> semantic memory
```

Outputs:

```text
m_dense: B x S x T_lat x N x D
m_sem:   B x S x T_lat x M x D
```

where:

```text
S = 3 condition slots
N = H_tok * W_tok
M = 64 or 128
```

Dense memory preserves local detail. Semantic memory provides compressed scene structure.

## Graph Cross-Attention

At selected Wan/VACE blocks:

```text
blocks = [5, 11, 17, 23, 29, 35]
```

the target stream receives condition memory:

```text
h_target <- h_target + graph_cross_attention(...)
```

Condition streams are read-only. The cross-attention is one-way:

```text
condition -> target
```

Use two memory paths:

```text
semantic graph attention:
  Q = target tokens
  K,V = semantic memory

dense graph attention:
  Q = target tokens
  K,V = dense memory
```

## SDPA / Flash Attention Requirement

Dense memory attention must not use naive all-token `nn.MultiheadAttention` over the full
spatiotemporal memory. Use:

```text
torch.nn.functional.scaled_dot_product_attention
```

and rely on PyTorch SDPA dispatch to use flash or memory-efficient kernels when available.

Dense attention must be time-windowed:

```text
target_t -> condition_{t-2:t+2}
```

Semantic attention may be broader because `M << N`, but should still respect availability masks.

If memory is still high, chunk dense attention by frame or spatial token blocks. Do not crop the
input frames or latents to make the smoke pass.

## Geometry-Aware Cross-Attention

The first implementation may inject relative pose as an additive embedding into condition K/V.

Preferred attention score form:

```text
softmax(QK^T / sqrt(d) + b_geo + b_slot + b_time) V
```

where:

```text
b_geo: target ray, condition ray, time-window relative pose
b_slot: front / neighbor / PAD slot type
b_time: local temporal offset tau - t
```

The minimal acceptable implementation is:

```text
condition K/V includes:
  condition Plucker embedding
  time-window relative pose embedding
  condition slot/type embedding
```

This keeps geometry in the cross-attention even before adding explicit pairwise bias.

## Sigma-Aware Memory Gates

High-noise and low-noise stages use different condition information:

```text
high sigma:
  semantic memory stronger
  dense memory weaker

low sigma:
  semantic memory weaker
  dense memory stronger
```

Use learnable gates:

```text
g_sem = MLP(sigma)
g_dense = MLP(sigma)
```

The graph attention output projections and gates should be initialized conservatively:

```text
out_proj = 0
gate starts near 0
```

This preserves the pretrained VACE behavior at initialization.

## Training

Single-stage training:

```text
1. sample synchronized 6-view latent-cache clip
2. rank 0 samples target view y
3. broadcast target view to all ranks
4. build fixed condition slots from graph
5. corrupt front with 5% very-light noise
6. corrupt available neighbors with light noise
7. add flow-matching noise to target
8. build dynamic Plucker rays and time-window relative poses
9. encode condition bank into dense + semantic memory
10. run front+target through Wan2.1-VACE backbone
11. inject graph cross-attention at selected blocks
12. compute loss only on target
```

Loss:

```text
L = mean(||v_pred_target - (eps_target - z_target)||^2)
```

Metrics:

```text
loss
target_view
condition_view_ids
condition_available_mask
front_condition_noise_sigma_mean/max
neighbor_condition_noise_sigma_mean/max
front_translation_norm_mean/max
front_rotation_angle_max
training_method = "p61_graph_autoregressive_single_target_vace"
```

## Inference

Use the graph order:

```text
cross_left  = sample(target=cross_left,  cond=[front, PAD, PAD])
cross_right = sample(target=cross_right, cond=[front, PAD, PAD])
rear_left   = sample(target=rear_left,   cond=[front, cross_left, PAD])
rear_right  = sample(target=rear_right,  cond=[front, cross_right, PAD])
rear        = sample(target=rear,        cond=[front, rear_left, rear_right])
```

All generated views should be kept in latent form for later conditions.

Use shared-private target initialization noise across all five targets:

```text
eps_v = alpha * eps_shared + sqrt(1 - alpha^2) * eps_private_v
```

Initial alpha:

```text
alpha = 0.3 or 0.5
```

## Trainable Parameters

Freeze:

```text
VAE
text encoder
majority of Wan2.1-VACE base weights
```

Train:

```text
LoRA on selected VACE/Wan attention layers
condition bank encoder
semantic resampler
graph cross-attention
Plucker MLP
relative pose MLP
view embeddings
condition type/slot/availability embeddings
sigma-aware gates
```

## Risks And Mitigations

### Risk: Neighbor memory is too shallow

Mitigation:

```text
use 2-4 lightweight condition encoder blocks
add Perceiver semantic memory
increase encoder depth only if smoke and loss behavior justify it
```

### Risk: Dense memory attention is still expensive

Mitigation:

```text
SDPA / flash attention
time-windowed dense attention
frame or spatial chunking if needed
never crop to pass smoke
```

### Risk: Autoregressive error propagation

Mitigation:

```text
light neighbor corruption in training
front always available
eventual optional refinement stage, outside this spec
```

### Risk: Model ignores geometry and uses RGB correlations

Mitigation:

```text
dynamic Plucker for all target/condition tokens
time-window relative pose embeddings are required
condition/target view embeddings are required
geometry-conditioned cross-attention is required
```

## Non-Goals

Do not implement in this stage:

```text
bundle refinement
global panorama adjustment
joint all-view denoising
latent or RGB crop to make smoke pass
one separate model per view
raw egomotion API inputs
```

