# Ray_WAN P5: VACE Synchronized Front-Conditioned Multi-View Completion

Date: 2026-04-30

This document is the implementation guide for P5. P5 is a new family and must not modify
P3/P4 training, inference, or checkpoint paths.

## Task

Given a front-view video over the same time span:

```text
front_{1:T}
```

generate synchronized target-view videos:

```text
{cross_left, cross_right, rear_left, rear_right, rear}_{1:T}
```

This is synchronized missing-view completion. It is not future prediction and not single-frame
image-to-video.

## Backbone

P5 uses Wan2.1-VACE-14B, not Wan2.1-I2V. The model family is:

```text
P5 = Wan2.1-VACE + front-conditioned multi-view completion adapters
```

Wan2.1-I2V remains available through the Wan21-P3/P4 family. P5 checkpoints are separate and
use a P5 metadata marker.

## Public Data Boundary

The public batch boundary follows P4:

```text
z_all: B x 6 x 16 x T_lat x H_lat x W_lat
K: B x 6 x 3 x 3
E: B x 6 x 4 x 4
T_anchor_front: B x T_lat x 4 x 4
text_emb / text_mask
```

P5 does not expose raw egomotion or vehicle-frame data. Motion embeddings are derived internally
from `T_anchor_front`.

## VACE Latent Context

P5 uses VACE-style context channels. For every stream:

```text
vace_context = concat(inactive_latent, reactive_latent, latent_mask)
```

with:

```text
inactive_latent: 16 channels
reactive_latent: 16 channels
latent_mask: 64 channels
total: 96 channels
```

Front stream is known:

```text
inactive_latent = z_front
reactive_latent = 0
latent_mask = 0
```

Target streams are unknown:

```text
inactive_latent = 0
reactive_latent = 0
latent_mask = 1
```

The denoising latent `x` still contains the clean front stream and noisy target streams.

## Token Conditioning

Each token receives:

```text
h =
  VACE/base patch token
  + view_embedding
  + Plucker ray embedding
  + trajectory embedding
  + condition role embedding
```

### View Embedding

One learned embedding per camera:

```text
front, cross_left, cross_right, rear_left, rear_right, rear
```

### Dynamic Plucker Embedding

P5 reuses P4 dynamic rays. The per-frame target camera transforms are derived from:

```text
T_anchor_front @ inv(E_front) @ E_cam
```

and passed through `compute_plucker_rays` with the dynamic `E.ndim == 5` path.

### Trajectory Embedding

P5 derives relative motion from `T_anchor_front`:

```text
Delta_T_t = inverse(T_anchor_front[t - 1]) @ T_anchor_front[t]
motion_vec_t = [dx, dy, dz, rx, ry, rz]
```

where `r*` is the SO(3) log vector. This embedding is broadcast to all views and tokens at
the same latent time.

### Role Embedding

```text
front source: condition role
target views: generation role
```

The front stream is never a denoising target.

## Noise

Front stream remains clean by default:

```text
z_front_input = z_front
```

Target streams use flow-matching noise:

```text
z_target_sigma = (1 - sigma) * z_target + sigma * eps_target
v_target = eps_target - z_target
```

P5 uses shared-private multi-view target noise:

```text
eps_v = alpha * eps_shared + sqrt(1 - alpha^2) * eps_private_v
```

`alpha` is configurable and defaults to `0.5`.

## Attention

P5 inserts additional modules at selected Wan/VACE blocks:

```text
cross_view_blocks = [5, 11, 17, 23, 29, 35]
```

The inserted modules are zero/gate initialized so the pretrained VACE prior is not disrupted
at initialization.

### Synchronized Front-To-Target Attention

Targets query front tokens around the same latent time:

```text
Q = target_view[t]
K,V = front[t - k : t + k]
```

`k` is configurable and defaults to `2`. The front stream is read-only and is not updated by
target tokens.

### Adjacent Target Cross-View Attention

P5 uses a fixed camera graph:

```text
front <-> cross_left
front <-> cross_right
cross_left <-> rear_left
cross_right <-> rear_right
rear_left <-> rear
rear_right <-> rear
```

Each target stream queries adjacent streams at the same latent time. The front stream remains
read-only.

## P5 Block Layout

The effective block layout is:

```text
1. VACE/base Wan block
2. target = target + synchronized front-to-target cross attention
3. target = target + adjacent target cross-view attention
```

Wan/VACE native self-attention and cross-frame behavior remain inside the base block. P5 adapters
provide explicit synchronized front reading and adjacent multi-view coupling.

## Training

The canonical P5 training target is all non-front views:

```text
target_views = [1, 2, 3, 4, 5]
```

Loss is applied only to target streams:

```text
L = mean(||v_pred_target - v_target||^2)
```

Front loss is always zero.

Metrics include:

```text
loss
sigma_mean/min/max
target_views
shared_noise_alpha
front_translation_norm_mean/max
front_rotation_angle_max
sync_temporal_window
training_method = "p5_vace_sync_front_multiview_completion"
```

## Inference

Inference receives:

```text
front_rgb/video
K_all
E_all
T_anchor_front
text prompt
```

The loop:

```text
1. encode front video
2. initialize all target views using shared-private noise
3. keep front latent clean at every denoising step
4. denoise target latents using P5 VACE adapters
5. decode target views
```

## Isolation

P5 must be additive. It may reuse P4 transforms and Plucker code, but must not mutate:

```text
P3/P4 configs
P3/P4 training entrypoints
P3/P4 inference entrypoints
P3/P4 checkpoint format
Wan21-P3/P4 entrypoints
```

## Validation

Minimum validation:

```text
pytest tests/test_p5_training.py tests/test_p5_inference.py -v
pytest tests/test_p3_training.py tests/test_p4_training.py tests/test_wan21_training.py -v
```

GPU smoke:

```text
2GPU P5 VACE 10-step latent-cache smoke
```

Success criteria:

```text
train_log_p5.jsonl has 10 rows
loss is finite
step checkpoint contains p5_lora.pt, shared_modules.pt, metadata.json
stderr has no traceback
front stream remains preserved during inference
```
