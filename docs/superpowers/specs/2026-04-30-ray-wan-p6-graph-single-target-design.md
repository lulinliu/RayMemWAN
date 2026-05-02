# Ray_WAN P6: VACE Graph-Conditioned Single-Target Completion

Date: 2026-04-30

P6 is the additive implementation target for graph-conditioned single-target P5-style completion.
It does not modify P3, P4, or the existing multi-target P5 path.

## Objective

Given a clean synchronized front video, generate one synchronized target-view video at a time:

```text
front_{1:T} + graph adjacent conditions -> target_view_{1:T}
```

The target view is one of:

```text
cross_left, cross_right, rear_left, rear_right, rear
```

P6 is not future prediction. The target video is aligned to the same timestamps as the front video.

## Fixed Stream Layout

P6 always uses four stream slots:

```text
stream 0: front condition, always clean and available
stream 1: adjacent condition A, available if present in the camera graph
stream 2: adjacent condition B, available if present in the camera graph
stream 3: target noisy stream
```

The shape is fixed across ranks and steps:

```text
z_streams: B x 4 x 16 x T_lat x H_lat x W_lat
```

Unavailable adjacent slots are zero-filled and marked unavailable. They occur only because some
target cameras have fewer than two non-front graph neighbors. There is no random condition dropout.

## Camera Graph

Use the fixed camera graph:

```text
front <-> cross_left
front <-> cross_right
cross_left <-> rear_left
cross_right <-> rear_right
rear_left <-> rear
rear_right <-> rear
```

Front is always included as stream 0. Adjacent condition slots use non-front graph neighbors of
the target view.

Examples:

```text
target = cross_left
streams = front, rear_left, unavailable, cross_left

target = rear_left
streams = front, cross_left, rear, rear_left

target = rear
streams = front, rear_left, rear_right, rear
```

## Sampling

For training, rank 0 samples one non-front target view and broadcasts it to all ranks. All ranks
derive the same adjacent slots and availability mask from the camera graph.

DDP ranks must never independently sample target views or stream layouts.

## Condition Noise Policy

Front condition is always clean:

```text
z_front_condition = z_front
front_available = 1
front_loss_weight = 0
```

Available adjacent condition views are not dropped. They are either clean or lightly noised:

```text
with probability p_noise:
  sigma_cond ~ Uniform(cond_noise_min, cond_noise_max)
  z_adj_condition = (1 - sigma_cond) * z_adj + sigma_cond * eps

otherwise:
  z_adj_condition = z_adj
```

Initial defaults:

```text
p_noise = 0.30
cond_noise_min = 0.02
cond_noise_max = 0.15
```

This simulates imperfect generated neighbors at inference time while preserving the assumption
that front is the stable clean anchor.

## Geometry Is Mandatory

P6 must not rely on RGB latents alone. It uses the same public camera boundary as P4/P5:

```text
z_all: B x 6 x 16 x T_lat x H_lat x W_lat
K: B x 6 x 3 x 3
E: B x 6 x 4 x 4
T_anchor_front: B x T_lat x 4 x 4
text_emb / text_mask
```

Per stream, compute dynamic camera transforms:

```text
E_front_cam = inverse(E_front) @ E_cam
E_anchor_cam[t] = T_anchor_front[t] @ E_front_cam
```

Then compute dynamic Plucker rays:

```text
rays = compute_plucker_rays(K, E_anchor_cam)
```

Every token receives:

```text
Wan/VACE patch token
+ view embedding
+ role embedding
+ availability embedding
+ dynamic Plucker ray embedding
+ front trajectory embedding
```

The model knows which camera each stream represents, which fixed slot is available, and which
per-frame 3D ray each token belongs to.

## VACE Context

Use VACE context channels:

```text
vace_context = concat(inactive_latent, reactive_latent, latent_mask)
```

Front and available adjacent conditions:

```text
inactive_latent = condition latent
reactive_latent = 0
latent_mask = 0
```

Unavailable adjacent slot:

```text
inactive_latent = 0
reactive_latent = 0
latent_mask = 0
```

Target:

```text
inactive_latent = 0
reactive_latent = 0
latent_mask = 1
```

## Attention

Wan/VACE native self-attention remains per stream. P6 adds target-centric graph condition
attention at selected blocks:

```text
Q = target tokens
K,V = available condition tokens
```

Use synchronized temporal windows:

```text
target[t] attends to condition[t - w : t + w]
```

Condition streams are read-only. Only the target stream receives the graph attention residual.

## Loss

Only the target stream has flow-matching loss:

```text
z_target_sigma = (1 - sigma) * z_target + sigma * eps
v_target = eps - z_target
L = mean(||v_pred_target - v_target||^2)
```

Condition streams have zero loss.

## Inference

Use graph-order autoregressive inference:

```text
1. front -> cross_left
2. front -> cross_right
3. front + cross_left -> rear_left
4. front + cross_right -> rear_right
5. front + rear_left + rear_right -> rear
```

Generated adjacent views are supplied through the same fixed adjacent slots.

