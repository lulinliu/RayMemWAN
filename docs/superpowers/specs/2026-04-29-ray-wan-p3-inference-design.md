# Ray_WAN P3 Inference Design

Date: 2026-04-29

## Goal

Add an inference path for the P3 training method without changing the existing V1/P2 training or inference code paths.

P3 inference should answer one question first: given a front video and target camera intrinsics/extrinsics, can the P3 model generate camera-conditioned target-view videos with the same stream structure it saw during P3 training?

This is smoke inference, not a final demo pipeline.

## Non-Goals

- Do not modify current V1/P2 training code.
- Do not change `RayWanDiT` or `RayWanDiTP3` training semantics.
- Do not change checkpoint format.
- Do not assume high-noise P3 LoRA exists.
- Do not treat full denoise from sigma 1.0 as the only correctness signal while only low-noise P3 has been trained.

## Existing P3 Training Contract

P3 training uses four streams:

```text
stream 0: source front, clean latent, role=source, view_id=0, timestep=0
stream 1: target noisy latent, role=target, view_id=random target
stream 2: target noisy latent, role=target, view_id=random target
stream 3: target noisy latent, role=target, view_id=random target
```

The three target views are sampled from all six global camera IDs, so the front camera can appear as a generated target while also existing as the clean source stream.

The model receives camera conditioning by adding token-level condition embeddings:

```text
hidden += PluckerMLP(plucker_for_stream_camera)
hidden += CamIDEmbed(global_view_id)
hidden += RoleEmbed(source_or_target)
```

Cross-view attention is complete bidirectional attention across the active streams.

## Recommended First Inference Mode

The first supported mode should be canonical 3-target inference:

```text
source front + exactly 3 target views
```

This matches P3 training stream count exactly and avoids a stream-count train/infer gap.

Example:

```text
target_views = [1, 3, 5]
stream_view_ids = [0, 1, 3, 5]
stream_role_ids = [0, 1, 1, 1]
```

If target views include front:

```text
target_views = [0, 2, 5]
stream_view_ids = [0, 0, 2, 5]
stream_role_ids = [0, 1, 1, 1]
```

This is valid. The first stream is the clean source front. The second stream is a generated front target.

## Experimental Modes

Two optional modes can be added after the canonical path is working:

1. `all-target`
   - source front plus five target streams.
   - Convenient for generating all non-source outputs in one denoise pass.
   - Distribution risk: P3 training used four streams, not six.

2. `tiled-triplets`
   - Run multiple canonical triplets, such as `[1, 2, 3]` and `[3, 4, 5]`.
   - Useful for smoke visualization and overlap checks.
   - Distribution is training-matched per pass, but separate passes do not share denoise state.

Canonical 3-target inference is the default and the only mode required for first acceptance.

## Data Flow

Inputs:

- `front_rgb`: `(T, 3, H, W)` raw uint8-like RGB or float raw 0..255.
- `K_all`: `(6, 3, 3)`.
- `E_all`: `(6, 4, 4)`.
- `text_emb`, `text_mask`.
- `null_emb`, `null_mask`.
- `target_views`: exactly three global camera IDs for canonical mode.

Front video preprocessing:

```text
front_rgb -> normalize to [-1, 1] -> VAE encode -> z_front
```

For T=41, expected latent shape is:

```text
z_front: (16, 11, 60, 104)
```

Target initialization:

```text
z_targets = randn(3, 16, 11, 60, 104)
```

Stream construction:

```text
z_streams = cat([
    z_front clean,
    z_target_0 noisy,
    z_target_1 noisy,
    z_target_2 noisy,
])

z_streams shape: (1, 4, 16, 11, 60, 104)
stream_view_ids: (4,)
stream_role_ids: (4,)
```

Plucker construction:

```text
plucker_all = compute_plucker_rays(K_all[None], E_all[None], h_tok=30, w_tok=52)
plucker_streams = plucker_all[:, stream_view_ids]
plucker_streams = plucker_streams[:, :, :latent_frames]
```

No image is needed to compute Plucker rays. Target camera condition comes from the target view's own `K/E`, plus global camera ID embedding.

## Denoising Loop

At every sigma step:

1. Force source stream back to clean front latent.
2. Run conditional P3 model.
3. Run unconditional P3 model.
4. Apply CFG.
5. Update only through the returned velocity field.
6. Force source stream back to clean front latent again.

Pseudo-code:

```text
for sigma, sigma_next in schedule:
    z_streams[:, 0] = z_front

    v_cond = low_or_high_p3(
        z_streams, sigma, text_emb, text_mask,
        plucker_streams, stream_view_ids, stream_role_ids,
    )
    v_uncond = low_or_high_p3(
        z_streams, sigma, null_emb, null_mask,
        plucker_streams, stream_view_ids, stream_role_ids,
    )
    v = v_uncond + guide_scale * (v_cond - v_uncond)

    z_streams = z_streams + (sigma_next - sigma) * v
    z_streams[:, 0] = z_front
```

The flow matching convention matches training:

```text
z_sigma = (1 - sigma) * z0 + sigma * eps
v_target = eps - z0
```

Therefore Euler sampling uses:

```text
z_next = z_current + (sigma_next - sigma) * v_pred
```

## High/Low Expert Policy

If only low-noise P3 checkpoint exists:

- Default smoke should use `start_sigma=0.9`.
- This tests the low-noise P3 model in the range it trained for.
- Full denoise from `start_sigma=1.0` may still look like noise because high-noise P3 is untrained.

If both low-noise and high-noise P3 checkpoints exist:

```text
sigma > 0.9  -> high P3
sigma <= 0.9 -> low P3
```

If high checkpoint is missing and user explicitly requests full denoise:

- Use unmodified high expert only as an experimental smoke option.
- Mark output metadata as `high_p3_checkpoint_missing=true`.
- Do not interpret noisy output as proof that low P3 failed.

## New Files

Additive files only:

```text
ray_wan/inference/teacher_p3.py
ray_wan/scripts/inference_p3_smoke.py
tests/test_p3_inference.py
slurm/inference_p3_smoke_1gpu.sbatch
```

No existing training file needs to change for first implementation.

## teacher_p3.py API

Proposed objects:

```python
@dataclass
class RayWanP3InferenceBundle:
    vae: object
    low_dit: torch.nn.Module
    high_dit: torch.nn.Module | None
    text_encoder: TextEncoderLike
    scheduler: FlowMatchScheduler
```

Main function:

```python
def inference_p3(
    front_rgb: torch.Tensor,
    K_all: torch.Tensor,
    E_all: torch.Tensor,
    text_prompt: str,
    target_views: list[int],
    bundle: RayWanP3InferenceBundle,
    num_steps: int = 40,
    guide_scale: float = 3.5,
    start_sigma: float = 0.9,
    high_switch_sigma: float = 0.9,
    use_high_expert: bool = False,
) -> torch.Tensor:
    ...
```

Return:

```text
pred_targets: (num_targets, 3, T, H, W)
```

## inference_p3_smoke.py

Responsibilities:

1. Load config and checkpoint.
2. Select one or more UUIDs.
3. Load front video, GT target videos, K/E, text cache.
4. Run canonical P3 inference.
5. Write:

```text
front_input.mp4
gt_view_<id>.mp4
pred_view_<id>.mp4
comparison_grid.mp4
config_used.json
summary.json
```

Default smoke:

```text
target_views = [1, 3, 5]
start_sigma = 0.9
num_steps = 40
guide_scale = 3.5
```

## Tests

`tests/test_p3_inference.py` should cover:

1. Canonical stream construction shape:
   - `z_streams`: `(B, 4, 16, T, H, W)`.
   - `stream_view_ids`: `[0, *target_views]`.
   - `stream_role_ids`: `[0, 1, 1, 1]`.

2. Target views can include front:
   - target `[0, 2, 5]` creates stream view IDs `[0, 0, 2, 5]`.

3. Source front is preserved:
   - after one or more mock sampler steps, source stream remains exactly equal to `z_front`.

4. Plucker indexing uses global target IDs:
   - target view 5 uses `plucker_all[:, 5]`, not local index 3.

5. CFG calls conditional and unconditional paths with identical stream IDs and Plucker tensors.

6. Output shape is `(3, 3, T, H, W)` for canonical mode.

CPU mock tests should not load the 14B checkpoint.

## Smoke Validation

First GPU smoke:

```text
1 GPU
1 UUID
target_views = [1, 3, 5]
start_sigma = 0.9
num_steps = 10
walltime = 20 min
```

Acceptance:

- Script runs end-to-end.
- Output mp4s exist.
- Comparison grid exists.
- No OOM.
- No traceback.
- Source-front preserved assertion passes.

Second visual smoke:

```text
1 GPU
1 UUID
target_views = [1, 3, 5]
start_sigma = 0.9
num_steps = 40
walltime = 55 min
```

Acceptance:

- Output videos can be inspected.
- If results are blurry or weak, classify as training progress issue.
- If results are pure snow at `start_sigma=0.9`, debug P3 inference or checkpoint loading before blaming high-noise.

## Known Risks

1. Low-only P3 cannot prove full denoise quality from sigma 1.0.
2. All-target inference may be out-of-distribution because P3 trained on four streams.
3. If target includes front, the generated front target may not match the clean source front early in training.
4. CFG doubles memory and time.
5. Untrained high P3 can dominate visual failure for full denoise.

## Decision

Implement canonical 3-target P3 inference first, defaulting to `start_sigma=0.9`.

After that path is stable, add optional all-target or tiled-triplets modes only for visual exploration.
