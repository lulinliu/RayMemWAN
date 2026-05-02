# Ray_WAN P4 Front-Pose Conditioning Design

Date: 2026-04-29

## Goal

Condition the P3 multi-view diffusion model on the **per-frame world pose of the front camera**, so that the model learns multi-view view synthesis under real driving motion rather than under the static-rig assumption.

The single new datum per clip — and the only trajectory concept anywhere in P4 — is:

```
T_anchor_front: (T_lat, 4, 4)
    SE(3); the front camera's pose at each latent frame, expressed in
    the clip-anchor frame (= the front camera's pose at the clip's t=0).

T_anchor_front[0] == I   by construction.
```

The other 5 cameras' per-frame anchor-frame poses are derived from `T_anchor_front` and the static rig calibration as a one-line matrix multiply at training/inference time:

```
E_anchor_cam_i(t) = T_anchor_front(t) @ E_front_cam_i
    where E_front_cam_i is the static rig offset of camera i relative to
    the front camera (computed once per clip from rig calibration).
```

This is the entire trajectory interface. The model, the inference API, the checkpoint format, the sidecar file, the user's downstream code — they all see exactly one trajectory tensor: `T_anchor_front`.

P4 is a **conditioning upgrade, not an architecture upgrade**. No new learnable modules. P3 checkpoints warm-start P4 directly because the `state_dict` is identical.

## Non-Goals

- Do not change the P3 stream contract (still 1 source + 3 target streams during training).
- Do not change `RayWanDiTP3`, `RayCrossViewAttentionP3`, `PluckerMLP`, `CamIDEmbed`, or `RoleEmbed`.
- Do not change loss formulation, sigma sampling, or stage A/B partitioning.
- Do not introduce pose dropout. Front pose is always available in this dataset.
- Do not invalidate the existing latent cache. Front pose is loaded as a sidecar.
- Do not modify any V1 / P2 / P3 file.

## Existing P3 Contract Recap

Streams: `(B, 4, 16, T_lat, H, W)`.
- Stream 0: clean source front, role 0, view_id 0, time 0.
- Streams 1..3: noisy targets, role 1, view_ids ∈ random sample of 3 unique IDs from `range(6)` (front may appear).

Plucker: `(B, S, T_lat, 6, h_tok, w_tok)`. Currently the time dimension is a `broadcast` of a single time-invariant computation (LATENT_TIME=21 hard-coded in [ray_wan/models/plucker.py:8](ray_wan/models/plucker.py#L8)). Camera extrinsics fed to plucker are `(B, 6, 4, 4)`, which is the **rig calibration**, not the world pose of the cameras as the car moves.

Cross-view attention bias at blocks `(7, 15, 23, 31)`: `attn_mask = -alpha * line_distance(q_ray, k_ray)`. With time-invariant rays, the bias collapses to "what would two rays look like if the car never moved", which silently breaks cross-view geometry under any non-trivial driving motion.

## P4 Geometric Contract

For every clip, the pipeline holds a single `T_anchor_front` tensor of shape `(T_lat, 4, 4)` carrying the front camera's per-frame pose in the clip-anchor frame, with `T_anchor_front[0] == I`.

Per-camera anchor-frame pose is derived per training step:

```
E_front_cam_i := E_rig_front^(-1) @ E_rig_cam_i           # static, (6, 4, 4)
E_anchor_cam_i(t) := T_anchor_front(t) @ E_front_cam_i    # dynamic, (T_lat, 6, 4, 4)
```

Plucker rays are then computed from `K_all` and `E_anchor_cam(t)` per latent frame. Direction = unit ray in anchor frame; moment = origin × direction with origin in anchor frame.

Properties that fall out of this construction:

- `E_anchor_cam_0(0) = I` and `E_anchor_cam_i(0) = E_rig_front^(-1) @ E_rig_cam_i` (a pure rig offset). At `t=0`, P4's geometry collapses to "P3 with anchor at front origin" — numerically very close to current P3 behavior, hence warm-start safe.
- For `t > 0`, `E_anchor_cam_i(t)` reflects "where camera i actually was in the anchor world at time t". `_pairwise_ray_distance` between any two tokens (any stream, any latent time) becomes the **true 3D line distance** between their world rays. Static-scene cross-time / cross-view correspondences (e.g. a tree visible to front at t=0 and to cross_left at t=5) get geometric bias ≈ 0, which is the correct prior.

### Why no time-alignment penalty term

An earlier sketch suggested `attn_bias = -alpha * ray_distance - beta * |t_q - t_k|`. **This is wrong for driving multi-view.** As the front camera moves, the geometrically correct cross-view correspondence is *cross-time* (a static world point slides through the camera frusta over the clip). Penalizing time-mismatched matches would actively suppress the most informative signal P4 unlocks. The bias formula stays exactly as in P3.

## Front Pose at Latent Rate

Wan2.1 VAE has temporal stride `vae_stride[0] = 4`. With `clip_length = 41`:

```
T_lat = (T_clip - 1) // 4 + 1 = 11
```

`T_anchor_front` is a `(T_lat, 4, 4)` tensor: one 4×4 SE(3) per latent frame.

Latent frame ↔ RGB frame coverage:

| latent_idx | RGB frames covered | center RGB index |
|---|---|---|
| 0 | {0} (causal first frame) | 0.0 |
| 1 | [1..4] | 2.5 |
| 2 | [5..8] | 6.5 |
| 3 | [9..12] | 10.5 |
| 4 | [13..16] | 14.5 |
| 5 | [17..20] | 18.5 |
| 6 | [21..24] | 22.5 |
| 7 | [25..28] | 26.5 |
| 8 | [29..32] | 30.5 |
| 9 | [33..36] | 34.5 |
| 10 | [37..40] | 38.5 |

Helper, exact and unambiguous:

```python
def latent_center_rgb_index(latent_idx: int, vae_temporal_stride: int = 4) -> float:
    if latent_idx == 0:
        return 0.0
    return (latent_idx - 1) * vae_temporal_stride + (vae_temporal_stride - 1) / 2.0 + 1.0
```

Each latent frame's front pose is sampled at the **center RGB time** of its window. `target_timestamps` is the existing dataset field that lists each RGB frame's wall-clock time in microseconds (`int64`). The wall-clock time at fractional RGB index `r` is linearly interpolated from the integer `target_timestamps`:

```python
def latent_wall_clock_us(target_timestamps: list[int], latent_idx: int, stride: int = 4) -> int:
    """Returns wall-clock in microseconds (matches the unit of camera/egomotion timestamps)."""
    r = latent_center_rgb_index(latent_idx, stride)
    lo = math.floor(r)
    hi = min(lo + 1, len(target_timestamps) - 1)
    frac = r - lo
    return round((1 - frac) * target_timestamps[lo] + frac * target_timestamps[hi])
```

For each latent frame the loader produces a `T_world_front(t)` and re-anchors against `T_world_front(0)`:

```
T_anchor_front(t) := T_world_front(0)^(-1) @ T_world_front(t)
T_anchor_front(0) == I  by definition.
```

Time interpolation between front-pose samples uses SE(3) interpolation:
- Translation: linear.
- Rotation: SLERP between adjacent quaternion samples.

The output of this stage is `T_anchor_front: (T_lat, 4, 4) torch.float32`.

## Implementation note: where front-pose values come from

This is one paragraph and only here for completeness; readers can skip it.

**Inventory of what the dataset has under `<uuid>/`:**

- `calibration/` — entirely static (no time axis):
  - `camera_intrinsics[.offline]/` (per-camera `width, height, cx, cy`, distortion polynomials).
  - `sensor_extrinsics[.offline]/` (per-sensor static SE(3); P3 uses the offline version for `E_rig_front`).
  - `vehicle_dimensions/`, `lidar_intrinsics.offline/` — not used by P4.
- `camera/<sensor>/...timestamps.parquet` — per-frame timestamps for each camera (used by P3's `_target_timestamps`).
- `labels/egomotion/<uuid>.egomotion.parquet` — 100 Hz vehicle pose: `timestamp, qx,qy,qz,qw, x,y,z, vx,vy,vz, ax,ay,az, curvature`.

The dataset has **no** field that stores the front camera's per-frame world pose directly, and `calibration/` deliberately contains only static rig data. The dataset loader fills `T_world_front(t)` internally as `T_world_rig(t) @ E_rig_front`, where `T_world_rig(t)` comes from `labels/egomotion/<uuid>.egomotion.parquet` (interpolated to latent times via SLERP+linear) and `E_rig_front` comes from `calibration/sensor_extrinsics.offline.parquet` (the static rig calibration P3 already loads). This composition lives entirely inside `compute_T_anchor_front_for_clip` and the sidecar precompute script. No part of P4 outside the dataset loader sees the rig pose, the egomotion parquet, or any vehicle-frame quantity. The single tensor that crosses the dataset boundary is `T_anchor_front`.

**Timestamp units (verified against an actual sample UUID):** all `timestamp` columns in this dataset — both camera `timestamps.parquet` and `egomotion.parquet` — are in **microseconds**, not nanoseconds. Camera frames come at ~33,333 µs (30 fps) and egomotion samples come at ~10,000 µs (100 Hz). The existing dataset code at [multiview_dataset.py:69](ray_wan/data/multiview_dataset.py#L69) already auto-detects scale (`target_dt = 1_000_000 // target_fps` when `source_dt < 1_000_000`), so target timestamps generated by `_target_timestamps` are also in microseconds. P4's pose interpolation must use the same unit convention. PoC sanity check:

```python
df = pd.read_parquet(...).sort_values("timestamp")
dt = df["timestamp"].diff().dropna().median()
assert 9_000 < dt < 11_000   # ~10 ms in microseconds → 100 Hz egomotion
```

`compute_T_anchor_front_for_clip` does the wall-clock arithmetic in the same integer-microsecond space as `target_timestamps`, with SE(3) interpolation in float64 to preserve sub-microsecond precision through the SLERP. The egomotion file fully covers the camera window in every UUID we've inspected (ego span ≈ 100 s, camera span ≈ 20 s, both anchored near `0`), so no edge-extrapolation is required at clip boundaries.

## Data Processing Pipeline

End-to-end flow from raw on-disk data to the `T_anchor_front` tensor that the model consumes. Every step here is implemented inside the dataset boundary; the only output surface is the single tensor `T_anchor_front: (T_lat, 4, 4) float32`.

### Step 0: Preconditions

Per UUID, we assume:
- `<uuid>/calibration/sensor_extrinsics.offline/sensor_extrinsics.offline.parquet` exists (P3 already requires this).
- `<uuid>/labels/egomotion/<uuid>.egomotion.parquet` exists with the columns listed in §Implementation Note.
- `<uuid>/camera/<sensor>/<uuid>.<sensor>.timestamps.parquet` exists for at least the front camera (P3 already requires this for `target_timestamps`).
- All timestamp fields are in microseconds, integer.

Phase 0's `inspect_p4_front_pose_health.py` script asserts these for every UUID before training starts.

### Step 1: Pick clip start (already done by P3)

`RaySixCamDataset.__getitem__` calls `_sample_clip_start` to pick a starting frame index in the front camera's RGB timeline. This step is identical to P3.

### Step 2: Generate target_timestamps (already done by P3)

`_target_timestamps(front_ts, clip_start, clip_length=41, target_fps=16)` returns a `list[int]` of length 41, each entry the **microsecond** wall-clock time for one of the 41 RGB frames the VAE will encode. The first entry is `front_ts[clip_start]`; subsequent entries are evenly spaced at `1_000_000 // 16 = 62_500 µs`.

This list is the time backbone for everything that follows. P4 uses **the same `target_timestamps`** that P3 already produces — no new sampling logic.

### Step 3: Load egomotion parquet for the UUID

```python
ego_path = uuid_dir / "labels" / "egomotion" / f"{uuid}.egomotion.parquet"
ego_df = pd.read_parquet(ego_path).sort_values("timestamp").reset_index(drop=True)
ego_ts = ego_df["timestamp"].to_numpy(dtype=np.int64)        # (N_ego,) microseconds
ego_quat = ego_df[["qx", "qy", "qz", "qw"]].to_numpy(dtype=np.float64)   # (N_ego, 4)
ego_xyz  = ego_df[["x", "y", "z"]].to_numpy(dtype=np.float64)            # (N_ego, 3)
```

Stays in float64 throughout the pose pipeline; conversion to float32 happens only at the final output cast.

### Step 4: Compute latent wall-clock timestamps

For each latent frame `k ∈ {0..T_lat-1}`, compute the microsecond wall-clock at the center of its RGB window:

```python
latent_us = [latent_wall_clock_us(target_timestamps, k, stride=4) for k in range(T_lat)]
# → list of int64 microseconds, length T_lat (= 11 for clip_length=41)
```

For T_lat=11, this gives 11 wall-clock anchors interpolated from `target_timestamps`.

### Step 5: Sample T_world_rig at each latent timestamp

For each `latent_us[k]`, locate the bracketing pair of ego rows and interpolate:

```python
def interpolate_T_world_rig_at(ego_ts, ego_quat, ego_xyz, ts_us):
    pos = np.searchsorted(ego_ts, ts_us, side="left")
    pos = max(1, min(pos, len(ego_ts) - 1))
    t0, t1 = int(ego_ts[pos - 1]), int(ego_ts[pos])
    frac = 0.0 if t1 == t0 else (ts_us - t0) / (t1 - t0)
    q = slerp_quat_xyzw(ego_quat[pos - 1], ego_quat[pos], frac)
    p = (1.0 - frac) * ego_xyz[pos - 1] + frac * ego_xyz[pos]
    return se3_from_quat_xyz_pose(q, p)                       # (4, 4) float64
```

Stack `T_lat` results: `T_world_rig: (T_lat, 4, 4) float64`.

The egomotion file is at 100 Hz (10,000 µs spacing). VAE-stride-aligned latent centers land roughly every 250,000 µs (4 RGB frames × 62,500 µs), so each latent center sits between two ego rows separated by 10,000 µs — interpolation `frac` is always in `[0, 1]`, and the SLERP great-circle arc is bounded by ~3.6° (100 Hz vehicle pose changes very little per row).

### Step 6: Compose with static rig to get T_world_front

Read the static rig calibration that P3 already loads:

```python
E_rig = quat_xyz_to_se3(pd.read_parquet(extrinsics_path))     # (6, 4, 4) float32
E_rig_front = E_rig[FRONT_IDX].to(torch.float64)              # (4, 4) float64
T_world_front = T_world_rig @ E_rig_front                      # (T_lat, 4, 4) float64
```

`FRONT_IDX = 0` per `SENSOR_ORDER` (front_wide_120fov is index 0).

### Step 7: Re-anchor at clip's t=0

```python
T_world_front_anchor = T_world_front[0]                                   # (4, 4)
T_anchor_front = se3_inverse(T_world_front_anchor) @ T_world_front        # (T_lat, 4, 4)
T_anchor_front[0] = torch.eye(4, dtype=torch.float64)                      # force exact I
```

Forcing exact identity at index 0 absorbs ~1e-7 numerical drift from the inverse-then-multiply, so downstream `_pairwise_ray_distance` and warm-start invariants don't see floating-point noise on what should be the cleanest matrix in the tensor.

### Step 8: Cast to float32 and return

```python
return T_anchor_front.to(torch.float32)                                   # (T_lat, 4, 4) float32
```

### Two callers

The exact same Step 3-8 pipeline is invoked from two places:

**(a) `RaySixCamDataset.__getitem__` (non-cached path)** — runs at every dataloader fetch. Cost: one parquet read + ~T_lat SLERP/SE(3) ops per item, < 5 ms wall-clock per item on a fast NVMe disk.

**(b) `precompute_p4_pose_sidecar.py` (cached path, default for training)** — walks every existing latent-cache file once, reads the cache's stored `target_timestamps`, runs Steps 3-8, and writes `<latent_cache_root>/per_uuid/<uuid>/clip_<id>_p4.pt` containing exactly `{"T_anchor_front": tensor}`. At training time `RayLatentCacheDataset` loads the sidecar from disk; the egomotion parquet is not re-read.

### Failure modes the pipeline catches

| Failure | Where caught | Behavior |
|---|---|---|
| Egomotion parquet missing | Step 3 file open | `FileNotFoundError`; Phase 0 lists the UUID. |
| Egomotion timestamp range fails to cover any `latent_us[k]` | Step 5 `searchsorted` boundary | Phase 0 records the UUID under `uuids_with_invalid_T_anchor_front`. |
| Quaternion non-unit (drift > 1e-3) | `slerp_quat_xyzw` re-normalizes inputs internally | Silent fix; no failure. |
| Static rig missing front sensor | Step 6 `E_rig[FRONT_IDX]` | `IndexError` → Phase 0 records UUID. |
| Anchor identity residual > 1e-5 | Step 7's forced identity + Phase 0 audit | Phase 0 reports `anchor_identity_residual_max`. |
| Translation drift > 100 m within 2.5 s clip | Phase 0 audit on `front_translation_norm_p99` | Phase 0 surfaces; sets `recommended_PLUCKER_MOMENT_SCALE`. |

### How this connects to the Plucker pipeline

The flow above produces `T_anchor_front` per clip. At training/inference, the per-step code does:

```python
E_front_cam = se3_inverse(E_rig[:, FRONT_IDX:FRONT_IDX+1]) @ E_rig                  # (B, 6, 4, 4)
E_anchor_cam = T_anchor_front[:, :, None] @ E_front_cam[:, None]                    # (B, T_lat, 6, 4, 4)
plucker_all = compute_plucker_rays(K, E_anchor_cam, h_tok=30, w_tok=52)             # (B, 6, T_lat, 6, 30, 52)
plucker = plucker_all[:, stream_view_ids][:, :, :latent_frames]                     # (B, S, T_lat, 6, 30, 52)
```

This is the **single point** where the front-pose tensor enters the model. Two consumers downstream:
1. `PluckerMLP(plucker)` → adds to hidden at every transformer block (token-level condition).
2. Cross-view attention reads raw `plucker` to compute the ray-distance bias at blocks `(7, 15, 23, 31)`.

No other module in P4 references trajectory data directly.

## API additions

`ray_wan/data/transforms.py` gets new helpers; existing functions are unchanged.

```python
def slerp_quat_xyzw(q0: torch.Tensor, q1: torch.Tensor, frac: float) -> torch.Tensor: ...
def se3_from_quat_xyz_pose(q_xyzw: torch.Tensor, t_xyz: torch.Tensor) -> torch.Tensor: ...
def se3_inverse(T: torch.Tensor) -> torch.Tensor: ...
def compute_T_anchor_front_for_clip(
    uuid_dir: Path,
    target_timestamps: list[int],
    rig_calibration: torch.Tensor,    # (6, 4, 4), as already loaded by P3
    t_lat: int,
    vae_temporal_stride: int = 4,
) -> torch.Tensor:
    """
    Returns the per-frame front-camera pose in the clip-anchor frame:
        T_anchor_front: (T_lat, 4, 4) float32, with T_anchor_front[0] == I.

    The function takes a UUID directory and the target_timestamps for the
    clip, and returns the front-pose tensor. Internal data sources used to
    fill the values are not part of the function's public contract.
    """
```

`se3_inverse` is closed-form (orthogonal R, translation t):

```python
def se3_inverse(T: torch.Tensor) -> torch.Tensor:
    R = T[..., :3, :3]
    t = T[..., :3, 3:4]
    Rt = R.transpose(-1, -2)
    out = torch.zeros_like(T)
    out[..., :3, :3] = Rt
    out[..., :3, 3:4] = -Rt @ t
    out[..., 3, 3] = 1.0
    return out
```

Use `se3_inverse`, never `torch.linalg.inv`, for SE(3) operations.

## Dataset and cache changes

### `RaySixCamDataset` (non-cached path)

```python
# in RaySixCamDataset.__getitem__, after target_ts is computed
T_anchor_front = compute_T_anchor_front_for_clip(
    uuid_dir=uuid_dir,
    target_timestamps=target_ts,
    rig_calibration=E_rig_full,   # (6, 4, 4), already loaded for "E"
    t_lat=(self.config.clip_length - 1) // 4 + 1,
    vae_temporal_stride=4,
)  # (T_lat, 4, 4)
```

Add to the returned dict:

```python
"T_anchor_front": T_anchor_front,
```

Add a corresponding `torch.stack` in `ray_six_cam_collate`.

### Latent cache: front-pose sidecar

The existing cache (`latent_t41_stride4_v1`) is large. P4 ships a sidecar file per clip:

```
<latent_cache_root>/per_uuid/<uuid>/clip_<id>_p4.pt
```

containing exactly one key — the front-pose tensor and nothing else:

```python
{"T_anchor_front": torch.float32 tensor of shape (T_lat, 4, 4)}
```

`RayLatentCacheDataset.__getitem__` is extended to:

1. Load the existing latent cache file (P3 format, untouched).
2. If the sidecar exists, load `T_anchor_front` and merge into the returned dict.
3. If the sidecar does not exist, raise a clear `FileNotFoundError` listing the missing path. Never silently fall back, because the user's stated invariant is "front pose always exists".

A new precomputation script `ray_wan/scripts/precompute_p4_pose_sidecar.py` walks every existing cache file, reads the corresponding `target_timestamps` field that the cache already stores, calls `compute_T_anchor_front_for_clip`, and writes the sidecar containing only `T_anchor_front`.

This means:
- Existing cache stays valid.
- Sidecar precompute is fast (one parquet read per clip, no GPU).
- Loading P3 cache without sidecar still works for V1/P3 jobs.

## Numerical safety: Plucker moment scaling

This is the single most likely source of training failure if implemented naively.

P3 has `origin = E_rig_cam[..., :3, 3]` with magnitudes in the range of meters (camera mount offsets, 0.5–3 m). Moments `cross(origin, dir)` therefore have magnitudes ≤ a few meters. `PluckerMLP` (init `Normal(0, 0.02²)`) is comfortable with this scale.

In P4, `origin = E_anchor_cam[..., :3, 3]` includes the front camera's translation since clip start. With `target_fps=16`, `clip_length=41`, the clip duration is `40 / 16 = 2.5 s`. At highway speeds (~30 m/s), the front camera's anchor-frame translation at the last latent frame can reach **~75 m**. Moments scale linearly with origin magnitude, so PluckerMLP inputs jump by up to 25× compared to P3. Without rescaling, the first linear layer's outputs blow up.

**Mitigation (single-line fix in `compute_plucker_rays`):**

```python
PLUCKER_MOMENT_SCALE = 50.0   # meters; chosen so 1× std of front-camera anchor translation maps to unit moment

# inside compute_plucker_rays, before stacking:
moment = torch.cross(origin.expand_as(dirs_anchor), dirs_anchor, dim=-1) / PLUCKER_MOMENT_SCALE
plucker = torch.cat([dirs_anchor, moment], dim=-1)
```

`PLUCKER_MOMENT_SCALE = 50.0` is chosen so that a 50 m front-camera displacement produces moments of unit magnitude. Direction stays unit-norm. With this scaling:

- At t=0 (front camera at the anchor): origin is the camera mount offset (≤ 3 m), moment ≤ 3/50 = 0.06.
- At t=10 (max front-camera drift in clip): origin can reach 75 m, moment ≤ 75/50 = 1.5 — comfortably bf16-safe.

This is the only numerical change in P4. The constant must be applied identically in training and inference, and its value is confirmed by the Phase 0 health check below.

## `compute_plucker_rays` signature change

`compute_plucker_rays` becomes signature-overloaded. `E` may be either:
- `(B, 6, 4, 4)` static rig (old V1 / P3 callers, current default behavior with broadcast over `LATENT_TIME=21`), or
- `(B, T_lat, 6, 4, 4)` per-frame anchor-frame poses (new P4 path).

Implementation switches on `E.ndim`:

```python
def compute_plucker_rays(K, E, h_tok=30, w_tok=52, t_lat=None):
    if E.ndim == 4:
        # legacy static path; behavior identical to current
        return _compute_plucker_static(K, E, h_tok, w_tok)
    if E.ndim == 5:
        if t_lat is None:
            t_lat = E.shape[1]
        return _compute_plucker_dynamic(K, E, h_tok, w_tok)
    raise ValueError(f"expected E.ndim 4 or 5, got {E.ndim}")
```

The hard-coded `LATENT_TIME = 21` constant is removed from the dynamic path. The static path keeps it for backwards compatibility but the value should be checked against `t_lat` whenever a caller specifies one (raise instead of silently truncating).

## Training Pipeline

### New files

```
ray_wan/training/forward_ray_p4.py         # adds training_step_ray_p4
ray_wan/training/train_ray_p4.py           # adds CONFIGS["stage_a41_p4"], main loop
ray_wan/configs/stage_a41_p4.py            # config registration
ray_wan/scripts/precompute_p4_pose_sidecar.py
ray_wan/scripts/inspect_p4_front_pose_health.py
ray_wan/inference/teacher_p4.py            # canonical inference with T_anchor_front
ray_wan/scripts/inference_p4_smoke.py
slurm/stage_a41_p4_lcache_2gpu_4k_w200.sbatch
slurm/stage_a41_p4_lcache_2gpu_900_w50.sbatch
slurm/inference_p4_smoke_1gpu.sbatch
tests/test_p4_training.py
tests/test_p4_inference.py
```

### `forward_ray_p4.training_step_ray_p4`

Mirrors `training_step_ray_p3` exactly except for two blocks:

```python
# A) static rig camera-to-front offsets (front anchor)
E_rig = batch["E"].to(device=resolved_device, dtype=torch.float32)            # (B, 6, 4, 4)
E_front = E_rig[:, FRONT_IDX:FRONT_IDX + 1]                                    # (B, 1, 4, 4)
E_front_cam = se3_inverse(E_front) @ E_rig                                     # (B, 6, 4, 4)
                                                                               # E_front_cam[:, FRONT_IDX] == I

# B) per-frame anchor-frame camera pose driven by front-camera trajectory
T_anchor_front = batch["T_anchor_front"].to(
    device=resolved_device, dtype=torch.float32
)                                                                              # (B, T_lat, 4, 4)
E_anchor_cam = T_anchor_front[:, :, None] @ E_front_cam[:, None]               # (B, T_lat, 6, 4, 4)

# replace plucker call
plucker_all = compute_plucker_rays(K, E_anchor_cam, h_tok=h_tok, w_tok=w_tok)  # (B, 6, T_lat, 6, h, w)
plucker = plucker_all[:, streams.stream_view_ids][:, :, :latent_frames]
plucker = plucker.to(dtype=z_all.dtype)
```

Everything downstream (DiT call, loss, metrics) is byte-identical to P3. The metrics dict additionally logs front-pose health:

```python
metrics["front_translation_norm_mean"] = T_anchor_front[:, :, :3, 3].norm(dim=-1).mean().detach()
metrics["front_translation_norm_max"]  = T_anchor_front[:, :, :3, 3].norm(dim=-1).max().detach()
metrics["front_rotation_angle_max"]    = se3_log_rotation_angle(T_anchor_front).abs().max().detach()
metrics["training_method"]             = "p4_front_pose_anchor"
```

These three fields are the per-step health monitor on the front-pose tensor. If they ever NaN, training stops; if they are uniformly zero, sidecar loading is broken; if `front_translation_norm_max` exceeds, e.g., 200 m, the clip is suspicious and worth flagging.

**No pose dropout.** Front pose is always available; if a sidecar is missing, the loader raises rather than substituting identity.

### `train_ray_p4`

Identical structure to `train_ray_p3` with three substitutions:
- `from ray_wan.training.forward_ray_p4 import training_step_ray_p4`
- `from ray_wan.configs.stage_a41_p4 import STAGE_A41_P4_CONFIG`
- `CONFIGS = {"stage_a41_p4": STAGE_A41_P4_CONFIG}`

Reuses `RayWanDiTP3` directly; no `RayWanDiTP4` class is introduced.

`build_components_p4` mirrors `build_components_p3` and supports `resume_from` pointing at any P3 or P4 checkpoint directory. The `low_lora` and `shared_modules` keys load identically.

### `stage_a41_p4` config

```python
STAGE_A41_P4_CONFIG = replace(
    STAGE_A41_P3_CONFIG,
    run=replace(STAGE_A41_P3_CONFIG.run, train_log_name="train_log_p4.jsonl"),
)
```

All hyperparameters are identical to `stage_a41_p3`. The log name is bumped only so P3 and P4 logs in the same workspace don't collide.

### What does *not* change at training

- DiT forward path (one line of dtype cast at most).
- LoRA injection.
- Optimizer / LR / DDP / gradient checkpointing.
- Loss formulation, target_local_indices, sigma sampling.
- `ray_shared_modules_p3` keys (still `plucker_mlp / cam_id_embed / role_embed / cross_view`). P3 ↔ P4 checkpoints are mutually loadable.

## Inference Pipeline

### `teacher_p4.inference_p4`

Signature differs from `teacher_p3.inference_p3` by exactly one positional argument:

```python
@torch.no_grad()
def inference_p4(
    front_rgb: torch.Tensor,
    K_all: torch.Tensor,                 # (6, 3, 3)
    E_rig: torch.Tensor,                 # (6, 4, 4) static rig calibration
    T_anchor_front: torch.Tensor,        # (T_lat, 4, 4) per-frame front-camera pose
    text_prompt: str,
    target_views: list[int],
    bundle: RayWanP4InferenceBundle,
    num_steps: int = 40,
    guide_scale: float = 3.5,
    start_sigma: float = 0.9,
    high_switch_sigma: float = 0.9,
    use_high_expert: bool = False,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    ...
```

`T_anchor_front` is required, not optional. It is the single trajectory input to the inference API. Three legitimate ways for a caller to construct it:

1. **From the dataset**: load a UUID via `RaySixCamDataset` and read `sample["T_anchor_front"]`.
2. **Synthetic, hand-built**: construct any `(T_lat, 4, 4)` SE(3) sequence with `T_anchor_front[0] == I`. Examples: `T_anchor_front[t] = translate(0, 0, v*t/T_lat)` for straight-line driving, or a rotation-then-translation composition for left/right turns.
3. **From a planner**: a downstream module can produce `T_anchor_front` directly.

`inference_p4` itself never reads any vehicle pose or egomotion data. The caller is responsible for providing `T_anchor_front`.

**Coordinate caveat for synthetic trajectories.** `T_anchor_front(t)` is the trajectory of the **front camera origin** in the anchor frame, not the trajectory of the vehicle's rear axle or geometric center. For straight-line motion the two coincide numerically. For turns they do not — the front camera, mounted ahead of the vehicle's rotation center, traces a wider arc than the rear axle. Synthetic-trajectory authors must reason in front-camera coordinates.

### `inference_p4_smoke.py`

Same I/O contract as `inference_p3_smoke.py`. Adds:

- `--trajectory-source {dataset}` for now (only one mode is required for first acceptance: read `T_anchor_front` from the dataset).
- Writes `T_anchor_front` summary (translation norm range, rotation angle range) into `summary.json` so smoke runs are inspectable.

Optional `--trajectory-source identity` for sanity checking (forces `T_anchor_front[t] = I` for all t) is described in §Optional Ablations; it is not required for first acceptance.

## Front-Pose Health Check (Phase 0)

Before any training code runs, a single dry-run script verifies that the front-pose tensor can be produced and is numerically healthy for every UUID. The script reads only and runs once.

### `scripts/inspect_p4_front_pose_health.py`

For every UUID:

1. Call `compute_T_anchor_front_for_clip(uuid_dir, simulated_target_timestamps, rig_calibration, t_lat=11)` once with the dataset's default clip-sampling parameters.
2. Validate the returned `T_anchor_front: (T_lat, 4, 4)`:
   - `‖T_anchor_front[0] - I‖_F < 1e-5` (anchor-identity invariant holds numerically).
   - For each t: rotation block is orthogonal (`‖R^T R - I‖_F < 1e-4`), bottom row is `[0, 0, 0, 1]`.
   - All 16 entries are finite (no NaN/Inf).
3. Record per-clip statistics:
   - `‖T_anchor_front[t][:3, 3]‖` for each t (front-camera anchor-frame translation magnitude).
   - SO(3) log-magnitude of the rotation block for each t (front-camera rotation since anchor).
   - Frame-to-frame translation jump: `‖T_anchor_front[t+1][:3,3] - T_anchor_front[t][:3,3]‖`.

### Output: `front_pose_health_p4.json`

```json
{
  "total_uuids_scanned": ...,
  "uuids_with_valid_T_anchor_front": ...,
  "uuids_with_invalid_T_anchor_front": [...],
  "front_pose_metrics": {
    "anchor_identity_residual_max": ...,
    "rotation_orthogonality_residual_max": ...,
    "front_translation_norm_p50_meters": ...,
    "front_translation_norm_p99_meters": ...,
    "front_rotation_angle_p50_radians": ...,
    "front_rotation_angle_p99_radians": ...,
    "front_pose_frame_to_frame_jump_p99_meters": ...
  },
  "recommended_PLUCKER_MOMENT_SCALE": ...,
  "front_pose_curvature_stratification": {
    "high_curvature_clip_count": ...,
    "low_curvature_clip_count": ...
  }
}
```

The report contains no field that names the underlying data source. The fields describe properties of the `T_anchor_front` tensor and only that tensor.

### Acceptance

- `uuids_with_invalid_T_anchor_front == []`.
- `anchor_identity_residual_max < 1e-5`.
- `rotation_orthogonality_residual_max < 1e-4`.
- `front_translation_norm_p99_meters < 100` (sanity bound; the actual p99 sets `recommended_PLUCKER_MOMENT_SCALE` so 1× std maps to ≈ unit moment magnitude).
- `front_pose_frame_to_frame_jump_p99_meters < 5` (no implausible discontinuities between adjacent latent frames).

If any UUID fails to produce a valid `T_anchor_front`, Phase 0 fails. Phase 1 does not start until Phase 0 passes. The recommended `PLUCKER_MOMENT_SCALE` from this report is what gets baked into `compute_plucker_rays`; the spec's default of `50.0` is a placeholder.

## Tests

### `tests/test_p4_training.py`

1. `test_compute_T_anchor_front_anchors_first_frame_to_identity`: For a synthetic input, the returned `T_anchor_front[0]` is exactly the identity (within float32 precision: norm < 1e-6).

2. `test_latent_center_rgb_index_matches_stride_4_table`: Verify the `(latent_idx → center RGB index)` table above frame-by-frame for stride 4, clip_length 41.

3. `test_compute_plucker_rays_dynamic_recovers_static_when_T_anchor_is_identity`: With `E_anchor_cam(t) = I @ E_front_cam` for all t (i.e., a clip with no front-camera motion), the dynamic plucker output equals the static plucker output up to broadcasting and the moment-scale constant. This is the warm-start safety check.

4. `test_se3_inverse_round_trip`: `se3_inverse(T) @ T ≈ I` for random SE(3) drawn from quaternion + translation up to 100 m.

5. `test_training_step_ray_p4_runs_on_mock`: End-to-end forward + backward on a `MiniWanModel` with a synthetic `T_anchor_front` containing both translation and rotation. Verify v_pred shape, finite values, and that gradients reach `plucker_mlp.fc1.weight`.

6. `test_front_pose_log_fields_present`: After one training step on the mock, `metrics["front_translation_norm_mean"]` is a finite scalar > 0 when `T_anchor_front` is non-trivial.

7. `test_train_ray_p4_does_not_mutate_p3_configs`: Importing `train_ray_p4` does not change `train_ray_p3.CONFIGS` keys.

### `tests/test_p4_inference.py`

1. `test_inference_p4_requires_T_anchor_front`: Calling `inference_p4` without `T_anchor_front` raises `TypeError`.

2. `test_inference_p4_with_identity_T_anchor_matches_p3_geometry_close_enough`: Constructed identity `T_anchor_front` produces plucker rays whose direction component matches `inference_p3` to within 1e-4. (Moments differ only by the moment scale constant, which is documented.)

3. `test_inference_p4_source_front_stream_remains_preserved`: Same source-front preservation invariant as P3.

4. `test_inference_p4_cfg_calls_pass_identical_T_anchor_front`: Cond and uncond DiT calls receive the same plucker tensor.

5. `test_inference_p4_accepts_synthetic_T_anchor_front`: Construct `T_anchor_front` by hand (e.g., a straight-line series with `T_anchor_front[0] = I`) and call `inference_p4`. The call completes without reading any per-frame data files; only the user-provided `T_anchor_front` and the static rig calibration are used.

CPU mock tests do not load the 14B checkpoint. SE(3) generation uses `torch.manual_seed(0)` for determinism.

## Smoke Validation

### Training smoke

```
1 GPU
config=stage_a41_p4
stage=A.1
50 steps
walltime=20 min
```

Acceptance:
- Training completes 50 steps without NaN.
- `front_translation_norm_mean` is in [0, 50] m and `front_translation_norm_max` is in [0, 100] m for typical highway clips.
- `front_rotation_angle_max` is in [0, π/2].
- Per-step log fields `flow_view_*` are finite and within ~2× of P3 baseline at the same step. (Loss may differ — P4 sees a different conditioning input — but should not explode.)

### Inference smoke

```
1 GPU
1 UUID
target_views=[1, 3, 5]
start_sigma=0.9
num_steps=10
walltime=20 min
```

Acceptance:
- `inference_p4_smoke.py` writes the same six MP4s as P3 smoke (`front_input.mp4`, `gt_view_*`, `pred_view_*`, `comparison_grid.mp4`), plus `summary.json` with non-zero front-translation norm.
- `front_preserved` is `true`.

### Warm-start smoke

```
1 GPU, 50 steps
config=stage_a41_p4
resume_from=outputs/stage_a41_p3_lcache_vanilla_2g_4k_w200_<jobid>/step_00000400
```

Acceptance:
- Loading raises no `unexpected_keys` and no `missing_shared_keys`.
- Step 1 loss is within 1.5× of the resumed P3 checkpoint's last logged loss.
- Step 50 loss is monotonically improving on average over a 10-step rolling window.

## Risks and how training catches them

1. **Sidecar missing**: dataloader raises `FileNotFoundError` immediately; user re-runs `precompute_p4_pose_sidecar.py`.
2. **Plucker moment magnitude blow-up**: caught by per-step `front_translation_norm_max` log + a hard assertion that `plucker.abs().max() < 1e3` inside `compute_plucker_rays`. If hit, raise with the offending UUID and clip start.
3. **Non-orthogonal rotation block**: `slerp_quat_xyzw` re-normalizes inputs; `se3_from_quat_xyz_pose` re-orthogonalizes via `R = R @ (R^T R)^(-1/2)` only if `‖R^T R - I‖_F > 1e-3`. Phase 0 catches systematic failures.
4. **Anchor frame zero-division**: `T_world_front(0)` can never be singular in practice (rotation matrices are always invertible). Use `se3_inverse`, not `torch.linalg.inv`.
5. **Misalignment between sidecar and cache**: precompute script reads the same `target_timestamps` field that the cache stores, guaranteeing alignment. Tests check this with a round-trip.
6. **Quaternion precision drift**: pose intermediates stay in float64; conversion to float32 happens at the very last step (after SLERP and SE(3) compose).

## Optional Ablations (not required for first acceptance)

These are entirely optional and listed for completeness; the main acceptance gate above does not require any of them.

- **A1: identity-pose ablation**. Run inference with `T_anchor_front[t] = I` for all t (a clip in which the front camera does not move) and compare visually against the dataset-derived pose. Quantifies the contribution of per-frame front pose at inference time.
- **A2: turning vs straight stratification**. Split a hold-out set by mean front-camera rotation magnitude (`front_rotation_angle_mean` per clip) and compare loss between high- and low-curvature buckets.
- **A3: cross-view attention map probe**. Hook attention weights at one cross-view block and check that `(front, t=0)` tokens near the right edge of the image attend strongly to `(cross_left, t≈5)` tokens near the left edge of the image when the front-pose trajectory describes a left turn.

These ablations are nice-to-have, not gates.

## Summary of changes vs P3

| Surface | P3 | P4 |
|---|---|---|
| Streams | 1 source + 3 target | unchanged |
| Stream IDs | `stream_view_ids`, `stream_role_ids` | unchanged |
| `RayWanDiTP3` | as in P3 | unchanged (reused) |
| Cross-view module | `RayCrossViewAttentionP3` | unchanged (reused) |
| Plucker time dim | broadcast (LATENT_TIME=21) | per-frame from `T_anchor_front` |
| Plucker E input shape | `(B, 6, 4, 4)` | `(B, T_lat, 6, 4, 4)` |
| Plucker moment scale | raw meters | divided by `PLUCKER_MOMENT_SCALE` (Phase 0 sets value) |
| Dataset output | rgb, K, E, text, view_ids | adds `T_anchor_front (T_lat, 4, 4)` (per-frame front-camera pose; the only trajectory interface) |
| Latent cache | `latent_t41_stride4_v1` | unchanged + `clip_<id>_p4.pt` sidecar holding only `T_anchor_front` |
| Inference trajectory input | n/a | required `T_anchor_front` argument; accepts dataset-derived, hand-built, or planner-produced SE(3) sequences |
| Pose dropout | n/a | none (always available) |
| Time-alignment β term | n/a | not added (would harm cross-time matching) |
| Checkpoint format | `low_lora.pt` + `shared_modules.pt` | unchanged; cross-loadable with P3 |
| Loss / metrics | as in P3 | adds 3 front-pose health log fields |

## Decision

Implement P4 as a strictly additive set of files under `forward_ray_p4 / train_ray_p4 / teacher_p4`, with the only edits in shared infrastructure being (a) an `ndim`-dispatch on `compute_plucker_rays`, (b) a `T_anchor_front` field in the dataset and a sidecar-loading branch in the latent cache loader, (c) `se3_inverse` and `compute_T_anchor_front_for_clip` in `data/transforms.py`, (d) a `PLUCKER_MOMENT_SCALE` constant in `models/plucker.py` whose value is fixed by Phase 0 and applied identically in training and inference. P3 paths remain bitwise unchanged.

First acceptance is Phase 0 (front-pose health) plus the three smoke validations above. Optional ablations are deferred until smokes pass.
