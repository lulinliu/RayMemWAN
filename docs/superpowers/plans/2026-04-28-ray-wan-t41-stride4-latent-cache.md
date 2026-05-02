# Ray_WAN T41 Stride-4 Latent Cache Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a fixed T=41, front-timestamp stride=4 latent cache so Ray_WAN training can load precomputed Wan VAE latents instead of decoding videos and running VAE encode every step.

**Architecture:** A new offline cache writer produces three deterministic latent clips per UUID. Each clip uses front camera stride-4 frame indices to define target timestamps, then aligns every non-front camera by nearest timestamp before VAE encoding normalized RGB into `z_all`. Training gains an opt-in latent-cache dataset path; when disabled, the existing online video path remains unchanged.

**Tech Stack:** PyTorch, Wan2.1 VAE from `Wan2.2/wan/modules/vae2_1.py`, existing Ray_WAN dataset utilities, Slurm array jobs, JSONL cache indexes, `.pt` tensors.

---

## Key Decisions

- Cache type: **latent cache**, not RGB cache.
- Clip spec: `clip_length=41`, `front_stride=4`, output resolution `(480, 832)`.
- Sampling policy: **3 deterministic windows per UUID**, not full sliding-window enumeration.
- Window starts: choose three well-separated valid starts from the front camera timeline.
- Alignment rule: stride applies only to front camera. Other views use timestamp nearest-neighbor alignment.
- VAE input rule: real RGB always normalized as `rgb / 127.5 - 1.0` before `vae.encode`.
- Blank image condition: unchanged, normalized zero video, handled by existing model code.
- Text embeddings: not duplicated into latent cache; dataset loads existing UUID/null text cache at training time.
- Existing training path: bit-compatible when `use_latent_cache=False`.

## Expected Data Size

Current dataset root: `/scratch/project/prj-02-phai-lab/lulin/longtail/data_ft/by_uuid`

Observed UUID count: `8299`

Samples with 3 clips per UUID:

```text
8299 * 3 = 24897 latent samples
```

Per-sample latent size:

```text
z_all shape = (6, 16, 11, 60, 104)
elements = 6 * 16 * 11 * 60 * 104 = 6,589,440
bf16 bytes = 13,178,880 bytes ≈ 12.6 MiB
```

Expected total:

```text
~328 GB raw tensor payload
~350 GB with torch.save overhead and metadata
```

RGB cache would be much larger:

```text
(6, 41, 3, 480, 832) uint8 ≈ 294 MB/sample
24897 samples ≈ 7.3 TB
```

So latent cache is the right first cache target.

## Cache Layout

Create:

```text
cache/latent_t41_stride4_v1/
  index.jsonl
  stats.json
  failed.jsonl
  per_uuid/
    <uuid>/
      clip_000000.pt
      clip_000001.pt
      clip_000002.pt
  visual_checks/
    <uuid>_clip_000000_front_raw_vs_cached_decode.mp4
    <uuid>_clip_000000_front_raw_vs_cached_decode_mid.png
```

Each `clip_*.pt` payload:

```python
{
    "cache_version": "latent_t41_stride4_v1",
    "uuid": str,
    "clip_id": int,
    "sensor_order": list[str],
    "data_root": str,
    "clip_length": 41,
    "front_stride": 4,
    "output_size": (480, 832),
    "vae_name": "Wan2_1_VAE",
    "vae_input_range": "normalized_minus_one_one",
    "z_all": torch.Tensor,          # bf16, (6, 16, 11, 60, 104)
    "K": torch.Tensor,              # fp32, (6, 3, 3)
    "E": torch.Tensor,              # fp32, (6, 4, 4)
    "target_timestamps": torch.Tensor,  # int64, (41,)
    "frame_indices": dict[str, torch.Tensor],  # each int64, (41,)
    "timestamp_error": dict[str, torch.Tensor], # each int64, (41,)
    "clip_start_frame": int,
    "front_indices": torch.Tensor,  # int64, (41,)
}
```

`index.jsonl` entry:

```json
{"path":"per_uuid/<uuid>/clip_000000.pt","uuid":"<uuid>","clip_id":0,"clip_start_frame":123,"num_frames":41}
```

## Sampling Policy: 3 Windows, Not Full Sliding

Full sliding windows are too large and overly redundant. For example, one UUID with 900 front frames and stride-4 T=41 has valid starts up to `900 - 160 - 1`; enumerating every possible start would produce hundreds of nearly identical clips.

Use exactly three deterministic starts per UUID:

```python
span = (clip_length - 1) * front_stride  # 160
max_start = num_front_frames - span - 1
starts = [
    round(max_start * 0.25),
    round(max_start * 0.50),
    round(max_start * 0.75),
]
```

If `max_start < 0`, skip the UUID and write `failed.jsonl`.

If duplicate starts occur for short clips, deduplicate, then fill with available endpoints if possible:

```python
candidates = [0, round(max_start * 0.25), round(max_start * 0.50), round(max_start * 0.75), max_start]
starts = first 3 unique sorted candidates
```

Rationale:

- Fixed 3 clips per UUID keeps total cache size predictable.
- Early/mid/late coverage is better than sampling only around the current 10s anchor.
- Deterministic starts make cache reproducible and debuggable.
- Later, if we want more data, create `latent_t41_stride4_v2` with 5 or 7 clips per UUID.

## Alignment Rule

For each UUID and each selected start:

```python
front_indices = start + torch.arange(41) * 4
target_timestamps = front_timestamps[front_indices]

for sensor in SENSOR_ORDER:
    sensor_indices = nearest_indices(sensor_timestamps[sensor], target_timestamps)
```

Do **not** apply front indices to non-front views.

This preserves temporal alignment under stride. Intrinsics and extrinsics are static per UUID and ordered by `SENSOR_ORDER`.

---

## Task 1: Add Cache Config

**Files:**
- Modify: `ray_wan/configs/default.py`
- Create: `ray_wan/configs/stage_a41_latent_cache_vdrop.py`
- Test: `tests/test_latent_cache_config.py`

- [ ] Add `LatentCacheConfig` dataclass:

```python
@dataclass(frozen=True)
class LatentCacheConfig:
    use_latent_cache: bool = False
    latent_cache_root: Path | None = None
    cache_version: str = "latent_t41_stride4_v1"
    clip_length: int = 41
    front_stride: int = 4
    clips_per_uuid: int = 3
```

- [ ] Add `latent_cache: LatentCacheConfig = field(default_factory=LatentCacheConfig)` to `TrainConfig`.

- [ ] Add a stage config for cached training:

```python
STAGE_A41_LATENT_CACHE_VDROP_CONFIG = replace(
    STAGE_A41_12H_WARMUP30_VDROP_CONFIG,
    latent_cache=replace(
        LatentCacheConfig(),
        use_latent_cache=True,
        latent_cache_root=REPO_ROOT / "cache" / "latent_t41_stride4_v1",
    ),
)
```

- [ ] Register config in `ray_wan/training/train_ray.py` `CONFIGS`.

- [ ] Test config defaults and path override.

Run:

```bash
/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python -m pytest tests/test_latent_cache_config.py -q
```

Expected: pass.

---

## Task 2: Write Clip Sampling And Alignment Utilities

**Files:**
- Create: `ray_wan/data/latent_cache_index.py`
- Test: `tests/test_latent_cache_index.py`

- [ ] Implement `select_three_stride4_starts(num_front_frames, clip_length=41, stride=4)`.

Expected behavior:

```python
span = 160
max_start = num_front_frames - span - 1
```

- [ ] Implement `build_stride4_alignment(metadata, start, clip_length, stride)` returning:

```python
{
    "front_indices": Tensor[41],
    "target_timestamps": Tensor[41],
    "frame_indices": dict[sensor, Tensor[41]],
    "timestamp_error": dict[sensor, Tensor[41]],
}
```

- [ ] Tests:
  - 41-frame front indices are `start + arange(41) * 4`.
  - Non-front view uses nearest timestamps, not copied front indices.
  - Fails loudly when UUID is too short.
  - All six sensors present.

Run:

```bash
/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python -m pytest tests/test_latent_cache_index.py -q
```

Expected: pass.

---

## Task 3: Implement Offline Latent Cache Writer

**Files:**
- Create: `ray_wan/scripts/precompute_latent_cache.py`
- Test: `tests/test_precompute_latent_cache_smoke.py`

CLI:

```bash
python -m ray_wan.scripts.precompute_latent_cache \
  --data-root /scratch/project/prj-02-phai-lab/lulin/longtail/data_ft/by_uuid \
  --output-root cache/latent_t41_stride4_v1 \
  --clip-length 41 \
  --front-stride 4 \
  --clips-per-uuid 3 \
  --max-uuids 2 \
  --device cuda
```

Implementation details:

- Load Wan2.1 VAE once per process.
- For each UUID:
  - validate six camera videos/timestamps/parquets.
  - compute three starts.
  - load RGB clips using aligned indices.
  - scale K to `(480,832)`.
  - load E in vehicle frame.
  - normalize RGB using `normalize_rgb_for_wan_vae(..., source_range="raw_0_255")`.
  - encode each view through VAE.
  - assert `z_all.shape == (6, 16, 11, 60, 104)`.
  - save `.pt` atomically via temp file then rename.
  - append `index.jsonl` only after successful save.
- Write failures to `failed.jsonl` with UUID and exception string.
- Write `stats.json` with count, failures, mean timestamp errors, cache bytes.

Atomic save pattern:

```python
tmp = path.with_suffix(".tmp")
torch.save(payload, tmp)
tmp.rename(path)
```

Tests use a fake VAE and tiny tensors, not real Wan checkpoint.

Run:

```bash
/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python -m pytest tests/test_precompute_latent_cache_smoke.py -q
```

Expected: pass.

---

## Task 4: Add Latent Cache Dataset

**Files:**
- Create: `ray_wan/data/latent_cache_dataset.py`
- Test: `tests/test_latent_cache_dataset.py`

Dataset returns:

```python
{
    "uuid": str,
    "cache_path": str,
    "z_all": Tensor,        # (6, 16, 11, 60, 104)
    "K": Tensor,            # (6, 3, 3)
    "E": Tensor,            # (6, 4, 4)
    "text_emb": Tensor,     # loaded from existing text cache
    "text_mask": Tensor,
    "view_ids": Tensor,     # arange(6)
    "target_timestamps": Tensor,
    "frame_indices": dict,
}
```

Important:

- `z_all` loaded as bf16 or converted to bf16.
- `K/E` loaded as fp32.
- Text dropout still applies at dataset time with `text_drop_prob=0.10`.
- Does not load RGB.

Collate function mirrors existing `ray_six_cam_collate`, but with `z_all` and without `rgb`.

Tests:

- Loads a tiny fake cache index.
- Checks shapes.
- Checks text cache lookup by UUID.
- Checks `view_ids == [0,1,2,3,4,5]`.

Run:

```bash
/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python -m pytest tests/test_latent_cache_dataset.py -q
```

Expected: pass.

---

## Task 5: Wire Cached Latents Into Training

**Files:**
- Modify: `ray_wan/training/train_ray.py`
- Modify: `ray_wan/training/forward_ray.py`
- Test: `tests/test_training_step_latent_cache.py`

Approach:

- `build_dataset(config)` selects:
  - `RaySixCamDataset` when `use_latent_cache=False`.
  - `RayLatentCacheDataset` when `use_latent_cache=True`.
- `training_step_ray` checks for `batch["z_all"]`:

```python
if "z_all" in batch:
    z_all = batch["z_all"].to(resolved_device)
else:
    z_all = encode_batch_with_vae(components.vae, rgb_active)
```

- For view dropout:

```python
if num_active_targets != 5:
    z_all = z_all[:, active_views]
```

- K/E/plucker logic unchanged except no RGB path.
- VAE can be absent or not loaded in cached training mode, but simplest first version can still load VAE for blank latent. Later optimize blank latent cache separately.

Tests:

- Cached batch does not call fake VAE encode.
- `active_views=3` slices latent view dimension to 4.
- Standard online path still calls VAE encode.
- Loss finite.

Run:

```bash
/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python -m pytest tests/test_training_step_latent_cache.py tests/test_view_dropout.py -q
```

Expected: pass.

---

## Task 6: Visual Cache Validation

**Files:**
- Create: `ray_wan/scripts/visualize_latent_cache.py`
- No unit test required; this is operator validation.

CLI:

```bash
python -m ray_wan.scripts.visualize_latent_cache \
  --cache-root cache/latent_t41_stride4_v1_debug \
  --num-samples 4 \
  --output-dir outputs/latent_cache_visual_check
```

For each selected cache sample:

- Decode `z_all[0]` front latent through VAE.
- Load original raw front frames using stored `frame_indices`.
- Save side-by-side mp4:

```text
raw front | cached latent decode front
```

Pass condition:

- No snow.
- Decoded video matches raw front roughly.
- Motion is present.

---

## Task 7: Slurm For Debug Cache Generation

**Files:**
- Create: `slurm/precompute_latent_cache_t41_stride4_debug.sbatch`

Job:

```text
1 GPU
1-2 hours
max_uuids=8
clips_per_uuid=3
output=cache/latent_t41_stride4_v1_debug
```

Run:

```bash
sbatch slurm/precompute_latent_cache_t41_stride4_debug.sbatch
```

After completion verify:

```bash
wc -l cache/latent_t41_stride4_v1_debug/index.jsonl
cat cache/latent_t41_stride4_v1_debug/stats.json
```

Expected:

```text
24 samples if all 8 UUIDs are valid
0 or small failure count
```

---

## Task 8: Cached Training Smoke

**Files:**
- Create: `slurm/stage_a41_1gpu_10steps_latent_cache_debug.sbatch`
- Create: `slurm/stage_a41_2gpu_10steps_latent_cache_debug.sbatch`

Run 1GPU first:

```bash
sbatch slurm/stage_a41_1gpu_10steps_latent_cache_debug.sbatch
```

Then 2GPU DDP:

```bash
sbatch slurm/stage_a41_2gpu_10steps_latent_cache_debug.sbatch
```

Pass conditions:

- 10 log rows.
- `active_views` length 4.
- active subsets vary.
- loss finite.
- no VAE encode call in training step for `z_all` batches.
- no NCCL error.

---

## Task 9: Full Cache Generation

**Files:**
- Create: `slurm/precompute_latent_cache_t41_stride4_full_array.sbatch`

Plan:

- Use Slurm array over UUID shards.
- Each task gets one GPU and a shard of UUIDs.
- Each UUID produces 3 clips.
- Write shard-local index first:

```text
cache/latent_t41_stride4_v1/shards/index_<array_id>.jsonl
```

- After all shards complete, merge indexes into root `index.jsonl`.

Suggested array sizing:

```text
8299 UUIDs / 64 shards ≈ 130 UUIDs per shard
130 UUIDs * 3 clips = 390 clips per task
```

This is still a lot for one GPU task, so start with 128 shards if queue allows:

```text
8299 / 128 ≈ 65 UUIDs per shard
65 * 3 = 195 clips per task
```

Expected total output:

```text
~24,897 samples
~350 GB
```

---

## Task 10: Cached 500-Step Minimum Progress Run

After full or sufficiently large partial cache exists:

- Create `slurm/stage_a41_2gpu_500steps_latent_cache.sbatch`.
- Use high QoS only if requested.
- Compare against online 2GPU 500-step run:
  - step time
  - loss scale
  - GPU memory
  - no VAE initialization bottleneck

Pass condition:

- Cached run is materially faster per step.
- Loss remains finite.
- Checkpoint saves.

---

## Open Questions Before Full Cache

1. Should the 3 windows be global early/mid/late as planned, or centered around existing `clip_anchor_seconds=10` with offsets?

Recommended: early/mid/late. It broadens data coverage and is deterministic.

2. Should cache include target view decoded visual checks?

Recommended: debug cache only. Full cache should avoid extra decode cost.

3. Should we store `z_all` as `bf16` or `fp16`?

Recommended: `bf16`, matching training and avoiding precision surprises.

4. Should old online training jobs be cancelled?

No. They are independent; do not touch them unless explicitly requested.

