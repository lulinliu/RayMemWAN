# P6.5 v1 Design Onboarding Prompt

This is a self-contained prompt for an agent to fully understand the P6.5 v1
design from zero. It assumes nothing — read top to bottom and you have the
complete picture. ~5 minute read.

---

```
You will read this prompt completely before doing any work. After reading,
you understand Ray_WAN P6.5 v1's design end-to-end with no remaining gaps.

────────────────────────────────────────────────────────────────────────
0. WHAT RAY_WAN IS
────────────────────────────────────────────────────────────────────────
Ray_WAN is a Wan2.1-VACE-based video diffusion system for synchronized
multi-view driving video generation. The fixed setup:

  - A car has a calibrated 6-camera rig:
      view 0  front_wide_120fov   ← INPUT camera
      view 1  cross_left_120fov   ← TARGET 1
      view 2  cross_right_120fov  ← TARGET 2
      view 3  rear_left_70fov     ← TARGET 3
      view 4  rear_right_70fov    ← TARGET 4
      view 5  rear_tele_30fov     ← TARGET 5
  - All 6 cameras are time-synchronized; rig calibration K (intrinsics)
    and E (extrinsics, camera-to-rig) are FIXED constants.
  - Per-frame ego pose T_anchor_front gives the front camera's SE(3)
    pose at each clip latent frame, in an anchor frame fixed at clip
    start.

TASK (NOT future prediction — synchronized novel-view-completion):

    Given:    front camera video over t=1..T   (1 view)
              K, E, T_anchor_front
              text prompt
    Generate: 5 target view videos at the SAME timestamps t=1..T

User-stated success criterion:
    "rear/cross 视频肉眼上看就是对应那个相机视角的"
    "你不能都生成一堆视角朝前的视频"
i.e. viewpoint-correct, not pixel-perfect; geometry must visibly differ
between target views.

────────────────────────────────────────────────────────────────────────
1. WHAT FAILED BEFORE (the failure modes that motivate P6.5 v1)
────────────────────────────────────────────────────────────────────────
P6.2 (RayWanDiTP62VACE) and P6.3 (P63VACE) both:
  - Use a 2-stream backbone: [front_clean, target_noisy]
  - Use a 3-slot graph-autoregressive condition bank
  - Build VACE context such that:
      stream 0 (front)  inactive[0:16] = front_latent
      stream 1 (target) reactive[16:32] = front_latent  ← SAME front
                        mask[32:96]    = ones (all-on)

P6.3 added two numerical changes vs P6.2:
  - graph_gate_init_bias  -2.0 → -1.4 (sigmoid 0.119 → 0.20)
  - geo_projection_temperature  8.0 → 4.0 (in geometry SDPA)

P6.3 ablation evidence at step_3500 / step_5000 (over 24,000 clips):
  - graph_memory_gate stayed pinned at sigmoid init (didn't learn)
  - graph_delta_to_target_ratio identical (~0.079) across geometry modes
    {correct, zero, front, swap_rear_cross_left} — the geometry-aware
    SDPA branch is MODE-BLIND
  - view 5 vs swap_rear_cross_left frame L1 ≈ 30 (was 36 in P6.2; got
    WORSE) — model still doesn't use camera pose to differentiate views

DIAGNOSIS: cross-attn embedding-style geometry conditioning (Plücker +
target pose embedding + AdaLN modulation) is fundamentally too weak. The
model's MSE objective allows it to ignore embeddings and produce a
generic Wan/VACE driving prior that has comparable loss to a "correct
target view" because Wan's prior is heavily smoothing. With reactive=
front, target stream is anchored to FRONT content, so output looks like
front continuation, not the target camera.

────────────────────────────────────────────────────────────────────────
2. P6.5 v0 — THE CORE INSIGHT
────────────────────────────────────────────────────────────────────────
Stop asking the model to LEARN geometry from embeddings. INSTEAD: provide
geometry-correct PIXELS (via depth-warp) directly into the VACE reactive
channel. Model task drops from "render new view from pose embedding" to
"inpaint occluded pixels in a geometry-correct warped image".

SIDECAR (offline, one-time):
  For each clip, for each target view t in {1..5}:
    1. Take front RGB at the same time t.
    2. Take front depth (DepthCrafter, video-coherent, ~metric meters).
    3. Forward-splat warp:
         3D_in_front  = K_front_inv @ (u, v, 1) * depth(u, v)
         3D_in_target = inv(E[t]) @ E[front] @ 3D_in_front      (rig calib only)
         (u', v')     = K[t] @ 3D_in_target / 3D_in_target.z
       Splat with 3x3 radius + z-buffer.
    4. Wan VAE encode warped 41-RGB sequence -> warped_target_latent
       (16, 11, 60, 104) bf16.

Result lives in `clip_<id>_p65.pt`:
  warped_target_latents      (5, 16, 11, 60, 104) bf16
  warped_target_visibility   (5, 1,  11, 60, 104) f16  in [0, 1]
  warped_target_visibility_pixel_pct (5,) f32

Visibility:
  cross_left, cross_right ~28-30 %  (120° wide vs 120° wide overlap)
  rear_left, rear_right, rear_tele = 0 %  (front looks forward, rear looks back, NO overlap)

P6.5 v0 model change is ONE method:

  build_vace_context_p65(z_backbone, warped_target_latent, warped_target_visibility):
      inactive = zeros; reactive = zeros; mask = zeros

      # front stream (unchanged)
      inactive[:, 0] = z_backbone[:, 0]   # front

      # target stream (CHANGED vs P6.3):
      reactive[:, 1] = warped_target_latent              # geometry-aligned content
      mask[:, 1]     = visibility broadcast to 64 ch     # 0 in holes, 1 visible

      return cat([inactive, reactive, mask], dim=2)  # (B, 2, 96, T, H, W)

Everything else inherits from P6.3 unchanged: graph memory, target pose
modulation, condition bank, Plücker / cam_id / role / motion embeddings,
36 Wan VACE backbone blocks, 6 cross-view-block hooks for graph memory.

────────────────────────────────────────────────────────────────────────
3. P6.5 v1 — REAR VIEW FIX
────────────────────────────────────────────────────────────────────────
v0 alone is broken on rear views (visibility = 0 → reactive ≈ VAE-encoded
black ≈ a constant latent → no useful condition → rear training degrades
to P6.3 behavior).

P6.5 v1 adds a SECOND warp source: TEMPORAL-LOOKBACK.

PHYSICS: car drives forward → "what's now BEHIND ego at frame t" =
"what was IN FRONT of ego at frame t' = t - K_view". So a front frame
from a few latent frames ago covers what the rear views see now.

Math identical to v0 EXCEPT source pose comes from a different time:

    T_src_to_tgt = inv(T_anchor_cam[target, t]) @ T_anchor_cam[front, t-K_view]

Per-target lookback offsets (tuned from a 1-clip proof-of-concept):
    cross_left   K = 0   (use v0 same-time, leave v1 zeros)
    cross_right  K = 0   (use v0 same-time, leave v1 zeros)
    rear_left    K = 4
    rear_right   K = 4
    rear_tele    K = 6   (narrower 30° FOV needs longer baseline)

Result lives in `clip_<id>_p65adj.pt`:
  adjacent_warped_target_latents     (5, 16, 11, 60, 104) bf16
                                     (slots 0,1 zeros; slots 2,3,4 real warps)
  adjacent_warped_target_visibility  (5, 1, 11, 60, 104) f16
  adjacent_lookback_offset_per_slot  (5,) [0, 0, 4, 4, 6]

Rear visibility per clip: 10-25 % (depends on ego speed within the clip).

────────────────────────────────────────────────────────────────────────
4. DATASET-LEVEL VISIBILITY-MAX MERGE (the key v1 design choice)
────────────────────────────────────────────────────────────────────────
The model class is NOT changed for v1. The merge happens at
`RayLatentCacheDatasetP65.__getitem__`:

    sidecar_v0 = torch.load(clip_<id>_p65.pt)
    sidecar_v1 = torch.load(clip_<id>_p65adj.pt)
    use_adj = (sidecar_v1.visibility > sidecar_v0.visibility)   # per-token bool, (5, 1, 11, 60, 104)
    warped_merged = where(use_adj, sidecar_v1.warped, sidecar_v0.warped)
    vis_merged    = max(sidecar_v0.visibility, sidecar_v1.visibility)
    item["warped_target_latents"]    = warped_merged    # (5, 16, 11, 60, 104) bf16
    item["warped_target_visibility"] = vis_merged       # (5, 1,  11, 60, 104) f16

Per-target outcome:
  target 1 (cross_left)  vis_v0 ~ 0.3, vis_v1 = 0  → completely v0 (same-time)
  target 2 (cross_right) vis_v0 ~ 0.3, vis_v1 = 0  → completely v0
  target 3 (rear_left)   vis_v0 = 0,   vis_v1 ~ 0.18 → completely v1 (lookback)
  target 4 (rear_right)  vis_v0 = 0,   vis_v1 ~ 0.18 → completely v1
  target 5 (rear_tele)   vis_v0 = 0,   vis_v1 ~ 0.10 → completely v1

Model class stays unchanged: it gets ONE warped_target_latent and ONE
visibility per batch, and never knows whether they came from same-time
or temporal-lookback warp.

────────────────────────────────────────────────────────────────────────
5. SHAPE CONTRACTS (memorize these — they govern every interface)
────────────────────────────────────────────────────────────────────────
RGB resolution:        480 × 832
Latent resolution:     60 × 104  (8× spatial downsample)
RGB frames per clip:   41
Latent frames per clip:11        (Wan VAE 4× temporal compression)
VAE channels:          16

Existing latent cache (clip_<id>.pt):
  z_all              (6, 16, 11, 60, 104) bf16   ← 6 view GT latents
  K                  (6, 3, 3) f32              ← intrinsics @ 480×832
  E                  (6, 4, 4) f32              ← camera-to-rig
  frame_indices      per-sensor 41 absolute frame indices
  target_timestamps  (41,)
  output_size        (480, 832)

P4 sidecar (clip_<id>_p4.pt):
  T_anchor_front     (11, 4, 4) f32             ← front cam SE(3) per latent frame

P6.5 v0 sidecar (clip_<id>_p65.pt):
  warped_target_latents              (5, 16, 11, 60, 104) bf16
  warped_target_visibility           (5, 1,  11, 60, 104) f16
  warped_target_visibility_pixel_pct (5,) f32

P6.5 v1 sidecar (clip_<id>_p65adj.pt):
  adjacent_warped_target_latents     (5, 16, 11, 60, 104) bf16
  adjacent_warped_target_visibility  (5, 1,  11, 60, 104) f16
  adjacent_warped_target_visibility_pixel_pct (5,) f32
  adjacent_lookback_offset_per_slot  (5,) [0, 0, 4, 4, 6]

Training batch (after dataset merge + collate):
  z_all                       (B, 6, 16, 11, 60, 104) bf16
  K                           (B, 6, 3, 3)
  E                           (B, 6, 4, 4)
  T_anchor_front              (B, 11, 4, 4)
  text_emb, text_mask
  warped_target_latents       (B, 5, 16, 11, 60, 104)  ← merged v0+v1
  warped_target_visibility    (B, 5, 1, 11, 60, 104)

Model forward inputs (per batch):
  z_backbone                  (B, 2, 16, 11, 60, 104)  [front, target_noisy]
  warped_target_latent        (B, 16, 11, 60, 104)     after slicing slot=target-1
  warped_target_visibility    (B, 1,  11, 60, 104)     after slicing
  + the usual K-derived backbone_plucker, condition_plucker,
    relative_pose_features, target_pose_features, condition_latents,
    sigma, text_emb, ...

Model output:
  v_pred                      (B, 2, 16, 11, 60, 104)
  loss = MSE(v_pred[:, target_stream_index], v_target)  ← target stream ONLY

────────────────────────────────────────────────────────────────────────
6. TRAINING DATA PIPELINE — END TO END (1 step)
────────────────────────────────────────────────────────────────────────
Per training step in `training_step_ray_p65`:

  1. dataset.__getitem__(idx):
       - load clip_<id>.pt        → z_all, K, E, frame_indices
       - load clip_<id>_p4.pt     → T_anchor_front
       - load clip_<id>_p65.pt    → v0 sidecar
       - load clip_<id>_p65adj.pt → v1 sidecar
       - visibility-max merge → batch[warped_target_latents], batch[warped_target_visibility]

  2. resolve target view (rank 0 samples uniform 1..5, broadcasts to all DDP ranks)

  3. p61_graph_layout(target) → backbone_view_ids, condition_view_ids,
                                 condition_type_ids, condition_available_mask

  4. _prepare_z_all_for_p3 → device-side z_all of needed views

  5. sample sigma ~ FlowMatchScheduler(shift=3.0)

  6. build_p61_streams_from_latents:
       - target_noisy = (1-σ) * z_target_clean + σ * ε
       - v_target     = ε - z_target_clean              ← GT velocity
       - front cond:    95% clean, 5% light noise
       - neighbor cond: 70% clean, 30% mid noise (graph slot 1, 2)
       - z_backbone   = stack([front_cond, target_noisy])

  7. compute geometry features (no_grad):
       backbone_plucker, condition_plucker
       T_anchor_cam       (6, 11, 4, 4)
       relative_pose_features (B, 11, 3, 11, 6)
       target_pose_features   (B, 11, 6)

  8. slice warped sidecar:
       slot = int(target) - 1
       warp_t = batch["warped_target_latents"][:, slot]    # (B, 16, 11, 60, 104)
       vis_t  = batch["warped_target_visibility"][:, slot] # (B, 1,  11, 60, 104)

  9. v_pred = dit(z_backbone, sigma, text_emb, text_mask,
                  backbone_plucker, ..., target_pose_features,
                  warped_target_latent=warp_t,
                  warped_target_visibility=vis_t)

 10. loss = MSE(v_pred[:, P61_TARGET_STREAM_INDEX], v_target)
            (target stream only; rear_loss_weight=0.5 if target==5)

 11. loss.backward(); clip_grad_norm_(0.5); optimizer.step()
     If grad has any non-finite element, write
     `nonfinite_grad_rank<rank>.jsonl` and raise.

────────────────────────────────────────────────────────────────────────
7. MODEL FORWARD (inside RayWanDiTP65VACE.forward)
────────────────────────────────────────────────────────────────────────
Inherits everything from RayWanDiTP63VACE except `forward` and a new
`build_vace_context_p65`.

  def forward(self, z_backbone, ..., warped_target_latent, warped_target_visibility):
      if warped_target_latent is None or warped_target_visibility is None:
          raise ValueError("P6.5 forward requires warped_target_latent/visibility")
      vace_context = self.build_vace_context_p65(z_backbone,
                                                  warped_target_latent,
                                                  warped_target_visibility)
      return super().forward(..., vace_context=vace_context)

Inside RayWanDiTP63VACE.forward (unchanged):
  - patchify z_backbone with expert.patch_embedding (3D conv 1x2x2):
      hidden shape (B*2, 11*30*52 = 17160 tokens, dim=1536)
  - patchify vace_context with expert.vace_patch_embedding (3D conv 1x2x2,
    96 → dim): vace_hidden (B*2, 17160, dim)
  - add per-token conditioning embeddings (Plücker + cam_id + role + motion)
  - prepare AdaLN modulation e0 (sigma → time embedding); add target pose
    modulation only to target stream
  - run vace_blocks (Wan VACE's condition processing branch) → 6 hint
    tensors that get residual-injected into main blocks
  - main loop: 36 expert.blocks
      - each block: AdaLN-modulated self-attn (stream-wise) + cross-attn
        (text) + FFN; residual hint from vace_blocks added
      - at block_idx in cross_view_blocks (5, 11, 17, 23, 29, 35):
          target_tokens = hidden[target_stream]
          delta = graph_memory[i](target_tokens, dense_memory,
                                  semantic_memory, geometry, sigma)
          hidden[target_stream] += delta
  - expert.head + unpatchify → v_pred (B, 2, 16, 11, 60, 104)

Loss only on target stream; front stream's v_pred is discarded.

────────────────────────────────────────────────────────────────────────
8. MULTI-VIEW CONSISTENCY MECHANISM (be precise about this)
────────────────────────────────────────────────────────────────────────
P6.5 v1 has NO explicit multi-view consistency loss. It relies on 4
indirect mechanisms; only the last one is strong:

(A) Shared front condition: all 5 targets see the same front_latent in
    inactive channel + condition bank slot 0. Implicit alignment.

(B) Graph autoregressive: rear views condition on already-generated
    cross views via condition bank. DESIGNED to share content across
    views, but P6.3 ablation showed graph memory is mode-blind, so this
    path is currently weak. P6.5 v1 inherits this weakness.

(C) Shared K, E, T_anchor_front through Plücker / pose embeddings.
    Embedding-route, weak (mode-blind in P6.3 ablation).

(D) ⭐ DEPTH-WARP REACTIVE CONDITION (the v0+v1 core):
    All 5 targets' reactive channels are reprojections of the SAME 3D
    world (from the same front depth + ego trajectory). For pixels with
    visibility=1, the 5 views are GEOMETRICALLY CONSISTENT BY
    CONSTRUCTION. Coverage:
      cross views: ~30% per pixel from same-time warp
      rear views:  10-25% per pixel from temporal-lookback warp
    The remaining 70% (holes) are inpainted by Wan/VACE prior with NO
    consistency constraint between views.

So P6.5 v1's multi-view consistency = "shared 3D backing for ~30%
visible pixels + Wan prior for the holes". No cycle loss, no
all-to-all view attention, no epipolar constraint.

If overfit experiments show 5 generated views have inconsistent content
(same car shown in different positions across views), the next iteration
should add a cycle-consistency loss in pixel space — predict target,
warp back to front, MSE in front's visible region.

────────────────────────────────────────────────────────────────────────
9. INVARIANTS (DO NOT VIOLATE)
────────────────────────────────────────────────────────────────────────
1. All P6.x versions are PURELY ADDITIVE. NEVER modify P3 / P4 / P6.1 /
   P6.2 / P6.3 source files — there's a test that enforces this.
2. Backbone always 2 streams [front, target]. Condition bank always 3
   slots. Target views ∈ {1, 2, 3, 4, 5}. View 0 = front.
3. Loss is target-stream-only:
       pred_target = v_pred[:, P61_TARGET_STREAM_INDEX:+1]
       MSE(pred_target, v_target)
4. LR HARD CAP: new_module_lr=1e-5, lora_lr=1e-5, grad_clip=0.5,
   flow_shift=3.0, warmup=500. NEVER raise. Earlier 3e-5 jobs blew up
   at step 20.
5. P6.5 trainer MUST use `build_dataloader_p65` (uses
   `ray_latent_cache_collate_p65`). The stock `build_dataloader` strips
   warped_target_latents from the batch — this caused smoke 123791 to
   crash before the fix.
6. P6.5 sbatch MUST include `--restrict-to-existing-sidecars` or it
   will crash on the ~10/24,393 clips that lack a sidecar (missing
   DepthCrafter or P4 sidecar — the dataset has 8131 UUIDs but only
   8131 have full pipeline coverage).
7. P6.5 forward REQUIRES warped_target_latent and warped_target_visibility.
   It will not silently fall back to P6.3's reactive=front. There's a
   test that verifies this.
8. DDP: target view is sampled on rank 0 and broadcast — never sample
   per-rank or DDP shapes diverge.

────────────────────────────────────────────────────────────────────────
10. KEY FILES (read these to verify your understanding)
────────────────────────────────────────────────────────────────────────
ray_wan/configs/stage_a41_p65_vace.py          — constants
ray_wan/data/depth_warp.py                     — forward_splat_warp + se3_inverse
ray_wan/data/p65_warp_dataset.py               — dataset + visibility-max merge
ray_wan/scripts/build_p65_warp_sidecar.py      — v0 builder
ray_wan/scripts/build_p65_adjacent_warp_sidecar.py — v1 builder
ray_wan/models/ray_wan_dit_p65_vace.py         — model class (ONLY 1 method changed)
ray_wan/training/forward_ray_p65.py            — training step (slot slicing)
ray_wan/training/train_ray_p65.py              — trainer (uses build_dataloader_p65)
ray_wan/training/checkpoint_p65.py             — writes p65_lora.pt
slurm/build_p65_warp_sidecar_array.sbatch        — 8-shard v0 array
slurm/build_p65_adjacent_warp_sidecar_array.sbatch — 8-shard v1 array
slurm/stage_a41_p65_vace_1p3b_lcache_2gpu_smoke.sbatch         — 50 step
slurm/stage_a41_p65_vace_1p3b_lcache_2gpu_5k_w500.sbatch       — 5000 step
slurm/stage_a41_p65_vace_1p3b_lcache_2gpu_20k_w500.sbatch      — 20000 step
slurm/stage_a41_p65_vace_1p3b_overfit_cross_left.sbatch        — overfit cl, 8 clips, 3000 steps
slurm/stage_a41_p65_vace_1p3b_overfit_cross_right.sbatch       — overfit cr, 8 clips
slurm/stage_a41_p65_vace_1p3b_overfit_cross_both.sbatch        — overfit cl+cr, 16 clips
tests/test_p65_warping.py                      — depth_warp correctness
tests/test_p65_training.py                     — model + training contracts
tests/test_p65_adjacent_warp.py                — visibility-max merge correctness

Test status: 32/32 green (P6.2: 7 + P6.3: 10 + P6.5 v0: 10 + P6.5 v1: 4 + warping: 1).

Full historical experiment log:
  docs/superpowers/specs/2026-05-01-ray-wan-p63-experiment-log.md

────────────────────────────────────────────────────────────────────────
11. TWO HISTORIC BUGS THAT INFORM THE DESIGN
────────────────────────────────────────────────────────────────────────
BUG 1 (smoke 123791): trainer used stock build_dataloader → standard
collate that does NOT include warped_target_latents in batch → KeyError
at step 1. Fix: use build_dataloader_p65. Hardcoded — never use stock
build_dataloader for P6.5.

BUG 2 (training 124183/124184): sbatch missed
`--restrict-to-existing-sidecars` flag. Dataset hit one of ~10 clips
without sidecar at step 30 → FileNotFoundError → DDP rank 0 crash → rank 1
hang on broadcast → SIGABRT. Fix: add the flag (smoke had it). Hardcoded —
never submit P6.5 training without this flag.

────────────────────────────────────────────────────────────────────────
12. HOW TO VERIFY YOU UNDERSTAND
────────────────────────────────────────────────────────────────────────
You should be able to answer all of these without re-reading:

Q1: Why does P6.5 v0 fail on rear views even though the architecture
    "supports" all 5 target views?
A:  Because front camera physically can't see what's behind ego at the
    same time. Forward-splat from front_at_t to rear-view's image plane
    leaves 0% visibility — reactive ≈ VAE(black) ≈ constant latent.

Q2: How does v1 fix this without changing the model class?
A:  v1 uses a different SOURCE FRAME: front from t' = t - K_view, where
    car had not yet driven past the rear's current FOV. The merge is at
    dataset.__getitem__ via visibility-max — model only sees one merged
    warped_target_latent and is unaware which source supplied it.

Q3: What guarantees the 5 target views are mutually consistent?
A:  All 5 reactive channels are reprojections of the same 3D world from
    the same depth, so the visible (mask=1) regions are geometrically
    consistent by construction. The hole regions (mask=0) are inpainted
    by Wan prior with no inter-view constraint — so consistency is
    only enforced on ~30% of cross pixels and ~10-25% of rear pixels.

Q4: What's the difference between target_view=2 reactive in P6.3 vs P6.5 v1?
A:  P6.3:  reactive[stream=1] = front_latent (raw front, geometrically
            wrong for cross_right viewpoint)
    P6.5 v1: reactive[stream=1] = warped_target_latent[slot=1]
            = same-time forward-splat warp of front into cross_right's
              image plane via depth + rig calibration. Geometrically
              correct but holey.
    Mask:  P6.3 = 1.0 everywhere; P6.5 = visibility ∈ [0, 1] per token.

Q5: Where does sigma 0.119 → 0.197 come from?
A:  P6.3 raised graph_memory_gate's init_bias from -2.0 to -1.4. Sigmoid
    of that is 0.119 vs 0.197. P6.5 v1 inherits the -1.4 default
    (unchanged from P6.3). It's there in the model but NOT in the v1
    delta surface — v1's only change vs P6.3 is the depth-warp reactive.

Q6: Why is rear_tele's lookback K=6 while rear_left/right's is K=4?
A:  rear_tele has narrow 30° FOV looking straight backward. To find a
    front frame whose 120° forward view encompasses what rear_tele sees,
    ego needs to be further behind (i.e. earlier in time). K=6 puts the
    source farther back. K=4 is enough for the wider 70° rear_l/r FOVs.

If you can answer these, you understand P6.5 v1. Begin work.
```

---

## How to use

Paste the block above into a fresh agent's first user message. The agent
will have:
- Complete pipeline understanding (sidecar build → dataset merge → model
  forward → loss)
- All shape contracts memorized
- Knowledge of historic failure modes and the invariants they imposed
- Multi-view consistency mechanism (and its weaknesses)
- A self-test (Q1–Q6) to verify comprehension before doing work
