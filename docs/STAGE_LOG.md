# Ray_WAN Stage Log

## Phase 1 Done

Files:
- `ray_wan/configs/default.py` — 194 lines
- `ray_wan/training/distributed.py` — 118 lines
- `ray_wan/training/schedulers.py` — 27 lines
- `ray_wan/training/losses/masked_flow_match.py` — 56 lines
- `tests/test_phase1_infrastructure.py` — 123 lines
- Package skeleton files under `ray_wan/` — created

Verification:
- RED: `tests/test_phase1_infrastructure.py` failed with missing `ray_wan`.
- GREEN: `/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python -m pytest -q tests/test_phase1_infrastructure.py` passed, 5 tests.
- Compile: `/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python -m compileall -q ray_wan tests/test_phase1_infrastructure.py` exited 0.

Notes:
- `ruff` was not installed in the provided environment.

## Phase 2 Done

Files:
- `ray_wan/data/rig_parquet.py` — 130 lines
- `ray_wan/data/video_io.py` — 23 lines
- `ray_wan/data/text_emb_cache.py` — 36 lines
- `ray_wan/data/transforms.py` — 90 lines
- `ray_wan/data/multiview_dataset.py` — 158 lines
- `ray_wan/scripts/precompute_text_emb.py` — 66 lines
- `tests/test_dataset_loading.py` — 111 lines

Verification:
- RED: `tests/test_dataset_loading.py` failed with missing `SENSOR_ORDER`.
- GREEN: `/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python -m pytest -q tests/test_dataset_loading.py` passed, 2 tests.
- Combined Phase 1+2: `/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python -m pytest -q tests/test_phase1_infrastructure.py tests/test_dataset_loading.py` passed, 7 tests.
- Compile: `/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python -m compileall -q ray_wan tests` exited 0.

Notes:
- `mypy` was not installed in the provided environment.

## Phase 3 Done

Files:
- `ray_wan/models/plucker.py` — 48 lines
- `ray_wan/models/camera_embed.py` — 33 lines
- `ray_wan/models/ray_cross_view_attention.py` — 117 lines
- `tests/test_camera_embed.py` — 30 lines
- `tests/test_plucker.py` — 49 lines
- `tests/test_ray_cross_view_attention.py` — 36 lines

Verification:
- RED: Phase 3 tests failed with missing `PluckerMLP`, `CamIDEmbed`, `compute_plucker_rays`, and `RayCrossViewAttention`.
- GREEN: `/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python -m pytest -q tests/test_camera_embed.py tests/test_plucker.py tests/test_ray_cross_view_attention.py` passed, 7 tests.
- Checkpoint 1 tests: `/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python -m pytest -q tests/test_phase1_infrastructure.py tests/test_dataset_loading.py tests/test_camera_embed.py tests/test_plucker.py tests/test_ray_cross_view_attention.py` passed, 14 tests.
- Compile: `/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python -m compileall -q ray_wan tests` exited 0.

Notes:
- Wan2.2-I2V-A14B low/high expert weights were downloaded to `checkpoints/Wan2.2-I2V-A14B/` using existing Hugging Face login state, not the exposed token.

## Phase 4 Done

Files:
- `ray_wan/models/wan_vae.py`
- `ray_wan/models/wan22_backbone.py`
- `ray_wan/models/wan22_lora.py`
- `ray_wan/models/ray_wan_dit.py`
- `tests/test_wan22_lora.py`
- `tests/test_forward_smoke_cpu.py`

Verification:
- RED: Phase 4 tests failed with missing `LoRALinear`, `expected_lora_trainable_params`, and `RayWanDiT`.
- GREEN: `/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python -m pytest -q tests/test_wan22_lora.py tests/test_forward_smoke_cpu.py` passed, 4 tests.
- Real Wan2.2 sanity: loaded `checkpoints/Wan2.2-I2V-A14B/low_noise_model`; `in_dim=36`, `patch_embedding.in_channels=36`, and 36-channel patch embedding output shape `(1, 5120, 1, 1, 1)`.

Notes:
- `DESIGN.md §3.2`, `§5.1`, and `§5.2` were updated with the user-confirmed Wan2.2-I2V 36-channel decomposition.
- Importing `wan.modules.model` through Wan2.2's package `__init__` required optional S2V audio dependencies. Ray_WAN now stubs the `wan` package path so official `wan.modules.*` files can be imported directly without importing S2V.

## Phase 5 Done

Files:
- `ray_wan/training/forward_ray.py`
- `ray_wan/training/checkpoint.py`
- `ray_wan/training/train_ray.py`
- `ray_wan/configs/stage_a0.py`
- `ray_wan/configs/stage_a1.py`
- `ray_wan/configs/stage_b.py`
- `ray_wan/configs/smoke.py`
- `tests/test_training_logic.py`

Verification:
- RED: Phase 5 tests failed with missing `RayTrainingComponents`, checkpoint helpers, and stage config objects.
- GREEN: `/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python -m pytest -q tests/test_training_logic.py` passed, 3 tests.
- Checkpoint 2 tests: `/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python -m pytest -q tests/test_wan22_lora.py tests/test_forward_smoke_cpu.py tests/test_training_logic.py` passed, 7 tests.
- Full current test suite: `/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python -m pytest -q tests` passed, 21 tests.
- Compile: `/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python -m compileall -q ray_wan tests` exited 0.

## Phase 6 Done

Files:
- `ray_wan/inference/teacher.py`
- `ray_wan/inference/eval_metrics.py`
- `ray_wan/scripts/ray_shuffle_test.py`
- `tests/test_inference_and_sanity.py`

Verification:
- RED: Phase 6/7 tests failed with missing `cross_view_consistency`, `RayWanInferenceBundle`, `inference`, and `SANITY_ITEMS`.
- GREEN: `/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python -m pytest -q tests/test_inference_and_sanity.py` passed, 3 tests.

## Phase 7 Done

Files:
- `ray_wan/scripts/sanity_check.py`
- `slurm/stage0_sanity.sbatch`
- `slurm/stage_a0_2gpu.sbatch`
- `slurm/stage_a0_8gpu.sbatch`
- `slurm/stage_a1_16gpu.sbatch`
- `slurm/stage_b_16gpu.sbatch`

Verification:
- `SANITY_ITEMS` contains the 7 Stage 0 checks specified by DESIGN.md §8.
- `slurm/stage_a0_2gpu.sbatch` exports all NCCL/PyTorch environment variables from DESIGN.md §6.5.

Notes:
- DESIGN.md requires running a Wan2.2 official demo but does not specify prompt/image args. `sanity_check.py` therefore requires `--official-demo-command` unless explicitly skipped; `stage0_sanity.sbatch` requires `RAY_WAN_OFFICIAL_DEMO_COMMAND`.

## Phase 8 Done

Verification:
- CPU mock forward smoke: `/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python -m pytest -q tests/test_forward_smoke_cpu.py` passed, 2 tests.
- Local sanity up to item 5: `/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python -m ray_wan.scripts.sanity_check --stop-after 5 --skip-official-demo --skip-heavy-load --text-cache /scratch/project/prj-02-phai-lab/lulin/longtail/BEV_WAN/text_cache --device cpu` passed items 1-5.
- Full current test suite: `/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python -m pytest -q tests` passed, 24 tests.
- Compile: `/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python -m compileall -q ray_wan tests` exited 0.

Notes:
- Official demo was skipped locally because DESIGN.md does not define concrete demo args.
- 1-GPU forward smoke and 2-GPU DDP smoke remain pending user sbatch execution.

## View-Parallel Debug Path

Files:
- `ray_wan/training/view_parallel.py`
- `ray_wan/training/forward_ray.py`
- `ray_wan/training/train_ray.py`
- `ray_wan/models/ray_wan_dit.py`
- `ray_wan/models/ray_cross_view_attention.py`
- `ray_wan/configs/default.py`
- `ray_wan/configs/smoke.py`
- `tests/test_view_parallel.py`
- `tests/test_ray_cross_view_attention_local.py`
- `tests/test_forward_smoke_cpu.py`
- `tests/test_training_logic.py`
- `slurm/stage_a0_6gpu_view_parallel.sbatch`
- `slurm/stage_a0_12gpu_view_parallel_debug.sbatch`

Verification:
- RED: view-parallel tests first failed on missing `ray_wan.training.view_parallel`, missing `RayCrossViewAttention.forward_local`, and missing `RayWanDiT.forward_single_view`.
- GREEN: `/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python -m pytest tests/test_view_parallel.py tests/test_ray_cross_view_attention_local.py tests/test_forward_smoke_cpu.py tests/test_training_logic.py -q` passed, 10 tests.
- Full suite: `/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python -m pytest -q` passed, 29 tests.
- Compile: `/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python -m compileall -q ray_wan tests` exited 0.

Slurm:
- Submitted 6GPU single-node view-parallel smoke as job `93011`.
- Submitted 12GPU two-node view-parallel debug as job `93014`, with dependency `afterok:93011`.

Notes:
- Text cache now points to `/scratch/project/prj-02-phai-lab/lulin/longtail/BEV_WAN/text_cache` by default; smoke uses caption cache with `text_drop_prob=0.10`.
- Node-local process groups are created for all nodes in the same order on all ranks before selecting the local node group.

## SVT-Recompute Training Method

Files:
- `ray_wan/models/ray_wan_dit.py`
- `ray_wan/training/forward_ray.py`
- `ray_wan/training/train_ray.py`
- `tests/test_forward_smoke_cpu.py`
- `tests/test_training_logic.py`
- `slurm/stage_a0_1gpu_svt_recompute.sbatch`

Verification:
- RED: SVT-Recompute tests first failed on missing `RayWanDiT.forward_sequential_views_recompute` and missing `training_step_ray_svt_recompute`.
- GREEN: `/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python -m pytest tests/test_forward_smoke_cpu.py tests/test_training_logic.py tests/test_view_parallel.py tests/test_ray_cross_view_attention_local.py -q` passed, 12 tests.
- Full suite: `/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python -m pytest -q` passed, 31 tests.
- Compile: `/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python -m compileall -q ray_wan tests` exited 0.

Slurm:
- Submitted 1GPU SVT-Recompute smoke as job `93028`.
- Existing view-parallel jobs were left in queue: `93011` and dependent `93014`.
- Job `93028` completed successfully with exit code `0:0` in `00:05:15`.
- `outputs/stage_a0_1gpu_svt_recompute/train_log.jsonl` contains 3 logged steps with target-view losses and `training_method=sequential_view_recompute`.
- Checkpoint files were written under `outputs/stage_a0_1gpu_svt_recompute/step_00000003/`.

Notes:
- This is a separate training method, not a fallback path.
- Boundary hidden tensors remain on the current tensor device; the method does not offload boundary hidden to CPU.
- Found and fixed a DDP compatibility issue: SVT now dispatches through standard module `forward(..., training_mode="sequential_view_recompute")` instead of calling a custom method on a potentially DDP-wrapped module.
- Fresh verification after the fix: `/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python -m pytest -q` passed, 32 tests; compileall exited 0.

## SVT-Recompute DDP Validation

Files:
- `slurm/stage_a0_2node_2gpu_svt_recompute.sbatch`
- `slurm/stage_a0_1node_2gpu_svt_recompute.sbatch`

Verification before submit:
- `/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python -m pytest tests/test_training_logic.py tests/test_forward_smoke_cpu.py -q` passed, 10 tests.
- `/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python -m compileall -q ray_wan tests` exited 0.

Slurm:
- Submitted 2-node 2GPU SVT DDP smoke as job `93041`.
- Submitted 1-node 2GPU SVT DDP smoke as job `93043` to verify the same DDP code path if scheduler grants a single node first.
- At last check both were still pending for priority; no runtime logs existed yet.
- Job `93041` started and failed at rendezvous because fixed `MASTER_PORT=29500` was already in use on the master node.
- Fixed rendezvous port selection: default `MASTER_PORT` now derives from `SLURM_JOB_ID` unless explicitly provided.
- Job `93043` started and reached backward, then failed with DDP `mark variable ready twice` from multiple reentrant checkpoints over the same Wan LoRA parameters.
- Grouping all six views into one checkpoint avoided mark-ready-twice but caused OOM in job `93076`.
- Current fix restores per-view checkpointing for memory and enables DDP static graph only for `sequential_view_recompute`, which supports repeated reentrant checkpoint use.
- Verification after current fix: targeted SVT/DDP tests passed, 4 tests; compileall exited 0.
- Submitted current-fix jobs: `93113` (1-node 2GPU) and `93114` (2-node 2GPU).

Update 2026-04-25 23:03 CDT:
- Job `93113` (1-node 2GPU SVT DDP) completed with Slurm state `COMPLETED`, exit code `0:0`, elapsed `00:07:40`.
- `outputs/stage_a0_1node_2gpu_svt_recompute/train_log.jsonl` contains 3 logged steps with `training_method=sequential_view_recompute` and per-target-view losses.
- Checkpoint files were written under `outputs/stage_a0_1node_2gpu_svt_recompute/step_00000003/`: `low_lora.pt`, `shared_modules.pt`, `metadata.json`, and `optimizer.pt`.
- Job `93114` (2-node 2GPU SVT DDP) completed with Slurm state `COMPLETED`, exit code `0:0`, elapsed `00:05:30`.
- `outputs/stage_a0_2node_2gpu_svt_recompute/train_log.jsonl` contains 3 logged steps with `training_method=sequential_view_recompute` and per-target-view losses.
- Checkpoint files were written under `outputs/stage_a0_2node_2gpu_svt_recompute/step_00000003/`: `low_lora.pt`, `shared_modules.pt`, `metadata.json`, and `optimizer.pt`.
- Fresh local verification: `/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python -m pytest tests/test_inference_and_sanity.py tests/test_forward_smoke_cpu.py tests/test_training_logic.py tests/test_phase1_infrastructure.py -q` passed, 23 tests.

## Inference Smoke Validation

Files:
- `ray_wan/scripts/inference_smoke.py`
- `slurm/inference_smoke_1gpu.sbatch`

Purpose:
- Validate the inference path from a real smoke dataset sample: front video + all-view intrinsics/extrinsics + text embedding + stage A smoke checkpoint.
- The smoke uses `outputs/stage_a0_2node_2gpu_svt_recompute/step_00000003` and writes `outputs/inference_smoke/result.json` on success.

Slurm:
- Submitted 1GPU inference smoke as job `93129`.
- At 2026-04-25 23:03 CDT, job `93129` was running on `dgx001`.
- Job `93129` completed with Slurm state `COMPLETED`, exit code `0:0`, elapsed `00:05:40`.
- Runtime check while running showed H200 memory use around 93 GB and GPU utilization at 100%, confirming the real model path was active rather than idle.
- `outputs/inference_smoke/result.json` was written with output shape `[5, 3, 33, 480, 832]` and `"front_preserved": true`.
- Fresh local verification: `/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python -m pytest -q` passed, 37 tests.
- Fresh compile verification: `/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python -m compileall -q ray_wan tests` exited 0.

## Direct Stage B Smoke Validation

Files:
- `ray_wan/training/train_ray.py`
- `ray_wan/models/ray_wan_dit.py`
- `tests/test_training_logic.py`
- `tests/test_forward_smoke_cpu.py`
- `slurm/stage_b_1gpu_direct_svt_recompute.sbatch`
- `slurm/stage_b_2node_2gpu_direct_svt_recompute.sbatch`

Root cause fixed before B direct smoke:
- Direct stage B starts from the Wan2.2 `high_noise_model` without an A-stage `resume_from`.
- Stage B freezes shared modules and trains only high LoRA.
- With reentrant checkpointing, the first checkpoint input had no `requires_grad` when all upstream shared modules were frozen, so backward failed with `element 0 of tensors does not require grad`.
- Fixed by making the SVT hidden boundary a grad leaf only when gradient checkpointing is active and the hidden tensor otherwise has no grad.

Verification:
- Regression test added for SVT backpropagation when only backbone blocks are trainable.
- `/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python -m pytest tests/test_forward_smoke_cpu.py tests/test_training_logic.py -q` passed, 14 tests.
- `/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python -m compileall -q ray_wan tests` exited 0.

Slurm:
- Job `93168` was the first B direct 1GPU attempt and failed before the fix with missing grad_fn in backward.
- Job `93188` reran B direct 1GPU smoke after the fix and completed with Slurm state `COMPLETED`, exit code `0:0`, elapsed `00:05:14`.
- `outputs/stage_b_1gpu_direct_svt_recompute_v2/train_log.jsonl` contains 3 logged stage B steps with `training_method=sequential_view_recompute`.
- `outputs/stage_b_1gpu_direct_svt_recompute_v2/step_00000003/` contains `high_lora.pt`, `metadata.json`, and `optimizer.pt`.
- Job `93197` ran B direct 2-node 2GPU DDP smoke and completed with Slurm state `COMPLETED`, exit code `0:0`, elapsed `00:05:30`.
- `outputs/stage_b_2node_2gpu_direct_svt_recompute_v2/train_log.jsonl` contains 3 logged stage B steps with `training_method=sequential_view_recompute` and cross-rank `loss_mean_all_ranks`.
- `outputs/stage_b_2node_2gpu_direct_svt_recompute_v2/step_00000003/` contains `high_lora.pt`, `metadata.json`, and `optimizer.pt`; measured checkpoint size was about 301 MB.
- Fresh full local verification at 2026-04-25 23:38 CDT: `/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python -m pytest -q` passed, 39 tests.
