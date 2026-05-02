#!/bin/bash
#SBATCH --job-name=raywan-a41-lcache-32g-5k
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=8
#SBATCH --gres=gpu:H200:8
#SBATCH --cpus-per-task=8
#SBATCH --time=2-00:00:00
#SBATCH --qos=high
#SBATCH --output=logs/raywan_a41_lcache_32g_5k_%j.out
#SBATCH --error=logs/raywan_a41_lcache_32g_5k_%j.err

set -euo pipefail

export NCCL_DEBUG=INFO
export NCCL_DEBUG_SUBSYS=COLL,INIT
export NCCL_ASYNC_ERROR_HANDLING=1
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export TORCH_DISTRIBUTED_DEBUG=DETAIL
export TORCH_NCCL_TRACE_BUFFER_SIZE=2000
export TORCH_NCCL_DUMP_ON_TIMEOUT=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
export RAY_WAN_NODE_BROADCAST_LOAD=1

cd /scratch/project/prj-02-phai-lab/lulin/longtail/Ray_WAN
mkdir -p logs outputs
export PYTHONPATH="$(pwd)${PYTHONPATH:+:${PYTHONPATH}}"

export RAYWAN_OUTPUT_DIR="outputs/raywan_a41_lcache_32g_5k_${SLURM_JOB_ID}"
export RAYWAN_NUM_STEPS=5000
export RAYWAN_WARMUP_STEPS=500
export RAYWAN_SAVE_EVERY=100
export RAYWAN_NUM_WORKERS=4
export RAYWAN_LAUNCHER="outputs/launch_raywan_${SLURM_JOB_ID}.py"

cat > "${RAYWAN_LAUNCHER}" <<'PY'
from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path

from ray_wan.training.train_ray import CONFIGS, run_training

cfg = CONFIGS["stage_a41_latent_cache_vdrop"]
cfg = replace(
    cfg,
    optim=replace(cfg.optim, warmup_steps=int(os.environ["RAYWAN_WARMUP_STEPS"])),
    run=replace(
        cfg.run,
        stage_a1_steps=int(os.environ["RAYWAN_NUM_STEPS"]),
        save_every=int(os.environ["RAYWAN_SAVE_EVERY"]),
    ),
    data=replace(cfg.data, num_workers=int(os.environ["RAYWAN_NUM_WORKERS"])),
)
run_training(
    cfg,
    "A.1",
    Path(os.environ["RAYWAN_OUTPUT_DIR"]),
    num_steps=int(os.environ["RAYWAN_NUM_STEPS"]),
    training_mode="standard",
)
PY

echo "=== allocation ==="
scontrol show hostnames "${SLURM_JOB_NODELIST}"
echo "=== config ==="
echo "output=${RAYWAN_OUTPUT_DIR}"
echo "steps=${RAYWAN_NUM_STEPS} warmup=${RAYWAN_WARMUP_STEPS} save_every=${RAYWAN_SAVE_EVERY}"

srun /scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python "${RAYWAN_LAUNCHER}"
