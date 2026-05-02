#!/bin/bash
#SBATCH --job-name=raywan-p3-lcache-32g-4k
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=8
#SBATCH --gres=gpu:H200:8
#SBATCH --cpus-per-task=8
#SBATCH --time=2-00:00:00
#SBATCH --qos=high
#SBATCH --output=logs/stage_a41_p3_lcache_32g_4k_%j.out
#SBATCH --error=logs/stage_a41_p3_lcache_32g_4k_%j.err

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

export RAYWAN_OUTPUT_DIR="outputs/stage_a41_p3_lcache_vanilla_32g_4k_w200_${SLURM_JOB_ID}"
export RAYWAN_NUM_STEPS=4000
export RAYWAN_WARMUP_STEPS=200
export RAYWAN_SAVE_EVERY=200
export RAYWAN_NUM_WORKERS=4
export RAYWAN_LATENT_CACHE_ROOT="cache/latent_t41_stride4_v1"
export RAYWAN_LAUNCHER="outputs/launch_p3_32g_4k_${SLURM_JOB_ID}.py"

cat > "${RAYWAN_LAUNCHER}" <<'PY'
from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path

from ray_wan.training.train_ray_p3 import CONFIGS, run_training_p3

cfg = CONFIGS["stage_a41_p3"]
cfg = replace(
    cfg,
    optim=replace(cfg.optim, warmup_steps=int(os.environ["RAYWAN_WARMUP_STEPS"])),
    run=replace(
        cfg.run,
        stage_a1_steps=int(os.environ["RAYWAN_NUM_STEPS"]),
        save_every=int(os.environ["RAYWAN_SAVE_EVERY"]),
    ),
    data=replace(cfg.data, num_workers=int(os.environ["RAYWAN_NUM_WORKERS"])),
    latent_cache=replace(
        cfg.latent_cache,
        use_latent_cache=True,
        latent_cache_root=Path(os.environ["RAYWAN_LATENT_CACHE_ROOT"]),
    ),
)
run_training_p3(
    cfg,
    "A.1",
    Path(os.environ["RAYWAN_OUTPUT_DIR"]),
    num_steps=int(os.environ["RAYWAN_NUM_STEPS"]),
)
PY

echo "=== allocation ==="
scontrol show hostnames "${SLURM_JOB_NODELIST}"
echo "=== config ==="
echo "output=${RAYWAN_OUTPUT_DIR}"
echo "init_ckpt=vanilla_wan22_low_noise"
echo "latent_cache=${RAYWAN_LATENT_CACHE_ROOT}"
echo "steps=${RAYWAN_NUM_STEPS} warmup=${RAYWAN_WARMUP_STEPS} save_every=${RAYWAN_SAVE_EVERY}"

srun /scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python "${RAYWAN_LAUNCHER}"
