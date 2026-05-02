#!/bin/bash
#SBATCH --job-name=raywan-a0-1gpu-smoke
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:H200:1
#SBATCH --cpus-per-task=8
#SBATCH --time=03:00:00
#SBATCH --output=logs/stage_a0_1gpu_smoke_%j.out
#SBATCH --error=logs/stage_a0_1gpu_smoke_%j.err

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

mkdir -p logs outputs

/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python \
  -m ray_wan.training.train_ray \
  --config smoke \
  --stage A.0 \
  --output-dir outputs/stage_a0_1gpu_smoke \
  --num-steps 3 \
  --num-workers 0
