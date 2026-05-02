#!/bin/bash
#SBATCH --job-name=raywan-a0-vdrop
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=2
#SBATCH --gres=gpu:H200:2
#SBATCH --cpus-per-task=8
#SBATCH --time=01:00:00
#SBATCH --output=logs/stage_a0_2gpu_view_dropout_%j.out
#SBATCH --error=logs/stage_a0_2gpu_view_dropout_%j.err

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

srun /scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python \
  -m ray_wan.training.train_ray \
  --config smoke \
  --stage A.0 \
  --output-dir outputs/stage_a0_2gpu_view_dropout \
  --num-steps 10 \
  --num-workers 0 \
  --training-mode sequential_view_recompute \
  --view-dropout-active-targets 3
