#!/bin/bash
#SBATCH --job-name=raywan-a41-lcache-2g
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=2
#SBATCH --gres=gpu:H200:2
#SBATCH --cpus-per-task=8
#SBATCH --time=01:00:00
#SBATCH --qos=high
#SBATCH --output=logs/stage_a41_2gpu_latent_cache_vdrop_smoke_%j.out
#SBATCH --error=logs/stage_a41_2gpu_latent_cache_vdrop_smoke_%j.err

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

mkdir -p logs outputs

echo "=== allocation ==="
scontrol show hostnames "${SLURM_JOB_NODELIST}"
echo "=== pre-training nvidia-smi ==="
nvidia-smi

srun /scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python \
  -m ray_wan.training.train_ray \
  --config stage_a41_latent_cache_vdrop \
  --stage A.1 \
  --latent-cache-root cache/latent_t41_stride4_v1_debug \
  --output-dir "outputs/stage_a41_2gpu_latent_cache_vdrop_smoke_${SLURM_JOB_ID}" \
  --num-steps 10 \
  --num-workers 0 \
  --training-mode standard
