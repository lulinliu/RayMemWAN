#!/bin/bash
#SBATCH --job-name=raywan-lcache-t41
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:H200:1
#SBATCH --cpus-per-task=16
#SBATCH --time=08:00:00
#SBATCH --qos=high
#SBATCH --array=0-31
#SBATCH --output=logs/precompute_latent_cache_t41_stride4_array_%A_%a.out
#SBATCH --error=logs/precompute_latent_cache_t41_stride4_array_%A_%a.err

set -euo pipefail

export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

mkdir -p logs cache/latent_t41_stride4_v1/shards

echo "=== allocation ==="
scontrol show hostnames "${SLURM_JOB_NODELIST}"
echo "=== shard ${SLURM_ARRAY_TASK_ID}/32 ==="
echo "=== pre-cache nvidia-smi ==="
nvidia-smi

/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python \
  -m ray_wan.scripts.precompute_latent_cache \
  --data-root /scratch/project/prj-02-phai-lab/lulin/longtail/data_ft/by_uuid \
  --output-root cache/latent_t41_stride4_v1 \
  --clip-length 41 \
  --front-stride 4 \
  --clips-per-uuid 3 \
  --shard-index "${SLURM_ARRAY_TASK_ID}" \
  --shard-count 32 \
  --device cuda \
  --keep-going
