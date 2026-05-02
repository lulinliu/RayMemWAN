#!/bin/bash
#SBATCH --job-name=raywan-lcache-debug
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:H200:1
#SBATCH --cpus-per-task=16
#SBATCH --time=02:00:00
#SBATCH --qos=high
#SBATCH --output=logs/precompute_latent_cache_t41_stride4_debug_%j.out
#SBATCH --error=logs/precompute_latent_cache_t41_stride4_debug_%j.err

set -euo pipefail

export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

mkdir -p logs cache

echo "=== allocation ==="
scontrol show hostnames "${SLURM_JOB_NODELIST}"
echo "=== pre-cache nvidia-smi ==="
nvidia-smi

/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python \
  -m ray_wan.scripts.precompute_latent_cache \
  --data-root /scratch/project/prj-02-phai-lab/lulin/longtail/data_ft/by_uuid \
  --output-root cache/latent_t41_stride4_v1_debug \
  --clip-length 41 \
  --front-stride 4 \
  --clips-per-uuid 3 \
  --max-uuids 8 \
  --device cuda \
  --overwrite \
  --keep-going
