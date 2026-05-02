#!/bin/bash
#SBATCH --job-name=raywan-lcache-vis
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:H200:1
#SBATCH --cpus-per-task=8
#SBATCH --time=01:00:00
#SBATCH --qos=high
#SBATCH --output=logs/visualize_latent_cache_debug_%j.out
#SBATCH --error=logs/visualize_latent_cache_debug_%j.err

set -euo pipefail

export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

mkdir -p logs outputs

echo "=== allocation ==="
scontrol show hostnames "${SLURM_JOB_NODELIST}"
echo "=== pre-visualization nvidia-smi ==="
nvidia-smi

/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python \
  -m ray_wan.scripts.visualize_latent_cache \
  --config stage_a41_latent_cache_vdrop \
  --cache-root cache/latent_t41_stride4_v1_debug \
  --output-dir outputs/latent_cache_visual_check_debug \
  --device cuda
