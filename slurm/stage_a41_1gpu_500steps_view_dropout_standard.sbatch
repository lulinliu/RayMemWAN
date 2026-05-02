#!/bin/bash
#SBATCH --job-name=raywan-a41-vdrop-1g-500
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:H200:1
#SBATCH --cpus-per-task=8
#SBATCH --time=08:00:00
#SBATCH --qos=high
#SBATCH --output=logs/stage_a41_1gpu_500steps_view_dropout_standard_%j.out
#SBATCH --error=logs/stage_a41_1gpu_500steps_view_dropout_standard_%j.err

set -euo pipefail

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1

mkdir -p logs outputs

echo "=== allocation ==="
hostname
nvidia-smi

/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python \
  -m ray_wan.training.train_ray \
  --config stage_a41_12h_warmup30_vdrop \
  --stage A.1 \
  --output-dir "outputs/stage_a41_1gpu_500steps_view_dropout_standard_${SLURM_JOB_ID}" \
  --num-steps 500 \
  --num-workers 0 \
  --training-mode standard \
  --device cuda
