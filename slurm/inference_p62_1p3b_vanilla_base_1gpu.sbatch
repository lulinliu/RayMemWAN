#!/bin/bash
#SBATCH --job-name=raywan-p62-1p3b-inf-base
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:H200:1
#SBATCH --cpus-per-task=8
#SBATCH --time=02:00:00
#SBATCH --qos=high
#SBATCH --exclude=dgx002
#SBATCH --output=logs/inference_p62_1p3b_vanilla_base_%j.out
#SBATCH --error=logs/inference_p62_1p3b_vanilla_base_%j.err

set -euo pipefail

export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

cd /scratch/project/prj-02-phai-lab/lulin/longtail/Ray_WAN
mkdir -p logs outputs
export PYTHONPATH="$(pwd)${PYTHONPATH:+:${PYTHONPATH}}"

WAN21_VACE_DIR="${WAN21_VACE_DIR:-checkpoints/Wan2.1-VACE-1.3B}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/inference_p62_1p3b_vanilla_base_${SLURM_JOB_ID}}"
NUM_STEPS="${NUM_STEPS:-10}"
START_SIGMA="${START_SIGMA:-1.0}"
GUIDE_SCALE="${GUIDE_SCALE:-3.5}"
SHARED_NOISE_ALPHA="${SHARED_NOISE_ALPHA:-0.5}"
SEED="${SEED:-20260430}"

echo "wan21_vace_dir=${WAN21_VACE_DIR}"
echo "output_dir=${OUTPUT_DIR}"
echo "num_steps=${NUM_STEPS}"
echo "start_sigma=${START_SIGMA}"
echo "guide_scale=${GUIDE_SCALE}"
echo "shared_noise_alpha=${SHARED_NOISE_ALPHA}"
echo "seed=${SEED}"

srun /scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python \
  -m ray_wan.scripts.inference_p62_smoke \
  --config stage_a41_p62_vace_1p3b \
  --vanilla-base \
  --output-dir "${OUTPUT_DIR}" \
  --wan21-vace-dir "${WAN21_VACE_DIR}" \
  --num-steps "${NUM_STEPS}" \
  --start-sigma "${START_SIGMA}" \
  --guide-scale "${GUIDE_SCALE}" \
  --shared-noise-alpha "${SHARED_NOISE_ALPHA}" \
  --seed "${SEED}" \
  --device cuda
