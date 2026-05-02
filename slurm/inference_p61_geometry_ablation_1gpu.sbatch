#!/bin/bash
#SBATCH --job-name=raywan-p61-geoabl
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:H200:1
#SBATCH --cpus-per-task=8
#SBATCH --time=02:00:00
#SBATCH --qos=high
#SBATCH --output=logs/inference_p61_geometry_ablation_%j.out
#SBATCH --error=logs/inference_p61_geometry_ablation_%j.err

set -euo pipefail

export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

cd /scratch/project/prj-02-phai-lab/lulin/longtail/Ray_WAN
mkdir -p logs outputs
export PYTHONPATH="$(pwd)${PYTHONPATH:+:${PYTHONPATH}}"

CHECKPOINT_DIR="${CHECKPOINT_DIR:-outputs/stage_a41_p61_vace_1p3b_lcache_2g_20k_w500_adamw_shift3_lr3e5_lora1e5_gc05_119694/step_00001000}"
WAN21_VACE_DIR="${WAN21_VACE_DIR:-checkpoints/Wan2.1-VACE-1.3B}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/inference_p61_geometry_ablation_step1000_119694_${SLURM_JOB_ID}}"
NUM_STEPS="${NUM_STEPS:-10}"
START_SIGMA="${START_SIGMA:-1.0}"
GUIDE_SCALE="${GUIDE_SCALE:-3.5}"
SEED="${SEED:-20260430}"

echo "checkpoint_dir=${CHECKPOINT_DIR}"
echo "wan21_vace_dir=${WAN21_VACE_DIR}"
echo "output_dir=${OUTPUT_DIR}"
echo "num_steps=${NUM_STEPS}"
echo "start_sigma=${START_SIGMA}"
echo "guide_scale=${GUIDE_SCALE}"
echo "seed=${SEED}"

srun /scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python \
  -m ray_wan.scripts.inference_p61_geometry_ablation \
  --config stage_a41_p61_vace_1p3b \
  --checkpoint-dir "${CHECKPOINT_DIR}" \
  --output-dir "${OUTPUT_DIR}" \
  --wan21-vace-dir "${WAN21_VACE_DIR}" \
  --num-steps "${NUM_STEPS}" \
  --start-sigma "${START_SIGMA}" \
  --guide-scale "${GUIDE_SCALE}" \
  --seed "${SEED}" \
  --device cuda
