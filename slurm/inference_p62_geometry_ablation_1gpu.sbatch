#!/bin/bash
#SBATCH --job-name=raywan-p62-geo-ablate
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:H200:1
#SBATCH --cpus-per-task=8
#SBATCH --time=04:00:00
#SBATCH --qos=high
#SBATCH --exclude=dgx002
#SBATCH --output=logs/inference_p62_geometry_ablation_%j.out
#SBATCH --error=logs/inference_p62_geometry_ablation_%j.err

set -euo pipefail

export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

cd /scratch/project/prj-02-phai-lab/lulin/longtail/Ray_WAN
mkdir -p logs outputs
export PYTHONPATH="$(pwd)${PYTHONPATH:+:${PYTHONPATH}}"

CHECKPOINT_DIR="${CHECKPOINT_DIR:-}"
CHECKPOINT_ROOT="${CHECKPOINT_ROOT:-outputs/stage_a41_p62_vace_1p3b_lcache_2g_5k_w500_adamw_shift3_lr1e5_lora1e5_gc05_120929}"
MIN_CHECKPOINT_STEP="${MIN_CHECKPOINT_STEP:-500}"
WAIT_TIMEOUT_SEC="${WAIT_TIMEOUT_SEC:-7200}"
WAN21_VACE_DIR="${WAN21_VACE_DIR:-checkpoints/Wan2.1-VACE-1.3B}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/inference_p62_geometry_ablation_${SLURM_JOB_ID}}"
NUM_STEPS="${NUM_STEPS:-40}"
START_SIGMA="${START_SIGMA:-1.0}"
GUIDE_SCALE="${GUIDE_SCALE:-3.5}"
SHARED_NOISE_ALPHA="${SHARED_NOISE_ALPHA:-0.5}"
SEED="${SEED:-20260430}"
MODES="${MODES:-correct zero_geometry front_geometry swap_rear_cross_left}"

echo "checkpoint_dir=${CHECKPOINT_DIR}"
echo "checkpoint_root=${CHECKPOINT_ROOT}"
echo "min_checkpoint_step=${MIN_CHECKPOINT_STEP}"
echo "wait_timeout_sec=${WAIT_TIMEOUT_SEC}"
echo "output_dir=${OUTPUT_DIR}"
echo "num_steps=${NUM_STEPS}"
echo "start_sigma=${START_SIGMA}"
echo "guide_scale=${GUIDE_SCALE}"
echo "shared_noise_alpha=${SHARED_NOISE_ALPHA}"
echo "seed=${SEED}"
echo "modes=${MODES}"

CHECKPOINT_ARGS=()
if [[ -n "${CHECKPOINT_DIR}" ]]; then
  CHECKPOINT_ARGS=(--checkpoint-dir "${CHECKPOINT_DIR}")
else
  CHECKPOINT_ARGS=(--checkpoint-root "${CHECKPOINT_ROOT}" --min-checkpoint-step "${MIN_CHECKPOINT_STEP}" --wait-timeout-sec "${WAIT_TIMEOUT_SEC}")
fi

srun /scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python \
  -m ray_wan.scripts.inference_p62_geometry_ablation \
  --config stage_a41_p62_vace_1p3b \
  "${CHECKPOINT_ARGS[@]}" \
  --output-dir "${OUTPUT_DIR}" \
  --wan21-vace-dir "${WAN21_VACE_DIR}" \
  --num-steps "${NUM_STEPS}" \
  --start-sigma "${START_SIGMA}" \
  --guide-scale "${GUIDE_SCALE}" \
  --shared-noise-alpha "${SHARED_NOISE_ALPHA}" \
  --seed "${SEED}" \
  --device cuda \
  --modes ${MODES}
