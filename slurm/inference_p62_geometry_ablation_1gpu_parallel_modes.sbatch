#!/bin/bash
#SBATCH --job-name=raywan-p62-geo-4mode
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:H200:1
#SBATCH --cpus-per-task=32
#SBATCH --time=04:00:00
#SBATCH --qos=high
#SBATCH --exclude=dgx002
#SBATCH --output=logs/inference_p62_geometry_ablation_parallel_%j.out
#SBATCH --error=logs/inference_p62_geometry_ablation_parallel_%j.err

set -euo pipefail

export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"

cd /scratch/project/prj-02-phai-lab/lulin/longtail/Ray_WAN
mkdir -p logs outputs
export PYTHONPATH="$(pwd)${PYTHONPATH:+:${PYTHONPATH}}"

CHECKPOINT_DIR="${CHECKPOINT_DIR:-outputs/stage_a41_p62_vace_1p3b_lcache_2g_5k_w500_adamw_shift3_lr1e5_lora1e5_gc05_120929/step_00000500}"
WAN21_VACE_DIR="${WAN21_VACE_DIR:-checkpoints/Wan2.1-VACE-1.3B}"
OUTPUT_ROOT="${OUTPUT_ROOT:-outputs/inference_p62_geometry_ablation_parallel_${SLURM_JOB_ID}}"
NUM_STEPS="${NUM_STEPS:-40}"
START_SIGMA="${START_SIGMA:-1.0}"
GUIDE_SCALE="${GUIDE_SCALE:-3.5}"
SHARED_NOISE_ALPHA="${SHARED_NOISE_ALPHA:-0.5}"
SEED="${SEED:-20260430}"
MODES=(${MODES:-correct zero_geometry front_geometry swap_rear_cross_left})

echo "checkpoint_dir=${CHECKPOINT_DIR}"
echo "output_root=${OUTPUT_ROOT}"
echo "num_steps=${NUM_STEPS}"
echo "start_sigma=${START_SIGMA}"
echo "guide_scale=${GUIDE_SCALE}"
echo "shared_noise_alpha=${SHARED_NOISE_ALPHA}"
echo "seed=${SEED}"
echo "modes=${MODES[*]}"

mkdir -p "${OUTPUT_ROOT}"

pids=()
for MODE in "${MODES[@]}"; do
  MODE_OUT="${OUTPUT_ROOT}/mode_${MODE}"
  MODE_LOG="logs/inference_p62_geometry_ablation_parallel_${SLURM_JOB_ID}_${MODE}.out"
  MODE_ERR="logs/inference_p62_geometry_ablation_parallel_${SLURM_JOB_ID}_${MODE}.err"
  echo "launching mode=${MODE} output=${MODE_OUT}"
  /scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python \
    -m ray_wan.scripts.inference_p62_geometry_ablation \
    --config stage_a41_p62_vace_1p3b \
    --checkpoint-dir "${CHECKPOINT_DIR}" \
    --output-dir "${MODE_OUT}" \
    --wan21-vace-dir "${WAN21_VACE_DIR}" \
    --num-steps "${NUM_STEPS}" \
    --start-sigma "${START_SIGMA}" \
    --guide-scale "${GUIDE_SCALE}" \
    --shared-noise-alpha "${SHARED_NOISE_ALPHA}" \
    --seed "${SEED}" \
    --device cuda \
    --modes "${MODE}" \
    >"${MODE_LOG}" 2>"${MODE_ERR}" &
  pids+=("$!")
done

status=0
for pid in "${pids[@]}"; do
  if ! wait "${pid}"; then
    status=1
  fi
done

echo "all modes finished with status=${status}"
exit "${status}"
