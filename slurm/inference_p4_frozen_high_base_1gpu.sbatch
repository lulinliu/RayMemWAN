#!/bin/bash
#SBATCH --job-name=raywan-p4-frozen-high
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:H200:1
#SBATCH --cpus-per-task=8
#SBATCH --time=01:30:00
#SBATCH --output=logs/inference_p4_frozen_high_%j.out
#SBATCH --error=logs/inference_p4_frozen_high_%j.err

set -euo pipefail

cd /scratch/project/prj-02-phai-lab/lulin/longtail/Ray_WAN

export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

mkdir -p logs outputs

PYTHON_BIN="/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-outputs/stage_a41_p4_lcache_vanilla_2g_900_w50_111892/step_00000900}"
CONDITION_TARGET_FIRST_FRAME="${CONDITION_TARGET_FIRST_FRAME:-0}"
if [[ "${CONDITION_TARGET_FIRST_FRAME}" == "1" ]]; then
  OUTPUT_DIR="${OUTPUT_DIR:-outputs/inference_p4_frozen_high_base_900_firstframe_${SLURM_JOB_ID}}"
else
  OUTPUT_DIR="${OUTPUT_DIR:-outputs/inference_p4_frozen_high_base_900_${SLURM_JOB_ID}}"
fi
NUM_STEPS="${NUM_STEPS:-40}"
START_SIGMA="${START_SIGMA:-1.0}"
GUIDE_SCALE="${GUIDE_SCALE:-3.5}"
EXTRA_ARGS=()
if [[ "${CONDITION_TARGET_FIRST_FRAME}" == "1" ]]; then
  EXTRA_ARGS+=(--condition-target-first-frame)
fi

echo "checkpoint_dir=${CHECKPOINT_DIR}"
echo "output_dir=${OUTPUT_DIR}"
echo "num_steps=${NUM_STEPS}"
echo "start_sigma=${START_SIGMA}"
echo "guide_scale=${GUIDE_SCALE}"
echo "condition_target_first_frame=${CONDITION_TARGET_FIRST_FRAME}"

srun "${PYTHON_BIN}" \
  -m ray_wan.scripts.inference_p4_smoke \
  --config stage_a41_p4 \
  --checkpoint-dir "${CHECKPOINT_DIR}" \
  --output-dir "${OUTPUT_DIR}" \
  --target-views 1 3 5 \
  --trajectory-source dataset \
  --num-steps "${NUM_STEPS}" \
  --start-sigma "${START_SIGMA}" \
  --guide-scale "${GUIDE_SCALE}" \
  --use-frozen-high-base \
  "${EXTRA_ARGS[@]}" \
  --device cuda
