#!/bin/bash
#SBATCH --job-name=raywan-inf10-100883-s300
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:H200:1
#SBATCH --cpus-per-task=8
#SBATCH --time=08:00:00
#SBATCH --array=0-9
#SBATCH --output=logs/inference_10uuid_100883_step300_%A_%a.out
#SBATCH --error=logs/inference_10uuid_100883_step300_%A_%a.err

set -euo pipefail

export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

mkdir -p logs outputs

CHECKPOINT_DIR="outputs/stage_a41_16gpu_14h_view_dropout_standard_node_broadcast_100883/step_00000300"
OUTPUT_DIR="outputs/inference_10uuid_100883_step300_${SLURM_ARRAY_JOB_ID}"

echo "=== inference allocation ==="
hostname
nvidia-smi
echo "checkpoint=${CHECKPOINT_DIR}"
echo "output=${OUTPUT_DIR}"
echo "array_task=${SLURM_ARRAY_TASK_ID}"

/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python \
  -m ray_wan.scripts.inference_10uuid_smoke \
  --config stage_a41_12h_warmup30_vdrop \
  --checkpoint-dir "${CHECKPOINT_DIR}" \
  --output-dir "${OUTPUT_DIR}" \
  --num-uuids 10 \
  --uuid-shard-index "${SLURM_ARRAY_TASK_ID}" \
  --uuid-shard-count 10 \
  --a1-num-steps 20 \
  --full-num-steps 30 \
  --wait-for-checkpoint \
  --wait-timeout-sec 7200 \
  --device cuda
