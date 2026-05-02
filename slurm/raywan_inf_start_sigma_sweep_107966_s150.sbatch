#!/bin/bash
#SBATCH --job-name=raywan-sigma-sweep-s150
#SBATCH --array=0-4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:H200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=00:55:00
#SBATCH --qos=high
#SBATCH --exclude=dgx002
#SBATCH --output=/scratch/project/prj-02-phai-lab/lulin/longtail/Ray_WAN/logs/inference_sigma_sweep_107966_s150_%A_%a.out
#SBATCH --error=/scratch/project/prj-02-phai-lab/lulin/longtail/Ray_WAN/logs/inference_sigma_sweep_107966_s150_%A_%a.err

set -euo pipefail
cd /scratch/project/prj-02-phai-lab/lulin/longtail/Ray_WAN
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

SIGMAS=(0.1 0.3 0.5 0.7 0.9)
START_SIGMA="${SIGMAS[$SLURM_ARRAY_TASK_ID]}"
CHECKPOINT_DIR="outputs/stage_a41_2node_2gpu_500steps_view_dropout_standard_node_broadcast_107966/step_00000150"
OUTPUT_DIR="outputs/inference_sigma_sweep_107966_step150_${SLURM_ARRAY_JOB_ID}"

echo "=== inference start-sigma sweep 107966 step150 ==="
hostname
nvidia-smi
echo "checkpoint=${CHECKPOINT_DIR}"
echo "output=${OUTPUT_DIR}"
echo "start_sigma=${START_SIGMA}"

/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python \
  -m ray_wan.scripts.inference_start_sigma_sweep \
  --config stage_a41_12h_warmup30_vdrop \
  --checkpoint-dir "${CHECKPOINT_DIR}" \
  --output-dir "${OUTPUT_DIR}" \
  --dataset-idx 0 \
  --start-sigma "${START_SIGMA}" \
  --num-steps 40 \
  --guide-scale 3.5 \
  --device cuda
