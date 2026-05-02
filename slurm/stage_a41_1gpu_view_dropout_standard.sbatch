#!/bin/bash
#SBATCH --job-name=raywan-a41-vdrop-std
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:H200:1
#SBATCH --cpus-per-task=8
#SBATCH --time=01:00:00
#SBATCH --output=logs/stage_a41_1gpu_view_dropout_standard_%j.out
#SBATCH --error=logs/stage_a41_1gpu_view_dropout_standard_%j.err

set -euo pipefail

export NCCL_DEBUG=INFO
export NCCL_DEBUG_SUBSYS=COLL,INIT
export NCCL_ASYNC_ERROR_HANDLING=1
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export TORCH_DISTRIBUTED_DEBUG=DETAIL
export TORCH_NCCL_TRACE_BUFFER_SIZE=2000
export TORCH_NCCL_DUMP_ON_TIMEOUT=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1

mkdir -p logs outputs

echo "=== pre-training nvidia-smi ==="
nvidia-smi

PEAK_LOG="logs/stage_a41_1gpu_view_dropout_standard_${SLURM_JOB_ID}_gpu_mem.csv"
(
  while true; do
    date +%s
    nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits
    nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader,nounits || true
    sleep 5
  done
) > "${PEAK_LOG}" &
MONITOR_PID=$!
trap 'kill "${MONITOR_PID}" 2>/dev/null || true' EXIT

/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python \
  -m ray_wan.training.train_ray \
  --config smoke_41 \
  --stage A.1 \
  --output-dir "outputs/stage_a41_1gpu_view_dropout_standard_${SLURM_JOB_ID}" \
  --num-steps 1 \
  --num-workers 0 \
  --training-mode standard \
  --view-dropout-active-targets 3

kill "${MONITOR_PID}" 2>/dev/null || true
wait "${MONITOR_PID}" 2>/dev/null || true

echo "=== sampled peak gpu memory MiB ==="
awk -F, 'NF == 3 {used=$1; total=$2; util=$3; gsub(/ /, "", used); gsub(/ /, "", total); gsub(/ /, "", util); if (used ~ /^[0-9]+$/ && total ~ /^[0-9]+$/ && util ~ /^[0-9]+$/ && total > 100000 && used > max) max = used} END {print max + 0}' "${PEAK_LOG}"
