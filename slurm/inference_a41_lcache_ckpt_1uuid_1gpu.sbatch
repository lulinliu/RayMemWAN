#!/bin/bash
#SBATCH --job-name=raywan-inf-a41-s900
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:H200:1
#SBATCH --cpus-per-task=8
#SBATCH --time=01:00:00
#SBATCH --qos=high
#SBATCH --output=logs/inference_a41_lcache_ckpt_%j.out
#SBATCH --error=logs/inference_a41_lcache_ckpt_%j.err

set -euo pipefail

export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

cd /scratch/project/prj-02-phai-lab/lulin/longtail/Ray_WAN
mkdir -p logs outputs
export PYTHONPATH="$(pwd)${PYTHONPATH:+:${PYTHONPATH}}"

CHECKPOINT_DIR="${CHECKPOINT_DIR:-outputs/raywan_a41_lcache_2g_2k_110764/step_00000900}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/inference_a41_lcache_2g_2k_s900_${SLURM_JOB_ID}}"

echo "=== inference allocation ==="
hostname
nvidia-smi
echo "checkpoint=${CHECKPOINT_DIR}"
echo "output=${OUTPUT_DIR}"

/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python \
  -m ray_wan.scripts.inference_10uuid_smoke \
  --config stage_a41_latent_cache_vdrop \
  --checkpoint-dir "${CHECKPOINT_DIR}" \
  --output-dir "${OUTPUT_DIR}" \
  --num-uuids 1 \
  --a1-num-steps 40 \
  --full-num-steps 2 \
  --device cuda
