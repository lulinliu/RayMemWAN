#!/bin/bash
#SBATCH --job-name=raywan-p5-vace-smoke
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=2
#SBATCH --gres=gpu:H200:2
#SBATCH --cpus-per-task=8
#SBATCH --time=02:00:00
#SBATCH --qos=high
#SBATCH --output=logs/stage_a41_p5_vace_lcache_2g_smoke_%j.out
#SBATCH --error=logs/stage_a41_p5_vace_lcache_2g_smoke_%j.err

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
export RAY_WAN_NODE_BROADCAST_LOAD=1

cd /scratch/project/prj-02-phai-lab/lulin/longtail/Ray_WAN
mkdir -p logs outputs
export PYTHONPATH="$(pwd)${PYTHONPATH:+:${PYTHONPATH}}"

WAN21_VACE_DIR="${WAN21_VACE_DIR:-checkpoints/Wan2.1-VACE-14B}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/stage_a41_p5_vace_lcache_2g_smoke_${SLURM_JOB_ID}}"
LATENT_CACHE_ROOT="${LATENT_CACHE_ROOT:-cache/latent_t41_stride4_v1}"
NUM_STEPS="${NUM_STEPS:-2}"
NUM_WORKERS="${NUM_WORKERS:-2}"
SHARED_NOISE_ALPHA="${SHARED_NOISE_ALPHA:-0.5}"
NUM_TARGETS="${NUM_TARGETS:-3}"

echo "wan21_vace_dir=${WAN21_VACE_DIR}"
echo "output_dir=${OUTPUT_DIR}"
echo "latent_cache=${LATENT_CACHE_ROOT}"
echo "num_steps=${NUM_STEPS}"
echo "shared_noise_alpha=${SHARED_NOISE_ALPHA}"
echo "num_targets=${NUM_TARGETS}"
echo "cuda_visible_devices=${CUDA_VISIBLE_DEVICES:-unset}"

srun /scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python \
  -m ray_wan.training.train_ray_p5 \
  --config stage_a41_p5_vace \
  --output-dir "${OUTPUT_DIR}" \
  --latent-cache-root "${LATENT_CACHE_ROOT}" \
  --wan21-vace-dir "${WAN21_VACE_DIR}" \
  --num-steps "${NUM_STEPS}" \
  --num-workers "${NUM_WORKERS}" \
  --shared-noise-alpha "${SHARED_NOISE_ALPHA}" \
  --num-targets "${NUM_TARGETS}"
