#!/bin/bash
#SBATCH --job-name=raywan-p61-1p3b-2g-20k
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=2
#SBATCH --gres=gpu:H200:2
#SBATCH --cpus-per-task=8
#SBATCH --time=1-12:00:00
#SBATCH --qos=high
#SBATCH --output=logs/stage_a41_p61_vace_1p3b_lcache_2g_20k_%j.out
#SBATCH --error=logs/stage_a41_p61_vace_1p3b_lcache_2g_20k_%j.err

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

WAN21_VACE_DIR="${WAN21_VACE_DIR:-checkpoints/Wan2.1-VACE-1.3B}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/stage_a41_p61_vace_1p3b_lcache_2g_20k_w500_${SLURM_JOB_ID}}"
LATENT_CACHE_ROOT="${LATENT_CACHE_ROOT:-cache/latent_t41_stride4_v1}"
NUM_STEPS="${NUM_STEPS:-20000}"
WARMUP_STEPS="${WARMUP_STEPS:-500}"
SAVE_EVERY="${SAVE_EVERY:-500}"
NUM_WORKERS="${NUM_WORKERS:-4}"
FRONT_NOISE_PROB="${FRONT_NOISE_PROB:-0.05}"
NEIGHBOR_NOISE_PROB="${NEIGHBOR_NOISE_PROB:-0.3}"
SEMANTIC_QUERIES="${SEMANTIC_QUERIES:-64}"

echo "wan21_vace_dir=${WAN21_VACE_DIR}"
echo "output_dir=${OUTPUT_DIR}"
echo "latent_cache=${LATENT_CACHE_ROOT}"
echo "num_steps=${NUM_STEPS}"
echo "warmup_steps=${WARMUP_STEPS}"
echo "save_every=${SAVE_EVERY}"
echo "front_noise_prob=${FRONT_NOISE_PROB}"
echo "neighbor_noise_prob=${NEIGHBOR_NOISE_PROB}"
echo "semantic_queries=${SEMANTIC_QUERIES}"
echo "cuda_visible_devices=${CUDA_VISIBLE_DEVICES:-unset}"

srun /scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python \
  -m ray_wan.training.train_ray_p61 \
  --config stage_a41_p61_vace_1p3b \
  --output-dir "${OUTPUT_DIR}" \
  --latent-cache-root "${LATENT_CACHE_ROOT}" \
  --wan21-vace-dir "${WAN21_VACE_DIR}" \
  --num-steps "${NUM_STEPS}" \
  --warmup-steps "${WARMUP_STEPS}" \
  --save-every "${SAVE_EVERY}" \
  --num-workers "${NUM_WORKERS}" \
  --front-condition-noise-prob "${FRONT_NOISE_PROB}" \
  --neighbor-condition-noise-prob "${NEIGHBOR_NOISE_PROB}" \
  --semantic-queries "${SEMANTIC_QUERIES}"
