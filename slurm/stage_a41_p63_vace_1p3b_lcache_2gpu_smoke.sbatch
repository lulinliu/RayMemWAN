#!/bin/bash
#SBATCH --job-name=raywan-p63-1p3b-smoke2g
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=2
#SBATCH --gres=gpu:H200:2
#SBATCH --cpus-per-task=8
#SBATCH --time=02:00:00
#SBATCH --qos=high
#SBATCH --exclude=dgx002
#SBATCH --output=logs/stage_a41_p63_vace_1p3b_lcache_2g_smoke_%j.out
#SBATCH --error=logs/stage_a41_p63_vace_1p3b_lcache_2g_smoke_%j.err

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
OUTPUT_DIR="${OUTPUT_DIR:-outputs/stage_a41_p63_vace_1p3b_lcache_2g_smoke_${SLURM_JOB_ID}}"
LATENT_CACHE_ROOT="${LATENT_CACHE_ROOT:-cache/latent_t41_stride4_v1}"
NUM_STEPS="${NUM_STEPS:-200}"
WARMUP_STEPS="${WARMUP_STEPS:-500}"
SAVE_EVERY="${SAVE_EVERY:-50}"
NUM_WORKERS="${NUM_WORKERS:-4}"
TARGET_VIEW_SEQUENCE="${TARGET_VIEW_SEQUENCE:-1,2,3,4,5}"
FRONT_NOISE_PROB="${FRONT_NOISE_PROB:-0.05}"
NEIGHBOR_NOISE_PROB="${NEIGHBOR_NOISE_PROB:-0.3}"
SEMANTIC_QUERIES="${SEMANTIC_QUERIES:-64}"
GRAPH_GATE_INIT_BIAS="${GRAPH_GATE_INIT_BIAS:--1.4}"
GEO_HEAD_DIM="${GEO_HEAD_DIM:-16}"
GEO_PROJECTION_TEMPERATURE="${GEO_PROJECTION_TEMPERATURE:-4.0}"
NEW_MODULE_LR="${NEW_MODULE_LR:-1e-5}"
LORA_LR="${LORA_LR:-1e-5}"
GRAD_CLIP="${GRAD_CLIP:-0.5}"
REAR_LOSS_WEIGHT="${REAR_LOSS_WEIGHT:-0.5}"

echo "wan21_vace_dir=${WAN21_VACE_DIR}"
echo "output_dir=${OUTPUT_DIR}"
echo "latent_cache=${LATENT_CACHE_ROOT}"
echo "num_steps=${NUM_STEPS}"
echo "warmup_steps=${WARMUP_STEPS}"
echo "save_every=${SAVE_EVERY}"
echo "target_view_sequence=${TARGET_VIEW_SEQUENCE}"
echo "graph_gate_init_bias=${GRAPH_GATE_INIT_BIAS}"
echo "geo_head_dim=${GEO_HEAD_DIM}"
echo "geo_projection_temperature=${GEO_PROJECTION_TEMPERATURE}"
echo "new_module_lr=${NEW_MODULE_LR}"
echo "lora_lr=${LORA_LR}"
echo "grad_clip=${GRAD_CLIP}"
echo "rear_loss_weight=${REAR_LOSS_WEIGHT}"

srun /scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python \
  -m ray_wan.training.train_ray_p63 \
  --config stage_a41_p63_vace_1p3b \
  --output-dir "${OUTPUT_DIR}" \
  --latent-cache-root "${LATENT_CACHE_ROOT}" \
  --wan21-vace-dir "${WAN21_VACE_DIR}" \
  --num-steps "${NUM_STEPS}" \
  --warmup-steps "${WARMUP_STEPS}" \
  --save-every "${SAVE_EVERY}" \
  --new-module-lr "${NEW_MODULE_LR}" \
  --lora-lr "${LORA_LR}" \
  --grad-clip "${GRAD_CLIP}" \
  --num-workers "${NUM_WORKERS}" \
  --front-condition-noise-prob "${FRONT_NOISE_PROB}" \
  --neighbor-condition-noise-prob "${NEIGHBOR_NOISE_PROB}" \
  --semantic-queries "${SEMANTIC_QUERIES}" \
  --graph-gate-init-bias "${GRAPH_GATE_INIT_BIAS}" \
  --geo-head-dim "${GEO_HEAD_DIM}" \
  --geo-projection-temperature "${GEO_PROJECTION_TEMPERATURE}" \
  --rear-loss-weight "${REAR_LOSS_WEIGHT}" \
  --target-view-sequence "${TARGET_VIEW_SEQUENCE}"
