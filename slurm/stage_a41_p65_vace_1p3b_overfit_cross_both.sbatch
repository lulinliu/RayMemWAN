#!/bin/bash
#SBATCH --job-name=raywan-p65-overfit-cb
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=2
#SBATCH --gres=gpu:H200:2
#SBATCH --cpus-per-task=4
#SBATCH --mem=256G
#SBATCH --time=06:00:00
#SBATCH --qos=high
#SBATCH --exclude=dgx002
#SBATCH --output=logs/stage_a41_p65_overfit_cross_both_%j.out
#SBATCH --error=logs/stage_a41_p65_overfit_cross_both_%j.err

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

# Diagnostic overfit experiment: a single target view (cross_left=1),
# tiny dataset (8 clips), many steps. Loss should crash to ~0 if the
# architecture can use the warp signal at all. If loss plateaus high or
# noisy, the geometry-condition path is broken.
WAN21_VACE_DIR="${WAN21_VACE_DIR:-checkpoints/Wan2.1-VACE-1.3B}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/stage_a41_p65_overfit_cross_both_${SLURM_JOB_ID}}"
LATENT_CACHE_ROOT="${LATENT_CACHE_ROOT:-cache/latent_t41_stride4_v1}"
NUM_STEPS="${NUM_STEPS:-3000}"
WARMUP_STEPS="${WARMUP_STEPS:-200}"
SAVE_EVERY="${SAVE_EVERY:-500}"
NUM_WORKERS="${NUM_WORKERS:-2}"
MAX_ITEMS="${MAX_ITEMS:-16}"
TARGET_VIEW_SEQUENCE="${TARGET_VIEW_SEQUENCE:-1,2}"
FRONT_NOISE_PROB="${FRONT_NOISE_PROB:-0.05}"
NEIGHBOR_NOISE_PROB="${NEIGHBOR_NOISE_PROB:-0.3}"
SEMANTIC_QUERIES="${SEMANTIC_QUERIES:-64}"
GRAPH_GATE_INIT_BIAS="${GRAPH_GATE_INIT_BIAS:--1.4}"
GEO_HEAD_DIM="${GEO_HEAD_DIM:-16}"
GEO_PROJECTION_TEMPERATURE="${GEO_PROJECTION_TEMPERATURE:-4.0}"
NEW_MODULE_LR="${NEW_MODULE_LR:-1e-5}"
LORA_LR="${LORA_LR:-1e-5}"
GRAD_CLIP="${GRAD_CLIP:-0.5}"
REQUIRE_P65ADJ_SIDECAR="${REQUIRE_P65ADJ_SIDECAR:-1}"
REAR_LOSS_WEIGHT="${REAR_LOSS_WEIGHT:-0.5}"

echo "P6.5 OVERFIT cross_left+cross_right (target_view=1+2,2) — diagnostic"
echo "output_dir=${OUTPUT_DIR}"
echo "max_items=${MAX_ITEMS}  num_steps=${NUM_STEPS}  target_view_sequence=${TARGET_VIEW_SEQUENCE}"
echo "lr=${NEW_MODULE_LR}/${LORA_LR}  grad_clip=${GRAD_CLIP}  warmup=${WARMUP_STEPS}"

EXTRA_P65_ARGS=()
if [[ "${REQUIRE_P65ADJ_SIDECAR}" == "1" ]]; then EXTRA_P65_ARGS+=(--require-p65adj-sidecar); fi

srun /scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python \
  -m ray_wan.training.train_ray_p65 \
  --config stage_a41_p65_vace_1p3b \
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
  --max-items "${MAX_ITEMS}" \
  --front-condition-noise-prob "${FRONT_NOISE_PROB}" \
  --neighbor-condition-noise-prob "${NEIGHBOR_NOISE_PROB}" \
  --semantic-queries "${SEMANTIC_QUERIES}" \
  --graph-gate-init-bias "${GRAPH_GATE_INIT_BIAS}" \
  --geo-head-dim "${GEO_HEAD_DIM}" \
  --geo-projection-temperature "${GEO_PROJECTION_TEMPERATURE}" \
  --restrict-to-existing-sidecars \
  --rear-loss-weight "${REAR_LOSS_WEIGHT}" \
  --target-view-sequence "${TARGET_VIEW_SEQUENCE}" \
  "${EXTRA_P65_ARGS[@]}"
