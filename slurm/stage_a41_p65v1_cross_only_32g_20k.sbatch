#!/bin/bash
#SBATCH --job-name=raywan-p65v1-cross-32g-20k
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=8
#SBATCH --gres=gpu:H200:8
#SBATCH --cpus-per-task=2
#SBATCH --mem=512G
#SBATCH --time=2-00:00:00
#SBATCH --qos=standard
#SBATCH --requeue
#SBATCH --exclude=dgx002,dgx001
#SBATCH --output=logs/stage_a41_p65v1_cross_only_32g_20k_%j.out
#SBATCH --error=logs/stage_a41_p65v1_cross_only_32g_20k_%j.err

set -euo pipefail

export NCCL_DEBUG=WARN
export NCCL_ASYNC_ERROR_HANDLING=1
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
export RAY_WAN_NODE_BROADCAST_LOAD=1

# 32 GPU + 64 CPU total (4 nodes × 8 GPU/node × 2 CPU/GPU = 16 CPU/node)
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TOKENIZERS_PARALLELISM=false

cd /scratch/project/prj-02-phai-lab/lulin/longtail/Ray_WAN
mkdir -p logs outputs
export PYTHONPATH="$(pwd)${PYTHONPATH:+:${PYTHONPATH}}"

WAN21_VACE_DIR="${WAN21_VACE_DIR:-checkpoints/Wan2.1-VACE-1.3B}"
# STABLE OUTPUT_DIR across requeues so auto-resume picks up the latest ckpt
OUTPUT_DIR="${OUTPUT_DIR:-outputs/stage_a41_p65v1_cross_only_32g_20k_stable}"
LATENT_CACHE_ROOT="${LATENT_CACHE_ROOT:-cache/latent_t41_stride4_v1}"
NUM_STEPS="${NUM_STEPS:-20000}"
WARMUP_STEPS="${WARMUP_STEPS:-500}"
SAVE_EVERY="${SAVE_EVERY:-500}"
NUM_WORKERS="${NUM_WORKERS:-2}"
# CROSS-ONLY: train target views 1 (cross_left) and 2 (cross_right) only.
# Sensor mapping: 0=front, 1=cross_left, 2=cross_right, 3=rear_left, 4=rear_right, 5=rear_tele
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
# Cross views (1, 2) are FRONT-FACING side cameras with significant overlap to
# front view's FoV. Rear-view-specific loss reweighting (REAR_LOSS_WEIGHT) is
# moot here since views 3/4/5 are not in target set; keep at default 0.5.
REAR_LOSS_WEIGHT="${REAR_LOSS_WEIGHT:-0.5}"

mkdir -p "${OUTPUT_DIR}"

# Auto-resume: on requeue, pick up the latest step_* ckpt under OUTPUT_DIR.
# P6.5 trainer only supports --resume-from (not --auto-resume), so we discover
# the latest ckpt here and pass it explicitly.
RESUME_ARGS=()
LATEST_CKPT=$(ls -d "${OUTPUT_DIR}"/step_* 2>/dev/null | sort | tail -1 || true)
if [[ -n "${LATEST_CKPT}" && -d "${LATEST_CKPT}" ]]; then
  RESUME_ARGS+=(--resume-from "${LATEST_CKPT}")
  echo "RESUME from ${LATEST_CKPT}"
else
  echo "FRESH start (no prior step_* ckpt under ${OUTPUT_DIR})"
fi

echo "P6.5 V1 CROSS-ONLY (views 1+2) — 32 GPU (4 nodes × 8) × 2 CPU, ${NUM_STEPS} steps, save every ${SAVE_EVERY}"
echo "output_dir=${OUTPUT_DIR}"
echo "target_view_sequence=${TARGET_VIEW_SEQUENCE}  (1=cross_left, 2=cross_right)"
echo "SLURM_JOB_ID=${SLURM_JOB_ID}  RESTART_COUNT=${SLURM_RESTART_COUNT:-0}"
echo "Node list: ${SLURM_JOB_NODELIST}"
scontrol show hostnames "${SLURM_JOB_NODELIST}"

EXTRA_P65_ARGS=()
if [[ "${REQUIRE_P65ADJ_SIDECAR}" == "1" ]]; then EXTRA_P65_ARGS+=(--require-p65adj-sidecar); fi

srun /scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python \
  -m ray_wan.training.train_ray_p65 \
  --config stage_a41_p65_vace_1p3b \
  --output-dir "${OUTPUT_DIR}" \
  --latent-cache-root "${LATENT_CACHE_ROOT}" \
  --wan21-vace-dir "${WAN21_VACE_DIR}" \
  "${RESUME_ARGS[@]}" \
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
  --restrict-to-existing-sidecars \
  --rear-loss-weight "${REAR_LOSS_WEIGHT}" \
  --target-view-sequence "${TARGET_VIEW_SEQUENCE}" \
  "${EXTRA_P65_ARGS[@]}"
