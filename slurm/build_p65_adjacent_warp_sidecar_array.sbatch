#!/bin/bash
#SBATCH --job-name=raywan-p65adj-side
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:H200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=256G
#SBATCH --time=08:00:00
#SBATCH --qos=high
#SBATCH --exclude=dgx002
#SBATCH --array=0-7
#SBATCH --output=logs/build_p65_adjacent_warp_sidecar_%A_%a.out
#SBATCH --error=logs/build_p65_adjacent_warp_sidecar_%A_%a.err

set -euo pipefail

export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

cd /scratch/project/prj-02-phai-lab/lulin/longtail/Ray_WAN
mkdir -p logs outputs
export PYTHONPATH="$(pwd)${PYTHONPATH:+:${PYTHONPATH}}"

LATENT_CACHE_ROOT="${LATENT_CACHE_ROOT:-cache/latent_t41_stride4_v1}"
DATA_ROOT="${DATA_ROOT:-/scratch/project/prj-02-phai-lab/lulin/longtail/data_ft/by_uuid}"
VAE_PATH="${VAE_PATH:-/scratch/project/prj-02-phai-lab/lulin/longtail/BEV_WAN/checkpoints/Wan2.1-T2V-14B/Wan2.1_VAE.pth}"
SPLAT_RADIUS="${SPLAT_RADIUS:-1}"
VAE_BATCH_SIZE="${VAE_BATCH_SIZE:-8}"
NUM_SHARDS="${NUM_SHARDS:-8}"
MANIFEST_DIR="${MANIFEST_DIR:-outputs/p65adj_sidecar_manifest_${SLURM_ARRAY_JOB_ID}}"

mkdir -p "${MANIFEST_DIR}"
MANIFEST="${MANIFEST_DIR}/shard_${SLURM_ARRAY_TASK_ID}.jsonl"

echo "shard ${SLURM_ARRAY_TASK_ID} of ${NUM_SHARDS} (stride=${NUM_SHARDS}, offset=${SLURM_ARRAY_TASK_ID})"
echo "vae_batch_size=${VAE_BATCH_SIZE}"
echo "manifest=${MANIFEST}"

EXTRA_ARGS=()
if [[ "${OVERWRITE:-0}" == "1" ]]; then EXTRA_ARGS+=(--overwrite); fi

srun /scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python \
  -m ray_wan.scripts.build_p65_adjacent_warp_sidecar \
  --latent-cache-root "${LATENT_CACHE_ROOT}" \
  --data-root "${DATA_ROOT}" \
  --vae-path "${VAE_PATH}" \
  --splat-radius "${SPLAT_RADIUS}" \
  --vae-batch-size "${VAE_BATCH_SIZE}" \
  --uuid-stride "${NUM_SHARDS}" \
  --uuid-offset "${SLURM_ARRAY_TASK_ID}" \
  --max-clips -1 \
  --max-uuids -1 \
  --manifest "${MANIFEST}" \
  "${EXTRA_ARGS[@]}"
