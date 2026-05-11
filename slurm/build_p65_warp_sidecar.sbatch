#!/bin/bash
#SBATCH --job-name=raywan-p65-sidecar
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:H200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=256G
#SBATCH --time=04:00:00
#SBATCH --qos=high
#SBATCH --exclude=dgx002
#SBATCH --output=logs/build_p65_warp_sidecar_%j.out
#SBATCH --error=logs/build_p65_warp_sidecar_%j.err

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
MAX_CLIPS="${MAX_CLIPS:-10}"
MAX_UUIDS="${MAX_UUIDS:--1}"
MANIFEST="${MANIFEST:-outputs/p65_sidecar_manifest_${SLURM_JOB_ID}.jsonl}"

echo "latent_cache_root=${LATENT_CACHE_ROOT}"
echo "data_root=${DATA_ROOT}"
echo "vae_path=${VAE_PATH}"
echo "splat_radius=${SPLAT_RADIUS}"
echo "max_clips=${MAX_CLIPS}"
echo "max_uuids=${MAX_UUIDS}"
echo "manifest=${MANIFEST}"

EXTRA_ARGS=()
if [[ "${OVERWRITE:-0}" == "1" ]]; then EXTRA_ARGS+=(--overwrite); fi

srun /scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python \
  -m ray_wan.scripts.build_p65_warp_sidecar \
  --latent-cache-root "${LATENT_CACHE_ROOT}" \
  --data-root "${DATA_ROOT}" \
  --vae-path "${VAE_PATH}" \
  --splat-radius "${SPLAT_RADIUS}" \
  --max-clips "${MAX_CLIPS}" \
  --max-uuids "${MAX_UUIDS}" \
  --manifest "${MANIFEST}" \
  "${EXTRA_ARGS[@]}"
