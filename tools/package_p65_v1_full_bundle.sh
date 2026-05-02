#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RAYWAN_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
LONGTAIL_ROOT="$(cd "${RAYWAN_ROOT}/.." && pwd)"

BUNDLE_DATE="${BUNDLE_DATE:-$(date +%Y%m%d_%H%M%S)}"
BUNDLE_NAME="${BUNDLE_NAME:-raywan_p65_v1_full_${BUNDLE_DATE}}"
OUT_DIR="${OUT_DIR:-${LONGTAIL_ROOT}/packages}"
STAGING_DIR="${STAGING_DIR:-${OUT_DIR}/.${BUNDLE_NAME}_staging}"
BUNDLE_ROOT="${STAGING_DIR}/${BUNDLE_NAME}"
OUT_TAR="${OUT_TAR:-${OUT_DIR}/${BUNDLE_NAME}.tar.zst}"
LOG_FILE="${LOG_FILE:-${OUT_DIR}/${BUNDLE_NAME}.pack.log}"

ENV_PREFIX="${ENV_PREFIX:-${LONGTAIL_ROOT}/trajcrafter}"
BEVWAN_ROOT="${BEVWAN_ROOT:-${LONGTAIL_ROOT}/BEV_WAN}"
LATENT_CACHE_ROOT="${LATENT_CACHE_ROOT:-${RAYWAN_ROOT}/cache/latent_t41_stride4_v1}"
VACE_1P3B_DIR="${VACE_1P3B_DIR:-${RAYWAN_ROOT}/checkpoints/Wan2.1-VACE-1.3B}"
WAN21_CODE_ROOT="${WAN21_CODE_ROOT:-${BEVWAN_ROOT}/Wan2.1}"
TEXT_CACHE_ROOT="${TEXT_CACHE_ROOT:-${BEVWAN_ROOT}/text_cache}"
WAN21_T2V_VAE="${WAN21_T2V_VAE:-${BEVWAN_ROOT}/checkpoints/Wan2.1-T2V-14B/Wan2.1_VAE.pth}"

ZSTD_LEVEL="${ZSTD_LEVEL:-3}"
ZSTD_THREADS="${ZSTD_THREADS:-0}"
TAR_CHECKPOINT="${TAR_CHECKPOINT:-50000}"

required_paths=(
  "${ENV_PREFIX}"
  "${LATENT_CACHE_ROOT}"
  "${VACE_1P3B_DIR}"
  "${WAN21_CODE_ROOT}"
  "${TEXT_CACHE_ROOT}"
  "${WAN21_T2V_VAE}"
  "${RAYWAN_ROOT}/ray_wan"
  "${RAYWAN_ROOT}/slurm"
)

for path in "${required_paths[@]}"; do
  if [[ ! -e "${path}" ]]; then
    echo "missing required path: ${path}" >&2
    exit 2
  fi
done

if [[ -e "${OUT_TAR}" && "${FORCE:-0}" != "1" ]]; then
  echo "output already exists: ${OUT_TAR}" >&2
  echo "set FORCE=1 to overwrite" >&2
  exit 2
fi

mkdir -p "${OUT_DIR}"
rm -rf "${STAGING_DIR}"
mkdir -p \
  "${BUNDLE_ROOT}/Ray_WAN/cache" \
  "${BUNDLE_ROOT}/Ray_WAN/checkpoints" \
  "${BUNDLE_ROOT}/BEV_WAN/checkpoints/Wan2.1-T2V-14B" \
  "${BUNDLE_ROOT}/env" \
  "${BUNDLE_ROOT}/slurm_portable"

log() {
  printf '[%s] %s\n' "$(date '+%F %T')" "$*" | tee -a "${LOG_FILE}"
}

link_path() {
  local src="$1"
  local dst="$2"
  rm -f "${dst}"
  ln -s "${src}" "${dst}"
}

log "bundle=${BUNDLE_NAME}"
log "raywan_root=${RAYWAN_ROOT}"
log "output=${OUT_TAR}"
log "staging=${STAGING_DIR}"

log "packing relocatable conda env into staging/env/trajcrafter_env.tar"
"${ENV_PREFIX}/bin/conda-pack" \
  --prefix "${ENV_PREFIX}" \
  --format tar \
  --output "${BUNDLE_ROOT}/env/trajcrafter_env.tar" \
  --force \
  --ignore-editable-packages \
  --ignore-missing-files \
  | tee -a "${LOG_FILE}"

log "linking code and data into staging"
for name in ray_wan slurm tests docs Wan2.2; do
  if [[ -e "${RAYWAN_ROOT}/${name}" ]]; then
    link_path "${RAYWAN_ROOT}/${name}" "${BUNDLE_ROOT}/Ray_WAN/${name}"
  fi
done
for name in README.md pyproject.toml setup.py setup.cfg requirements.txt; do
  if [[ -e "${RAYWAN_ROOT}/${name}" ]]; then
    link_path "${RAYWAN_ROOT}/${name}" "${BUNDLE_ROOT}/Ray_WAN/${name}"
  fi
done

link_path "${LATENT_CACHE_ROOT}" "${BUNDLE_ROOT}/Ray_WAN/cache/latent_t41_stride4_v1"
link_path "${VACE_1P3B_DIR}" "${BUNDLE_ROOT}/Ray_WAN/checkpoints/Wan2.1-VACE-1.3B"
link_path "${WAN21_CODE_ROOT}" "${BUNDLE_ROOT}/BEV_WAN/Wan2.1"
link_path "${TEXT_CACHE_ROOT}" "${BUNDLE_ROOT}/BEV_WAN/text_cache"
link_path "${WAN21_T2V_VAE}" "${BUNDLE_ROOT}/BEV_WAN/checkpoints/Wan2.1-T2V-14B/Wan2.1_VAE.pth"

cat > "${BUNDLE_ROOT}/env_p65.sh" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail

export RAYWAN_BUNDLE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export RAYWAN_ROOT="${RAYWAN_BUNDLE_ROOT}/Ray_WAN"
export RAYWAN_PYTHON="${RAYWAN_BUNDLE_ROOT}/trajcrafter/bin/python"
export PYTHONPATH="${RAYWAN_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

export RAY_WAN_WAN21_CODE_ROOT="${RAYWAN_BUNDLE_ROOT}/BEV_WAN/Wan2.1"
export RAY_WAN_VAE_PATH="${RAYWAN_BUNDLE_ROOT}/BEV_WAN/checkpoints/Wan2.1-T2V-14B/Wan2.1_VAE.pth"
export RAY_WAN_WAN21_VACE_DIR="${RAYWAN_ROOT}/checkpoints/Wan2.1-VACE-1.3B"
export RAY_WAN_WAN21_VACE_1P3B_DIR="${RAYWAN_ROOT}/checkpoints/Wan2.1-VACE-1.3B"
export WAN21_VACE_DIR="${RAYWAN_ROOT}/checkpoints/Wan2.1-VACE-1.3B"
export LATENT_CACHE_ROOT="${RAYWAN_ROOT}/cache/latent_t41_stride4_v1"
export LD_LIBRARY_PATH="${RAYWAN_BUNDLE_ROOT}/trajcrafter/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

export NCCL_ASYNC_ERROR_HANDLING="${NCCL_ASYNC_ERROR_HANDLING:-1}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING="${TORCH_NCCL_ASYNC_ERROR_HANDLING:-1}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export PYTHONUNBUFFERED=1
EOF

cat > "${BUNDLE_ROOT}/setup_env_on_target.sh" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail

BUNDLE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_DIR="${BUNDLE_ROOT}/trajcrafter"

if [[ ! -x "${ENV_DIR}/bin/python" ]]; then
  ENV_ARCHIVE="${BUNDLE_ROOT}/env/trajcrafter_env.tar"
  if [[ ! -f "${ENV_ARCHIVE}" ]]; then
    echo "missing env archive: ${ENV_ARCHIVE}" >&2
    exit 2
  fi
  mkdir -p "${ENV_DIR}"
  tar -xf "${ENV_ARCHIVE}" -C "${ENV_DIR}"
fi

if [[ -x "${ENV_DIR}/bin/conda-unpack" ]]; then
  "${ENV_DIR}/bin/conda-unpack"
fi

source "${BUNDLE_ROOT}/env_p65.sh"
"${RAYWAN_PYTHON}" - <<'PY'
import os
import torch
print("python ok")
print("torch", torch.__version__)
print("cuda_available", torch.cuda.is_available())
print("RAY_WAN_WAN21_CODE_ROOT", os.environ.get("RAY_WAN_WAN21_CODE_ROOT"))
PY

echo "setup complete"
echo "next: source ${BUNDLE_ROOT}/env_p65.sh"
EOF

cat > "${BUNDLE_ROOT}/run_p65_smoke.sh" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail

BUNDLE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${BUNDLE_ROOT}/env_p65.sh"
cd "${RAYWAN_ROOT}"
mkdir -p logs outputs

NUM_STEPS="${NUM_STEPS:-10}"
MAX_ITEMS="${MAX_ITEMS:-8}"
NUM_WORKERS="${NUM_WORKERS:-1}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/p65_v1_bundle_smoke_$(date +%Y%m%d_%H%M%S)}"

exec "${RAYWAN_PYTHON}" -m ray_wan.training.train_ray_p65 \
  --config stage_a41_p65_vace_1p3b \
  --output-dir "${OUTPUT_DIR}" \
  --latent-cache-root "${LATENT_CACHE_ROOT}" \
  --wan21-vace-dir "${WAN21_VACE_DIR}" \
  --num-steps "${NUM_STEPS}" \
  --warmup-steps 2 \
  --save-every "${NUM_STEPS}" \
  --num-workers "${NUM_WORKERS}" \
  --max-items "${MAX_ITEMS}" \
  --target-view-sequence 1 \
  --restrict-to-existing-sidecars \
  --require-p65adj-sidecar
EOF

cat > "${BUNDLE_ROOT}/run_p65_overfit_cross_left.sh" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail

BUNDLE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${BUNDLE_ROOT}/env_p65.sh"
cd "${RAYWAN_ROOT}"
mkdir -p logs outputs

NUM_STEPS="${NUM_STEPS:-3000}"
MAX_ITEMS="${MAX_ITEMS:-8}"
NUM_WORKERS="${NUM_WORKERS:-1}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/p65_v1_bundle_overfit_cross_left_$(date +%Y%m%d_%H%M%S)}"

exec "${RAYWAN_PYTHON}" -m ray_wan.training.train_ray_p65 \
  --config stage_a41_p65_vace_1p3b \
  --output-dir "${OUTPUT_DIR}" \
  --latent-cache-root "${LATENT_CACHE_ROOT}" \
  --wan21-vace-dir "${WAN21_VACE_DIR}" \
  --num-steps "${NUM_STEPS}" \
  --warmup-steps 200 \
  --save-every 500 \
  --num-workers "${NUM_WORKERS}" \
  --max-items "${MAX_ITEMS}" \
  --target-view-sequence 1 \
  --new-module-lr 1e-5 \
  --lora-lr 1e-5 \
  --grad-clip 0.5 \
  --rear-loss-weight 0.5 \
  --restrict-to-existing-sidecars \
  --require-p65adj-sidecar
EOF

cat > "${BUNDLE_ROOT}/slurm_portable/p65_v1_overfit_cross_left_1g.sbatch" <<'EOF'
#!/bin/bash
#SBATCH --job-name=raywan-p65-bundle-of-cl
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=256G
#SBATCH --time=06:00:00
#SBATCH --output=logs/p65_bundle_overfit_cross_left_%j.out
#SBATCH --error=logs/p65_bundle_overfit_cross_left_%j.err

set -euo pipefail

BUNDLE_ROOT="${BUNDLE_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
source "${BUNDLE_ROOT}/env_p65.sh"
cd "${RAYWAN_ROOT}"
mkdir -p logs outputs

srun "${RAYWAN_PYTHON}" -m ray_wan.training.train_ray_p65 \
  --config stage_a41_p65_vace_1p3b \
  --output-dir "outputs/p65_v1_bundle_overfit_cross_left_${SLURM_JOB_ID}" \
  --latent-cache-root "${LATENT_CACHE_ROOT}" \
  --wan21-vace-dir "${WAN21_VACE_DIR}" \
  --num-steps "${NUM_STEPS:-3000}" \
  --warmup-steps "${WARMUP_STEPS:-200}" \
  --save-every "${SAVE_EVERY:-500}" \
  --num-workers "${NUM_WORKERS:-1}" \
  --max-items "${MAX_ITEMS:-8}" \
  --target-view-sequence 1 \
  --new-module-lr "${NEW_MODULE_LR:-1e-5}" \
  --lora-lr "${LORA_LR:-1e-5}" \
  --grad-clip "${GRAD_CLIP:-0.5}" \
  --rear-loss-weight "${REAR_LOSS_WEIGHT:-0.5}" \
  --restrict-to-existing-sidecars \
  --require-p65adj-sidecar
EOF

cat > "${BUNDLE_ROOT}/slurm_portable/p65_v1_5k_1g.sbatch" <<'EOF'
#!/bin/bash
#SBATCH --job-name=raywan-p65-bundle-5k
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=256G
#SBATCH --time=12:00:00
#SBATCH --output=logs/p65_bundle_5k_%j.out
#SBATCH --error=logs/p65_bundle_5k_%j.err

set -euo pipefail

BUNDLE_ROOT="${BUNDLE_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
source "${BUNDLE_ROOT}/env_p65.sh"
cd "${RAYWAN_ROOT}"
mkdir -p logs outputs

srun "${RAYWAN_PYTHON}" -m ray_wan.training.train_ray_p65 \
  --config stage_a41_p65_vace_1p3b \
  --output-dir "outputs/p65_v1_bundle_5k_${SLURM_JOB_ID}" \
  --latent-cache-root "${LATENT_CACHE_ROOT}" \
  --wan21-vace-dir "${WAN21_VACE_DIR}" \
  --num-steps "${NUM_STEPS:-5000}" \
  --warmup-steps "${WARMUP_STEPS:-500}" \
  --save-every "${SAVE_EVERY:-500}" \
  --num-workers "${NUM_WORKERS:-1}" \
  --new-module-lr "${NEW_MODULE_LR:-1e-5}" \
  --lora-lr "${LORA_LR:-1e-5}" \
  --grad-clip "${GRAD_CLIP:-0.5}" \
  --rear-loss-weight "${REAR_LOSS_WEIGHT:-0.5}" \
  --restrict-to-existing-sidecars \
  --require-p65adj-sidecar
EOF

chmod +x \
  "${BUNDLE_ROOT}/env_p65.sh" \
  "${BUNDLE_ROOT}/setup_env_on_target.sh" \
  "${BUNDLE_ROOT}/run_p65_smoke.sh" \
  "${BUNDLE_ROOT}/run_p65_overfit_cross_left.sh"

cat > "${BUNDLE_ROOT}/README_P65_V1_BUNDLE.md" <<EOF
# RayWAN P6.5 v1 Full Bundle

Built on: $(date '+%F %T %Z')

This bundle contains the code, data cache, Wan2.1-VACE checkpoint, Wan2.1 code,
text embedding cache, VAE checkpoint, and a relocatable conda environment needed
to train RayWAN P6.5 v1 from Wan2.1-VACE-1.3B.

## First use on target server

\`\`\`bash
tar --use-compress-program=zstd -xf ${BUNDLE_NAME}.tar.zst
cd ${BUNDLE_NAME}
bash setup_env_on_target.sh
source env_p65.sh
\`\`\`

## Smoke test

\`\`\`bash
bash run_p65_smoke.sh
\`\`\`

## One-GPU overfit

\`\`\`bash
bash run_p65_overfit_cross_left.sh
\`\`\`

## Slurm examples

\`\`\`bash
cd ${BUNDLE_NAME}
sbatch slurm_portable/p65_v1_overfit_cross_left_1g.sbatch
sbatch slurm_portable/p65_v1_5k_1g.sbatch
\`\`\`

P6.5 v1 starts from Wan2.1-VACE-1.3B. It trains LoRA plus RayWAN modules unless
you explicitly pass --resume-from.
EOF

{
  echo "bundle_name=${BUNDLE_NAME}"
  echo "created_at=$(date '+%F %T %Z')"
  echo "source_raywan_root=${RAYWAN_ROOT}"
  echo "source_env_prefix=${ENV_PREFIX}"
  echo "latent_cache_root=${LATENT_CACHE_ROOT}"
  echo "vace_1p3b_dir=${VACE_1P3B_DIR}"
  echo "wan21_code_root=${WAN21_CODE_ROOT}"
  echo "text_cache_root=${TEXT_CACHE_ROOT}"
  echo "wan21_t2v_vae=${WAN21_T2V_VAE}"
  echo
  echo "[git status]"
  (cd "${RAYWAN_ROOT}" && git status --short || true)
  echo
  echo "[python]"
  "${ENV_PREFIX}/bin/python" -V || true
  "${ENV_PREFIX}/bin/python" -m pip freeze || true
} > "${BUNDLE_ROOT}/PACKAGING_SOURCE.txt"

log "staging summary"
ls -lh "${BUNDLE_ROOT}/env/trajcrafter_env.tar" | tee -a "${LOG_FILE}" || true
echo "large data is included via staging symlinks:" | tee -a "${LOG_FILE}"
printf '  %s\n' \
  "Ray_WAN/cache/latent_t41_stride4_v1" \
  "Ray_WAN/checkpoints/Wan2.1-VACE-1.3B" \
  "BEV_WAN/text_cache" \
  "BEV_WAN/checkpoints/Wan2.1-T2V-14B/Wan2.1_VAE.pth" \
  | tee -a "${LOG_FILE}"

rm -f "${OUT_TAR}" "${OUT_TAR}.sha256"
log "creating full tar.zst; this is expected to take a long time"
(
  cd "${STAGING_DIR}"
  tar --dereference \
    --checkpoint="${TAR_CHECKPOINT}" \
    --checkpoint-action="echo=tar checkpoint %u" \
    -cf - "${BUNDLE_NAME}"
) | zstd "-${ZSTD_LEVEL}" -T"${ZSTD_THREADS}" -o "${OUT_TAR}" 2>&1 | tee -a "${LOG_FILE}"

log "writing sha256"
sha256sum "${OUT_TAR}" | tee "${OUT_TAR}.sha256" | tee -a "${LOG_FILE}" >/dev/null

log "done"
du -sh "${OUT_TAR}" | tee -a "${LOG_FILE}" || true
