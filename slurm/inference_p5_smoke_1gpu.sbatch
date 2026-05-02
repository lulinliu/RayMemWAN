#!/bin/bash
#SBATCH --job-name=raywan-p5-infer-smoke
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:H200:1
#SBATCH --cpus-per-task=8
#SBATCH --time=00:55:00
#SBATCH --output=logs/inference_p5_smoke_%j.out
#SBATCH --error=logs/inference_p5_smoke_%j.err

set -euo pipefail

export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

cd /scratch/project/prj-02-phai-lab/lulin/longtail/Ray_WAN
mkdir -p logs outputs
export PYTHONPATH="$(pwd)${PYTHONPATH:+:${PYTHONPATH}}"

PYTHON_BIN="/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python"

if [[ -z "${CHECKPOINT_DIR:-}" ]]; then
  CHECKPOINT_DIR="$("${PYTHON_BIN}" - <<'PY'
from pathlib import Path

candidates = []
for path in Path("outputs").glob("stage_a41_p5_vace_lcache_2g_smoke_*/step_*"):
    if (path / "metadata.json").exists() and (path / "p5_lora.pt").exists() and (path / "shared_modules.pt").exists():
        candidates.append(path)
if not candidates:
    raise SystemExit("no usable P5 checkpoint found under outputs/stage_a41_p5_vace_lcache_2g_smoke_*/step_*")
candidates.sort(key=lambda item: (item.stat().st_mtime, str(item)))
print(candidates[-1])
PY
)"
fi

WAN21_VACE_DIR="${WAN21_VACE_DIR:-checkpoints/Wan2.1-VACE-14B}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/inference_p5_smoke_${SLURM_JOB_ID}}"
NUM_STEPS="${NUM_STEPS:-10}"
START_SIGMA="${START_SIGMA:-1.0}"
GUIDE_SCALE="${GUIDE_SCALE:-3.5}"
SHARED_NOISE_ALPHA="${SHARED_NOISE_ALPHA:-0.5}"

echo "checkpoint_dir=${CHECKPOINT_DIR}"
echo "wan21_vace_dir=${WAN21_VACE_DIR}"
echo "output_dir=${OUTPUT_DIR}"
echo "num_steps=${NUM_STEPS}"
echo "start_sigma=${START_SIGMA}"
echo "shared_noise_alpha=${SHARED_NOISE_ALPHA}"

srun "${PYTHON_BIN}" \
  -m ray_wan.scripts.inference_p5_smoke \
  --config stage_a41_p5_vace \
  --checkpoint-dir "${CHECKPOINT_DIR}" \
  --output-dir "${OUTPUT_DIR}" \
  --wan21-vace-dir "${WAN21_VACE_DIR}" \
  --target-views 1 2 3 4 5 \
  --trajectory-source dataset \
  --num-steps "${NUM_STEPS}" \
  --start-sigma "${START_SIGMA}" \
  --guide-scale "${GUIDE_SCALE}" \
  --shared-noise-alpha "${SHARED_NOISE_ALPHA}" \
  --device cuda
