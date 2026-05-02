#!/bin/bash
#SBATCH --job-name=raywan-p4-infer-smoke
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:H200:1
#SBATCH --cpus-per-task=8
#SBATCH --time=00:55:00
#SBATCH --output=logs/inference_p4_smoke_%j.out
#SBATCH --error=logs/inference_p4_smoke_%j.err

set -euo pipefail

export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

mkdir -p logs outputs

PYTHON_BIN="/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python"

if [[ -z "${CHECKPOINT_DIR:-}" ]]; then
  CHECKPOINT_DIR="$("${PYTHON_BIN}" - <<'PY'
from pathlib import Path

candidates = []
for path in Path("outputs").glob("stage_a41_p4_2gpu_smoke_*/step_*"):
    if (path / "metadata.json").exists() and (path / "low_lora.pt").exists() and (path / "shared_modules.pt").exists():
        candidates.append(path)
if not candidates:
    raise SystemExit("no usable P4 low checkpoint found under outputs/stage_a41_p4_2gpu_smoke_*/step_*")
candidates.sort(key=lambda item: (item.stat().st_mtime, str(item)))
print(candidates[-1])
PY
)"
fi

OUTPUT_DIR="${OUTPUT_DIR:-outputs/inference_p4_smoke_${SLURM_JOB_ID}}"
NUM_STEPS="${NUM_STEPS:-10}"
START_SIGMA="${START_SIGMA:-0.9}"
GUIDE_SCALE="${GUIDE_SCALE:-3.5}"

echo "checkpoint_dir=${CHECKPOINT_DIR}"
echo "output_dir=${OUTPUT_DIR}"
echo "num_steps=${NUM_STEPS}"
echo "start_sigma=${START_SIGMA}"

srun "${PYTHON_BIN}" \
  -m ray_wan.scripts.inference_p4_smoke \
  --config stage_a41_p4 \
  --checkpoint-dir "${CHECKPOINT_DIR}" \
  --output-dir "${OUTPUT_DIR}" \
  --target-views 1 3 5 \
  --trajectory-source dataset \
  --num-steps "${NUM_STEPS}" \
  --start-sigma "${START_SIGMA}" \
  --guide-scale "${GUIDE_SCALE}" \
  --device cuda
