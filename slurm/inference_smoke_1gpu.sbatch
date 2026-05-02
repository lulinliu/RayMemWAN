#!/bin/bash
#SBATCH --job-name=raywan-infer-smoke
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:H200:1
#SBATCH --cpus-per-task=8
#SBATCH --time=06:00:00
#SBATCH --output=logs/inference_smoke_%j.out
#SBATCH --error=logs/inference_smoke_%j.err

set -euo pipefail

export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

mkdir -p logs outputs/inference_smoke

/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python \
  -m ray_wan.scripts.inference_smoke \
  --checkpoint-dir outputs/stage_a0_2node_2gpu_svt_recompute/step_00000003 \
  --output-json outputs/inference_smoke/result.json \
  --num-steps 2 \
  --device cuda
