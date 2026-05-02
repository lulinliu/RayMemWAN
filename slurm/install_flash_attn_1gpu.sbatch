#!/bin/bash
#SBATCH --job-name=raywan-install-fa
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:H200:1
#SBATCH --cpus-per-task=16
#SBATCH --time=04:00:00
#SBATCH --output=logs/install_flash_attn_%j.out
#SBATCH --error=logs/install_flash_attn_%j.err

set -euo pipefail

export PYTHONUNBUFFERED=1
export MAX_JOBS="${MAX_JOBS:-8}"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-9.0}"

PYTHON=/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python

mkdir -p logs

module load cuda12.6/toolkit/12.6.3

which nvcc
nvcc --version

"${PYTHON}" - <<'PY'
import torch
print("torch", torch.__version__)
print("cuda", torch.version.cuda)
print("cuda_available", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu", torch.cuda.get_device_name(0))
PY

"${PYTHON}" -m pip install --upgrade packaging ninja wheel setuptools
"${PYTHON}" -m pip uninstall -y flash-attn
"${PYTHON}" -m pip install --no-build-isolation --no-binary=flash-attn --no-cache-dir flash-attn==2.8.3

"${PYTHON}" - <<'PY'
import flash_attn
import torch
print("flash_attn", flash_attn.__version__)
print("torch", torch.__version__)
print("cuda", torch.version.cuda)
PY
