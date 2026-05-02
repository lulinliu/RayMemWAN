#!/bin/bash
#SBATCH --job-name=raywan-a1-16gpu-stub
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=8
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=8
#SBATCH --time=00:10:00
#SBATCH --output=logs/stage_a1_16gpu_stub_%j.out
#SBATCH --error=logs/stage_a1_16gpu_stub_%j.err

set -euo pipefail
echo "Stub only. Do not run production 16-GPU training from this scaffold."
exit 1
