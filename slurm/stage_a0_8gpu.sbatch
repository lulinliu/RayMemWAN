#!/bin/bash
#SBATCH --job-name=raywan-a0-8gpu-stub
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=8
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=8
#SBATCH --time=00:10:00
#SBATCH --output=logs/stage_a0_8gpu_stub_%j.out
#SBATCH --error=logs/stage_a0_8gpu_stub_%j.err

set -euo pipefail
echo "Stub only. Do not run until Checkpoint 3 smoke validation passes."
exit 1
