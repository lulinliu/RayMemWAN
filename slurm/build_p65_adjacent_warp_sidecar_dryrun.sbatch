#!/bin/bash
#SBATCH --job-name=raywan-p65adj-dryrun
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:H200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=256G
#SBATCH --time=01:00:00
#SBATCH --qos=high
#SBATCH --exclude=dgx002
#SBATCH --output=logs/build_p65adj_dryrun_%j.out
#SBATCH --error=logs/build_p65adj_dryrun_%j.err

set -euo pipefail
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /scratch/project/prj-02-phai-lab/lulin/longtail/Ray_WAN
mkdir -p logs outputs
export PYTHONPATH="$(pwd)${PYTHONPATH:+:${PYTHONPATH}}"

srun /scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python \
  -m ray_wan.scripts.build_p65_adjacent_warp_sidecar \
  --max-clips 5 --max-uuids 2 --vae-batch-size 8 \
  --manifest outputs/p65adj_dryrun_5clip.jsonl
