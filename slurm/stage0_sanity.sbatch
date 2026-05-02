#!/bin/bash
#SBATCH --job-name=raywan-stage0
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=04:00:00
#SBATCH --output=logs/stage0_sanity_%j.out
#SBATCH --error=logs/stage0_sanity_%j.err

set -euo pipefail

export PYTHONUNBUFFERED=1

# DESIGN.md requires running a concrete Wan2.2 official demo, but does not
# prescribe prompt/image args. Set this to the exact generate.py command args.
: "${RAY_WAN_OFFICIAL_DEMO_COMMAND:?Set exact Wan2.2 official demo command args}"

/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python \
  -m ray_wan.scripts.sanity_check \
  --stop-after 5 \
  --device cuda \
  --official-demo-command ${RAY_WAN_OFFICIAL_DEMO_COMMAND}
