#!/bin/bash
#SBATCH --job-name=raywan-i2v-official
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:H200:1
#SBATCH --cpus-per-task=8
#SBATCH --time=04:00:00
#SBATCH --output=logs/official_i2v_1gpu_%j.out
#SBATCH --error=logs/official_i2v_1gpu_%j.err

set -euo pipefail

export PYTHONUNBUFFERED=1

mkdir -p outputs logs

/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python \
  Wan2.2/generate.py \
  --task i2v-A14B \
  --size 1280*720 \
  --ckpt_dir checkpoints/Wan2.2-I2V-A14B \
  --offload_model True \
  --convert_model_dtype \
  --image Wan2.2/examples/i2v_input.JPG \
  --save_file outputs/official_i2v_1gpu.mp4 \
  --prompt "Summer beach vacation style, a white cat wearing sunglasses sits on a surfboard. The fluffy-furred feline gazes directly at the camera with a relaxed expression. Blurred beach scenery forms the background featuring crystal-clear waters, distant green hills, and a blue sky dotted with white clouds. The cat assumes a naturally relaxed posture, as if savoring the sea breeze and warm sunlight. A close-up shot highlights the feline's intricate details and the refreshing atmosphere of the seaside."
