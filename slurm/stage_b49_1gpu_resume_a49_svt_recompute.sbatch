#!/bin/bash
#SBATCH --job-name=raywan-b49-1gpu-a49
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:H200:1
#SBATCH --cpus-per-task=8
#SBATCH --time=06:00:00
#SBATCH --output=logs/stage_b49_1gpu_resume_a49_svt_recompute_%j.out
#SBATCH --error=logs/stage_b49_1gpu_resume_a49_svt_recompute_%j.err

set -euo pipefail

export NCCL_DEBUG=INFO
export NCCL_DEBUG_SUBSYS=COLL,INIT
export NCCL_ASYNC_ERROR_HANDLING=1
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export TORCH_DISTRIBUTED_DEBUG=DETAIL
export TORCH_NCCL_TRACE_BUFFER_SIZE=2000
export TORCH_NCCL_DUMP_ON_TIMEOUT=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1

mkdir -p logs outputs

echo "=== pre-training nvidia-smi ==="
nvidia-smi
echo "=== pre-training compute apps ==="
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv || true

/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python \
  -m ray_wan.training.train_ray \
  --config smoke_49 \
  --stage B \
  --resume-from outputs/stage_a49_1gpu_svt_recompute/step_00000003 \
  --output-dir outputs/stage_b49_1gpu_resume_a49_svt_recompute \
  --num-steps 3 \
  --num-workers 0 \
  --training-mode sequential_view_recompute
