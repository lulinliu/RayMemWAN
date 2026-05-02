#!/bin/bash
#SBATCH --job-name=raywan-a41-vdrop-32g-5k-nb
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=8
#SBATCH --gres=gpu:H200:8
#SBATCH --cpus-per-task=8
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/stage_a41_32gpu_2d_5000_warmup100_view_dropout_standard_node_broadcast_%j.out
#SBATCH --error=logs/stage_a41_32gpu_2d_5000_warmup100_view_dropout_standard_node_broadcast_%j.err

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
export RAY_WAN_NODE_BROADCAST_LOAD=1

mkdir -p logs outputs

echo "=== allocation ==="
scontrol show hostnames "${SLURM_JOB_NODELIST}"
echo "=== pre-training nvidia-smi per node ==="
srun --ntasks="${SLURM_NNODES}" --ntasks-per-node=1 nvidia-smi
echo "=== pre-training compute apps per node ==="
srun --ntasks="${SLURM_NNODES}" --ntasks-per-node=1 nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv || true

srun /scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python \
  -m ray_wan.training.train_ray \
  --config stage_a41_2d_warmup100_vdrop \
  --stage A.1 \
  --output-dir "outputs/stage_a41_32gpu_2d_5000_warmup100_view_dropout_standard_node_broadcast_${SLURM_JOB_ID}" \
  --num-steps 5000 \
  --num-workers 4 \
  --training-mode standard
