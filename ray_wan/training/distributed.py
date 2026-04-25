from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Iterable

import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel

from ray_wan.configs.default import DistributedConfig


@dataclass(frozen=True)
class DistributedContext:
    rank: int
    world_size: int
    local_rank: int
    device: torch.device
    is_distributed: bool


def apply_nccl_env(config: DistributedConfig | None = None) -> None:
    cfg = config or DistributedConfig()
    env = {
        "NCCL_DEBUG": cfg.nccl_debug,
        "NCCL_DEBUG_SUBSYS": cfg.nccl_debug_subsys,
        "NCCL_ASYNC_ERROR_HANDLING": cfg.nccl_async_error_handling,
        "TORCH_NCCL_ASYNC_ERROR_HANDLING": cfg.torch_nccl_async_error_handling,
        "TORCH_DISTRIBUTED_DEBUG": cfg.torch_distributed_debug,
        "TORCH_NCCL_TRACE_BUFFER_SIZE": cfg.torch_nccl_trace_buffer_size,
        "TORCH_NCCL_DUMP_ON_TIMEOUT": cfg.torch_nccl_dump_on_timeout,
        "PYTORCH_CUDA_ALLOC_CONF": cfg.pytorch_cuda_alloc_conf,
        "PYTHONUNBUFFERED": cfg.python_unbuffered,
    }
    for key, value in env.items():
        os.environ.setdefault(key, value)


def setup_distributed(device: str | torch.device | None = None) -> DistributedContext:
    apply_nccl_env()
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_distributed = world_size > 1

    if device is None:
        resolved = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    else:
        resolved = torch.device(device)

    if resolved.type == "cuda":
        torch.cuda.set_device(resolved)

    if is_distributed and not dist.is_initialized():
        backend = "nccl" if resolved.type == "cuda" else "gloo"
        dist.init_process_group(backend=backend, rank=rank, world_size=world_size)

    return DistributedContext(
        rank=rank,
        world_size=world_size,
        local_rank=local_rank,
        device=resolved,
        is_distributed=is_distributed,
    )


def ddp_kwargs(local_rank: int) -> dict[str, object]:
    return {
        "device_ids": [local_rank],
        "output_device": local_rank,
        "broadcast_buffers": False,
        "find_unused_parameters": True,
        "gradient_as_bucket_view": True,
        "static_graph": False,
    }


def wrap_ddp(module: nn.Module, local_rank: int) -> DistributedDataParallel:
    return DistributedDataParallel(module, **ddp_kwargs(local_rank))


def _barrier(local_rank: int | None = None) -> None:
    if not dist.is_available() or not dist.is_initialized():
        return
    if torch.cuda.is_available():
        device_id = torch.cuda.current_device() if local_rank is None else local_rank
        dist.barrier(device_ids=[device_id])
    else:
        dist.barrier()


def all_gather_floats(values: dict[str, float] | Iterable[float]) -> list[list[float]]:
    if isinstance(values, dict):
        ordered = [float(values[key]) for key in sorted(values)]
    else:
        ordered = [float(value) for value in values]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tensor = torch.tensor(ordered, dtype=torch.float32, device=device)
    if not dist.is_available() or not dist.is_initialized():
        return [tensor.cpu().tolist()]

    gathered = [torch.empty_like(tensor) for _ in range(dist.get_world_size())]
    dist.all_gather(gathered, tensor)
    return [item.cpu().tolist() for item in gathered]


def grad_norm(parameters: Iterable[nn.Parameter], norm_type: float = 2.0) -> float:
    grads = [p.grad.detach() for p in parameters if p.grad is not None]
    if not grads:
        return 0.0

    device = grads[0].device
    norms = torch.stack([torch.linalg.vector_norm(g.to(device), ord=norm_type) for g in grads])
    total = torch.linalg.vector_norm(norms, ord=norm_type)
    return float(total.item())
