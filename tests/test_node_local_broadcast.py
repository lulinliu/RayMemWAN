from __future__ import annotations

import multiprocessing as mp
from pathlib import Path

import torch
import torch.distributed as dist
from torch import nn


def _node_broadcast_worker(rank: int, world_size: int, init_file: str, queue: mp.Queue) -> None:
    from ray_wan.training.distributed import (
        broadcast_module_state_dict_from_node_src,
        broadcast_tensor_from_node_src,
        build_node_local_context,
    )

    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=world_size)
    try:
        context = build_node_local_context()
        module = nn.Sequential(nn.Linear(3, 4), nn.LayerNorm(4))
        with torch.no_grad():
            for idx, tensor in enumerate(module.state_dict().values()):
                tensor.fill_(float(idx + 1 if rank == 0 else -7))

        broadcast_module_state_dict_from_node_src(module, context)
        values = [float(tensor.flatten()[0].item()) for tensor in module.state_dict().values()]

        payload = torch.full((2, 3), 11.0 if rank == 0 else -3.0)
        payload = broadcast_tensor_from_node_src(payload, context)
        queue.put((rank, context.node_ranks, context.local_src_rank, values, float(payload[0, 0].item())))
    finally:
        dist.destroy_process_group()


def test_node_local_context_broadcasts_module_and_tensor(tmp_path: Path) -> None:
    ctx = mp.get_context("spawn")
    queue: mp.Queue = ctx.Queue()
    init_file = str(tmp_path / "init")
    procs = [ctx.Process(target=_node_broadcast_worker, args=(rank, 2, init_file, queue)) for rank in range(2)]
    for proc in procs:
        proc.start()
    results = [queue.get(timeout=20) for _ in procs]
    for proc in procs:
        proc.join(timeout=20)
        assert proc.exitcode == 0

    for rank, node_ranks, local_src_rank, values, payload_value in sorted(results):
        assert node_ranks == (0, 1)
        assert local_src_rank == 0
        assert values == [1.0, 2.0, 3.0, 4.0]
        assert payload_value == 11.0
