from __future__ import annotations

import torch
from torch import nn


class TinyBlock(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.self_attn = nn.Module()
        self.self_attn.q = nn.Linear(dim, dim)
        self.self_attn.k = nn.Linear(dim, dim)
        self.self_attn.v = nn.Linear(dim, dim)
        self.self_attn.o = nn.Linear(dim, dim)
        self.cross_attn = nn.Linear(dim, dim)


class TinyExpert(nn.Module):
    def __init__(self, dim: int = 8, layers: int = 3) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([TinyBlock(dim) for _ in range(layers)])


def test_inject_lora_targets_only_self_attn_qkvo_and_freezes_base() -> None:
    from ray_wan.models.wan22_lora import LoRALinear, inject_lora_into_wan22_expert

    expert = TinyExpert()
    result = inject_lora_into_wan22_expert(expert, rank=2, alpha=1, assert_wan22_count=False)

    assert result.replaced == 12
    assert result.trainable_params == 12 * (8 * 2 + 2 * 8)
    for block in expert.blocks:
        for name in ("q", "k", "v", "o"):
            module = getattr(block.self_attn, name)
            assert isinstance(module, LoRALinear)
            assert module.base.weight.requires_grad is False
            assert module.lora_a.weight.requires_grad is True
            assert module.lora_b.weight.requires_grad is True
        assert isinstance(block.cross_attn, nn.Linear)
        assert block.cross_attn.weight.requires_grad is False


def test_wan22_lora_expected_param_formula() -> None:
    from ray_wan.models.wan22_lora import expected_lora_trainable_params

    assert expected_lora_trainable_params(num_layers=40, dim=5120, rank=32, targets_per_layer=4) == 52_428_800
