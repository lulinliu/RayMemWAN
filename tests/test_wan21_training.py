from __future__ import annotations

import math
from pathlib import Path

import torch
from torch import nn


class MiniWan21Block(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, e: torch.Tensor, **_: object) -> torch.Tensor:
        assert e.shape == (x.shape[0], 6, x.shape[-1])
        return x + self.proj(self.norm(x + e[:, 0].unsqueeze(1).to(dtype=x.dtype) * 0.01))


class MiniWan21Head(nn.Module):
    def __init__(self, dim: int, out_dim: int, patch_size: tuple[int, int, int]) -> None:
        super().__init__()
        self.out_dim = out_dim
        self.patch_size = patch_size
        self.proj = nn.Linear(dim, out_dim * math.prod(patch_size))

    def forward(self, x: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        assert e.shape == (x.shape[0], x.shape[-1])
        return self.proj(x + e.unsqueeze(1).to(dtype=x.dtype) * 0.01)


class MiniWan21Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.dim = 64
        self.out_dim = 16
        self.freq_dim = 32
        self.text_len = 512
        self.patch_size = (1, 2, 2)
        self.patch_embedding = nn.Conv3d(36, 64, kernel_size=self.patch_size, stride=self.patch_size)
        self.text_embedding = nn.Linear(4096, 64)
        self.img_emb = nn.Sequential(nn.LayerNorm(1280), nn.Linear(1280, 64))
        self.time_embedding = nn.Sequential(nn.Linear(32, 64), nn.SiLU(), nn.Linear(64, 64))
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(64, 64 * 6))
        self.blocks = nn.ModuleList([MiniWan21Block(64) for _ in range(4)])
        self.head = MiniWan21Head(64, 16, self.patch_size)
        self.freqs = torch.ones(1024, 16)

    def unpatchify(self, x: torch.Tensor, grid_sizes: torch.Tensor) -> list[torch.Tensor]:
        outputs: list[torch.Tensor] = []
        for tokens, grid in zip(x, grid_sizes.tolist()):
            f, h, w = grid
            u = tokens[: f * h * w].view(f, h, w, *self.patch_size, self.out_dim)
            u = torch.einsum("fhwpqrc->cfphqwr", u)
            outputs.append(u.reshape(self.out_dim, f, h * self.patch_size[1], w * self.patch_size[2]))
        return outputs


def _mini_components():
    from ray_wan.models.ray_wan_dit_wan21 import RayWanDiTP3Wan21
    from ray_wan.training.forward_ray import RayTrainingComponents
    from ray_wan.training.train_ray_p3 import ray_shared_modules_p3

    model = RayWanDiTP3Wan21(
        expert=MiniWan21Model(),
        dim=64,
        dim_attn=16,
        heads=4,
        cross_view_blocks=(0, 1, 2, 3),
        blank_image_cond_latent=torch.zeros(16, 3, 4, 4),
    )
    return RayTrainingComponents(vae=None, low_dit=model, shared_modules=ray_shared_modules_p3(model)), model


def _batch(include_pose: bool = False) -> dict[str, torch.Tensor]:
    z_all = torch.randn(1, 6, 16, 3, 4, 4)
    K = torch.eye(3).expand(1, 6, 3, 3).clone()
    K[..., 0, 0] = 16.0
    K[..., 1, 1] = 16.0
    E = torch.eye(4).expand(1, 6, 4, 4).clone()
    batch = {
        "z_all": z_all,
        "K": K,
        "E": E,
        "text_emb": torch.randn(1, 256, 4096),
        "text_mask": torch.ones(1, 256, dtype=torch.bool),
    }
    if include_pose:
        T_anchor_front = torch.eye(4).expand(1, 3, 4, 4).clone()
        T_anchor_front[:, 1, 0, 3] = 1.0
        T_anchor_front[:, 2, 0, 3] = 2.0
        batch["T_anchor_front"] = T_anchor_front
    return batch


def test_sample_sigma_unified_covers_full_range() -> None:
    from ray_wan.training.forward_ray_wan21 import sample_sigma_unified
    from ray_wan.training.schedulers import FlowMatchScheduler

    torch.manual_seed(0)
    sigma = sample_sigma_unified(4096, FlowMatchScheduler(), "cpu")

    assert float(sigma.min()) < 0.02
    assert float(sigma.max()) > 0.99
    assert torch.isfinite(sigma).all()


def test_training_step_p3_wan21_runs_on_mock() -> None:
    from ray_wan.training.forward_ray_wan21 import training_step_ray_p3_wan21
    from ray_wan.training.schedulers import FlowMatchScheduler

    torch.manual_seed(0)
    components, model = _mini_components()
    result = training_step_ray_p3_wan21(_batch(), components, FlowMatchScheduler(), device="cpu")
    result.loss.backward()

    assert result.metrics["stage"] == "unified"
    assert result.metrics["training_method"] == "p3_wan21_single_expert_unified"
    assert result.v_pred.shape == (1, 4, 16, 3, 4, 4)
    assert model.role_embed.weight.grad is not None


def test_wan21_adapter_pads_text_and_prepends_image_context() -> None:
    _, model = _mini_components()
    text_emb = torch.randn(1, 256, 4096)

    context = model._prepare_context(text_emb, batch=1, streams=4)

    assert context.shape == (4, 769, 64)


def test_training_step_p4_wan21_runs_on_mock() -> None:
    from ray_wan.training.forward_ray_wan21 import training_step_ray_p4_wan21
    from ray_wan.training.schedulers import FlowMatchScheduler

    torch.manual_seed(0)
    components, model = _mini_components()
    result = training_step_ray_p4_wan21(_batch(include_pose=True), components, FlowMatchScheduler(), device="cpu")
    result.loss.backward()

    assert result.metrics["stage"] == "unified"
    assert result.metrics["training_method"] == "p4_wan21_front_pose_single_expert_unified"
    assert "front_translation_norm_max" in result.metrics
    assert model.plucker_mlp.fc1.weight.grad is not None


def test_wan21_checkpoint_uses_single_lora_key(tmp_path: Path) -> None:
    from ray_wan.training.checkpoint_wan21 import load_checkpoint_wan21, save_checkpoint_wan21

    components, _ = _mini_components()
    ckpt = save_checkpoint_wan21(components, optimizer=None, step=7, output_dir=tmp_path)
    payload = load_checkpoint_wan21(ckpt)

    assert (ckpt / "single_lora.pt").exists()
    assert (ckpt / "shared_modules.pt").exists()
    assert not (ckpt / "low_lora.pt").exists()
    assert not (ckpt / "high_lora.pt").exists()
    assert "single_lora" in payload
    assert "shared_modules" in payload
    assert payload["metadata"]["stage"] == "unified"


def test_wan21_train_imports_do_not_mutate_wan22_configs() -> None:
    import ray_wan.training.train_ray_p3 as train_ray_p3
    import ray_wan.training.train_ray_p4 as train_ray_p4

    before_p3 = set(train_ray_p3.CONFIGS)
    before_p4 = set(train_ray_p4.CONFIGS)
    import ray_wan.training.train_ray_p3_wan21 as train_ray_p3_wan21
    import ray_wan.training.train_ray_p4_wan21 as train_ray_p4_wan21

    assert set(train_ray_p3.CONFIGS) == before_p3
    assert set(train_ray_p4.CONFIGS) == before_p4
    assert list(train_ray_p3_wan21.CONFIGS) == ["stage_a41_p3_wan21"]
    assert list(train_ray_p4_wan21.CONFIGS) == ["stage_a41_p4_wan21"]
