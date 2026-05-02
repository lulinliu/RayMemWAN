from __future__ import annotations

import torch


def test_cross_view_consistency_uses_design_edges() -> None:
    from ray_wan.inference.eval_metrics import cross_view_consistency

    hidden = torch.zeros(1, 6, 4, 8)
    hidden[:, 0] = 1.0
    hidden[:, 1] = 1.0
    hidden[:, 2] = 1.0
    hidden[:, 3] = 1.0
    hidden[:, 4] = -1.0
    hidden[:, 5] = -1.0

    scores = cross_view_consistency(hidden)

    assert set(scores) == {"edge_cosine_mean", "edge_0_1", "edge_0_2", "edge_1_3", "edge_3_5", "edge_5_4", "edge_4_2"}
    assert torch.isclose(scores["edge_0_1"], torch.tensor(1.0))
    assert torch.isclose(scores["edge_5_4"], torch.tensor(1.0))
    assert scores["edge_cosine_mean"].ndim == 0


def test_teacher_inference_cfg_calls_both_experts_and_preserves_front() -> None:
    from ray_wan.inference.teacher import RayWanInferenceBundle, inference
    from ray_wan.training.schedulers import FlowMatchScheduler

    class TinyVAE:
        def encode(self, videos: list[torch.Tensor]) -> list[torch.Tensor]:
            return [torch.ones(16, 3, 4, 4)]

        def decode(self, zs: list[torch.Tensor]) -> list[torch.Tensor]:
            return [torch.zeros(3, 9, 32, 32) for _ in zs]

    class TinyText:
        def encode_cached(self, prompt: str) -> tuple[torch.Tensor, torch.Tensor]:
            del prompt
            return torch.ones(1, 256, 4096), torch.ones(1, 256, dtype=torch.bool)

        def null_cached(self) -> tuple[torch.Tensor, torch.Tensor]:
            return torch.zeros(1, 256, 4096), torch.ones(1, 256, dtype=torch.bool)

    class TinyDiT(torch.nn.Module):
        def __init__(self, value: float) -> None:
            super().__init__()
            self.value = value
            self.calls = 0

        def forward(self, z, sigma, text_emb, text_mask, plucker, view_ids):
            del sigma, text_emb, text_mask, plucker, view_ids
            self.calls += 1
            return torch.zeros_like(z) + self.value

    low = TinyDiT(0.1)
    high = TinyDiT(0.2)
    bundle = RayWanInferenceBundle(
        vae=TinyVAE(),
        low_dit=low,
        high_dit=high,
        text_encoder=TinyText(),
        scheduler=FlowMatchScheduler(),
    )
    front_rgb = torch.zeros(9, 3, 32, 32)
    K = torch.eye(3).expand(6, 3, 3).clone()
    E = torch.eye(4).expand(6, 4, 4).clone()

    out = inference(front_rgb, K, E, "prompt", bundle, num_steps=4, guide_scale=3.5)

    assert out.shape == (5, 3, 9, 32, 32)
    assert low.calls > 0
    assert high.calls > 0
    assert bundle.last_front_preserved is True


def test_teacher_inference_slices_plucker_to_latent_frames() -> None:
    from ray_wan.inference.teacher import RayWanInferenceBundle, inference
    from ray_wan.training.schedulers import FlowMatchScheduler

    class TinyVAE:
        def encode(self, videos):
            return [torch.zeros(16, 9, 4, 4)]

        def decode(self, latents):
            return [torch.zeros(3, item.shape[1], 32, 32) for item in latents]

    class TinyText:
        def encode_cached(self, prompt):
            del prompt
            return torch.zeros(1, 256, 4096), torch.ones(1, 256, dtype=torch.bool)

        def null_cached(self):
            return torch.zeros(1, 256, 4096), torch.ones(1, 256, dtype=torch.bool)

    class CheckingDiT(torch.nn.Module):
        def forward(self, z, sigma, text_emb, text_mask, plucker, view_ids):
            del sigma, text_emb, text_mask, view_ids
            assert plucker.shape[2] == z.shape[3]
            return torch.zeros_like(z)

    bundle = RayWanInferenceBundle(
        vae=TinyVAE(),
        low_dit=CheckingDiT(),
        high_dit=CheckingDiT(),
        text_encoder=TinyText(),
        scheduler=FlowMatchScheduler(),
    )
    front_rgb = torch.zeros(33, 3, 32, 32)
    K = torch.eye(3).expand(6, 3, 3).clone()
    E = torch.eye(4).expand(6, 4, 4).clone()

    inference(front_rgb, K, E, "prompt", bundle, num_steps=2)


def test_sanity_check_dispatch_table_contains_seven_items() -> None:
    from ray_wan.scripts.sanity_check import SANITY_ITEMS

    assert [item.name for item in SANITY_ITEMS] == [
        "load_checkpoints",
        "official_demo",
        "dataset_one_uuid",
        "plucker_math",
        "lora_param_count",
        "forward_smoke_1gpu",
        "ddp_smoke_2gpu",
    ]
