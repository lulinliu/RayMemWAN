from __future__ import annotations

import torch


def test_normalize_rgb_for_wan_vae_raw_maps_to_minus_one_one() -> None:
    from ray_wan.models.wan_vae import normalize_rgb_for_wan_vae

    rgb = torch.tensor([0.0, 127.5, 255.0])
    normalized = normalize_rgb_for_wan_vae(rgb, source_range="raw_0_255")

    assert torch.allclose(normalized, torch.tensor([-1.0, 0.0, 1.0]))


def test_normalize_rgb_for_wan_vae_auto_keeps_normalized_tensor() -> None:
    from ray_wan.models.wan_vae import normalize_rgb_for_wan_vae

    rgb = torch.tensor([-1.0, -0.25, 0.0, 0.75, 1.0])
    normalized = normalize_rgb_for_wan_vae(rgb, source_range="auto")

    assert torch.equal(normalized, rgb)


def test_normalize_rgb_for_wan_vae_auto_rejects_ambiguous_range() -> None:
    from ray_wan.models.wan_vae import normalize_rgb_for_wan_vae

    rgb = torch.tensor([0.0, 1.5])

    try:
        normalize_rgb_for_wan_vae(rgb, source_range="auto")
    except ValueError as exc:
        assert "Wan VAE auto-normalization" in str(exc)
    else:
        raise AssertionError("expected ambiguous RGB range to raise ValueError")


def test_training_encode_normalizes_before_vae_encode() -> None:
    from ray_wan.training.forward_ray import encode_batch_with_vae

    class CapturingVAE:
        def __init__(self) -> None:
            self.seen: list[torch.Tensor] = []

        def encode(self, videos: list[torch.Tensor]) -> list[torch.Tensor]:
            self.seen.extend(video.detach().clone() for video in videos)
            return [torch.zeros(16, 1, 1, 1, dtype=video.dtype) for video in videos]

    vae = CapturingVAE()
    rgb = torch.full((1, 1, 1, 3, 2, 2), 255.0)

    z = encode_batch_with_vae(vae, rgb)

    assert z.shape == (1, 1, 16, 1, 1, 1)
    assert len(vae.seen) == 1
    assert torch.allclose(vae.seen[0], torch.ones_like(vae.seen[0]))


def test_inference_encode_front_normalizes_before_vae_encode() -> None:
    from ray_wan.inference.teacher import _encode_front

    class CapturingVAE:
        def __init__(self) -> None:
            self.seen: torch.Tensor | None = None

        def encode(self, videos: list[torch.Tensor]) -> list[torch.Tensor]:
            self.seen = videos[0].detach().clone()
            return [torch.zeros(16, 1, 1, 1, dtype=videos[0].dtype)]

    vae = CapturingVAE()
    front_rgb = torch.zeros(1, 3, 2, 2)

    z = _encode_front(vae, front_rgb)

    assert z.shape == (16, 1, 1, 1)
    assert vae.seen is not None
    assert torch.allclose(vae.seen, -torch.ones_like(vae.seen))
