from __future__ import annotations

from pathlib import Path

import torch


class FakeVAE:
    def __init__(self) -> None:
        self.seen: list[torch.Tensor] = []

    def encode(self, videos: list[torch.Tensor]) -> list[torch.Tensor]:
        self.seen.extend(video.detach().clone() for video in videos)
        return [torch.zeros(16, 11, 60, 104, dtype=video.dtype) + idx for idx, video in enumerate(videos)]


def test_encode_rgb_views_with_vae_normalizes_each_view() -> None:
    from ray_wan.scripts.precompute_latent_cache import encode_rgb_views_with_vae

    vae = FakeVAE()
    rgb = torch.zeros(6, 41, 3, 8, 8)
    rgb[1] = 255.0

    z_all = encode_rgb_views_with_vae(vae, rgb, device=torch.device("cpu"), dtype=torch.bfloat16)

    assert z_all.shape == (6, 16, 11, 60, 104)
    assert z_all.dtype == torch.bfloat16
    assert len(vae.seen) == 6
    assert torch.allclose(vae.seen[0], -torch.ones_like(vae.seen[0]))
    assert torch.allclose(vae.seen[1], torch.ones_like(vae.seen[1]))


def test_save_cache_payload_is_atomic_enough_for_reader(tmp_path: Path) -> None:
    from ray_wan.scripts.precompute_latent_cache import save_cache_payload

    path = tmp_path / "per_uuid" / "uuid" / "clip_000000.pt"
    payload = {"z_all": torch.zeros(6, 16, 11, 60, 104, dtype=torch.bfloat16), "uuid": "uuid"}

    save_cache_payload(path, payload)

    loaded = torch.load(path, map_location="cpu")
    assert loaded["uuid"] == "uuid"
    assert loaded["z_all"].shape == (6, 16, 11, 60, 104)
    assert not path.with_suffix(path.suffix + ".tmp").exists()
