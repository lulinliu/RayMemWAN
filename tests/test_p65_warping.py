from __future__ import annotations

import torch

from ray_wan.data.depth_warp import forward_splat_warp, se3_inverse_torch


def test_se3_inverse_round_trip():
    T = torch.eye(4)
    T[:3, :3] = torch.tensor([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])  # 90° about z
    T[:3, 3] = torch.tensor([1.0, 2.0, 3.0])
    Tinv = se3_inverse_torch(T)
    out = T @ Tinv
    assert torch.allclose(out, torch.eye(4), atol=1e-6)


def test_identity_warp_preserves_image():
    """Warping with identity transform should round-trip the input."""
    H, W = 32, 64
    rgb = (torch.rand(1, 3, H, W) * 255).to(torch.uint8)
    depth = torch.full((1, H, W), 10.0)  # constant depth, all visible
    K = torch.tensor([[float(W), 0, W / 2], [0, float(H), H / 2], [0, 0, 1]])
    warped, vis = forward_splat_warp(rgb, depth, K, K, torch.eye(4), out_h=H, out_w=W, splat_radius=0)
    assert warped.shape == (1, 3, H, W) and warped.dtype == torch.uint8
    assert vis.shape == (1, 1, H, W)
    assert vis.float().mean() > 0.9, f"identity warp should cover most pixels, got vis={vis.float().mean()}"
    # In visible region, pixel values should match input (single-pixel splat preserves exactly)
    mask = vis[0, 0] > 0
    diff = (warped[0].permute(1, 2, 0)[mask].float() - rgb[0].permute(1, 2, 0)[mask].float()).abs().mean()
    assert diff < 1.0, f"identity warp should preserve pixel values exactly, got mean diff {diff}"


def test_translation_warp_shifts_pixels():
    """Translating the camera +1 along x should shift pixels."""
    H, W = 32, 64
    rgb = torch.zeros(1, 3, H, W, dtype=torch.uint8)
    rgb[0, :, H // 2, W // 2] = 200  # single bright pixel at center
    depth = torch.full((1, H, W), 5.0)
    K = torch.tensor([[float(W), 0, W / 2], [0, float(H), H / 2], [0, 0, 1]])
    # Translate camera +1m along x in world; means the world point appears -1m in cam x
    T_rel = torch.eye(4)
    T_rel[0, 3] = 1.0
    warped, vis = forward_splat_warp(rgb, depth, K, K, T_rel, out_h=H, out_w=W, splat_radius=0)
    # original center pixel should NOT be at center anymore
    assert vis[0, 0, H // 2, W // 2] < 0.5 or warped[0, 0, H // 2, W // 2].item() < 100, \
        "after translating camera +x, pixel should have shifted"


def test_warp_output_shapes_match_inputs():
    H_in, W_in = 24, 48
    H_out, W_out = 30, 60
    T = 5
    rgb = (torch.rand(T, 3, H_in, W_in) * 255).to(torch.uint8)
    depth = torch.full((T, H_in, W_in), 10.0)
    K_in = torch.tensor([[float(W_in), 0, W_in / 2], [0, float(H_in), H_in / 2], [0, 0, 1]])
    K_out = torch.tensor([[float(W_out), 0, W_out / 2], [0, float(H_out), H_out / 2], [0, 0, 1]])
    warped, vis = forward_splat_warp(rgb, depth, K_in, K_out, torch.eye(4), out_h=H_out, out_w=W_out, splat_radius=1)
    assert warped.shape == (T, 3, H_out, W_out)
    assert vis.shape == (T, 1, H_out, W_out)
