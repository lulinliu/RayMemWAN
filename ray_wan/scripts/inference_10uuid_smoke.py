from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch

from ray_wan.data.multiview_dataset import RayMultiViewDataConfig, RaySixCamDataset
from ray_wan.data.rig_parquet import SENSOR_ORDER
from ray_wan.data.text_emb_cache import load_text_embedding
from ray_wan.inference.teacher import RayWanInferenceBundle, inference
from ray_wan.models.ray_wan_dit import RayWanDiT
from ray_wan.models.wan22_backbone import load_wan22_expert
from ray_wan.models.wan22_lora import inject_lora_into_wan22_expert
from ray_wan.models.wan_vae import load_wan21_vae, precompute_blank_image_cond_latent
from ray_wan.training.checkpoint import load_checkpoint
from ray_wan.training.schedulers import FlowMatchScheduler
from ray_wan.training.train_ray import CONFIGS


VIEW_LABELS = ("front_wide", "cross_left", "cross_right", "rear_left", "rear_right", "rear_tele")


class CachedTextEncoder:
    def __init__(self, text_emb: torch.Tensor, text_mask: torch.Tensor, null_emb: torch.Tensor, null_mask: torch.Tensor) -> None:
        self.text_emb = text_emb
        self.text_mask = text_mask
        self.null_emb = null_emb
        self.null_mask = null_mask

    def encode_cached(self, prompt: str) -> tuple[torch.Tensor, torch.Tensor]:
        del prompt
        return self.text_emb, self.text_mask

    def null_cached(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.null_emb, self.null_mask


def select_evenly_spaced_indices(total: int, count: int) -> list[int]:
    if total <= 0:
        raise ValueError(f"expected total > 0, got {total}")
    if count <= 0:
        raise ValueError(f"expected count > 0, got {count}")
    if total <= count:
        return list(range(total))
    if count == 1:
        return [0]
    return [round(i * (total - 1) / (count - 1)) for i in range(count)]


def front_motion_score(front_rgb: torch.Tensor) -> float:
    if front_rgb.ndim != 4:
        raise ValueError(f"expected front_rgb shape (T, C, H, W), got {tuple(front_rgb.shape)}")
    if front_rgb.shape[0] < 2:
        return 0.0
    return float((front_rgb[1:].float() - front_rgb[:-1].float()).abs().mean().item())


def _to_uint8(frames: torch.Tensor) -> torch.Tensor:
    x = frames.detach().float().cpu()
    if x.numel() == 0:
        raise ValueError("expected non-empty frames tensor")
    if float(x.max()) > 2.0:
        x = x.clamp(0.0, 255.0) / 255.0
    elif float(x.min()) < 0.0:
        x = (x.clamp(-1.0, 1.0) + 1.0) * 0.5
    else:
        x = x.clamp(0.0, 1.0)
    return (x * 255.0).round().to(torch.uint8)


def make_pair_grid_frame(front: torch.Tensor, gt: torch.Tensor, pred: torch.Tensor) -> torch.Tensor:
    if front.ndim != 3 or gt.ndim != 4 or pred.ndim != 4:
        raise ValueError(
            "expected front (3,H,W), gt (5,3,H,W), pred (5,3,H,W), "
            f"got {tuple(front.shape)}, {tuple(gt.shape)}, {tuple(pred.shape)}"
        )
    front_u8 = _to_uint8(front)
    gt_u8 = _to_uint8(gt)
    pred_u8 = _to_uint8(pred)
    top = torch.cat([front_u8, front_u8], dim=2)
    rows = [top]
    for view_idx in range(5):
        rows.append(torch.cat([gt_u8[view_idx], pred_u8[view_idx]], dim=2))
    return torch.cat(rows, dim=1)


def _draw_label(frame: torch.Tensor, label: str) -> torch.Tensor:
    from PIL import Image, ImageDraw

    image = Image.fromarray(frame.permute(1, 2, 0).numpy())
    draw = ImageDraw.Draw(image)
    pad = 5
    bbox = draw.textbbox((pad, pad), label)
    draw.rectangle((bbox[0] - 3, bbox[1] - 3, bbox[2] + 3, bbox[3] + 3), fill=(0, 0, 0))
    draw.text((pad, pad), label, fill=(255, 255, 255))
    return torch.from_numpy(__import__("numpy").array(image)).permute(2, 0, 1).contiguous()


def make_labeled_pair_grid_frame(front: torch.Tensor, gt: torch.Tensor, pred: torch.Tensor) -> torch.Tensor:
    front_u8 = _draw_label(_to_uint8(front), "FRONT input")
    gt_u8 = _to_uint8(gt)
    pred_u8 = _to_uint8(pred)
    top = torch.cat([front_u8, front_u8], dim=2)
    rows = [top]
    for local_idx, label in enumerate(VIEW_LABELS[1:]):
        rows.append(
            torch.cat(
                [
                    _draw_label(gt_u8[local_idx], f"GT {label}"),
                    _draw_label(pred_u8[local_idx], f"PRED {label}"),
                ],
                dim=2,
            )
        )
    return torch.cat(rows, dim=1)


def write_mp4_or_frames(path: Path, video: torch.Tensor, fps: int) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = _to_uint8(video).permute(0, 2, 3, 1).numpy()
    try:
        import imageio.v2 as imageio

        with imageio.get_writer(path, fps=fps, codec="libx264", quality=8) as writer:
            for frame in frames:
                writer.append_data(frame)
        return {"path": str(path), "format": "mp4", "frames": int(frames.shape[0])}
    except Exception as exc:
        from PIL import Image

        frame_dir = path.with_suffix("")
        frame_dir.mkdir(parents=True, exist_ok=True)
        for idx, frame in enumerate(frames):
            Image.fromarray(frame).save(frame_dir / f"frame_{idx:04d}.png")
        return {"path": str(frame_dir), "format": "png_frames", "frames": int(frames.shape[0]), "warning": repr(exc)}


def write_png(path: Path, frame: torch.Tensor) -> None:
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(_to_uint8(frame).permute(1, 2, 0).numpy()).save(path)


def _checkpoint_ready(checkpoint_dir: Path) -> bool:
    required = ("metadata.json", "low_lora.pt", "shared_modules.pt")
    return checkpoint_dir.is_dir() and all((checkpoint_dir / name).exists() for name in required)


def wait_for_checkpoint(checkpoint_dir: Path, timeout_sec: int, poll_sec: int = 30) -> None:
    start = time.time()
    last_sizes: dict[Path, int] | None = None
    while True:
        if _checkpoint_ready(checkpoint_dir):
            files = [checkpoint_dir / name for name in ("metadata.json", "low_lora.pt", "shared_modules.pt")]
            sizes = {path: path.stat().st_size for path in files}
            if sizes == last_sizes:
                return
            last_sizes = sizes
        if time.time() - start > timeout_sec:
            raise TimeoutError(f"checkpoint did not become stable within {timeout_sec}s: {checkpoint_dir}")
        time.sleep(poll_sec)


def _build_dataset(config_name: str, max_items: int | None) -> RaySixCamDataset:
    config = CONFIGS[config_name]
    data_cfg = replace(config.data, max_items=max_items, text_drop_prob=0.0)
    return RaySixCamDataset(
        RayMultiViewDataConfig(
            data_root=data_cfg.data_root,
            text_emb_cache_root=data_cfg.text_emb_cache_root,
            uuid_allowlist_json=data_cfg.uuid_allowlist_json,
            clip_length=data_cfg.clip_length,
            output_size=data_cfg.output_size,
            target_fps=data_cfg.target_fps,
            clip_anchor_seconds=data_cfg.clip_anchor_seconds,
            clip_jitter_seconds=data_cfg.clip_jitter_seconds,
            use_undistorted_simplecalib=data_cfg.use_undistorted_simplecalib,
            use_offline_extrinsics=data_cfg.use_offline_extrinsics,
            text_drop_prob=data_cfg.text_drop_prob,
            max_items=data_cfg.max_items,
            num_workers=0,
        )
    )


def _load_bundle(checkpoint_dir: Path, config_name: str, device: torch.device) -> RayWanInferenceBundle:
    config = CONFIGS[config_name]
    payload = load_checkpoint(checkpoint_dir)
    vae = load_wan21_vae(config.checkpoints.vae_path, dtype=torch.bfloat16, device=device)
    blank = precompute_blank_image_cond_latent(
        vae,
        output_size=config.data.output_size,
        clip_length=config.data.clip_length,
        device=device,
        dtype=torch.bfloat16,
    )

    low = load_wan22_expert(config.checkpoints.wan22_low_dir, dtype=torch.bfloat16, device=device)
    inject_lora_into_wan22_expert(low, rank=config.model.lora_rank, alpha=config.model.lora_alpha)
    low_dit = RayWanDiT(low, blank_image_cond_latent=blank).to(device=device, dtype=torch.bfloat16).eval()
    if "low_lora" not in payload:
        raise FileNotFoundError(f"expected low_lora.pt in {checkpoint_dir}")
    low_dit.load_state_dict(payload["low_lora"], strict=False)

    high = load_wan22_expert(config.checkpoints.wan22_high_dir, dtype=torch.bfloat16, device=device)
    inject_lora_into_wan22_expert(high, rank=config.model.lora_rank, alpha=config.model.lora_alpha)
    high_dit = RayWanDiT(high, blank_image_cond_latent=blank).to(device=device, dtype=torch.bfloat16).eval()
    if "high_lora" in payload:
        high_dit.load_state_dict(payload["high_lora"], strict=False)

    if "shared_modules" in payload:
        for dit in (low_dit, high_dit):
            shared = torch.nn.ModuleDict(
                {
                    "plucker_mlp": dit.plucker_mlp,
                    "cam_id_embed": dit.cam_id_embed,
                    "cross_view": dit.cross_view,
                }
            )
            shared.load_state_dict(payload["shared_modules"], strict=False)

    null_emb, null_mask = load_text_embedding(config.data.text_emb_cache_root, "null")
    empty = torch.empty(0)
    return RayWanInferenceBundle(
        vae=vae,
        low_dit=low_dit,
        high_dit=high_dit,
        text_encoder=CachedTextEncoder(empty, empty.bool(), null_emb.unsqueeze(0), null_mask.unsqueeze(0)),
        scheduler=FlowMatchScheduler(),
    )


def _set_text_encoder(bundle: RayWanInferenceBundle, sample: dict[str, Any], device: torch.device) -> None:
    null_emb, null_mask = bundle.text_encoder.null_cached()
    bundle.text_encoder = CachedTextEncoder(
        text_emb=sample["text_emb"].unsqueeze(0).to(device=device, dtype=torch.bfloat16),
        text_mask=sample["text_mask"].unsqueeze(0).to(device=device),
        null_emb=null_emb.to(device=device, dtype=torch.bfloat16),
        null_mask=null_mask.to(device=device),
    )


def _pred_to_tchw(pred: torch.Tensor) -> torch.Tensor:
    if pred.ndim != 5 or pred.shape[0] != 5:
        raise ValueError(f"expected prediction shape (5, 3, T, H, W), got {tuple(pred.shape)}")
    return pred.permute(0, 2, 1, 3, 4).contiguous()


def _write_mode_outputs(
    output_dir: Path,
    mode: str,
    front: torch.Tensor,
    gt_targets: torch.Tensor,
    pred_targets: torch.Tensor,
    fps: int,
) -> dict[str, Any]:
    mode_dir = output_dir / mode
    pred_tchw = _pred_to_tchw(pred_targets)
    results: dict[str, Any] = {"mode": mode, "videos": []}
    for local_idx, label in enumerate(VIEW_LABELS[1:]):
        results["videos"].append(write_mp4_or_frames(mode_dir / f"pred_{label}.mp4", pred_tchw[local_idx], fps))
    grid_frames = []
    for frame_idx in range(front.shape[0]):
        grid_frames.append(make_labeled_pair_grid_frame(front[frame_idx], gt_targets[:, frame_idx], pred_tchw[:, frame_idx]))
    grid = torch.stack(grid_frames, dim=0)
    results["grid"] = write_mp4_or_frames(mode_dir / "comparison_grid.mp4", grid, fps)
    mid = front.shape[0] // 2
    write_png(mode_dir / "middle_frame_grid.png", grid[mid])
    torch.save({"pred": pred_targets.cpu(), "gt": gt_targets.cpu(), "front": front.cpu()}, mode_dir / "tensors.pt")
    return results


def run_one_sample(
    sample: dict[str, Any],
    bundle: RayWanInferenceBundle,
    checkpoint_dir: Path,
    output_root: Path,
    config_name: str,
    a1_num_steps: int,
    full_num_steps: int,
    device: torch.device,
) -> dict[str, Any]:
    uuid = str(sample["uuid"])
    sample_dir = output_root / uuid
    sample_dir.mkdir(parents=True, exist_ok=True)
    front = sample["rgb"][0]
    gt_targets = sample["rgb"][1:]
    motion = front_motion_score(front)
    if motion <= 0.01:
        raise ValueError(f"front video appears frozen for uuid={uuid}; motion_score={motion:.6f}")

    _set_text_encoder(bundle, sample, device)
    front_device = front.to(device)
    K_all = sample["K"].to(device)
    E_all = sample["E"].to(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.time()
    a1_pred = inference(
        front_device,
        K_all,
        E_all,
        uuid,
        bundle,
        num_steps=a1_num_steps,
        guide_scale=3.5,
        start_sigma=0.9,
        use_high_expert=False,
    )
    full_pred = inference(
        front_device,
        K_all,
        E_all,
        uuid,
        bundle,
        num_steps=full_num_steps,
        guide_scale=3.5,
        start_sigma=1.0,
        high_switch_sigma=0.9,
        use_high_expert=True,
    )
    elapsed = time.time() - started
    peak_gb = torch.cuda.max_memory_allocated(device) / 1024**3 if device.type == "cuda" else 0.0

    fps = CONFIGS[config_name].data.target_fps
    write_mp4_or_frames(sample_dir / "front_input.mp4", front, fps)
    for local_idx, label in enumerate(VIEW_LABELS[1:]):
        write_mp4_or_frames(sample_dir / f"gt_{label}.mp4", gt_targets[local_idx], fps)
    a1_outputs = _write_mode_outputs(sample_dir, "a1_only", front, gt_targets, a1_pred, fps)
    full_outputs = _write_mode_outputs(sample_dir, "full_probe", front, gt_targets, full_pred, fps)
    metadata = {
        "uuid": uuid,
        "checkpoint_dir": str(checkpoint_dir),
        "config": config_name,
        "front_motion_score": motion,
        "a1_num_steps": a1_num_steps,
        "full_num_steps": full_num_steps,
        "elapsed_sec": elapsed,
        "gpu_peak_memory_gb": peak_gb,
        "a1_shape": list(a1_pred.shape),
        "full_shape": list(full_pred.shape),
        "a1_outputs": a1_outputs,
        "full_outputs": full_outputs,
        "sensors": SENSOR_ORDER,
    }
    (sample_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True))
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--config", choices=sorted(CONFIGS), default="stage_a41_12h_warmup30_vdrop")
    parser.add_argument("--num-uuids", type=int, default=10)
    parser.add_argument("--uuid-shard-index", type=int, default=None)
    parser.add_argument("--uuid-shard-count", type=int, default=1)
    parser.add_argument("--a1-num-steps", type=int, default=20)
    parser.add_argument("--full-num-steps", type=int, default=30)
    parser.add_argument("--wait-for-checkpoint", action="store_true")
    parser.add_argument("--wait-timeout-sec", type=int, default=7200)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=20260428)
    args = parser.parse_args()

    if args.wait_for_checkpoint:
        wait_for_checkpoint(args.checkpoint_dir, args.wait_timeout_sec)
    elif not _checkpoint_ready(args.checkpoint_dir):
        raise FileNotFoundError(f"checkpoint is not ready: {args.checkpoint_dir}")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    dataset = _build_dataset(args.config, max_items=None)
    indices = select_evenly_spaced_indices(len(dataset), args.num_uuids)
    if args.uuid_shard_count <= 0:
        raise ValueError(f"expected uuid_shard_count > 0, got {args.uuid_shard_count}")
    if args.uuid_shard_index is not None:
        if args.uuid_shard_index < 0 or args.uuid_shard_index >= args.uuid_shard_count:
            raise ValueError(
                f"expected uuid_shard_index in [0, {args.uuid_shard_count}), got {args.uuid_shard_index}"
            )
        indices = [idx for pos, idx in enumerate(indices) if pos % args.uuid_shard_count == args.uuid_shard_index]
    if not indices:
        raise ValueError("no UUID indices selected for this shard")

    device = torch.device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    bundle = _load_bundle(args.checkpoint_dir, args.config, device)
    summaries = []
    for ordinal, dataset_idx in enumerate(indices):
        random.seed(args.seed + dataset_idx)
        sample = dataset[dataset_idx]
        summary = run_one_sample(
            sample,
            bundle,
            args.checkpoint_dir,
            args.output_dir,
            args.config,
            args.a1_num_steps,
            args.full_num_steps,
            device,
        )
        summary["dataset_idx"] = dataset_idx
        summary["ordinal"] = ordinal
        summaries.append(summary)
    summary_path = args.output_dir / f"summary_shard_{args.uuid_shard_index if args.uuid_shard_index is not None else 0}.json"
    summary_path.write_text(json.dumps(summaries, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
