from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

import torch

from ray_wan.inference.teacher_p61 import P61_GEOMETRY_MODES, inference_p61
from ray_wan.scripts.inference_p3_smoke import _jsonable, _load_one_sample, _make_comparison_grid, _write_mp4
from ray_wan.scripts.inference_p61_smoke import (
    CONFIGS,
    TARGET_VIEWS,
    _build_dataset,
    _front_pose_summary,
    _load_bundle,
    _resolve_checkpoint,
)


def _mean(values: list[float]) -> float:
    return float(sum(values) / max(1, len(values)))


def _percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    idx = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * q)))
    return float(ordered[idx])


def _flatten_block_metric(records: list[dict[str, Any]], key: str) -> list[float]:
    values: list[float] = []
    for record in records:
        for block in record.get("graph_blocks", []):
            if key in block:
                values.append(float(block[key]))
    return values


def _flatten_record_metric(records: list[dict[str, Any]], key: str) -> list[float]:
    return [float(record[key]) for record in records if key in record]


def _summarize_debug_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    graph_ratios = _flatten_block_metric(records, "graph_delta_to_target_ratio")
    graph_delta_norms = _flatten_block_metric(records, "graph_delta_norm")
    target_norms = _flatten_block_metric(records, "target_hidden_norm")
    g_sem = _flatten_block_metric(records, "g_sem_mean")
    g_dense = _flatten_block_metric(records, "g_dense_mean")
    return {
        "record_count": len(records),
        "graph_block_record_count": len(graph_ratios),
        "graph_delta_to_target_ratio_mean": _mean(graph_ratios),
        "graph_delta_to_target_ratio_p50": _percentile(graph_ratios, 0.50),
        "graph_delta_to_target_ratio_p99": _percentile(graph_ratios, 0.99),
        "graph_delta_to_target_ratio_max": max(graph_ratios) if graph_ratios else 0.0,
        "graph_delta_norm_mean": _mean(graph_delta_norms),
        "target_hidden_norm_mean": _mean(target_norms),
        "g_sem_mean": _mean(g_sem),
        "g_dense_mean": _mean(g_dense),
        "cond_emb_to_hidden_ratio_mean": _mean(_flatten_record_metric(records, "cond_emb_to_hidden_ratio")),
        "backbone_plucker_emb_norm_mean": _mean(_flatten_record_metric(records, "backbone_plucker_emb_norm")),
        "backbone_cam_emb_norm_mean": _mean(_flatten_record_metric(records, "backbone_cam_emb_norm")),
        "backbone_motion_emb_norm_mean": _mean(_flatten_record_metric(records, "backbone_motion_emb_norm")),
        "condition_plucker_emb_norm_mean": _mean(_flatten_record_metric(records, "condition_plucker_emb_norm")),
        "condition_cam_emb_norm_mean": _mean(_flatten_record_metric(records, "condition_cam_emb_norm")),
        "condition_dense_memory_norm_mean": _mean(_flatten_record_metric(records, "condition_dense_memory_norm")),
        "condition_semantic_memory_norm_mean": _mean(_flatten_record_metric(records, "condition_semantic_memory_norm")),
        "sigmas_seen": sorted({float(record["sigma"]) for record in records if "sigma" in record}, reverse=True),
    }


def _prediction_diff(reference: torch.Tensor, candidate: torch.Tensor) -> dict[str, Any]:
    diff = (candidate.detach().float().cpu() - reference.detach().float().cpu()).abs()
    per_view = diff.flatten(1).mean(dim=1)
    return {
        "mean_abs_rgb_diff": float(diff.mean().item()),
        "max_abs_rgb_diff": float(diff.max().item()),
        "per_target_view_mean_abs_rgb_diff": {
            str(view_id): float(per_view[idx].item()) for idx, view_id in enumerate(TARGET_VIEWS)
        },
    }


def _write_mode_outputs(
    mode_dir: Path,
    mode: str,
    front: torch.Tensor,
    gt_targets: torch.Tensor,
    pred: torch.Tensor,
    fps: int,
) -> dict[str, Any]:
    pred_tchw = pred.detach().cpu().permute(0, 2, 1, 3, 4).contiguous()
    outputs: dict[str, Any] = {"pred": {}}
    for local_idx, view_id in enumerate(TARGET_VIEWS):
        outputs["pred"][str(view_id)] = _write_mp4(mode_dir / f"pred_view_{view_id}.mp4", pred_tchw[local_idx], fps)
    outputs["comparison_grid"] = _write_mp4(
        mode_dir / "comparison_grid.mp4",
        _make_comparison_grid(front, gt_targets, pred_tchw, TARGET_VIEWS),
        fps,
    )
    outputs["mode"] = mode
    return outputs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", choices=sorted(CONFIGS), default="stage_a41_p61_vace_1p3b")
    parser.add_argument("--checkpoint-dir", type=Path, default=None)
    parser.add_argument("--checkpoint-root", type=Path, default=None)
    parser.add_argument("--min-checkpoint-step", type=int, default=0)
    parser.add_argument("--wait-timeout-sec", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--wan21-vace-dir", type=Path, default=None)
    parser.add_argument("--uuid", type=str, default=None)
    parser.add_argument("--num-steps", type=int, default=10)
    parser.add_argument("--start-sigma", type=float, default=1.0)
    parser.add_argument("--guide-scale", type=float, default=3.5)
    parser.add_argument("--shared-noise-alpha", type=float, default=0.5)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=20260430)
    parser.add_argument("--modes", nargs="+", choices=P61_GEOMETRY_MODES, default=list(P61_GEOMETRY_MODES))
    parser.add_argument("--overwrite", action="store_true")
    parser.set_defaults(vanilla_base=False, zero_shot_conditioning=False)
    return parser.parse_args()


def _prepare_output_dir(output_dir: Path, overwrite: bool) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = output_dir / "geometry_ablation_summary.json"
    if summary.exists() and not overwrite:
        raise FileExistsError(f"refusing to overwrite existing geometry ablation output: {summary}")
    if overwrite:
        for path in output_dir.glob("**/*"):
            if path.is_file() and path.suffix in {".json", ".mp4"}:
                path.unlink()


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    checkpoint_dir = _resolve_checkpoint(args)
    output_dir = args.output_dir
    _prepare_output_dir(output_dir, args.overwrite)
    device = torch.device(args.device)
    dataset = _build_dataset(args.config)
    dataset_idx, sample, motion = _load_one_sample(dataset, args.uuid)
    uuid = str(sample["uuid"])
    config = CONFIGS[args.config]
    bundle, load_info = _load_bundle(
        args.config,
        sample,
        device,
        args.wan21_vace_dir,
        checkpoint_dir,
        vanilla_base=False,
        zero_shot_conditioning=False,
    )
    if not hasattr(bundle.dit, "set_geometry_debug"):
        raise TypeError("P61 geometry ablation requires a DIT with set_geometry_debug")
    bundle.dit.set_geometry_debug(True)

    front = sample["rgb"][0]
    gt_targets = sample["rgb"][TARGET_VIEWS]
    K_all = sample["K"].to(device=device)
    E_all = sample["E"].to(device=device)
    T_anchor_front = sample["T_anchor_front"].to(device=device)
    fps = config.data.target_fps
    root_outputs = {
        "front_input": _write_mp4(output_dir / "front_input.mp4", front, fps),
        "gt": {},
    }
    for local_idx, view_id in enumerate(TARGET_VIEWS):
        root_outputs["gt"][str(view_id)] = _write_mp4(output_dir / f"gt_view_{view_id}.mp4", gt_targets[local_idx], fps)

    (output_dir / "config_used.json").write_text(
        json.dumps(
            {
                "args": _jsonable(vars(args)),
                "resolved_checkpoint_dir": str(checkpoint_dir) if checkpoint_dir is not None else None,
                "config_name": args.config,
                "config": _jsonable(config),
                "selected_dataset_idx": dataset_idx,
                "selected_uuid": uuid,
                "target_views": TARGET_VIEWS,
            },
            indent=2,
            sort_keys=True,
        )
    )

    predictions: dict[str, torch.Tensor] = {}
    mode_summaries: dict[str, Any] = {}
    for mode in args.modes:
        mode_dir = output_dir / mode
        mode_dir.mkdir(parents=True, exist_ok=True)
        bundle.dit.clear_geometry_debug_records()
        generator = torch.Generator(device=device).manual_seed(args.seed)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        started = time.time()
        pred = inference_p61(
            front.to(device),
            K_all,
            E_all,
            T_anchor_front,
            uuid,
            bundle,
            num_steps=args.num_steps,
            guide_scale=args.guide_scale,
            start_sigma=args.start_sigma,
            shared_noise_alpha=args.shared_noise_alpha,
            generator=generator,
            geometry_mode=mode,
        )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed_sec = time.time() - started
        peak_gb = torch.cuda.max_memory_allocated(device) / 1024**3 if device.type == "cuda" else 0.0
        pred_cpu = pred.detach().cpu()
        predictions[mode] = pred_cpu
        records = list(bundle.dit.geometry_debug_records)
        (mode_dir / "geometry_debug_records.json").write_text(json.dumps(_jsonable(records), indent=2, sort_keys=True))
        outputs = _write_mode_outputs(mode_dir, mode, front, gt_targets, pred_cpu, fps)
        mode_summaries[mode] = {
            "mode": mode,
            "elapsed_sec": elapsed_sec,
            "gpu_peak_memory_gb": peak_gb,
            "condition_preserved": bundle.last_condition_preserved,
            "pred_shape": list(pred_cpu.shape),
            "debug_summary": _summarize_debug_records(records),
            "outputs": outputs,
        }

    reference_mode = "correct" if "correct" in predictions else args.modes[0]
    reference = predictions[reference_mode]
    for mode, pred in predictions.items():
        mode_summaries[mode]["diff_vs_reference"] = _prediction_diff(reference, pred)

    summary = {
        "uuid": uuid,
        "dataset_idx": dataset_idx,
        "checkpoint_dir": str(checkpoint_dir) if checkpoint_dir is not None else None,
        "config": args.config,
        "target_views": TARGET_VIEWS,
        "training_family": "p61_vace_geometry_ablation",
        "reference_mode": reference_mode,
        "modes": list(args.modes),
        "num_steps": args.num_steps,
        "start_sigma": args.start_sigma,
        "guide_scale": args.guide_scale,
        "shared_noise_alpha": args.shared_noise_alpha,
        "front_motion_score": motion,
        "root_outputs": root_outputs,
        "load_info": load_info,
        "mode_summaries": mode_summaries,
    }
    summary.update(_front_pose_summary(sample["T_anchor_front"]))
    (output_dir / "geometry_ablation_summary.json").write_text(json.dumps(_jsonable(summary), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
