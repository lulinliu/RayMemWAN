from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

import torch

from ray_wan.inference.teacher_p61 import P61_GEOMETRY_MODES
from ray_wan.inference.teacher_p62 import inference_p62
from ray_wan.scripts.inference_p3_smoke import _jsonable, _load_one_sample, _make_comparison_grid, _write_mp4
from ray_wan.scripts.inference_p61_geometry_ablation import (
    _prediction_diff,
    _prepare_output_dir,
    _summarize_debug_records,
)
from ray_wan.scripts.inference_p62_smoke import (
    CONFIGS,
    TARGET_VIEWS,
    _build_dataset,
    _front_pose_summary,
    _load_bundle,
    _resolve_checkpoint,
)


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
    parser.add_argument("--config", choices=sorted(CONFIGS), default="stage_a41_p62_vace_1p3b")
    parser.add_argument("--checkpoint-dir", type=Path, default=None)
    parser.add_argument("--checkpoint-root", type=Path, default=None)
    parser.add_argument("--min-checkpoint-step", type=int, default=0)
    parser.add_argument("--wait-timeout-sec", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--wan21-vace-dir", type=Path, default=None)
    parser.add_argument("--uuid", type=str, default=None)
    parser.add_argument("--num-steps", type=int, default=40)
    parser.add_argument("--start-sigma", type=float, default=1.0)
    parser.add_argument("--guide-scale", type=float, default=3.5)
    parser.add_argument("--shared-noise-alpha", type=float, default=0.5)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=20260430)
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=P61_GEOMETRY_MODES,
        default=["correct", "zero_geometry", "front_geometry", "swap_rear_cross_left"],
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.set_defaults(vanilla_base=False)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    checkpoint_dir = _resolve_checkpoint(args)
    output_dir = args.output_dir
    _prepare_output_dir(output_dir, args.overwrite)
    device = torch.device(args.device)
    dataset = _build_dataset(args.config.replace("p62", "p61"))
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
    )
    if not hasattr(bundle.dit, "set_geometry_debug"):
        raise TypeError("P62 geometry ablation requires a DIT with set_geometry_debug")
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
        pred = inference_p62(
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
        "training_family": "p62_vace_geometry_ablation",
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
