from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from ray_wan.configs.stage_a41_p4 import STAGE_A41_P4_CONFIG
from ray_wan.data.multiview_dataset import _sample_clip_start, _target_timestamps
from ray_wan.data.rig_parquet import (
    SENSOR_ORDER,
    build_6cam_metadata,
    discover_uuid_dirs,
    filter_uuid_dirs,
    load_uuid_allowlist,
    read_timestamps,
    validate_6cam_metadata,
)
from ray_wan.data.transforms import compute_T_anchor_front_for_clip, quat_xyz_to_se3, se3_log_rotation_angle


def _percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))


def _validate_pose(T_anchor_front: torch.Tensor) -> tuple[bool, dict[str, float]]:
    identity = torch.eye(4, dtype=T_anchor_front.dtype)
    anchor_residual = float(torch.linalg.vector_norm(T_anchor_front[0] - identity).item())
    R = T_anchor_front[:, :3, :3]
    eye3 = torch.eye(3, dtype=T_anchor_front.dtype).view(1, 3, 3)
    ortho = torch.linalg.vector_norm(R.transpose(-1, -2) @ R - eye3, dim=(-2, -1))
    ortho_max = float(ortho.max().item())
    bottom = T_anchor_front[:, 3]
    expected_bottom = torch.tensor([0.0, 0.0, 0.0, 1.0], dtype=T_anchor_front.dtype).view(1, 4)
    bottom_max = float(torch.linalg.vector_norm(bottom - expected_bottom, dim=-1).max().item())
    finite = bool(torch.isfinite(T_anchor_front).all().item())
    valid = bool(finite and anchor_residual < 1e-5 and ortho_max < 1e-4 and bottom_max < 1e-5)
    return valid, {
        "anchor_identity_residual": anchor_residual,
        "rotation_orthogonality_residual": ortho_max,
        "bottom_row_residual": bottom_max,
    }


def inspect_front_pose_health(args: argparse.Namespace) -> tuple[dict[str, Any], int]:
    config = STAGE_A41_P4_CONFIG
    data_root = args.data_root or config.data.data_root
    allowlist = load_uuid_allowlist(config.data.uuid_allowlist_json)
    uuid_dirs = filter_uuid_dirs(discover_uuid_dirs(data_root), allowlist, args.max_uuids)
    random.seed(args.seed)

    invalid: list[str] = []
    anchor_residuals: list[float] = []
    ortho_residuals: list[float] = []
    translation_norms: list[float] = []
    rotation_angles: list[float] = []
    jumps: list[float] = []
    per_clip_rotation_max: list[float] = []

    for uuid_dir in uuid_dirs:
        try:
            metadata = build_6cam_metadata(
                uuid_dir,
                use_undistorted_simplecalib=config.data.use_undistorted_simplecalib,
                use_offline_extrinsics=config.data.use_offline_extrinsics,
            )
            validate_6cam_metadata(metadata)
            front_ts = read_timestamps(metadata.camera_timestamp_paths[SENSOR_ORDER[0]])
            clip_start = _sample_clip_start(
                len(front_ts),
                config.data.clip_length,
                config.data.target_fps,
                config.data.clip_anchor_seconds,
                config.data.clip_jitter_seconds,
            )
            target_ts = _target_timestamps(front_ts, clip_start, config.data.clip_length, config.data.target_fps)
            E = quat_xyz_to_se3(pd.read_parquet(metadata.extrinsics_path))
            T_anchor_front = compute_T_anchor_front_for_clip(
                metadata.uuid_dir,
                target_ts,
                E,
                t_lat=(config.data.clip_length - 1) // 4 + 1,
                vae_temporal_stride=4,
            )
            valid, stats = _validate_pose(T_anchor_front)
            if not valid:
                invalid.append(metadata.uuid)
            anchor_residuals.append(stats["anchor_identity_residual"])
            ortho_residuals.append(stats["rotation_orthogonality_residual"])
            trans = T_anchor_front[:, :3, 3].norm(dim=-1)
            angles = se3_log_rotation_angle(T_anchor_front)
            jump = (T_anchor_front[1:, :3, 3] - T_anchor_front[:-1, :3, 3]).norm(dim=-1)
            translation_norms.extend(float(item) for item in trans.tolist())
            rotation_angles.extend(float(item) for item in angles.tolist())
            jumps.extend(float(item) for item in jump.tolist())
            per_clip_rotation_max.append(float(angles.max().item()))
        except Exception:
            invalid.append(uuid_dir.name)

    threshold = _percentile(per_clip_rotation_max, 50.0)
    high_curvature_clip_count = sum(1 for value in per_clip_rotation_max if value >= threshold) if per_clip_rotation_max else 0
    low_curvature_clip_count = len(per_clip_rotation_max) - high_curvature_clip_count
    report = {
        "total_uuids_scanned": len(uuid_dirs),
        "uuids_with_valid_T_anchor_front": len(uuid_dirs) - len(invalid),
        "uuids_with_invalid_T_anchor_front": invalid,
        "front_pose_metrics": {
            "anchor_identity_residual_max": max(anchor_residuals) if anchor_residuals else 0.0,
            "rotation_orthogonality_residual_max": max(ortho_residuals) if ortho_residuals else 0.0,
            "front_translation_norm_p50_meters": _percentile(translation_norms, 50.0),
            "front_translation_norm_p99_meters": _percentile(translation_norms, 99.0),
            "front_rotation_angle_p50_radians": _percentile(rotation_angles, 50.0),
            "front_rotation_angle_p99_radians": _percentile(rotation_angles, 99.0),
            "front_pose_frame_to_frame_jump_p99_meters": _percentile(jumps, 99.0),
        },
        "recommended_PLUCKER_MOMENT_SCALE": 25.0,
        "front_pose_curvature_stratification": {
            "high_curvature_clip_count": high_curvature_clip_count,
            "low_curvature_clip_count": low_curvature_clip_count,
        },
    }
    metrics = report["front_pose_metrics"]
    exit_code = 0
    if invalid:
        exit_code = 1
    if metrics["anchor_identity_residual_max"] >= 1e-5:
        exit_code = 1
    if metrics["rotation_orthogonality_residual_max"] >= 1e-4:
        exit_code = 1
    if metrics["front_translation_norm_p99_meters"] >= 100.0:
        exit_code = 1
    if metrics["front_pose_frame_to_frame_jump_p99_meters"] >= 5.0:
        exit_code = 1
    return report, exit_code


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--max-uuids", type=int, default=None)
    parser.add_argument("--seed", type=int, default=20260429)
    parser.add_argument("--output", type=Path, default=Path("front_pose_health_p4.json"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report, exit_code = inspect_front_pose_health(args)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
