#!/usr/bin/env python3
"""Run pose → windows → temporal model → gate on a single new video.

This is the inference counterpart of build_dataset.py. It does not require a
train/test split and produces no ground-truth metrics; it exports observable
class distribution and coverage only.

Usage:
    python scripts/predict_video.py --video data/raw/class_1.mp4 \
        --checkpoint models/checkpoints/<experiment>.pt \
        --out-dir reports/inference/class_1
"""

from __future__ import annotations

import argparse
import logging
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.assign_zones import assign as assign_zones_df
from scripts.assign_zones import load_grid
from src.contracts.labels import (
    CANONICAL_TRAINING_LABELS,
    INDEX_TO_LABEL,
    UNCERTAIN_LABEL,
)
from src.models.factory import model_from_checkpoint
from src.models.reviewed_ensemble import ENSEMBLE_MODES, ReviewedEnsemblePredictor
from src.pose.extractor import extract_poses_from_video
from src.pose.visualization import render_pose_overlay_video
from src.preprocessing.cleaner import clean_and_normalize_poses
from src.preprocessing.windows import build_track_windows
from src.reporting.exporter import export_bundle
from src.reporting.bias_analysis import analyze_positions
from src.uncertainty.gate import UncertaintyThresholds, explain_uncertainty_gate

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("predict_video")


def predict_dataframe(
    poses: pd.DataFrame,
    model: Any,
    *,
    input_size: int,
    thresholds: UncertaintyThresholds,
    quality_thresholds: Dict[str, float],
    sample_fps: float = 10.0,
    window_seconds: float = 4.0,
    stride_seconds: float = 2.0,
    batch_size: int = 128,
    temperature: float = 1.0,
) -> pd.DataFrame:
    """Build windows per track, run the model, apply the uncertainty gate."""
    records: List[Dict[str, Any]] = []
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    tensors: List[np.ndarray] = []
    include_mask = input_size == 94

    for (session_id, camera_id, track_id), group in poses.groupby(["session_id", "camera_id", "track_id"]):
        win_records, win_tensors = build_track_windows(
            track_df=group,
            window_seconds=window_seconds,
            stride_seconds=stride_seconds,
            sample_fps=sample_fps,
            split="inference",
            include_mask=include_mask,
            quality_thresholds=quality_thresholds,
        )
        if win_records:
            records.extend(win_records)
            tensors.append(win_tensors)

    if not records:
        raise ValueError(
            "No window could be built. Track may be shorter than the window "
            f"({window_seconds}s) or no person was detected."
        )

    X = np.concatenate(tensors, axis=0)
    if X.shape[-1] != input_size:
        raise ValueError(
            f"Feature dimension {X.shape[-1]} does not match checkpoint input_size {input_size}."
        )

    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if isinstance(model, ReviewedEnsemblePredictor):
        probs = model.probabilities(X)
    else:
        model.eval()
        device = next(model.parameters()).device
        with torch.no_grad():
            probs = np.concatenate([
                torch.softmax(model(torch.from_numpy(X[i:i + batch_size]).float().to(device)) / temperature, dim=-1).cpu().numpy()
                for i in range(0, len(X), batch_size)
            ])
        with torch.no_grad():
            probs = np.concatenate([
                torch.softmax(model(torch.from_numpy(X[i:i + batch_size]).float().to(device)) / temperature, dim=-1).cpu().numpy()
                for i in range(0, len(X), batch_size)
            ])

    rows: List[Dict[str, Any]] = []
    for i, record in enumerate(records):
        pred_idx = int(np.argmax(probs[i]))
        gated, reason = explain_uncertainty_gate(
            probs[i],
            visible_ratio=float(record["mean_visible_ratio"]),
            mean_keypoint_confidence=float(record["mean_pose_confidence"]),
            upper_body_visible_ratio=record.get("mean_upper_body_visible_ratio"),
            thresholds=thresholds,
            class_labels=CANONICAL_TRAINING_LABELS,
        )
        rows.append(
            {
                "window_id": record["window_id"],
                "session_id": record["session_id"],
                "camera_id": record["camera_id"],
                "track_id": record["track_id"],
                "t_start_ms": record["t_start_ms"],
                "t_end_ms": record["t_end_ms"],
                "class_phase": record.get("class_phase"),
                "zone_id": record.get("zone_id"),
                "true_label": None,
                "pred_label": INDEX_TO_LABEL[pred_idx],
                "gated_label": gated,
                "p_max": round(float(probs[i][pred_idx]), 6),
                "gate_reason": reason,
                "label_source": None,
                "mean_visible_ratio": record["mean_visible_ratio"],
                "mean_upper_body_visible_ratio": record.get("mean_upper_body_visible_ratio"),
                "mean_pose_confidence": record["mean_pose_confidence"],
                "quality_state": record["quality_state"],
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the full inference flow on a video or pose dataset.")
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--video", help="Path to input video")
    inputs.add_argument("--poses", help="Path to existing extracted poses.csv")
    model_src = parser.add_mutually_exclusive_group(required=True)
    model_src.add_argument("--checkpoint", help="Path to trained PyTorch .pt checkpoint")
    model_src.add_argument("--ensemble", choices=ENSEMBLE_MODES, help="Use integrated frozen ensemble predictor")
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--session-id", default=None)
    parser.add_argument("--config", default="configs/baseline.yaml")
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--no-zone", action="store_true")
    parser.add_argument("--zone-config", default="configs/zones/grid_3x3.yaml")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--min-probability", type=float, default=None, help="Override uncertainty gate min_probability")
    parser.add_argument("--skip-preview", action="store_true", help="Skip head-blurred preview; never export an unblurred preview implicitly.")
    args = parser.parse_args()

    video = Path(args.video) if args.video else None
    checkpoint_path = Path(args.checkpoint) if args.checkpoint else None
    if video and not video.is_file():
        raise FileNotFoundError(f"Video not found: {video}")
    if args.poses and not Path(args.poses).is_file():
        raise FileNotFoundError(f"Poses file not found: {args.poses}")
    if checkpoint_path and not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    session_id = args.session_id or (video.stem if video else Path(args.poses).stem)
    out_dir = Path(args.out_dir) if args.out_dir else Path("reports/inference") / session_id
    started = time.perf_counter()

    with open(args.config, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}
    qg = cfg.get("quality_gate", {})
    unc = cfg.get("uncertainty", {})
    if args.ensemble:
        temperature = 1.0
        default_min_prob = 0.0
        min_prob = float(args.min_probability if args.min_probability is not None else default_min_prob)
        if not qg.get("allow_upper_body_visibility"):
            qg = {**qg, "allow_upper_body_visibility": True}
    else:
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        calibration = checkpoint.get("calibration") or {}
        temperature = float(calibration.get("temperature", 1.0))
        min_prob = float(args.min_probability if args.min_probability is not None else
                         calibration.get("min_probability", unc.get("min_probability", 0.60)))
    thresholds = UncertaintyThresholds(
        min_visible_ratio=float(qg.get("min_visible_ratio", 0.60)),
        min_mean_keypoint_confidence=float(qg.get("min_mean_keypoint_confidence", 0.30)),
        min_probability=min_prob,
        upper_body_min_visible_ratio=float(qg.get("upper_body_min_visible_ratio", 0.72))
        if qg.get("allow_upper_body_visibility") else None,
    )

    if video is not None:
        logger.info("Extracting pose for %s ...", video)
        poses, meta = extract_poses_from_video(
            video_path=video,
            session_id=session_id,
            track=True,
            max_frames=args.max_frames,
            device=args.device,
            config_path=args.config,
        )
    else:
        logger.info("Loading pre-extracted poses from %s ...", args.poses)
        poses = pd.read_csv(args.poses)
        args.skip_preview = True
        meta = {
            "sample_fps": float(cfg.get("video", {}).get("sample_fps", 10.0)),
            "sampled_frames": int(len(poses[["session_id", "camera_id", "frame_idx"]].drop_duplicates())),
            "raw_frames": None,
            "pose_model": "pre_extracted_poses",
            "confidence_threshold": float(qg.get("min_mean_keypoint_confidence", 0.30)),
            "total_detections": int(len(poses)),
        }
    if poses.empty:
        raise ValueError("No pose detections; cannot infer.")

    if not args.no_zone:
        zone_cfg_path = Path(args.zone_config)
        if zone_cfg_path.is_file():
            poses = assign_zones_df(poses, load_grid(zone_cfg_path))

    raw_poses = poses.copy()
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_poses.to_csv(out_dir / "poses.csv", index=False)
    tracking = cfg.get("tracking", {})
    poses = pd.concat([
        clean_and_normalize_poses(group, min_track_seconds=float(tracking.get("min_track_seconds", 2.0)),
                                  merge_max_gap_seconds=tracking.get("merge_max_gap_seconds"))
        for _, group in poses.groupby(["session_id", "camera_id"], sort=False)
    ], ignore_index=True)

    if args.ensemble:
        model = ReviewedEnsemblePredictor(mode=args.ensemble)
        input_size = 94
        model_label = args.ensemble
        temporal_device = "cpu"
    else:
        model = model_from_checkpoint(checkpoint)
        model.to(torch.device(args.device or "cpu"))
        input_size = int(checkpoint.get("input_size", 77))
        model_label = checkpoint_path.stem
        temporal_device = str(next(model.parameters()).device)

    predictions = predict_dataframe(
        poses,
        model,
        input_size=input_size,
        thresholds=thresholds,
        quality_thresholds=qg,
        sample_fps=float(meta["sample_fps"]),
        window_seconds=float(cfg.get("sequence", {}).get("window_seconds", 4.0)),
        stride_seconds=float(cfg.get("sequence", {}).get("stride_seconds", 2.0)),
        batch_size=args.batch_size,
        temperature=temperature,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    pred_path = out_dir / "predictions.csv"
    predictions.to_csv(pred_path, index=False)
    positions, position_report = analyze_positions(predictions)
    positions.to_csv(out_dir / "position_metrics.csv", index=False)
    (out_dir / "position_report.json").write_text(json.dumps(position_report, indent=2, allow_nan=False), encoding="utf-8")
    preview_path = None
    if not args.skip_preview and video is not None:
        preview_path = out_dir / "head_blurred_preview.mp4"
        render_pose_overlay_video(video_path=video, output_path=preview_path, poses_df=raw_poses,
                                  sample_fps=float(meta["sample_fps"]), blur_face=True,
                                  conf_threshold=float(meta["confidence_threshold"]), max_frames=args.max_frames,
                                  pipeline_label=f"{meta['pose_model']} + {meta.get('tracker', 'tracking')}", session_title=session_id)

    paths = export_bundle(
        predictions,
        out_dir / "export",
        experiment_id=model_label,
        metric_scope="inference_no_ground_truth",
        anonymize=bool(cfg.get("reporting", {}).get("anonymize", True)),
    )
    elapsed = time.perf_counter() - started
    video_seconds = float(meta["sampled_frames"]) / max(float(meta["sample_fps"]), 1e-9)
    inference_meta = {
        "video": str(video) if video else None,
        "session_id": session_id,
        "checkpoint": str(checkpoint_path) if checkpoint_path else f"ensemble_{args.ensemble}",
        "ensemble": args.ensemble,
        "sampled_frames": int(meta["sampled_frames"]),
        "raw_frames": meta["raw_frames"],
        "sample_fps": float(meta["sample_fps"]),
        "resolution": meta.get("resolution"),
        "pose_model": meta.get("pose_model"),
        "imgsz": meta.get("imgsz"),
        "tracker": meta.get("tracker"),
        "config": str(Path(args.config).resolve()),
        "temporal_device": temporal_device,
        "temperature": temperature,
        "min_probability": min_prob,
        "preview": str(preview_path) if preview_path else None,
        "poses": str(out_dir / "poses.csv"),
        "privacy_mode": "head_blur_detected_people_requires_visual_review" if preview_path else "no_preview",
        "ground_truth_metrics_available": False,
        "detections": int(meta["total_detections"]),
        "windows": int(len(predictions)),
        "accepted": int((predictions["gated_label"] != UNCERTAIN_LABEL).sum()),
        "uncertain": int((predictions["gated_label"] == UNCERTAIN_LABEL).sum()),
        "elapsed_s": round(elapsed, 3),
        "end_to_end_fps": round(float(meta["sampled_frames"]) / max(elapsed, 1e-9), 2),
        "seconds_per_video_minute": round(elapsed / max(video_seconds / 60.0, 1e-9), 2),
    }
    (out_dir / "inference_meta.json").write_text(
        json.dumps(inference_meta, indent=2), encoding="utf-8"
    )

    logger.info("Input: %s | frames sampled: %s", (video or Path(args.poses)).name, meta["sampled_frames"])
    logger.info(
        "Windows: %d | accepted: %d | uncertain: %d",
        len(predictions),
        int((predictions["gated_label"] != UNCERTAIN_LABEL).sum()),
        int((predictions["gated_label"] == UNCERTAIN_LABEL).sum()),
    )
    logger.info(
        "End-to-end: %.2f FPS | %.2f s per video minute | elapsed %.1fs",
        inference_meta["end_to_end_fps"],
        inference_meta["seconds_per_video_minute"],
        elapsed,
    )
    for name, path in paths.items():
        logger.info("%s: %s", name, path)


if __name__ == "__main__":
    main()
