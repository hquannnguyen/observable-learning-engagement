"""Frozen ensemble predictors integrated from the reviewed lecture benchmarks.

Supports three validated 94-dim (posefeat-v2) ensemble modes stored under
``models/ensembles/reviewed_v2/``:
- ``reviewed_pose_classwise_v2``: Classwise blend (Test Macro-F1=0.5430, Acc=60.58% on 3,369 windows)
- ``blend_full50_reviewed_high_low``: Base blend + reviewed HIGH/LOW pair refinement (Macro-F1=0.5177)
- ``blend_full50``: Calibrated Logistic Regression + TCN 50/50 blend (Macro-F1=0.4914)
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Callable, Dict, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import torch
import yaml
from torch import nn

from src.models.tcn import ParticipationTCN
from src.pose.extractor import extract_poses_from_video
from src.preprocessing.cleaner import clean_and_normalize_poses
from src.preprocessing.windows import build_track_windows
from src.uncertainty.gate import UncertaintyThresholds, explain_uncertainty_gate

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ENSEMBLE_DIR = ROOT / "models" / "ensembles" / "reviewed_v2"
DEFAULT_POSE_CONFIG = ROOT / "configs" / "experiments" / "yolo11_feat94_weak_v02_rules.yaml"

CODES = ("HIGH", "MODERATE", "LOW")
LABELS = tuple(f"{code}_OBSERVED_PARTICIPATION" for code in CODES)

BLEND_FULL50 = "blend_full50"
REVIEWED_HIGH_LOW = "blend_full50_reviewed_high_low"
REVIEWED_CLASSWISE_V2 = "reviewed_pose_classwise_v2"

ENSEMBLE_MODES = (
    REVIEWED_CLASSWISE_V2,
    REVIEWED_HIGH_LOW,
    BLEND_FULL50,
)

ASSET_SHA256 = {
    "linear_aggregate.joblib": "cb605a71107bb980349ebbfa720af00badb5dcc9ea6ede79a765a0f7d0bfeada",
    "tcn_expanded_astra.pt": "57242ab5d616fbe76913e8c3d9582eb049fa32ff616766d97a869cfd415b89c0",
    "pair_trees.joblib": "ddfa75faaa987a61eb261d29a4981255c54004f06863a4fd05615c9c7d814b9c",
    "pose_visual_trees.joblib": "848b4bcce29ac1042702407514d45302c10658699bf38c1c5a83d3c0c59e1cdc",
    "source_model.pt": "1b734de6b2d997dea57438bb3113dedd51620b49d964c18d3ee3c8e906e43dfd",
}


def pose_quarter_summary(x: np.ndarray) -> np.ndarray:
    """Summarize 40-step sequences into 4 temporal quarter means + clipped std."""
    quarters = x.reshape(len(x), 4, 10, 94).mean(axis=2).reshape(len(x), -1)
    return np.column_stack([quarters, np.clip(x, -12, 12).std(axis=1)])


def pose_stats(x: np.ndarray) -> np.ndarray:
    """Compute quantile, kinematic, and visibility statistics over [N, 40, 94]."""
    x = np.clip(x, -12, 12)
    p = x[:, :, :34].reshape(len(x), 40, 17, 2)
    valid = x[:, :, 77:] > 0.5
    shoulder = (p[:, :, 5] + p[:, :, 6]) / 2
    wrist = (p[:, :, 9] + p[:, :, 10]) / 2
    hips = (p[:, :, 11] + p[:, :, 12]) / 2
    diff = np.stack(
        [
            p[:, :, 0] - shoulder,
            wrist - shoulder,
            hips - shoulder,
            p[:, :, 9] - p[:, :, 10],
            p[:, :, 5] - p[:, :, 6],
            p[:, :, 7] - p[:, :, 9],
            p[:, :, 8] - p[:, :, 10],
        ],
        axis=2,
    ).reshape(len(x), 40, -1)
    q = np.quantile(np.concatenate([x[:, :, :34], x[:, :, 68:77], diff], axis=2), [0.1, 0.5, 0.9], axis=1)
    speeds = np.linalg.norm(x[:, :, 34:68].reshape(len(x), 40, 17, 2), axis=3)
    motion = speeds.mean(axis=1)
    clips = np.stack([np.abs(np.diff(diff[:, j : j + 10], axis=1)).mean(axis=1) for j in [0, 10, 20, 30]], axis=1)
    return np.column_stack(
        [pose_quarter_summary(x), q.transpose(1, 0, 2).reshape(len(x), -1), motion, clips.reshape(len(x), -1), valid.mean(1)]
    ).astype(np.float32)


class TwoSourceNet(nn.Module):
    """Dual-head MLP combining reviewed human and AI-consensus supervision."""

    def __init__(self, n_features: int) -> None:
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(n_features, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.30),
            nn.Linear(128, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(0.22),
        )
        self.heads = nn.ModuleList([nn.Linear(64, 3), nn.Linear(64, 3)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.trunk(x)
        return torch.stack([h(z) for h in self.heads], dim=1)


def _verified_asset(name: str, asset_dir: Path = DEFAULT_ENSEMBLE_DIR) -> Path:
    path = asset_dir / name
    if not path.is_file():
        raise FileNotFoundError(f"Thiếu tệp mô hình ensemble: {path}")
    expected = ASSET_SHA256.get(name)
    if expected:
        with path.open("rb") as fh:
            actual = hashlib.file_digest(fh, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"Tệp mô hình khác checksum chuẩn đã chốt: {name}")
    return path


class ReviewedEnsemblePredictor:
    """Runs one of the three verified 94-dim ensemble pipelines."""

    def __init__(self, mode: str = REVIEWED_CLASSWISE_V2, asset_dir: Path = DEFAULT_ENSEMBLE_DIR) -> None:
        if mode not in ENSEMBLE_MODES:
            raise ValueError(f"Unknown ensemble mode {mode!r}; expected one of {ENSEMBLE_MODES}")
        self.mode = mode
        self.asset_dir = Path(asset_dir)

        self.linear = joblib.load(_verified_asset("linear_aggregate.joblib", self.asset_dir))
        checkpoint = torch.load(
            _verified_asset("tcn_expanded_astra.pt", self.asset_dir),
            map_location="cpu",
            weights_only=True,
        )
        if checkpoint.get("arch") != "tcn" or not np.array_equal(self.linear.classes_, np.arange(3)):
            raise ValueError("Kiến trúc hoặc thứ tự lớp của checkpoint TCN/Logistic không khớp.")
        self.tcn = ParticipationTCN(**checkpoint["model_kwargs"])
        self.tcn.load_state_dict(checkpoint["model_state_dict"])
        self.tcn.eval()
        self.mean = checkpoint["mean"]
        self.scale = checkpoint["scale"]
        self.clip = checkpoint["clip"]

        self.pair = None
        if mode in (REVIEWED_HIGH_LOW, REVIEWED_CLASSWISE_V2):
            self.pair = joblib.load(_verified_asset("pair_trees.joblib", self.asset_dir))
            if not np.array_equal(self.pair.classes_, [0, 2]):
                raise ValueError("Thứ tự lớp của checkpoint Cao–Thấp (pair_trees) không khớp.")

        self.visual_trees = None
        self.source_model = None
        if mode == REVIEWED_CLASSWISE_V2:
            self.visual_trees = joblib.load(_verified_asset("pose_visual_trees.joblib", self.asset_dir))
            learned = torch.load(
                _verified_asset("source_model.pt", self.asset_dir),
                map_location="cpu",
                weights_only=True,
            )
            if not np.array_equal(self.visual_trees.classes_, np.arange(3)):
                raise ValueError("Thứ tự lớp của mô hình pose_visual_trees không khớp.")
            self.source_model = TwoSourceNet(learned["n"])
            self.source_model.load_state_dict(learned["weights"])
            self.source_model.eval()
            self.source_mean = learned["mean"]
            self.source_sd = learned["sd"]
            self.source_weight = learned["source_weight"]
            self.source_fraction = learned["candidate_fraction"]

    def probabilities(self, features: np.ndarray) -> np.ndarray:
        """Predict canonical 3-class probabilities [HIGH, MODERATE, LOW] for [N, 40, 94]."""
        if features.ndim != 3 or features.shape[1:] != (40, 94) or not np.isfinite(features).all():
            raise ValueError("Dữ liệu đầu vào ensemble cần dạng [N, 40, 94] và hoàn toàn hữu hạn.")

        linear_features = pose_quarter_summary(features)
        logits = np.log(np.clip(self.linear.predict_proba(linear_features), 1e-9, 1.0))
        logits += np.array([0.35, 0.0, -0.35])
        linear = np.exp(logits - logits.max(axis=1, keepdims=True))
        linear /= linear.sum(axis=1, keepdims=True)

        with torch.inference_mode():
            normalized = (torch.from_numpy(features) - self.mean) / self.scale
            normalized = normalized.clamp(-self.clip, self.clip)
            temporal = torch.cat([self.tcn(part).softmax(1) for part in normalized.split(256)]).numpy()

        blended = 0.5 * (linear + temporal)
        if self.pair is not None:
            pair = self.pair.predict_proba(linear_features)
            mass = blended[:, 0] + blended[:, 2]
            blended[:, 0] = 0.85 * blended[:, 0] + 0.15 * mass * pair[:, 0]
            blended[:, 2] = 0.85 * blended[:, 2] + 0.15 * mass * pair[:, 1]

        if self.mode == REVIEWED_CLASSWISE_V2:
            return self._enhanced_probabilities(features, blended)
        return blended

    def _enhanced_probabilities(self, features: np.ndarray, base: np.ndarray) -> np.ndarray:
        z = pose_stats(features)
        with torch.inference_mode():
            x = ((torch.from_numpy(z) - self.source_mean) / self.source_sd).clamp(-8, 8)
            heads = torch.cat([self.source_model(batch).softmax(2) for batch in x.split(512)]).numpy()
        source_score = (1 - self.source_weight) * heads[:, 0] + self.source_weight * heads[:, 1]
        source = (1 - self.source_fraction) * base + self.source_fraction * source_score
        visual = 0.25 * base + 0.75 * self.visual_trees.predict_proba(z)
        previous_accuracy = 0.25 * visual + 0.75 * source
        weights = np.array([0.80, 0.25, 0.25])
        combined = base * weights + previous_accuracy * (1 - weights)
        return combined / combined.sum(axis=1, keepdims=True)


def analyze_video_with_ensemble(
    video: Path,
    stage: Callable[[str], None] = print,
    *,
    mode: str = REVIEWED_CLASSWISE_V2,
    max_frames: Optional[int] = None,
    config_path: Path = DEFAULT_POSE_CONFIG,
    pose_model: Optional[Path] = None,
    min_probability: float = 0.0,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Run full video -> YOLO11m-Pose + ByteTrack -> windows -> ensemble -> gate."""
    pose_weights = Path(pose_model) if pose_model else (ROOT / "yolo11m-pose.pt")
    if not pose_weights.is_file():
        pose_weights = ROOT / "yolov8n-pose.pt"
    if not pose_weights.is_file():
        raise FileNotFoundError(f"Thiếu trọng số pose trong {ROOT}")

    stage("Đang nạp tổ hợp mô hình đã chốt…")
    predictor = ReviewedEnsemblePredictor(mode=mode)
    config = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(min(torch.get_num_threads(), 4))

    stage(f"Đang trích điểm khớp và theo dõi người ({device.upper()})…")
    raw, meta = extract_poses_from_video(
        video_path=Path(video),
        session_id=Path(video).stem,
        config_path=config_path,
        model_name=str(pose_weights),
        track=True,
        device=device,
        max_frames=max_frames,
    )
    if raw.empty:
        raise ValueError("Video không có phát hiện người đủ rõ để trích pose.")

    stage("Đang tạo cửa sổ 4 giây và phân loại mức tham gia…")
    quality = {**config["quality_gate"], "allow_upper_body_visibility": True}
    sequence = config["sequence"]
    cleaned = clean_and_normalize_poses(raw, min_track_seconds=float(config["tracking"]["min_track_seconds"]))
    records, tensors = [], []
    for _, group in cleaned.groupby(["session_id", "camera_id", "track_id"], sort=False):
        windows, features = build_track_windows(
            group,
            sample_fps=float(meta["sample_fps"]),
            window_seconds=float(sequence["window_seconds"]),
            stride_seconds=float(sequence["stride_seconds"]),
            include_mask=True,
            split="inference",
            quality_thresholds=quality,
        )
        if windows:
            records.extend(windows)
            tensors.append(features)
    if not tensors:
        raise ValueError("Không tạo được cửa sổ 4 giây. Hãy dùng đoạn có người được theo dõi liên tục ít nhất 4 giây.")

    probabilities = predictor.probabilities(np.concatenate(tensors))
    gate = UncertaintyThresholds(
        min_visible_ratio=float(quality["min_visible_ratio"]),
        min_mean_keypoint_confidence=float(quality["min_mean_keypoint_confidence"]),
        min_probability=float(min_probability),
        upper_body_min_visible_ratio=(
            float(quality["upper_body_min_visible_ratio"]) if quality.get("allow_upper_body_visibility") else None
        ),
    )

    rows = []
    for record, probs in zip(records, probabilities):
        best = int(probs.argmax())
        label, reason = explain_uncertainty_gate(
            probs,
            visible_ratio=float(record["mean_visible_ratio"]),
            mean_keypoint_confidence=float(record["mean_pose_confidence"]),
            upper_body_visible_ratio=record.get("mean_upper_body_visible_ratio"),
            thresholds=gate,
        )
        rows.append(
            {
                **record,
                "model": predictor.mode,
                "pred_label": CODES[best],
                "gated_label": label.removesuffix("_OBSERVED_PARTICIPATION"),
                "score": float(probs[best]),
                "gate_reason": reason,
                "accepted_by_upper_body": (
                    reason == "ACCEPTED" and float(record["mean_visible_ratio"]) < gate.min_visible_ratio
                ),
                **{f"p_{code.lower()}": float(p) for code, p in zip(CODES, probs)},
            }
        )
    return pd.DataFrame(rows).sort_values(["track_id", "t_start_ms"]), raw
