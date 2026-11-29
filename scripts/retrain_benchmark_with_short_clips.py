"""Add reviewed Train clips to the frozen Logistic/TCN benchmark for a new run."""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.new_experiment import create_experiment
from src.contracts.labels import CANONICAL_TRAINING_LABELS
from src.models.reviewed_ensemble import pose_quarter_summary

BENCHMARK = ROOT / "data/benchmarks/macro_f1_0491"
FORM = ROOT / "data/annotations/train_full_ai_assist/annotator_a.csv"
CONFIG = ROOT / "configs/experiments/macro_f1_0491_plus_classes_20261129.yaml"
CLASSES = list(CANONICAL_TRAINING_LABELS)
CLASS_INDEX = {label: index for index, label in enumerate(CLASSES)}
KEYS = ["window_id", "session_id", "camera_id", "track_id", "t_start_ms", "t_end_ms", "split"]


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def read_csv(path):
    return pd.read_csv(path, keep_default_na=False)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def clip_additions(config, windows, features, ids, holdout_indices):
    sessions = set(config["data"]["short_clip_sessions"])
    form = read_csv(FORM)
    clips = form.loc[form.session_id.isin(sessions)].copy()
    assert set(clips.session_id) == sessions and clips.split.eq("train").all()
    assert clips.window_id.is_unique and clips.class_phase.eq("lecture").all()
    additions = clips.loc[
        clips.annotation_state.eq("VALID")
        & clips.label_source.isin(["HUMAN", "ADJUDICATED"])
        & clips.participation_label.isin(CLASS_INDEX)
    ].copy()
    metadata_digests = {}
    for session, rows in additions.groupby("session_id"):
        path = ROOT / "data/raw" / session / "metadata.json"
        metadata = json.loads(path.read_text(encoding="utf-8-sig"))
        assert metadata["session_id"] == session and metadata["consent_confirmed"] is True
        assert rows.camera_id.eq(metadata["camera_id"]).all()
        for row in rows.itertuples():
            assert any(phase["name"] == "lecture" and phase["start_ms"] <= row.t_start_ms
                       and row.t_end_ms <= phase["end_ms"] for phase in metadata["class_phase"])
        metadata_digests[session] = digest(path)
    assert set(additions.session_id) == sessions
    assert set(windows.loc[windows.session_id.isin(sessions), "window_id"]) == set(clips.window_id)
    additions = additions.merge(windows[KEYS + ["pose_index", "benchmark_exclusion"]], on=KEYS,
                                validate="one_to_one", how="left")
    assert additions.benchmark_exclusion.eq("UNVERIFIED_SHORT_CLIP_SOURCE").all()
    additions["pose_index"] = additions.pose_index.astype(int)
    assert np.array_equal(ids[additions.pose_index], additions.window_id.to_numpy())

    holdout_hashes = {hashlib.sha256(features[i].tobytes()).digest() for i in holdout_indices}
    clip_hashes = [hashlib.sha256(features[i].tobytes()).digest() for i in additions.pose_index]
    assert len(set(clip_hashes)) == len(clip_hashes) and not holdout_hashes.intersection(clip_hashes)

    def origin(evidence):
        if json.loads(evidence).get("method") == "TRACK_15S_PROPAGATED_HUMAN_REVIEW":
            return "HUMAN_TRACK_PROPAGATED"
        return "HUMAN_REVIEW_OR_IMPORT"

    additions["label_origin"] = additions.annotation_evidence.map(origin)
    additions["target"] = additions.participation_label
    additions["target_index"] = additions.target.map(CLASS_INDEX)
    cols = KEYS + ["target", "target_index", "label_origin", "pose_index", "class_phase", "label_source"]
    return additions[cols], clips.annotation_state.value_counts().to_dict(), metadata_digests


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tcn-trainer", type=Path, required=True, help="Original run_experiment.py for the TCN benchmark")
    args = parser.parse_args()
    trainer_path = args.tcn_trainer.resolve(strict=True)
    sys.dont_write_bytecode = True
    spec = importlib.util.spec_from_file_location("frozen_tcn_trainer", trainer_path)
    trainer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(trainer)
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    seed = config["project"]["seed"]
    assert list(trainer.CLASSES) == CLASSES and trainer.SEED == seed

    manifest = json.loads((BENCHMARK / "dataset_manifest.json").read_text(encoding="utf-8"))
    inputs = ["window_manifest.csv", "pose_windows.npz", "experiment_splits.npz"]
    inputs += [f"splits/{split}.csv" for split in ("train_logistic", "train_tcn", "val", "test")]
    for name in inputs:
        assert digest(BENCHMARK / name) == manifest["files"][name]["sha256"], name
    train_logistic = read_csv(BENCHMARK / "splits/train_logistic.csv")
    train_tcn = read_csv(BENCHMARK / "splits/train_tcn.csv")
    val = read_csv(BENCHMARK / "splits/val.csv")
    windows = read_csv(BENCHMARK / "window_manifest.csv")
    frozen_split = np.load(BENCHMARK / "experiment_splits.npz", allow_pickle=False)
    with np.load(BENCHMARK / "pose_windows.npz", allow_pickle=False) as source:
        features, ids = source["X"], source["window_ids"]
    assert features.shape[1:] == (40, 94) and np.array_equal(ids, windows.window_id.to_numpy())
    holdout = np.r_[frozen_split["val_pose_index"], frozen_split["test_pose_index"]]
    added, clip_states, metadata_digests = clip_additions(config, windows, features, ids, holdout)
    for training in (train_logistic, train_tcn):
        assert set(training.pose_index).isdisjoint(added.pose_index)
    train_logistic = pd.concat([train_logistic, added], ignore_index=True)
    tracks = train_logistic.groupby(["session_id", "camera_id", "track_id"]).window_id.transform("size")
    weights = 1 / np.sqrt(tracks.to_numpy(dtype=float))
    train_logistic["sample_weight"] = weights / weights.mean()
    train_tcn = pd.concat([
        train_tcn, added.assign(sample_weight=config["training"]["tcn"]["new_human_sample_weight"])
    ], ignore_index=True)
    for training in (train_logistic, train_tcn):
        assert training.window_id.is_unique and training.split.eq("train").all()
        assert set(training.pose_index).isdisjoint(holdout)
    print(f"DATA Logistic={len(train_logistic)} TCN={len(train_tcn)} added={len(added)}", flush=True)

    out = create_experiment(name="macro-f1-0491-plus-classes", config_path=CONFIG,
                            notes="Added lecture clips class_1..class_5 to Train. Same frozen Val and Test.")
    trainer.OUT = out
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    for filename, table in [("train_logistic.csv", train_logistic), ("train_tcn.csv", train_tcn),
                            ("added_short_clip_windows.csv", added)]:
        table.to_csv(out / filename, index=False, encoding="utf-8-sig")
    write_json(out / "dataset_inputs.json", {
        "frozen_benchmark": manifest["dataset_version"],
        "frozen_input_sha256": {name: manifest["files"][name]["sha256"] for name in inputs},
        "source_form_sha256": digest(FORM), "clip_metadata_sha256": metadata_digests,
        "training_entrypoint_sha256": digest(Path(__file__)), "original_tcn_trainer_sha256": digest(trainer_path),
        "source_audit": "Sampled classroom footage across all six sessions has a distinct scene from the five short clips. MP4 creation fields are Dec 2025 for the short clips and Oct 2026 for IMG_3354.MOV. No exact pose tensors overlap frozen Val/Test.",
        "clip_annotation_states": clip_states, "added_by_session": added.session_id.value_counts().to_dict(),
        "added_label_counts": added.target.value_counts().to_dict(), "added_by_origin": added.label_origin.value_counts().to_dict(),
    })

    logistic = make_pipeline(StandardScaler(), LogisticRegression(random_state=seed, **config["training"]["logistic"]))
    with threadpool_limits(limits=3):
        logistic.fit(pose_quarter_summary(features[train_logistic.pose_index]), train_logistic.target_index,
                     logisticregression__sample_weight=train_logistic.sample_weight)
    joblib.dump(logistic, out / "linear_aggregate.joblib")
    assert np.array_equal(logistic.classes_, np.arange(len(CLASSES)))
    print("FIT Logistic", flush=True)
    val_human = val.loc[frozen_split["val_human_mask"]]
    assert len(val_human) == 90
    name, history, tcn, normalize = trainer.train_student(
        "tcn", "plus_classes", features, train_tcn.pose_index.to_numpy(),
        train_tcn.target_index.to_numpy(), train_tcn.sample_weight.to_numpy(),
        val_human.pose_index.to_numpy(), val_human.target_index.to_numpy())
    pd.DataFrame(history["history"]).to_csv(out / "training_history.csv", index=False)

    bias = np.asarray(config["ensemble"]["logistic_log_probability_offset"])
    blend = config["ensemble"]["weights"]

    def probabilities(table):
        pose = features[table.pose_index]
        with threadpool_limits(limits=3):
            linear = logistic.predict_proba(pose_quarter_summary(pose))
        logits = np.log(np.clip(linear, 1e-9, 1.0)) + bias
        linear = np.exp(logits - logits.max(axis=1, keepdims=True))
        linear /= linear.sum(axis=1, keepdims=True)
        temporal = trainer.predict(tcn, normalize(pose))
        return {"logistic_offset": linear, "tcn": temporal, "blend_full50_plus_classes": blend[0] * linear + blend[1] * temporal}

    def metrics(table, prob):
        return {model: trainer.metrics(table.target_index.to_numpy(), values.argmax(1), CLASSES)
                for model, values in prob.items()}

    validation = metrics(val, probabilities(val))
    write_json(out / "selection_before_test.json", {
        "selected": "blend_full50_plus_classes", "rule": "Same fixed mixture/offset as parent; TCN epoch chosen on 90 frozen human Val windows.",
        "full_val": validation, "tcn_val_human_training": history,
        "checkpoint_sha256": {path.name: digest(path) for path in [out / "linear_aggregate.joblib", out / f"{name}.pt"]},
    })
    test = read_csv(BENCHMARK / "splits/test.csv")
    assert np.array_equal(test.pose_index.to_numpy(), frozen_split["test_pose_index"])
    assert np.array_equal(test.target_index.to_numpy(), frozen_split["test_target"])
    prob = probabilities(test)
    scores = metrics(test, prob)
    predictions = test[KEYS + ["target", "label_evidence_group"]].copy()
    predictions["prediction"] = np.asarray(CLASSES)[prob["blend_full50_plus_classes"].argmax(1)]
    predictions.to_csv(out / "predictions.csv", index=False, encoding="utf-8-sig")
    write_json(out / "metrics.json", {
        "experiment_id": out.name, "train_logistic": len(train_logistic), "train_tcn": len(train_tcn),
        "added": len(added), "val": len(val), "test": len(test), "validation": validation, "test_metrics": scores,
        "frozen_baseline_test": manifest["scoring"],
    })
    print("RESULT", out, scores["blend_full50_plus_classes"]["macro_f1"], flush=True)


if __name__ == "__main__":
    main()
