"""Train the benchmark TCN with all eligible, labeled Train windows."""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.new_experiment import create_experiment
from scripts.retrain_benchmark_with_short_clips import (
    BENCHMARK, CLASSES, CLASS_INDEX, FORM, KEYS, clip_additions, digest, read_csv, write_json,
)

CONFIG = ROOT / "configs/experiments/tcn_all_train_20261129.yaml"
WEAK_DATASET = ROOT / "data/features_v02_yolo11_weak_r2_lecture"


def load_supplemental_rows(config, unlabeled, windows, features, ids):
    previous = read_csv(BENCHMARK / "splits/train_tcn.csv").merge(unlabeled, on=KEYS, validate="one_to_one")
    previous["training_source"] = "FROZEN_TCN_TRAIN"
    previous["label_source"] = previous.label_origin.map({
        "REFERENCE_600": "ADJUDICATED", "AI_POSE_CONSENSUS": "WEAK_RULE", "ASTRA_VISUAL_REVIEW": "WEAK_RULE",
    })
    previous["label_rule_version"] = previous.label_origin.map({
        "REFERENCE_600": "", "AI_POSE_CONSENSUS": "dual-label-600-consensus-20261126",
        "ASTRA_VISUAL_REVIEW": "astra-visual-review-20261126",
    })
    assert previous.label_source.notna().all()
    assert previous.target.map(CLASS_INDEX).equals(previous.target_index)

    weak = read_csv(WEAK_DATASET / "participation_windows.csv")
    weak = weak.loc[
        weak.split.eq("train") & weak.quality_state.eq("VALID") & weak.class_phase.eq("lecture")
        & weak.label_source.eq("WEAK_RULE") & weak.label_rule_version.ne("")
        & weak.participation_label.isin(CLASS_INDEX)
    ].merge(unlabeled.loc[~unlabeled.window_id.isin(previous.window_id), KEYS], on=KEYS, validate="one_to_one")
    weak = weak.merge(windows[KEYS + ["pose_index"]], on=KEYS, validate="one_to_one")
    with np.load(WEAK_DATASET / "window_features.npz", allow_pickle=False) as source:
        assert np.array_equal(source["window_ids"], ids)
        assert np.array_equal(source["all_features"][weak.pose_index], features[weak.pose_index])
    weak["target"] = weak.participation_label
    weak["target_index"] = weak.target.map(CLASS_INDEX)
    weak["sample_weight"] = config["training"]["weak_rule_weight"]
    weak["training_source"] = "LECTURE_WEAK_RULE"
    weak["label_origin"] = weak.label_source
    return previous, weak


def select_train_rows(config, windows, features, ids, holdout, human_only):
    short, _, clip_metadata = clip_additions(config, windows, features, ids, holdout)
    form = read_csv(FORM).merge(
        windows[KEYS + ["pose_index", "benchmark_eligible", "benchmark_exclusion"]],
        on=KEYS, how="left", validate="one_to_one",
    )
    assert form.pose_index.notna().all() and form.split.eq("train").all()
    assert np.array_equal(ids[form.pose_index], form.window_id.to_numpy())
    eligible = form.benchmark_eligible | form.session_id.isin(config["data"]["short_clip_sessions"])
    form_sources = ["HUMAN"] if human_only else ["HUMAN", "ADJUDICATED"]
    valid_form = (
        form.annotation_state.eq("VALID") & form.label_source.isin(form_sources)
        & form.participation_label.isin(CLASS_INDEX)
    )
    human = form.loc[eligible & valid_form].copy()
    expected_short = short.loc[short.label_source.isin(form_sources), "window_id"]
    assert set(human.loc[~human.benchmark_eligible, "window_id"]) == set(expected_short)
    human["target"] = human.participation_label
    human["target_index"] = human.target.map(CLASS_INDEX)
    human["sample_weight"] = config["training"]["form_label_weight"]
    human["training_source"] = "ANNOTATION_FORM"
    human["label_origin"] = human.label_source
    human["label_rule_version"] = ""

    columns = KEYS + ["pose_index", "class_phase", "target", "target_index", "sample_weight",
                      "training_source", "label_origin", "label_source", "label_rule_version"]
    if human_only:
        train = human[columns].reset_index(drop=True)
        assert len(train) == config["data"]["expected_train_windows"] and train.label_source.eq("HUMAN").all()
    else:
        unlabeled = form.loc[eligible & form.annotation_state.eq("") & form.participation_label.eq(""), KEYS + ["class_phase"]]
        previous, weak = load_supplemental_rows(config, unlabeled, windows, features, ids)
        train = pd.concat([human[columns], previous[columns], weak[columns]], ignore_index=True)
    assert train.window_id.is_unique and train.pose_index.is_unique and train.split.eq("train").all()
    assert train.loc[train.label_source.eq("WEAK_RULE"), "label_rule_version"].ne("").all()
    assert np.array_equal(ids[train.pose_index], train.window_id.to_numpy())
    assert set(train.pose_index).isdisjoint(holdout)
    holdout_hashes = {hashlib.sha256(features[i].tobytes()).digest() for i in holdout}
    assert all(hashlib.sha256(features[i].tobytes()).digest() not in holdout_hashes for i in train.pose_index)

    excluded = form.loc[~form.window_id.isin(train.window_id), KEYS + ["annotation_state"]].copy()
    excluded["reason"] = np.select(
        [~excluded.window_id.isin(form.loc[eligible, "window_id"]), excluded.annotation_state.eq("OCCLUDED")],
        ["FROZEN_SPLIT_BOUNDARY_OR_DUPLICATE", "ANNOTATION_OCCLUDED"],
        default="NO_VALID_HUMAN_LABEL" if human_only else "NO_VALID_TRAIN_LABEL",
    )
    assert len(train) + len(excluded) == len(form)
    return train, excluded, clip_metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tcn-trainer", type=Path, required=True, help="Original benchmark run_experiment.py")
    parser.add_argument("--config", type=Path, default=CONFIG, help="Experiment YAML")
    args = parser.parse_args()
    trainer_path = args.tcn_trainer.resolve(strict=True)
    spec = importlib.util.spec_from_file_location("frozen_tcn_trainer", trainer_path)
    trainer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(trainer)
    config_path = args.config.resolve(strict=True)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    label_policy = config["data"].get("training_label_policy", "all_eligible")
    if label_policy not in {"all_eligible", "human_only"}:
        raise ValueError(f"Unknown training label policy: {label_policy}")
    human_only = label_policy == "human_only"
    mode = "human_only" if human_only else "all_train"
    assert list(trainer.CLASSES) == CLASSES and trainer.SEED == config["project"]["seed"]

    manifest = json.loads((BENCHMARK / "dataset_manifest.json").read_text(encoding="utf-8"))
    inputs = ["window_manifest.csv", "pose_windows.npz", "experiment_splits.npz", "splits/val.csv", "splits/test.csv"]
    if not human_only:
        inputs.append("splits/train_tcn.csv")
    for name in inputs:
        assert digest(BENCHMARK / name) == manifest["files"][name]["sha256"], name
    windows = read_csv(BENCHMARK / "window_manifest.csv")
    val = read_csv(BENCHMARK / "splits/val.csv")
    with np.load(BENCHMARK / "pose_windows.npz", allow_pickle=False) as source:
        features, ids = source["X"], source["window_ids"]
    assert features.shape[1:] == (40, 94) and np.array_equal(ids, windows.window_id.to_numpy())
    with np.load(BENCHMARK / "experiment_splits.npz", allow_pickle=False) as source:
        val_human = val.loc[source["val_human_mask"]]
        test_indices, test_target = source["test_pose_index"], source["test_target"]
        holdout = np.r_[source["val_pose_index"], test_indices]
    assert len(val_human) == 90
    train, excluded, clip_metadata = select_train_rows(config, windows, features, ids, holdout, human_only)
    counts = train.training_source.value_counts().to_dict()
    excluded_counts = excluded.reason.value_counts().to_dict()
    print(f"TRAIN {len(train)} {counts}; EXCLUDED {excluded_counts}", flush=True)

    out = create_experiment(name=f"tcn-{mode.replace('_', '-')}", config_path=config_path,
                            notes=f"Training label policy: {label_policy}. Same frozen Val/Test.")
    trainer.OUT = out
    train.to_csv(out / "training_rows.csv", index=False, encoding="utf-8-sig")
    excluded.to_csv(out / "excluded_train_windows.csv", index=False, encoding="utf-8-sig")
    provenance = {
        "frozen_benchmark": manifest["dataset_version"],
        "frozen_input_sha256": {name: manifest["files"][name]["sha256"] for name in inputs},
        "form_sha256": digest(FORM), "clip_metadata_sha256": clip_metadata,
        "entrypoint_sha256": digest(Path(__file__)), "trainer_path": str(trainer_path),
        "trainer_sha256": digest(trainer_path), "training_sources": counts, "excluded_reasons": excluded_counts,
        "train_by_class": train.target.value_counts().to_dict(), "train_by_session": train.session_id.value_counts().to_dict(),
    }
    if not human_only:
        provenance["weak_windows_sha256"] = digest(WEAK_DATASET / "participation_windows.csv")
    write_json(out / "dataset_inputs.json", provenance)
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    name, history, model, normalize = trainer.train_student(
        "tcn", mode, features, train.pose_index.to_numpy(), train.target_index.to_numpy(copy=True),
        train.sample_weight.to_numpy(copy=True), val_human.pose_index.to_numpy(), val_human.target_index.to_numpy())
    pd.DataFrame(history["history"]).to_csv(out / "training_history.csv", index=False)

    def predict(table):
        return trainer.predict(model, normalize(features[table.pose_index])).argmax(1)

    full_val = trainer.metrics(val.target_index.to_numpy(), predict(val), CLASSES)
    write_json(out / "selection_before_test.json", {
        "rule": "Best TCN epoch by Macro-F1 on 90 frozen human Val windows", "best_epoch": history["best_epoch"],
        "epochs_run": history["epochs_run"], "val_human": history["validation"], "val_full": full_val,
        "checkpoint_sha256": digest(out / f"{name}.pt"),
    })
    test = read_csv(BENCHMARK / "splits/test.csv")
    assert np.array_equal(test.pose_index.to_numpy(), test_indices) and np.array_equal(test.target_index.to_numpy(), test_target)
    prediction = predict(test)
    full_test = trainer.metrics(test_target, prediction, CLASSES)
    human_mask = test.label_evidence_group.eq("HUMAN_REVIEW_OR_IMPORT").to_numpy()
    test_human = trainer.metrics(test_target[human_mask], prediction[human_mask], CLASSES)
    test[KEYS + ["target", "label_evidence_group"]].assign(prediction=np.asarray(CLASSES)[prediction]).to_csv(
        out / "predictions.csv", index=False, encoding="utf-8-sig")
    write_json(out / "metrics.json", {
        "experiment_id": out.name, "model": name, "train_windows": len(train), "train_sources": counts,
        "excluded_reasons": excluded_counts, "best_epoch": history["best_epoch"], "epochs_run": history["epochs_run"],
        "val": full_val, "test": full_test, "test_human_review_or_import": test_human,
    })
    print(f"RESULT {out} Test Macro-F1={full_test['macro_f1']:.6f}", flush=True)


if __name__ == "__main__":
    main()
