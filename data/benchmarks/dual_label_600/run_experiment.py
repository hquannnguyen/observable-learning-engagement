"""Two independent pose labelers and a chronological downstream benchmark."""
import hashlib
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "3")
os.environ.setdefault("MKL_NUM_THREADS", "3")
sys.dont_write_bytecode = True
import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, cohen_kappa_score, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(r"D:\ThiGiacMayTinh\observable-learning-engagement")
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from src.contracts.labels import CANONICAL_TRAINING_LABELS
from src.models.lstm import ParticipationLSTM
from src.models.tcn import ParticipationTCN

CLASSES = list(CANONICAL_TRAINING_LABELS)
STATES = CLASSES + ["OCCLUDED"]
SPLITS = ["train", "val", "test"]
KEYS = ["window_id", "session_id", "camera_id", "track_id", "t_start_ms", "t_end_ms", "split"]
REF = ROOT / "data/annotations/review_v03_independent_20261124/adjudicated_v03.csv"
FEAT = ROOT / "data/features_v02_yolo11_weak"
EMBARGO = 30000
THRESHOLD = 0.60
SEED = 42

def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()

def write_json(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")

def annotation_codes(rows):
    return np.array([STATES.index(label) if state == "VALID" else 3
                     for state, label in zip(rows.annotation_state, rows.participation_label)])

def metrics(truth, pred, names):
    codes = list(range(len(names)))
    return {
        "n": int(len(truth)),
        "accuracy": float(accuracy_score(truth, pred)),
        "macro_f1": float(f1_score(truth, pred, labels=codes, average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(truth, pred, labels=codes).tolist(),
        "classes": names,
        "classification_report": classification_report(truth, pred, labels=codes, target_names=names,
                                                       output_dict=True, zero_division=0),
    }

def teacher_features(x):
    pose = x[:, :, :34]
    motion = x[:, :, 34:68]
    other = x[:, :, 68:]
    # Linear model sees means and spread in four temporal bins.
    blocks = x.reshape(len(x), 4, 10, x.shape[-1])
    linear = np.concatenate([blocks.mean(2).reshape(len(x), -1), x.std(1)], axis=1)
    # Trees see robust pose quantiles and within-window motion summaries.
    quartiles = np.quantile(pose, [0.1, 0.5, 0.9], axis=1).transpose(1, 0, 2)
    trees = np.concatenate([quartiles.reshape(len(x), -1),
                            np.abs(motion).mean(1), np.abs(motion).max(1),
                            other.mean(1), other.std(1), other.min(1), other.max(1),
                            pose[:, 20:].mean(1) - pose[:, :20].mean(1)], axis=1)
    return linear.astype(np.float32), trees.astype(np.float32)

def bounded_pseudo_indices(df, candidates, seed_rows):
    """Use disjoint weak examples per track and reserve human time intervals."""
    key = ["session_id", "camera_id", "track_id"]
    seed_groups = {k: list(zip(g.t_start_ms, g.t_end_ms)) for k, g in seed_rows.groupby(key)}
    accepted = []
    for k, g in df.loc[candidates].groupby(key):
        end = -1
        human = seed_groups.get(k, [])
        for idx, row in g.sort_values("t_start_ms").iterrows():
            start, stop = row.t_start_ms, row.t_end_ms
            if start > end and all(stop < lo or start > hi for lo, hi in human):
                accepted.append(idx)
                end = stop
    return np.array(accepted, dtype=int)

def predict(model, tensor):
    model.eval()
    with torch.inference_mode():
        return torch.cat([model(xx).softmax(1) for xx in tensor.split(256)]).numpy()

def train_student(arch, mode, x, train_indices, target, weights, val_idx, y_val):
    torch.manual_seed(SEED)
    x_train = x[train_indices]
    mu = x_train.mean(axis=(0, 1), dtype=np.float64).astype(np.float32)
    sigma = x_train.std(axis=(0, 1), dtype=np.float64).astype(np.float32)
    sigma = np.maximum(sigma, 0.05)
    def normalize(values):
        return torch.from_numpy(np.clip((values - mu) / sigma, -8., 8.))
    tr = normalize(x_train)
    v = normalize(x[val_idx])
    if arch == "lstm":
        params = dict(input_size=94, hidden_size=32, num_layers=1, dropout=0.35)
        model = ParticipationLSTM(**params)
    else:
        params = dict(input_size=94, hidden_size=24, num_levels=3, dropout=0.35)
        model = ParticipationTCN(**params)
    ds = TensorDataset(tr, torch.as_tensor(target, dtype=torch.long), torch.as_tensor(weights, dtype=torch.float32))
    dl = DataLoader(ds, batch_size=64, shuffle=True, generator=torch.Generator().manual_seed(SEED))
    class_mass = np.bincount(target, weights=weights, minlength=3)
    class_weights = np.sqrt(class_mass.mean() / class_mass)
    class_weights = torch.tensor(class_weights, dtype=torch.float32)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    criterion = nn.CrossEntropyLoss(weight=class_weights, reduction="none")
    best, best_state, best_epoch = -1.0, None, 0
    history = []
    for epoch in range(1, 41):
        model.train()
        for xx, yy, ww in dl:
            optimizer.zero_grad()
            loss = (criterion(model(xx), yy) * ww).sum() / ww.sum()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
        val_pred = predict(model, v).argmax(1)
        score = float(f1_score(y_val, val_pred, labels=[0, 1, 2], average="macro", zero_division=0))
        history.append({"epoch": epoch, "val_macro_f1": score})
        if score > best + 1e-8:
            best, best_epoch = score, epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if epoch - best_epoch >= 8:
            break
    model.load_state_dict(best_state)
    name = f"{arch}_{mode}"
    record = {"validation": metrics(y_val, predict(model, v).argmax(1), CLASSES),
              "best_epoch": best_epoch, "epochs_run": len(history), "history": history,
              "train_count": len(train_indices), "train_counts_by_class": np.bincount(target, minlength=3).tolist(),
              "train_effective_weight_by_class": class_mass.tolist(), "params": params}
    torch.save({"arch": arch, "model_state_dict": best_state, "model_kwargs": params,
                "mean": torch.from_numpy(mu), "scale": torch.from_numpy(sigma),
                "classes": CLASSES, "clip": 8., "best_epoch": best_epoch}, OUT / f"{name}.pt")
    print("FIT", name, "N", len(train_indices), "VAL_F1", round(best, 4), "EPOCH", best_epoch, flush=True)
    return name, record, model, normalize

def main():
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    f = pd.read_csv(FEAT / "participation_windows.csv", keep_default_na=False)
    app_forms = {}
    for split in SPLITS:
        app_forms[split] = pd.read_csv(ROOT / f"data/annotations/{split}_full_ai_assist/annotator_a.csv",
                                      keep_default_na=False)
        assert len(f[f.split == split].merge(app_forms[split][KEYS], on=KEYS, validate="one_to_one")) == len(app_forms[split])
    with np.load(FEAT / "window_features.npz") as data:
        assert np.array_equal(data["window_ids"], f.window_id.to_numpy())
        x = data["all_features"]
    assert x.shape == (len(f), 40, 94) and np.isfinite(x).all()
    assert not f.duplicated(KEYS[1:-1]).any() and f.window_id.is_unique

    # The source guide timestamps these six clips in one original recording.
    # Unverified short clips are predicted but excluded from all fitting/scoring.
    s = f.session_id.str.extract(r"^session_00([1-6])$")[0]
    offsets = (pd.to_numeric(s, errors="coerce") - 1) * 900000
    g0, g1 = offsets + f.t_start_ms, offsets + f.t_end_ms
    allowed = s.notna().to_numpy(copy=True)
    for boundary in (1800000, 3600000):
        allowed &= ~((g0 < boundary + EMBARGO) & (g1 > boundary - EMBARGO)).to_numpy()
    seen = set()
    exact_removed = {}
    for split in reversed(SPLITS):
        idx = np.flatnonzero((f.split == split).to_numpy() & allowed)
        wire = [(i, hashlib.sha256(x[i].tobytes()).digest()) for i in idx]
        drop = [i for i, digest in wire if digest in seen]
        allowed[drop] = False
        exact_removed[split] = len(drop)
        seen.update(d for i, d in wire if allowed[i])
    f["benchmark_eligible"] = allowed
    f["source_recording_group"] = np.where(s.notna(), "IMG_3354", "UNVERIFIED_SHORT_CLIP")
    f["source_start_ms"] = g0.astype("Int64")
    f["source_end_ms"] = g1.astype("Int64")
    f["benchmark_exclusion"] = ""
    f.loc[~allowed, "benchmark_exclusion"] = "SOURCE_BOUNDARY_OR_EXACT_DUPLICATE"
    f.loc[s.isna(), "benchmark_exclusion"] = "UNVERIFIED_SHORT_CLIP_SOURCE"
    assert g1[(f.split == "train") & allowed].max() < g0[(f.split == "val") & allowed].min()
    assert g1[(f.split == "val") & allowed].max() < g0[(f.split == "test") & allowed].min()
    f[KEYS + ["source_recording_group", "source_start_ms", "source_end_ms",
              "benchmark_eligible", "benchmark_exclusion"]].to_csv(OUT / "benchmark_manifest.csv", index=False, encoding="utf-8-sig")

    ref = pd.read_csv(REF, keep_default_na=False)
    ids = f.reset_index(names="feature_idx")[KEYS + ["feature_idx", "benchmark_eligible"]]
    def reference_rows(split):
        original = ref.loc[ref.split == split]
        joined = original.merge(ids, on=KEYS, validate="one_to_one")
        assert len(original) == len(joined)
        return joined.loc[joined.benchmark_eligible].copy()
    seeds = reference_rows("train")
    validation = reference_rows("val")
    yt = annotation_codes(seeds)
    assert set(yt) == set(range(4))
    it = seeds.feature_idx.to_numpy()
    linear, tree = teacher_features(x)
    models = {
        "linear": (make_pipeline(StandardScaler(), LogisticRegression(C=0.03, class_weight="balanced",
                                                                      max_iter=1500, random_state=SEED)), linear),
        "trees": (ExtraTreesClassifier(n_estimators=400, max_depth=7, min_samples_leaf=6,
                                        max_features=0.50, class_weight="balanced", n_jobs=3,
                                        random_state=SEED + 1), tree),
    }
    prob = {}
    for name, (model, features) in models.items():
        model.fit(features[it], yt)
        assert list(model.classes_) == list(range(4))
        prob[name] = model.predict_proba(features)
        joblib.dump(model, OUT / f"labeler_{name}.joblib")
        print("LABELER", name, "FIT_N", len(it), flush=True)
    pa, pb = prob["linear"], prob["trees"]
    a, b = pa.argmax(1), pb.argmax(1)
    qa, qb = pa.max(1), pb.max(1)
    agrees = a == b
    accepted = agrees & (np.minimum(qa, qb) >= THRESHOLD)
    certain = accepted & (a < 3)
    comparison = f[KEYS].copy()
    for name, pp in prob.items():
        comparison[f"{name}_prediction"] = np.array(STATES)[pp.argmax(1)]
        for cls, column in enumerate(["high", "moderate", "low", "occluded"]):
            comparison[f"{name}_p_{column}"] = pp[:, cls].round(6)
    comparison["agree"] = agrees
    comparison["consensus"] = np.where(accepted, np.array(STATES)[a], "")
    comparison["decision"] = np.select([accepted, agrees], ["CONSENSUS", "LOW_CONFIDENCE"], default="DISAGREE")
    comparison["benchmark_eligible"] = allowed

    labeler_eval = {}
    for split in SPLITS:
        take = (f.split == split).to_numpy()
        part = comparison.loc[take]
        part.to_csv(OUT / f"compare_{split}.csv", index=False, encoding="utf-8-sig")
        base_columns = ["window_id", "session_id", "camera_id", "track_id", "t_start_ms", "t_end_ms",
                        "split", "video_path", "pose_overlay_path", "class_phase", "declared_class_phase",
                        "phase_source", "phase_verified", "phase_evidence"]
        base = app_forms[split][base_columns].merge(part, on=KEYS, validate="one_to_one")
        # Independent label columns and scores are saved above for all windows.
        # Here, retain seed references and export only high-agreement proposals.
        selected = base.consensus.ne("")
        is_valid = base.consensus.isin(CLASSES)
        base["participation_label"] = base.consensus.where(is_valid, "")
        base["annotation_state"] = np.select([is_valid, selected], ["VALID", "OCCLUDED"], default="")
        base["label_source"] = np.where(is_valid, "WEAK_RULE", "")
        base["label_rule_version"] = np.where(is_valid, "dual-pose-v1", "")
        base["annotator_id"] = np.where(selected, "AI:LogReg+ExtraTrees", "")
        base["annotation_confidence"] = np.where(selected,
            np.minimum(base[["linear_p_high", "linear_p_moderate", "linear_p_low", "linear_p_occluded"]].max(axis=1),
                       base[["trees_p_high", "trees_p_moderate", "trees_p_low", "trees_p_occluded"]].max(axis=1)).round(6).astype(object), "")
        base["annotation_evidence"] = [
            json.dumps({"basis": "AI_POSE_MODEL_AGREEMENT", "labelers": ["LogisticRegression", "ExtraTrees"],
                        "decision": decision}) for decision in base.decision]
        base["annotation_guide_version"] = "v0.2"
        for column in ("zone_id", "atomic_behavior", "occlusion_level", "notes"):
            base[column] = ""
        # Preserve independent source annotations for all original 600 rows,
        # while never using val/test references to create teacher predictions.
        orig = ref.loc[ref.split == split].set_index("window_id")
        base = base.set_index("window_id")
        annotation_fields = [k for k in app_forms[split].columns if k not in base_columns]
        for column in annotation_fields:
            base[column] = base[column].astype(object)
            base.loc[orig.index, column] = orig[column]
        base = base.reset_index()
        base["AI_consensus_status"] = base["decision"]
        base["label_origin"] = np.where(base.window_id.isin(orig.index), "REFERENCE_600",
                                        np.where(base.decision.eq("CONSENSUS"), "AI_POSE_CONSENSUS", "PENDING_REVIEW"))
        base.to_csv(OUT / f"consensus_{split}.csv",
                    columns=list(app_forms[split].columns) + ["label_origin", "AI_consensus_status"],
                    index=False, encoding="utf-8-sig")
        labeler_eval[split] = {
            "rows": int(take.sum()), "agreement": float(agrees[take].mean()),
            "kappa": float(cohen_kappa_score(a[take], b[take], labels=list(range(4)))),
            "confusion_linear_vs_trees": confusion_matrix(a[take], b[take], labels=list(range(4))).tolist(),
            "accepted_agreement": int((take & accepted).sum()), "accepted_class": int((take & certain).sum()),
            "accepted_state_counts": pd.Series(np.array(STATES)[a[take & accepted]]).value_counts().to_dict(),
            "consensus_export_origin": base.label_origin.value_counts().to_dict(),
            "disagree": int((take & ~agrees).sum()), "low_confidence_agreement": int((take & agrees & ~accepted).sum()),
        }
        print("LABELS", split, labeler_eval[split], flush=True)
    write_json("labeler_agreement.json", labeler_eval)

    good_seed = seeds.loc[seeds.annotation_state == "VALID"]
    ih = good_seed.feature_idx.to_numpy()
    yh = annotation_codes(good_seed)
    good_val = validation.loc[validation.annotation_state == "VALID"]
    iv = good_val.feature_idx.to_numpy()
    yv = annotation_codes(good_val)
    # Exclude all original reference rows from the pseudo pool, including OCCLUDED.
    cand = certain & allowed & f.split.eq("train").to_numpy() & ~f.window_id.isin(ref.window_id).to_numpy()
    ip = bounded_pseudo_indices(f, cand, seeds)
    assert len(ip) > 0
    iw = np.concatenate([ih, ip])
    yw = np.concatenate([yh, a[ip]])
    # Cap total weak weight relative to reference weight.
    pseudo_weight = min(0.35, len(ih) / len(ip))
    ww = np.concatenate([np.ones(len(ih)), np.full(len(ip), pseudo_weight)])
    pd.concat([f.loc[ih, KEYS].assign(target=np.array(CLASSES)[yh], origin="REFERENCE_600", weight=1.),
               f.loc[ip, KEYS].assign(target=np.array(CLASSES)[a[ip]], origin="AI_POSE_CONSENSUS", weight=pseudo_weight)]
              ).to_csv(OUT / "training_rows.csv", index=False, encoding="utf-8-sig")
    trials = {}
    fitted = {}
    for arch in ("lstm", "tcn"):
        for mode, ii, yy, w in [("reference", ih, yh, np.ones(len(ih))),
                                ("expanded", iw, yw, ww)]:
            name, record, model, normalize = train_student(arch, mode, x, ii, yy, w, iv, yv)
            trials[name], fitted[name] = record, (model, normalize)
    chosen = max(trials, key=lambda name: trials[name]["validation"]["macro_f1"])
    best_expanded = max((k for k in trials if k.endswith("expanded")),
                       key=lambda name: trials[name]["validation"]["macro_f1"])
    write_json("selection_before_test.json", {
        "criterion": "maximum validation reference macro-F1", "selected": chosen,
        "best_expanded": best_expanded, "trials": trials,
        "checkpoint_sha256": {name: sha(OUT / f"{name}.pt") for name in trials},
        "fit_reference_count": len(seeds), "fit_valid_count": len(ih), "validation_valid_count": len(iv),
        "weak_training_count": len(ip), "weak_training_weight": pseudo_weight,
        "embargo_ms_each_side": EMBARGO, "exact_cross_split_features_excluded": exact_removed,
        "eligible_by_split": f.loc[allowed, "split"].value_counts().to_dict(),
        "source_recording_group": "IMG_3354",
    })

    test = reference_rows("test")
    good_test = test.loc[test.annotation_state == "VALID"]
    ie = good_test.feature_idx.to_numpy()
    ye = annotation_codes(good_test)
    majority = DummyClassifier(strategy="most_frequent").fit(np.zeros((len(yh), 1)), yh)
    final_results = {"majority": metrics(ye, majority.predict(np.zeros((len(ye), 1))), CLASSES)}
    pred_table = good_test[KEYS + ["participation_label", "label_source"]].copy()
    for name, (model, normalize) in fitted.items():
        prediction = predict(model, normalize(x[ie])).argmax(1)
        final_results[name] = metrics(ye, prediction, CLASSES)
        final_results[name]["per_session"] = {
            s: metrics(ye[m], prediction[m], CLASSES)
            for s in sorted(good_test.session_id.unique()) if (m := good_test.session_id.eq(s).to_numpy()).any()
        }
        pred_table[name] = np.array(CLASSES)[prediction]
        print("TEST", name, round(final_results[name]["macro_f1"], 4), flush=True)
    for split, review in [("val", validation), ("test", test)]:
        i = review.feature_idx.to_numpy()
        y = annotation_codes(review)
        labeler_eval[split]["vs_reference_four_outcomes"] = {
            name: metrics(y, pp[i].argmax(1), STATES) for name, pp in prob.items()}
        high = accepted[i]
        labeler_eval[split]["accepted_reference_coverage"] = int(high.sum())
        labeler_eval[split]["accepted_reference_accuracy"] = float(accuracy_score(y[high], a[i][high])) if high.any() else None
    write_json("labeler_agreement.json", labeler_eval)
    write_json("test_metrics.json", {"selected_by_validation": chosen, "best_expanded_by_validation": best_expanded,
                                     "n_test_valid": len(ie), "n_test_reference_all_states": len(test),
                                     "results": final_results,
                                     "reference_sha256": sha(REF), "feature_archive_sha256": sha(FEAT / "window_features.npz")})
    pred_table.to_csv(OUT / "test_reference_predictions.csv", index=False, encoding="utf-8-sig")
    print("DONE", chosen, best_expanded, "TEST_N", len(ie), flush=True)

if __name__ == "__main__":
    main()
