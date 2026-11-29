from pathlib import Path
from collections import Counter
import hashlib
import json
import shutil
import zipfile
import tempfile

import numpy as np
import pandas as pd

OUT=Path(__file__).resolve().parent
WORK=OUT.parent
PAST=WORK/"train_eval_relabel463_20261127"
RUN=WORK/"improve_macro_f1_20261127"
ASTRA=WORK/"astra_retrain_20261126"
FOLDER=Path(r"D:\ThiGiacMayTinh\observable-learning-engagement\data\features_v02_yolo11_weak")
BENCH=WORK/"dual_label_600_20261126/benchmark_manifest.csv"
KEYS=["window_id","session_id","camera_id","track_id","t_start_ms","t_end_ms","split"]
CLASSES=[f"{k}_OBSERVED_PARTICIPATION" for k in ("HIGH","MODERATE","LOW")]
CLASS_INDEX=dict(zip(CLASSES,range(3)))
HUMAN={"DIRECT_HUMAN_OBSERVATION","EXISTING_HUMAN_ANNOTATION","EXISTING_HUMAN_LABEL_AND_AI_FIVE_FRAME_BEHAVIOR"}
ARCHIVE=OUT.with_suffix(".zip")

def read(p):
    return pd.read_csv(p,keep_default_na=False)

def sha(p):
    value=hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda:f.read(1<<20),b""):
            value.update(chunk)
    return value.hexdigest()

def write_csv(rel,d):
    p=OUT/rel
    p.parent.mkdir(exist_ok=True)
    d.to_csv(p,index=False,encoding="utf-8-sig")

def write_json(rel,d):
    (OUT/rel).write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")

def parse_basis(s):
    if not s:return ""
    try:
        obj=json.loads(s)
    except (ValueError,TypeError):
        return ""
    return obj.get("basis","") if isinstance(obj,dict) else ""

def main():
    run_test=json.loads((RUN/"test_metrics.json").read_text(encoding="utf-8"))
    run_val=json.loads((RUN/"selection_before_test.json").read_text(encoding="utf-8"))
    old_info=json.loads((PAST/"metrics.json").read_text(encoding="utf-8"))
    assert run_test["selected"]==run_val["selected"]=="blend_full50"
    model=run_val["models"]["blend_full50"]
    assert model["components"]==["old_linear_aggregate_offset","ref_led_tcn"] and model["weights"]==[0.5,0.5]
    metrics=run_test["models"]["blend_full50"]
    manifest=read(BENCH)
    catalog=manifest.reset_index(names="pose_index")
    feat=read(FOLDER/"participation_windows.csv")
    assert catalog[KEYS].equals(feat[KEYS])
    assert catalog.window_id.is_unique and len(catalog)==23394
    sources={
        "annotations/train_full.csv": PAST/"label_snapshots/train.csv",
        "annotations/val_annotator_a.csv": PAST/"label_snapshots/val.csv",
        "annotations/test_form_for_scoring.csv": PAST/"test_form_for_scoring.csv",
        "annotations/test_annotator_a_snapshot.csv": PAST/"label_snapshots/test.csv",
        "provenance/test_patch_manifest.json": PAST/"test_patch_manifest.json",
        "provenance/test_ai_patch_250.csv": WORK/"test_relabel_463_sol_20261127/ai_labels_ready.csv",
        "provenance/test_excluded_213.csv": WORK/"test_relabel_463_sol_20261127/video_review_queue.csv",
        "provenance/selection_protocol.json": RUN/"protocol.json",
    }
    annotations={}
    for name in ("train","val","test"):
        key={"train":"train_full","val":"val_annotator_a","test":"test_form_for_scoring"}[name]
        source=sources[f"annotations/{key}.csv"]
        expected=old_info["input_forms"][name]["sha256"] if name!="test" else run_test["test_form_sha256"]
        assert sha(source)==expected
        d=read(source)
        assert d.split.eq(name).all() and d.window_id.is_unique
        j=d.merge(catalog[KEYS+["pose_index"]],on=KEYS,validate="one_to_one",sort=False)
        assert len(j)==len(d)=={"train":9888,"val":8617,"test":4889}[name]
        annotations[name]=j
    patch=json.loads(sources["provenance/test_patch_manifest.json"].read_text(encoding="utf-8"))
    assert sha(sources["provenance/test_ai_patch_250.csv"])==patch["patch_sha256"]
    assert sha(sources["provenance/test_excluded_213.csv"])==patch["excluded_queue_sha256"]
    assert sha(sources["annotations/test_annotator_a_snapshot.csv"])==patch["base_sha256"]
    for rel,src in sources.items():
        dest=OUT/rel
        dest.parent.mkdir(exist_ok=True)
        shutil.copyfile(src,dest)
        assert sha(src)==sha(dest)
    lin=read(PAST/"training_rows.csv").rename(columns={"participation_label":"target","weight_aggregate":"sample_weight",
                                                      "label_evidence_group":"label_origin"})
    tcn=read(ASTRA/"training_expanded_astra.csv").rename(columns={"origin":"label_origin","weight":"sample_weight"})
    val=annotations["val"].copy()
    val=val.merge(catalog[KEYS+["benchmark_eligible"]],on=KEYS,validate="one_to_one")
    val=val.loc[val.benchmark_eligible & val.annotation_state.eq("VALID")].copy()
    val["selection_human_subset"]=val.annotation_evidence.map(parse_basis).isin(HUMAN)
    assert int(val.selection_human_subset.sum())==90
    val=val.rename(columns={"participation_label":"target"})[KEYS+["target","selection_human_subset"]]
    test=annotations["test"].loc[annotations["test"].score_eligible].copy()
    test=test.rename(columns={"participation_label":"target"})[KEYS+["target","label_evidence_group","test_score_label_origin"]]
    pred=read(RUN/"test_predictions.csv")
    eval_ids=pred.loc[pred.score_eligible,KEYS+["participation_label"]].rename(columns={"participation_label":"target"})
    assert test[KEYS+["target"]].equals(eval_ids)
    assert len(test)==metrics["n"]==3369
    splits={"train_logistic":lin[KEYS+["target","label_origin","sample_weight"]],
            "train_tcn":tcn[KEYS+["target","label_origin","sample_weight"]],"val":val,"test":test}
    expected={"train_logistic":6849,"train_tcn":2326,"val":6706,"test":3369}
    split_arrays={}
    counts={}
    allowed=catalog.loc[catalog.benchmark_eligible,KEYS+["pose_index"]]
    for name,original in splits.items():
        d=original.merge(allowed,on=KEYS,validate="one_to_one",sort=False)
        assert len(d)==len(original)==expected[name] and d.window_id.is_unique
        assert d.split.eq("train" if name.startswith("train_") else name).all()
        assert d.target.isin(CLASS_INDEX).all()
        d["target_index"]=d.target.map(CLASS_INDEX)
        if "sample_weight" in d:
            assert np.isfinite(d.sample_weight).all() and d.sample_weight.gt(0).all()
            split_arrays[f"{name}_sample_weight"]=d.sample_weight.to_numpy(dtype=np.float64)
        split_arrays[f"{name}_pose_index"]=d.pose_index.to_numpy(dtype=np.int32)
        split_arrays[f"{name}_target"]=d.target_index.to_numpy(dtype=np.int8)
        split_arrays[f"{name}_window_ids"]=d.window_id.to_numpy(dtype=str)
        if name=="val":
            split_arrays["val_human_mask"]=d.selection_human_subset.to_numpy(dtype=bool)
        counts[name]={"windows":len(d),"target_counts":d.target.value_counts().to_dict()}
        if "label_origin" in d:counts[name]["source_counts"]=d.label_origin.value_counts().to_dict()
        write_csv(f"splits/{name}.csv",d)
    train_pos=set(split_arrays["train_logistic_pose_index"])|set(split_arrays["train_tcn_pose_index"])
    val_pos=set(split_arrays["val_pose_index"]);test_pos=set(split_arrays["test_pose_index"])
    assert train_pos.isdisjoint(val_pos|test_pos) and val_pos.isdisjoint(test_pos)
    old_ref=json.loads((ASTRA/"selection_before_test.json").read_text(encoding="utf-8"))
    assert old_ref["trials"]["tcn_expanded_astra"]["train_count"]==2326
    write_csv("window_manifest.csv",catalog)
    np.savez_compressed(OUT/"experiment_splits.npz",**split_arrays,class_names=np.array(CLASSES))
    archive_pose=FOLDER/"window_features.npz"
    with np.load(archive_pose,allow_pickle=False) as p:
        ids=p["window_ids"]
        x=p["all_features"]
        schema=str(p["feature_schema_version"])
        fps=float(p["sample_fps"])
    assert x.dtype==np.float32 and x.shape==(23394,40,94) and np.isfinite(x).all()
    assert schema=="posefeat-v2" and fps==10
    assert np.array_equal(ids,catalog.window_id.to_numpy())
    for n in splits:
        assert np.array_equal(ids[split_arrays[n+"_pose_index"]],split_arrays[n+"_window_ids"])
    print("WRITING_POSE",x.shape,flush=True)
    np.savez_compressed(OUT/"pose_windows.npz",X=x,window_ids=ids,feature_schema_version=np.asarray(schema),
                        sample_fps=np.asarray(fps))
    del x

    score={"model":"blend_full50","macro_f1":metrics["macro_f1"],"accuracy":metrics["accuracy"],
           "test_scored_windows":metrics["n"],
           "human_evidence_test_subset":metrics["human_review_or_import_only"]["n"]}
    write_json("provenance/result_reference.json",score)
    doc="""# Dataset dùng trong lượt Test macro-F1 0,491

Gói chứa 23.394 cửa sổ pose ở 10 FPS (40 mốc × 94 đặc trưng/cửa sổ) và nhãn CSV
đúng phiên bản. Hai nhánh Train dùng các nguồn giám sát riêng. Một cửa sổ có thể
xuất hiện ở cả hai nhánh Train với nhãn của từng nhánh.

| Vai trò | Số cửa sổ dùng |
|---|---:|
| Train Logistic Regression | 6.849 |
| Train TCN | 2.326 |
| Val | 6.706 |
| Val, tập con có bằng chứng nhãn người dùng để chọn | 90 |
| Test chấm điểm | 3.369 |

- annotations/ lưu phiếu Train, Val, bản Test đã áp dụng 250 đề xuất Sol, và
  bản Test tool lúc đóng băng đầu vào. Các dòng thiếu căn cứ không có điểm.
- splits/ ghi danh sách chính xác, nhãn, chỉ số pose và trọng số của từng nhánh.
- pose_windows.npz có X và window_ids. window_manifest.csv nối đặc trưng với cửa
  sổ. experiment_splits.npz có chỉ số và nhãn để nạp nhanh.
- provenance/ chứa nhật ký thay đổi Test, 213 ca loại vì chưa đủ căn cứ, và
  thông tin về lượt đã chấm. Mã 0 = HIGH, 1 = MODERATE, 2 = LOW.
- Video gốc không nằm trong ZIP. Muốn xem trong tool, dùng đường dẫn video của
  dự án gốc. Đánh giá chia theo thời gian trong cùng bản ghi lớp học.

Ví dụ nạp Test đã dùng để chấm:

```python
import numpy as np
with np.load("pose_windows.npz", allow_pickle=False) as pose:
    frames = pose["X"]
with np.load("experiment_splits.npz", allow_pickle=False) as splits:
    X_test = frames[splits["test_pose_index"]]
    y_test = splits["test_target"]
```
"""
    (OUT/"README.md").write_text(doc,encoding="utf-8")
    files=[f for f in OUT.rglob("*") if f.is_file() and f.suffix not in {".py",".pyc"} and f.name!="dataset_manifest.json"]
    result={"dataset_version":"macro-f1-0491-frozen-20261127",
            "full_windows":23394,"pose_shape":[23394,40,94],"scoring":score,"splits":counts,
            "val_human_subset":90,"class_index":CLASS_INDEX,"source_pose_sha256":sha(archive_pose),
            "files":{f.relative_to(OUT).as_posix():{"bytes":f.stat().st_size,"sha256":sha(f)} for f in files}}
    write_json("dataset_manifest.json",result)
    files.append(OUT/"dataset_manifest.json")
    temp=ARCHIVE.with_suffix(".tmp")
    with zipfile.ZipFile(temp,"w",zipfile.ZIP_DEFLATED,compresslevel=4) as z:
        for f in sorted(files):
            z.write(f,f.relative_to(OUT).as_posix(),compress_type=zipfile.ZIP_STORED if f.suffix==".npz" else zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(temp) as z:
        assert z.testzip() is None
        assert set(z.namelist())==set(result["files"])|{"dataset_manifest.json"}
        for rel,meta in result["files"].items():
            h=hashlib.sha256()
            with z.open(rel) as f:
                for chunk in iter(lambda:f.read(1<<20),b""):h.update(chunk)
            assert h.hexdigest()==meta["sha256"]
    temp.replace(ARCHIVE)
    print("PACK_OK",ARCHIVE,ARCHIVE.stat().st_size,expected,flush=True)

if __name__=="__main__":
    main()
