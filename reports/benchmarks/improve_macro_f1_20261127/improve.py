"""Improve class-balanced recognition without changing the frozen Test labels."""
from pathlib import Path
from itertools import product
import hashlib
import importlib.util
import json
import sys
import zipfile

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

OUT=Path(__file__).resolve().parent
WORK=OUT.parent
PREVIOUS=WORK/"train_eval_relabel463_20261127"
REFERENCE=WORK/"dataset_600_tai_test_v2_20261126"
DUAL=WORK/"dual_label_600_20261126"
OLD_ASTRA=WORK/"astra_retrain_20261126"
sys.dont_write_bytecode=True
spec=importlib.util.spec_from_file_location("previous_run",PREVIOUS/"run_relabel_scoring.py")
old=importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
b=old.b
h=old.h
KEYS=h.KEYS
CLASSES=h.CLASSES
TARGETS=np.arange(len(CLASSES))

def read(p):
    return pd.read_csv(p, keep_default_na=False)

def emit(name,obj):
    (OUT/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")

def csv(name,frame):
    frame.to_csv(OUT/name,index=False,encoding="utf-8-sig")

def target(s):
    return s.map(dict(zip(CLASSES,TARGETS))).astype(int).to_numpy(copy=True)

def temporal(checkpoint_path):
    c=torch.load(checkpoint_path,map_location="cpu",weights_only=True)
    factory={"lstm":b.ParticipationLSTM,"tcn":b.ParticipationTCN}[c["arch"]]
    model=factory(**c["model_kwargs"])
    model.load_state_dict(c["model_state_dict"])
    return lambda x:b.predict(model,((torch.from_numpy(x)-c["mean"])/c["scale"]).clamp(-c["clip"],c["clip"]))

def f1(y,p):
    return b.metrics(y,p.argmax(1),CLASSES)["macro_f1"]

def evaluated(y,p,is_ref,val_sessions):
    full=b.metrics(y,p.argmax(1),CLASSES)
    ref=b.metrics(y[is_ref],p[is_ref].argmax(1),CLASSES)
    by_session={s:f1(y[mask],p[mask]) for s in np.unique(val_sessions)
                if (mask:=val_sessions==s).any()}
    return {"selection_score":.5*full["macro_f1"]+.5*ref["macro_f1"],
            "full_macro_f1":full["macro_f1"],"ref_macro_f1":ref["macro_f1"],
            "full_acc":full["accuracy"],"session_macro_f1":by_session,
            "ref_support":int(is_ref.sum())}

def balance_fit(d):
    yi=target(d.participation_label)
    per_track=d.groupby(["session_id","camera_id","track_id"]).window_id.transform("size").to_numpy()
    w=1/np.sqrt(per_track)
    mass=np.bincount(yi,weights=w,minlength=3)
    w*=np.sqrt(mass.mean()/mass[yi])
    return w/w.mean()

def grouped_models():
    return {
        "trainfull_boost":("full","trees",HistGradientBoostingClassifier(
            max_iter=160,learning_rate=.06,max_leaf_nodes=15,min_samples_leaf=25,
            l2_regularization=2.,early_stopping=False,random_state=42)),
        "trainfull_trees":("full","trees",ExtraTreesClassifier(
            n_estimators=400,max_depth=13,min_samples_leaf=12,max_features=.5,n_jobs=3,random_state=42)),
        "trainref_linear":("ref","linear",make_pipeline(StandardScaler(),LogisticRegression(
            C=.035,max_iter=2000,random_state=42))),
        "trainref_trees":("ref","trees",ExtraTreesClassifier(
            n_estimators=400,max_depth=8,min_samples_leaf=6,max_features=.55,n_jobs=3,random_state=42)),
    }

def main():
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    manifest=read(DUAL/"benchmark_manifest.csv").reset_index(names="feature_idx")
    metadata=read(b.FEAT/"participation_windows.csv")
    assert metadata[KEYS].equals(manifest[KEYS])
    with np.load(b.FEAT/"window_features.npz",allow_pickle=False) as file:
        assert np.array_equal(file["window_ids"],manifest.window_id.to_numpy())
        x=file["all_features"]
    assert x.shape==(23394,40,94) and np.isfinite(x).all()
    prior=json.loads((PREVIOUS/"metrics.json").read_text(encoding="utf-8"))
    snap={}
    for split in ("train","val"):
        p=PREVIOUS/"label_snapshots"/f"{split}.csv"
        assert b.sha(p)==prior["input_forms"][split]["sha256"]
        d=read(p).merge(manifest,on=KEYS,validate="one_to_one")
        snap[split]=d.loc[d.benchmark_eligible & d.annotation_state.eq("VALID")].copy()

    ref=read(REFERENCE/"annotations/all_600.csv")
    # Keep reference and full supervision as separate candidate regimes.
    t_ref=ref.loc[ref.split.eq("train") & ref.annotation_state.eq("VALID")].merge(
        manifest,on=KEYS,validate="one_to_one")
    t_ref=t_ref.loc[t_ref.benchmark_eligible].copy()
    val=snap["val"]
    is_ref=np.array([h.evidence(v)[0] in h.DIRECT for v in val.annotation_evidence])
    assert len(snap["train"])==6849 and len(t_ref)==168 and len(val)==6706 and is_ref.sum()==90
    assert set(snap["train"].session_id).isdisjoint(val.session_id)
    assert set(t_ref.session_id).isdisjoint(val.session_id)
    xi=x[val.feature_idx.to_numpy()]
    yv=target(val.participation_label)
    val_sessions=val.session_id.to_numpy()
    for name,data in [("train_full",snap["train"]),("train_ref",t_ref)]:
        csv(f"{name}_weights.csv", data[KEYS+["participation_label"]].assign(fit_weight=balance_fit(data)))
    emit("protocol.json",{"project":"Macro-F1 optimization on fixed Val",
        "train_full":len(snap["train"]),"train_ref":len(t_ref),"val_full":len(val),"val_reviewed":int(is_ref.sum()),
        "selection":"50% macro-F1 eligible full Val, 50% macro-F1 eligible human-reviewed/imported subset of Val",
        "reason":"Most full-Val labels are AI or pose; include both sources explicitly",
        "test":"Score exactly the previous 3,369 Test windows after freezing model selection",
        "pose_inputs":"normalized pose and motion only; no timestamps, track ids, sessions or label metadata as features",
        "candidates":"existing Train-only baselines, separately trained class/track-weighted pose classifiers, "
        "and fixed mixtures of the best full/reference candidates with bounded Val-selected offsets"})
    print("PROTOCOL_OK",len(snap["train"]),len(t_ref),len(val),int(is_ref.sum()),flush=True)

    funcs={}
    specs={}
    def add(name,fn,config):
        funcs[name]=fn
        specs[name]=config

    prior_selection=json.loads((PREVIOUS/"selection_before_test.json").read_text(encoding="utf-8"))
    for name in ("lstm_baseline","tcn_baseline","linear_aggregate_offset"):
        cfg=prior_selection["models"][name]
        path=PREVIOUS/cfg["checkpoint"]
        assert b.sha(path)==prior_selection["checkpoint_sha256"][cfg["checkpoint"]]
        if cfg["type"].startswith("aggregate_"):
            mode=cfg["type"].removeprefix("aggregate_")
            est=joblib.load(path)
            fn=lambda z,est=est,mode=mode:est.predict_proba(old.summarize_pose(z,mode))
        else:
            fn=temporal(path)
        bias=cfg["bias"]
        if any(bias):
            fn=lambda z,fn=fn,bias=bias:old.add_bias(fn(z),bias)
        add("old_"+name,fn,{"family":"full","checkpoint":str(path),"sha256":b.sha(path),**{k:v for k,v in cfg.items() if k!="checkpoint"}})

    # Earlier reference-led TCN used only Train samples and was chosen on Val.
    previous_astra=json.loads((OLD_ASTRA/"selection_before_test.json").read_text(encoding="utf-8"))
    previous_train=read(OLD_ASTRA/"training_expanded_astra.csv")
    assert previous_train.split.eq("train").all()
    assert len(previous_train[KEYS].merge(manifest.loc[manifest.benchmark_eligible,KEYS],on=KEYS,validate="one_to_one"))==len(previous_train)
    astra_checkpoint=OLD_ASTRA/"tcn_expanded_astra.pt"
    assert b.sha(astra_checkpoint)==previous_astra["checkpoint_sha256"]["tcn_expanded_astra"]
    add("ref_led_tcn",temporal(astra_checkpoint),{"family":"ref","checkpoint":str(astra_checkpoint),
                                             "sha256":b.sha(astra_checkpoint),"origin":"earlier reference-led TCN"})
    regimes={"full":snap["train"],"ref":t_ref}
    cache={}
    for name,(regime,representation,est) in grouped_models().items():
        tr=regimes[regime]
        key=regime,representation
        if key not in cache:
            cache[key]=old.summarize_pose(x[tr.feature_idx.to_numpy()],representation)
        weight=balance_fit(tr)
        args={"logisticregression__sample_weight":weight} if representation=="linear" else {"sample_weight":weight}
        est.fit(cache[key],target(tr.participation_label),**args)
        assert np.array_equal(est.classes_,TARGETS)
        cp=OUT/f"{name}.joblib"
        joblib.dump(est,cp)
        add(name,lambda z,est=est,r=representation:est.predict_proba(old.summarize_pose(z,r)),
            {"family":regime,"representation":representation,"checkpoint":str(cp),"sha256":b.sha(cp)})
        print("FIT",name,len(tr),flush=True)
    del cache

    val_probs={k:fn(xi) for k,fn in funcs.items()}
    vresults={k:evaluated(yv,p,is_ref,val_sessions) for k,p in val_probs.items()}
    best_full=max((k for k in funcs if specs[k]["family"]=="full"),key=lambda k:vresults[k]["selection_score"])
    best_ref=max((k for k in funcs if specs[k]["family"]=="ref"),key=lambda k:vresults[k]["selection_score"])
    for full_pct in (.25,.50,.75):
        name=f"blend_full{round(full_pct*100)}"
        pp=full_pct*val_probs[best_full]+(1-full_pct)*val_probs[best_ref]
        cfg={"components":[best_full,best_ref],"weights":[full_pct,1-full_pct],"bias":[0.,0.,0.]}
        vresults[name]=evaluated(yv,pp,is_ref,val_sessions)
        specs[name]=cfg
        # Only small offsets; protect the weaker validation session from a large regression.
        choice=None
        for high,low in product((-.3,0.,.3),repeat=2):
            if not (high or low):continue
            bias=[high,0.,low]
            rr=evaluated(yv,old.add_bias(pp,bias),is_ref,val_sessions)
            if rr["selection_score"]<=vresults[name]["selection_score"]:continue
            if any(rr["session_macro_f1"][s]<v-.015 for s,v in vresults[name]["session_macro_f1"].items()):continue
            if choice is None or rr["selection_score"]>choice[0]["selection_score"]:
                choice=(rr,bias)
        if choice:
            vresults[name+"_offset"]=choice[0]
            specs[name+"_offset"]={**cfg,"bias":choice[1]}
    selected=max(vresults,key=lambda k:vresults[k]["selection_score"])
    emit("selection_before_test.json",{"selected":selected,"validation":vresults,"models":specs,
                                         "best_full_branch":best_full,"best_reference_branch":best_ref})
    print("FROZEN",selected,vresults[selected],flush=True)
    for name,s in vresults.items():
        print("VAL",name,round(s["full_macro_f1"],4),round(s["ref_macro_f1"],4),round(s["selection_score"],4),flush=True)

    path=PREVIOUS/"test_form_for_scoring.csv"
    test=read(path).merge(manifest[KEYS+["feature_idx"]],on=KEYS,validate="one_to_one")
    old_pred=read(PREVIOUS/"test_full_predictions.csv")
    fields=KEYS+["participation_label","annotation_state","score_eligible"]
    previous_keys=test[fields].merge(old_pred[fields],on=fields,validate="one_to_one")
    assert len(previous_keys)==len(test)==4889
    eligible=test.score_eligible.to_numpy(dtype=bool)
    assert eligible.sum()==3369 and test.loc[eligible,"annotation_state"].eq("VALID").all()
    assert set(test.session_id).isdisjoint(set(val.session_id)|set(snap["train"].session_id))
    human=eligible & test.label_evidence_group.eq("HUMAN_REVIEW_OR_IMPORT").to_numpy()
    xt=x[test.feature_idx.to_numpy()]
    predictions=test[fields+["label_evidence_group"]].copy()
    tests={}
    tested=list(dict.fromkeys([selected,best_full,best_ref,"old_tcn_baseline","old_linear_aggregate_offset"]))
    test_probs={}
    def evaluate_model(name):
        if name in test_probs:
            return test_probs[name]
        config=specs[name]
        if "components" in config:
            p=sum(w*evaluate_model(k) for k,w in zip(config["components"],config["weights"]))
            if any(config["bias"]):p=old.add_bias(p,config["bias"])
        else:
            p=funcs[name](xt)
        test_probs[name]=p
        return p
    for name in tested:
        p=evaluate_model(name)
        pred=p.argmax(1)
        predictions[f"pred_{name}"]=np.array(CLASSES)[pred]
        result=b.metrics(target(test.loc[eligible,"participation_label"]),pred[eligible],CLASSES)
        result["human_review_or_import_only"]=b.metrics(target(test.loc[human,"participation_label"]),pred[human],CLASSES)
        tests[name]=result
        print("TEST",name,round(result["macro_f1"],5),round(result["accuracy"],5),"human",round(result["human_review_or_import_only"]["macro_f1"],5),flush=True)
    for name,previous_key in [("old_tcn_baseline","tcn_baseline"),("old_linear_aggregate_offset","linear_aggregate_offset")]:
        assert predictions[f"pred_{name}"].tolist()==test[KEYS].merge(old_pred[KEYS+[f"pred_{previous_key}"]],on=KEYS,
                                                     validate="one_to_one")[f"pred_{previous_key}"].tolist()
    p=evaluate_model(selected)
    for i,word in enumerate(("high","moderate","low")):
        predictions[f"p_{word}"]=p[:,i].round(6)
    csv("test_predictions.csv",predictions)
    emit("test_metrics.json",{"selected":selected,"test_n":3369,"human_review_or_import_n":int(human.sum()),
                             "test_form_sha256":b.sha(path),"models":tests})
    # Distribute any checkpoint used by the selected pipeline for local reproducibility.
    cpdir=OUT/"checkpoint"
    cpdir.mkdir(exist_ok=True)
    include=set()
    def checkpoint_assets(name):
        cfg=specs[name]
        if "components" in cfg:
            for k in cfg["components"]:checkpoint_assets(k)
        else:
            p=Path(cfg["checkpoint"])
            dest=cpdir/p.name
            if p.resolve()!=dest.resolve():dest.write_bytes(p.read_bytes())
            assert b.sha(dest)==cfg["sha256"]
            include.add(dest.name)
    checkpoint_assets(selected)
    emit("selected_model_asset_manifest.json",{"selected":selected,"files":sorted(include),"models":specs})
    doc=["# Hiệu chỉnh mô hình để tăng macro-F1","",
         "Giữ đúng 3.369 cửa sổ chấm và nhãn Test của lượt trước. Các điểm Test chỉ được tính sau khi chọn theo Val.",
         "Mô hình học từ Train full hoặc Train tham chiếu riêng. Trọng số mới cân bằng ảnh hưởng lớp và giảm ảnh hưởng track có quá nhiều cửa sổ.",
         "Điểm chọn là trung bình macro-F1 Val full và macro-F1 trên 90 mẫu Val có nguồn nhãn người.","",
         "| Mô hình | Macro-F1 Val full | Macro-F1 Val 90 mẫu | Macro-F1 Test | Accuracy Test |",
         "|---|---:|---:|---:|---:|"]
    for n in tested:
        a=vresults[n];m=tests[n]
        doc.append(f"| {n} | {a['full_macro_f1']:.4f} | {a['ref_macro_f1']:.4f} | {m['macro_f1']:.4f} | {m['accuracy']:.2%} |")
    doc+=["",f"Mô hình chốt theo Val: {selected}.",
          "Phiếu Test kết hợp các nguồn nhãn và chủ yếu có nguồn AI/pose. Báo riêng nhóm có bằng chứng đã rà hoặc nhập từ người trong test_metrics.json.",
          "Các phiên được chia theo thời gian trong cùng bản ghi. Kết quả một lần chạy chưa chứng minh tổng quát sang buổi khác."]
    (OUT/"BAO_CAO.md").write_text("\n".join(doc)+"\n",encoding="utf-8")
    zpath=OUT.with_suffix(".zip")
    with zipfile.ZipFile(zpath,"w",zipfile.ZIP_DEFLATED) as z:
        for pp in sorted(OUT.rglob("*")):
            if pp.is_file() and pp.suffix!=".pyc":z.write(pp,pp.relative_to(OUT).as_posix())
    with zipfile.ZipFile(zpath) as z:
        assert z.testzip() is None and len(predictions)==4889
    print("QA_OK",selected,zpath,flush=True)

if __name__=="__main__":
    main()
