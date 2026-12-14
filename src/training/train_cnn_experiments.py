"""Sabit nihai doğrulama üzerinde üç kontrollü 1D-CNN eğitimi."""
import argparse
import hashlib
import json
from math import ceil
import random
import sys
from threading import Event, Thread
from time import perf_counter

import numpy as np
import pandas as pd
import psutil
import torch
from torch import nn

from train_pilot_cnn import PilotCNN, ROOT, CLASSES, SPLITS, STORE, EpochDataset, confusion, scores, run_epoch, save_json

OUT = ROOT / "experiments/cnn_stage05"
CHANNEL = ("EEG Fpz-Cz",)


def fingerprint(indices):
    return hashlib.sha256(np.asarray(indices,dtype="<i8").tobytes()).hexdigest()


def subject_results(frame, predicted):
    return [{"subject":subject,"epochs":len(rows),**scores(confusion(
        frame.label_id.to_numpy()[rows],predicted[rows]))}
        for subject, rows in frame.groupby("subject").indices.items()]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment",choices=["E01","E02","E03"])
    args=parser.parse_args()
    config=json.loads((ROOT/"configs/cnn_experiments.json").read_text())
    OUT.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(config["cpu_threads"])
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    columns=["subject","recording","epoch_index","label_id","valid","wake30_eligible","final_role",
             "rail_fpz","qc_large_amplitude_fpz","qc_abrupt_step_fpz","qc_low_range_fpz"]
    meta=pd.read_csv(STORE/"epochs.csv",usecols=columns)
    roles=json.loads((SPLITS/"final_subjects.json").read_text())["roles"]
    assert list(map(len,(roles["train"],roles["validation"],roles["test"])))==[54,12,12]
    assert len(set().union(*map(set,roles.values())))==78
    for role in ("train","validation"):
        assert set(meta.loc[meta.final_role.eq(role),"subject"])==set(roles[role])
    val_indices=meta.index[meta.valid & meta.final_role.eq("validation")].to_numpy()
    targets=meta.iloc[val_indices].reset_index(drop=True)
    assert len(targets)==config["validation_examples"]
    flags=targets[["rail_fpz","qc_large_amplitude_fpz","qc_abrupt_step_fpz","qc_low_range_fpz"]].gt(0).any(axis=1).to_numpy()
    labels=targets.label_id.to_numpy()
    counts=meta.loc[meta.valid & meta.final_role.eq("train"),"label_id"].value_counts()
    mode=int(counts.idxmax())
    reference=scores(confusion(labels,np.full(len(labels),mode)))
    save_json(OUT/"reference.json",{"majority_class":CLASSES[mode],"validation_row_sha256":fingerprint(val_indices),
                                    "metrics":reference})
    batch=config["batch_size"]
    for run in config["runs"]:
        name,scenario=run["id"],run["scenario"]
        if args.experiment and args.experiment!=name:
            continue
        folder=OUT/name
        folder.mkdir(exist_ok=True)
        if (folder/"evaluation.json").is_file():
            print(f"{name}: doğrulanmış çıktı mevcut",flush=True)
            continue
        train=EpochDataset("final","train",scenario,CHANNEL)
        val=EpochDataset("final","validation",scenario,CHANNEL)
        assert len(train.indices)==run["train_examples"]
        assert np.array_equal(val.indices,val_indices) and np.array_equal(val.labels,labels)
        assert not np.intersect1d(train.indices,val.indices).size
        assert set(meta.subject.iloc[train.indices])==set(roles["train"])
        assert all(meta.final_role.iloc[train.indices]=="train")
        assert np.array_equal(train.indices,meta.index[meta.valid & meta.final_role.eq("train") &
            (meta.wake30_eligible if scenario=="wake30" else True)].to_numpy())
        stats=train.parameters
        assert stats==val.parameters and stats["subjects"]==roles["train"]
        assert stats["fit_role"]=="train" and stats["certified_after_quality_gate"]
        assert stats["row_sha256"]==fingerprint(train.indices)
        counts=np.bincount(train.labels,minlength=5)
        weights=np.array([stats["class_weight"][label] for label in CLASSES])
        np.testing.assert_allclose(weights,len(train.labels)/(5*counts))
        assert [stats["class_counts"][label] for label in CLASSES]==counts.tolist()
        seed=config["seed"]
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        model=PilotCNN().cpu()
        n_params=sum(p.numel() for p in model.parameters() if p.requires_grad)
        assert n_params==6245
        initial=hashlib.sha256()
        for tensor in model.state_dict().values():
            initial.update(tensor.detach().numpy().tobytes())
        init_hash=initial.hexdigest()
        optimizer=torch.optim.AdamW(model.parameters(),lr=config["learning_rate"],weight_decay=config["weight_decay"])
        train_loss=nn.CrossEntropyLoss(weight=torch.tensor(weights,dtype=torch.float32) if run["weighted"] else None)
        val_loss=nn.CrossEntropyLoss()
        applied=weights.tolist() if run["weighted"] else None
        save_json(folder/"config.json",{k:v for k,v in config.items() if k!="runs"} | run | {
            "fit_row_sha256":stats["row_sha256"],"validation_row_sha256":fingerprint(val.indices),
            "initial_state_sha256":init_hash,"applied_class_weights":applied,"normalization":scenario})
        proc=psutil.Process()
        first=proc.cpu_times()
        rss=[proc.memory_info().rss]
        stop=Event()
        def monitor():
            while not stop.wait(.5):
                rss.append(proc.memory_info().rss)
        thread=Thread(target=monitor,daemon=True)
        thread.start()
        started=perf_counter()
        history=[]
        best=-1.
        best_epoch=0
        path=ROOT/"models"/f"stage05_{name}_best.pt"
        limit_reason="Ortak epoch sınırı."
        steps_per_epoch=ceil(len(train.indices)/batch)
        try:
            for epoch in range(1,config["max_epochs"]+1):
                t0=perf_counter()
                training,_=run_epoch(model,train,train_loss,batch,optimizer=optimizer,seed=seed+epoch)
                train_seconds=perf_counter()-t0
                validation,_=run_epoch(model,val,val_loss,batch)
                row={"epoch":epoch,"epoch_seconds":perf_counter()-t0,"train_seconds":train_seconds,
                     "optimizer_steps":steps_per_epoch,"cumulative_optimizer_steps":steps_per_epoch*epoch,
                     "batch_median_ms":training["median_batch_ms"]}
                for prefix,m in (("train",training),("val",validation)):
                    row.update({f"{prefix}_{k}":m[k] for k in ("loss","accuracy","macro_f1")})
                history.append(row)
                if validation["macro_f1"]>best:
                    best=validation["macro_f1"]
                    best_epoch=epoch
                    temporary=path.with_suffix(".tmp")
                    torch.save({"model_state":model.state_dict(),"epoch":epoch,"validation_macro_f1":best,
                                "scenario":scenario,"classes":list(CLASSES),
                                "fit_row_sha256":stats["row_sha256"],"initial_state_sha256":init_hash},temporary)
                    temporary.replace(path)
                save_json(folder/"history.json",history)
                pd.DataFrame(history).to_csv(folder/"history.csv",index=False)
                print(f"{name} epoch {epoch} | {row['epoch_seconds']:.1f} sn | "
                      f"val Macro-F1 {validation['macro_f1']:.4f} | adım {steps_per_epoch*epoch}",flush=True)
                if epoch-best_epoch>=config["patience"]:
                    limit_reason="Doğrulama Macro-F1 erken durdurma."
                    break
        finally:
            stop.set()
            thread.join()
        elapsed=perf_counter()-started
        last=proc.cpu_times()
        cpu=(last.user+last.system)-(first.user+first.system)
        saved=torch.load(path,map_location="cpu",weights_only=True)
        assert saved["fit_row_sha256"]==stats["row_sha256"] and saved["initial_state_sha256"]==init_hash
        restored=PilotCNN().cpu()
        restored.load_state_dict(saved["model_state"],strict=True)
        result,preds=run_epoch(restored,val,val_loss,batch)
        assert saved["epoch"]==best_epoch and abs(result["macro_f1"]-best)<1e-12
        pred=np.concatenate(preds)
        exploratory={key:scores(confusion(labels[mask],pred[mask])) | {"epochs":int(mask.sum())}
                     for key,mask in (("flagged",flags),("unflagged",~flags)) if mask.any()}
        targets.assign(prediction_id=pred,quality_flag=flags).to_csv(folder/"validation_predictions.csv",index=False)
        save_json(folder/"evaluation.json",{"id":name,"scenario":scenario,"class_weights":applied,
            "best_epoch":best_epoch,"epochs":len(history),"validation":result,
            "participants":subject_results(targets,pred),"quality_groups":exploratory,
            "validation_row_sha256":fingerprint(val.indices),"fit_row_sha256":stats["row_sha256"],
            "initial_state_sha256":init_hash,"parameters":n_params,"train_examples":len(train.indices),
            "validation_examples":len(val.indices),"train_subjects":54,"validation_subjects":12,
            "test_rows_loaded_for_model":0,"checkpoint_reload_verified":True,
            "optimizer_steps_per_epoch":steps_per_epoch,"total_optimizer_steps":len(history)*steps_per_epoch,
            "best_checkpoint_steps":best_epoch*steps_per_epoch,"elapsed_seconds":elapsed,
            "peak_rss_bytes":max(rss),"cpu_seconds":cpu,"cpu_host_percent":100*cpu/(elapsed*(psutil.cpu_count() or 1)),
            "stop_reason":limit_reason})
        print(f"{name} tamamlandı | en iyi epoch {best_epoch} | Macro-F1 {best:.4f}",flush=True)


if __name__=="__main__":
    main()

