"""Yalnızca pilot eğitim ve pilot doğrulamada CPU 1D-CNN karşılaştırması."""
import hashlib
import json
from pathlib import Path
import platform
import random
import sys
from threading import Event, Thread
from time import perf_counter

import numpy as np
import pandas as pd
import psutil
import torch
from torch import nn

from pilot_cnn import PilotCNN

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/data_processing"))
from epoch_dataset import EpochDataset
from prepare_dataset import CLASSES, SPLITS, STORE, save_json

OUT = ROOT / "experiments/pilot_cnn"
CHECKPOINT = ROOT / "models/pilot_cnn_best.pt"


def confusion(y, pred):
    return np.bincount(5*y+pred, minlength=25).reshape(5, 5)


def ratio(a, b):
    return np.divide(a, b, out=np.zeros_like(a, dtype=float), where=b != 0)


def scores(cm):
    support, predicted = cm.sum(1), cm.sum(0)
    true = cm.diagonal()
    precision, recall = ratio(true, predicted), ratio(true, support)
    f1 = ratio(2*true, support+predicted)
    n = cm.sum()
    accuracy = true.sum()/n
    chance = (support/n) @ (predicted/n)
    return {"accuracy":float(accuracy), "macro_f1":float(f1.mean()),
            "weighted_f1":float(f1 @ support/n),
            "balanced_accuracy":float(recall[support>0].mean()),
            "kappa":float((accuracy-chance)/(1-chance)) if chance < 1 else None,
            "classes":[dict(label=label,support=int(support[i]),precision=float(precision[i]),
                            recall=float(recall[i]),f1=float(f1[i])) for i,label in enumerate(CLASSES)],
            "confusion":cm.tolist()}


def run_epoch(model, loader, criterion, batch_size, *, optimizer=None, seed=None):
    training = optimizer is not None
    model.train(training)
    matrix = np.zeros((5,5), dtype=np.int64)
    running_loss, loss_weight, examples, predictions, batch_times = 0., 0., 0, [], []
    batches = iter(loader.batches(batch_size, seed=seed))
    with torch.set_grad_enabled(training):
        while True:
            start = perf_counter()
            item = next(batches, None)
            if item is None:
                break
            x,y,_ = item
            labels = torch.from_numpy(y)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(torch.from_numpy(x))
            loss = criterion(logits, labels)
            if not torch.isfinite(loss):
                raise FloatingPointError("Sonlu olmayan kayıp.")
            if training:
                loss.backward()
                optimizer.step()
            guesses = logits.detach().argmax(dim=1).numpy()
            matrix += confusion(y,guesses)
            denominator = criterion.weight[labels].sum().item() if criterion.weight is not None else len(y)
            running_loss += loss.item()*denominator
            loss_weight += denominator
            examples += len(y)
            if not training:
                predictions.append(guesses)
            batch_times.append(perf_counter()-start)
    return scores(matrix) | {"loss":running_loss/loss_weight,"examples":examples,
        "median_batch_ms":1000*float(np.median(batch_times))}, predictions


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    cfg = json.loads((ROOT/"configs/pilot_cnn.json").read_text())
    if (cfg["pool"],cfg["scenario"],cfg["channel"]) != ("pilot","full","EEG Fpz-Cz"):
        raise ValueError("Aşama 04 pilot tam kayıt sözleşmesi değişti.")
    seed = cfg["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(cfg["cpu_threads"])
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    train = EpochDataset("pilot","train","full",(cfg["channel"],))
    valid = EpochDataset("pilot","validation","full",(cfg["channel"],))
    meta = pd.read_csv(STORE / "epochs.csv",usecols=["subject","recording","epoch_index","pilot_role"])
    split = json.loads((SPLITS/"pilot_subjects.json").read_text())["roles"]
    final = json.loads((SPLITS/"final_subjects.json").read_text())["roles"]
    train_people = set(meta.subject.iloc[train.indices])
    valid_people = set(meta.subject.iloc[valid.indices])
    assert train_people == set(split["train"]) and valid_people == set(split["validation"])
    assert (len(train_people),len(valid_people)) == (16,4) and not train_people & valid_people
    assert not (train_people | valid_people) & set(final["test"])
    assert not np.intersect1d(train.indices,valid.indices).size
    fit_hash = hashlib.sha256(train.indices.astype("<i8").tobytes()).hexdigest()
    assert train.parameters["row_sha256"] == valid.parameters["row_sha256"] == fit_hash
    assert train.parameters["fit_role"] == "train" and train.parameters["certified_after_quality_gate"]
    model = PilotCNN().cpu()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(),lr=cfg["learning_rate"],weight_decay=cfg["weight_decay"])
    # Disposable forward/backward verification, followed by a seeded reset.
    x,y,_ = train.batch(np.arange(8))
    output = model(torch.from_numpy(x))
    loss = criterion(output,torch.from_numpy(y))
    assert output.shape == (8,5) and torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    smoke_loss = loss.item()
    torch.manual_seed(seed)
    model = PilotCNN().cpu()
    optimizer = torch.optim.AdamW(model.parameters(),lr=cfg["learning_rate"],weight_decay=cfg["weight_decay"])
    batch = cfg["batch_size"]
    majority = int(np.argmax(np.bincount(train.labels,minlength=5)))
    ref_preds = np.full(len(valid.labels),majority,dtype=np.int64)
    reference = scores(confusion(valid.labels,ref_preds))
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    save_json(OUT/"architecture.json",{"input":[None,3000,1],"output":[None,5],
              "trainable_parameters":params,"layers":str(model),
              "feature_shapes":[[12,750],[12,250],[16,250],[16,125],[24,125],[48],[24],[5]],
              "smoke_loss":smoke_loss})
    proc = psutil.Process()
    cpu_start = proc.cpu_times()
    samples = [proc.memory_info().rss]
    stop = Event()
    def monitor():
        while not stop.wait(.5):
            samples.append(proc.memory_info().rss)
    monitor_thread = Thread(target=monitor,daemon=True)
    monitor_thread.start()
    history,best = [],-1.
    started = perf_counter()
    stop_reason = "Planlanan kısa pilot tamamlandı."
    try:
        for epoch in range(1,cfg["max_epochs"]+1):
            start = perf_counter()
            train_metrics,_ = run_epoch(model,train,criterion,batch,optimizer=optimizer,seed=seed+epoch)
            training_seconds = perf_counter()-start
            val_metrics,_ = run_epoch(model,valid,criterion,batch)
            elapsed = perf_counter()-start
            row={"epoch":epoch,"epoch_seconds":elapsed,"training_seconds":training_seconds,
                 "train_batch_median_ms":train_metrics["median_batch_ms"],
                 "val_batch_median_ms":val_metrics["median_batch_ms"]}
            for prefix,result in (("train",train_metrics),("val",val_metrics)):
                row.update({f"{prefix}_{key}":result[key] for key in ("loss","accuracy","macro_f1")})
            history.append(row)
            improved = val_metrics["macro_f1"] > best
            if improved:
                best = val_metrics["macro_f1"]
                temporary = CHECKPOINT.with_suffix(".tmp")
                torch.save({"model_state":model.state_dict(),"epoch":epoch,
                            "validation_macro_f1":best,"channel":cfg["channel"],
                            "classes":list(CLASSES),"fit_row_sha256":fit_hash},temporary)
                temporary.replace(CHECKPOINT)
            save_json(OUT/"history.json",history)
            pd.DataFrame(history).to_csv(OUT/"history.csv",index=False)
            print(f"Epoch {epoch}: {elapsed:.1f} sn | train loss {row['train_loss']:.4f} | "
                  f"val loss {row['val_loss']:.4f} | val macro-F1 {best:.4f} (en iyi)",flush=True)
            if elapsed > cfg["epoch_limit_seconds"] and epoch < cfg["max_epochs"]:
                stop_reason = "Ölçülen epoch süresi pilot zaman sınırını aştı."
                break
    finally:
        stop.set()
        monitor_thread.join()
    elapsed = perf_counter()-started
    cpu_end = proc.cpu_times()
    cpu_seconds = cpu_end.user + cpu_end.system - cpu_start.user - cpu_start.system
    logical = psutil.cpu_count() or 1
    saved = torch.load(CHECKPOINT,weights_only=True,map_location="cpu")
    assert saved["fit_row_sha256"] == fit_hash
    restored = PilotCNN()
    restored.load_state_dict(saved["model_state"],strict=True)
    restored.eval()
    with torch.inference_mode():
        probe = torch.from_numpy(valid.batch(np.arange(8))[0])
        original = PilotCNN()
        original.load_state_dict(saved["model_state"],strict=True)
        original.eval()
        torch.testing.assert_close(restored(probe),original(probe),rtol=0,atol=0)
    cnn,pred = run_epoch(restored,valid,criterion,batch)
    assert np.isclose(cnn["macro_f1"],saved["validation_macro_f1"])
    pred = np.concatenate(pred)
    subjects = meta.subject.iloc[valid.indices].to_numpy()
    subject_rows=[]
    for subject in sorted(valid_people):
        mask=subjects==subject
        for name,output in (("reference",ref_preds),("cnn",pred)):
            result=scores(confusion(valid.labels[mask],output[mask]))
            subject_rows.append({"subject":subject,"model":name,"epochs":int(mask.sum()),
                "accuracy":result["accuracy"],"macro_f1":result["macro_f1"],
                "present_classes":sum(entry["support"]>0 for entry in result["classes"])})
    pd.DataFrame(subject_rows).to_csv(OUT/"participant_metrics.csv",index=False)
    predictions=meta.iloc[valid.indices][["subject","recording","epoch_index"]].copy()
    predictions["label_id"]=valid.labels
    predictions["cnn_prediction"]=pred
    predictions["reference_prediction"]=ref_preds
    predictions.to_csv(OUT/"validation_predictions.csv",index=False)
    save_json(OUT/"evaluation.json",{"reference":reference,"reference_class":CLASSES[majority],
        "cnn":cnn,"best_epoch":saved["epoch"],"train_epochs":len(train.labels),"validation_epochs":len(valid.labels),
        "train_subjects":sorted(train_people),"validation_subjects":sorted(valid_people),
        "subject_overlap":0,"final_test_subject_overlap":0,"checkpoint_reload_verified":True,
        "seed":seed,"fit_row_sha256":fit_hash,"stop_reason":stop_reason,
        "resources":{"total_fit_seconds":elapsed,"first_epoch_seconds":history[0]["epoch_seconds"],
            "peak_rss_bytes":max(samples),"start_rss_bytes":samples[0],
            "cpu_process_seconds":cpu_seconds,"cpu_mean_core_equivalents":cpu_seconds/elapsed,
            "cpu_mean_host_percent":100*cpu_seconds/(elapsed*logical),
            "logical_cpus":logical,"torch_threads":torch.get_num_threads(),
            "torch_cuda_build":torch.version.cuda,"cuda_available":torch.cuda.is_available(),
            "torch":str(torch.__version__),"python":platform.python_version()}})
    print(f"En iyi epoch {saved['epoch']} | doğrulama macro-F1 {cnn['macro_f1']:.4f}",flush=True)


if __name__=="__main__":
    main()

