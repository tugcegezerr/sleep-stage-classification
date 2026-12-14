"""EEG kalite kapısı. Kesin kusur maskeleri ve ayrı inceleme bayrakları."""
import hashlib
import json
import time

import numpy as np
import pandas as pd

from prepare_dataset import CHANNELS, CLASSES, META, OUT, ROOT, SAMPLES, SPLITS, STORE, save_json

PARAMS = ROOT / "configs/stage03_training_statistics.json"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def prepare_quality():
    timer = time.perf_counter()
    frame = pd.read_csv(STORE / "epochs.csv")
    signal = np.load(STORE / "eeg.npy", mmap_mode="r")
    assert len(frame) == len(signal) and np.array_equal(frame.row,np.arange(len(signal)))
    # Use the source/label mask even when repeating this analysis.
    frame["valid_before_qc"] = frame.get("valid_before_qc",frame.valid)
    frame["wake30_before_qc"] = frame.get("wake30_before_qc",frame.wake30_eligible)
    frame["signal_before_qc"] = frame.get("signal_before_qc",frame.signal_valid)
    fields = ("nan_samples","inf_samples","flat","low_range","large_amplitude","abrupt_step")
    measures = {name:np.zeros((len(frame),2),dtype=np.int32) for name in fields}
    duplicate = np.zeros(len(frame),dtype=bool)
    missing = ~frame.signal_before_qc.to_numpy()
    raw_seen = {}
    manifest = read_json(META / "manifest_full_cassette.json")
    raw_hashes = {r["psg"][:6]:r["psg_sha256"] for r in manifest}
    if set(raw_hashes) != set(frame.recording):
        raise ValueError("Eksik PSG veya metadata kaydı.")
    for recording, group in frame.groupby("recording",sort=False):
        pos = group.row.to_numpy()
        if not np.array_equal(group.epoch_index,np.arange(len(group))) or not np.array_equal(pos,np.arange(pos[0],pos[0]+len(pos))):
            raise ValueError(f"Eksik epoch veya kesintili depo: {recording}")
        eeg_hash = hashlib.sha256()
        for start in range(pos[0],pos[-1]+1,128):
            stop = min(start+128,pos[-1]+1)
            block = signal[start:stop]
            eeg_hash.update(block)
            measures["nan_samples"][start:stop] = np.isnan(block).sum(axis=2)
            measures["inf_samples"][start:stop] = np.isinf(block).sum(axis=2)
            with np.errstate(invalid="ignore"):
                span = np.ptp(block,axis=2)
                measures["flat"][start:stop] = span==0
                measures["low_range"][start:stop] = span<=1
                measures["large_amplitude"][start:stop] = np.max(np.abs(block),axis=2)>150
                measures["abrupt_step"][start:stop] = np.max(np.abs(np.diff(block,axis=2)),axis=2)>75
        for key in (("raw",raw_hashes[recording]),("eeg",eeg_hash.hexdigest())):
            prior = raw_seen.setdefault(key,recording)
            if prior!=recording:
                duplicate[pos] = True
    fatal_finite = (measures["nan_samples"]+measures["inf_samples"]).any(axis=1)
    fatal_flat = measures["flat"].any(axis=1)
    frame["qc_signal_reject"] = missing | fatal_finite | fatal_flat | duplicate
    frame["signal_valid"] = ~frame.qc_signal_reject
    frame["valid"] = frame.valid_before_qc & frame.signal_valid
    frame["wake30_eligible"] = frame.wake30_before_qc & frame.signal_valid
    reasons = np.full(len(frame),"",dtype=object)
    for mask,name in ((missing,"missing_or_header_range"),(fatal_finite,"nan_inf"),
                      (fatal_flat,"flat_30s"),(duplicate,"duplicate_recording")):
        reasons[mask] = [f"{old}+{name}".strip("+") for old in reasons[mask]]
    frame["qc_reject_reason"]=reasons
    summary_rows = []
    for i,suffix in enumerate(("fpz","pz")):
        for name in fields:
            frame[f"qc_{name}_{suffix}"] = measures[name][:,i]
        summary_rows.append({
            "channel":CHANNELS[i],
            **{k:int((v[:,i]>0).sum()) for k,v in measures.items()},
            "rail_epochs":int((frame[f"rail_{suffix}"]>0).sum()),
        })
    counts=[]
    for scenario,prev,now in (("full","valid_before_qc","valid"),("wake30","wake30_before_qc","wake30_eligible")):
        for i,label in enumerate(CLASSES):
            counts.append({"scenario":scenario,"label":label,
                           "before":int((frame[prev]&frame.label_id.eq(i)).sum()),
                           "after":int((frame[now]&frame.label_id.eq(i)).sum())})
    pd.DataFrame(counts).to_csv(OUT/"quality_before_after.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(summary_rows).to_csv(OUT/"eeg_quality_flags.csv",index=False,encoding="utf-8-sig")
    frame.loc[frame.qc_signal_reject,["row","recording","epoch_index","qc_reject_reason"]].to_csv(
        OUT/"eeg_quality_exclusions.csv",index=False,encoding="utf-8-sig")
    marker = {"completed_before_final_fit":True,"verified_recordings":len(raw_hashes),
              "duplicate_recording_epochs":int(duplicate.sum()),"missing_or_range_epochs":int(missing.sum()),
              "nonfinite_epochs":int(fatal_finite.sum()),"flat_30s_epochs":int(fatal_flat.sum()),
              "rejected_signal_epochs":int(frame.qc_signal_reject.sum()),
              "removed_valid_epochs":int((frame.valid_before_qc & ~frame.valid).sum()),
              "before_valid":int(frame.valid_before_qc.sum()),"after_valid":int(frame.valid.sum()),
              "before_wake30":int(frame.wake30_before_qc.sum()),"after_wake30":int(frame.wake30_eligible.sum()),
              "seconds":time.perf_counter()-timer,"channels":summary_rows}
    temp = STORE/"epochs.qc.csv"
    frame.to_csv(temp,index=False)
    temp.replace(STORE/"epochs.csv")
    save_json(OUT/"quality_gate.json",marker)
    return signal,frame,marker


def certify_training_statistics(signal,frame,marker):
    params = read_json(PARAMS)
    certified={}
    for pool,runs in params["runs"].items():
        train_ids=read_json(SPLITS/f"{pool}_subjects.json")["roles"]["train"]
        for scenario, prior in runs.items():
            mask = frame.subject.isin(train_ids) & frame.valid
            if scenario=="wake30":
                mask &= frame.wake30_eligible
            rows = frame.row[mask].to_numpy(dtype="<i8")
            fingerprint = hashlib.sha256(rows.tobytes()).hexdigest()
            counts = np.bincount(frame.label_id[mask],minlength=5)
            n = int(counts.sum())
            if (counts==0).any():
                raise ValueError("Kalite kontrolü sonrası eğitimde eksik sınıf.")
            unchanged=(train_ids==prior["subjects"] and fingerprint==prior["row_sha256"]
                       and counts.tolist()==list(prior["class_counts"].values()))
            if unchanged:
                mean,std=prior["mean"],prior["std"]
            else:
                total,ss=np.zeros(2),np.zeros(2)
                for start in range(0,n,256):
                    data=signal[rows[start:start+256]].astype(np.float64)
                    total+=data.sum(axis=(0,2))
                    ss+=np.einsum("ncs,ncs->c",data,data)
                mean=total/(n*SAMPLES)
                std=np.sqrt(ss/(n*SAMPLES)-mean**2)
                mean,std=mean.tolist(),std.tolist()
            certified.setdefault(pool,{})[scenario]={
                "fit_role":"train","subjects":train_ids,"epochs":n,"row_sha256":fingerprint,
                "mean":mean,"std":std,"class_counts":dict(zip(CLASSES,counts.tolist())),
                "class_weight":dict(zip(CLASSES,(n/(5*counts)).tolist())),
                "certified_after_quality_gate":True,"reused_identical_signal_moments":unchanged}
    params["runs"]=certified
    params["status"]="certified_after_quality_gate"
    save_json(PARAMS,params)
    prep=read_json(OUT/"preparation.json")
    prep.update(valid_epochs=marker["after_valid"],wake30_epochs=marker["after_wake30"])
    save_json(OUT/"preparation.json",prep)


if __name__=="__main__":
    certify_training_statistics(*prepare_quality())

