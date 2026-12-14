"""Aşama 03: bağımsız tutarlılık denetimi, ölçümler ve grafikler."""
import hashlib
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import psutil

from epoch_dataset import EpochDataset, standardize
from prepare_dataset import (CHANNELS, CLASSES, EDA, OUT, ROOT, SAMPLES, SPLITS, STORE,
                             read_signal_epochs, save_json)
from dataset_inventory import RAW, META, digest, epoch_grid
from validate_dataset import inspect_pair
import json


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def audit():
    metadata = pd.read_csv(STORE / "epochs.csv")
    people = pd.read_csv(EDA / "subject_statistics.csv")
    report = load_json(OUT / "preparation.json")
    qc = load_json(OUT / "quality_gate.json")
    configs = load_json(ROOT / "configs/stage03_training_statistics.json")["runs"]
    signal = np.load(STORE / "eeg.npy", mmap_mode="r")
    assert signal.shape == (416424,2,3000) and signal.dtype == np.float32
    assert np.array_equal(metadata.row.to_numpy(),np.arange(len(signal)))
    assert len(metadata) == len(signal) and metadata.valid.sum() == qc["after_valid"]
    assert metadata.wake30_eligible.sum() == qc["after_wake30"]
    assert metadata.loc[~metadata.valid,"label_id"].eq(-1).all() or metadata.loc[
        ~metadata.valid & metadata.label_id.ge(0),"qc_signal_reject"].all()
    assert qc["completed_before_final_fit"] and all(
        params["certified_after_quality_gate"] for runs in configs.values() for params in runs.values())
    assert (metadata.onset_seconds == metadata.epoch_index*30).all()
    assert not (metadata.wake30_eligible & ~metadata.valid).any()
    manifest = load_json(META / "manifest_full_cassette.json")
    for row in manifest:
        for role in ("psg","hypnogram"):
            assert digest(RAW / row[role]) == row[f"{role}_sha256"]
    by_recording = metadata.groupby("recording", sort=False)
    for pair in [manifest[0], next(r for r in manifest if r["psg"].startswith("SC4362")), manifest[-1]]:
        psg,hyp = (RAW / pair[k] for k in ("psg","hypnogram"))
        info, annotations = inspect_pair(psg,hyp)
        labels,_,_ = epoch_grid(info["duration_seconds"],annotations)
        group = by_recording.get_group(psg.name[:6])
        assert labels.tolist() == group.original_label.tolist()
        data = next(read_signal_epochs(psg, info=info))[1]
        assert np.array_equal(data,signal[group.row.iloc[:len(data)]])
    assignments = {pool: load_json(SPLITS / f"{pool}_subjects.json")["roles"] for pool in configs}
    assert tuple(map(len, assignments["pilot"].values())) == (16,4)
    assert tuple(map(len, assignments["final"].values())) == (54,12,12)
    pilot_ids = set().union(*map(set,assignments["pilot"].values()))
    assert pilot_ids <= set(assignments["final"]["train"])
    class_rows, person_rows, stat_rows = [], [], []
    for pool, roles in assignments.items():
        assert sum(map(len,roles.values())) == len(set().union(*map(set,roles.values())))
        for role, ids in roles.items():
            assigned = metadata[f"{pool}_role"].eq(role)
            assert np.array_equal(assigned,metadata.subject.isin(ids))
            for scenario in (("full","wake30") if role=="train" else ("full",)):
                mask = assigned & metadata.valid
                if scenario=="wake30":
                    mask &= metadata.wake30_eligible
                indices = metadata.row[mask].to_numpy(dtype="<i8")
                counts = np.bincount(metadata.label_id[mask], minlength=5)
                assert (counts>0).all()
                class_rows.extend(dict(pool=pool,role=role,scenario=scenario,label=label,epochs=int(count))
                                  for label,count in zip(CLASSES,counts))
                if role!="train":
                    continue
                param = configs[pool][scenario]
                assert param["subjects"] == ids and param["epochs"] == len(indices)
                assert param["row_sha256"] == hashlib.sha256(indices.tobytes()).hexdigest()
                np.testing.assert_allclose(list(param["class_weight"].values()),len(indices)/(5*counts))
                assert list(param["class_counts"].values()) == counts.tolist()
                stat_rows.append((indices,param))
            person_rows.extend(dict(pool=pool,role=role,subject=r.subject,age=r.age,recordings=r.recordings)
                               for r in people[people.subject.isin(ids)].itertuples())
    # Recompute moments using only exact role-filtered memmap rows.
    for indices,param in stat_rows:
        n = len(indices)*SAMPLES
        total,ss = np.zeros(2),np.zeros(2)
        for offset in range(0,len(indices),512):
            block = signal[indices[offset:offset+512]].astype(np.float64)
            total += block.sum(axis=(0,2))
            ss += np.square(block).sum(axis=(0,2))
        np.testing.assert_allclose(param["mean"],total/n,rtol=1e-10,atol=1e-9)
        np.testing.assert_allclose(param["std"],np.sqrt(ss/n-(total/n)**2),rtol=1e-10,atol=1e-9)

    first = EpochDataset()
    two = EpochDataset(channels=CHANNELS)
    xn,yn,ok = two.batch(np.arange(32))
    assert xn.shape == (32,3000,2) and xn.dtype == np.float32 and yn.shape == (32,)
    assert first.batch([0])[0].shape == (1,3000,1)
    alternate = EpochDataset(channels=CHANNELS[1:])
    np.testing.assert_array_equal(alternate.batch(np.arange(32))[0][...,0],xn[...,1])
    seq = EpochDataset(sequence_length=5, channels=CHANNELS, scenario="wake30")
    anchors = seq.indices
    starts = anchors - np.minimum(seq.available-1,4)
    nights = metadata.recording.to_numpy()
    assert (nights[anchors] == nights[starts]).all()
    invalid = (~(metadata.valid & metadata.wake30_eligible & metadata.final_role.eq("train"))).to_numpy()
    cumulative = np.r_[0,np.cumsum(invalid)]
    assert ((cumulative[anchors+1]-cumulative[starts])==0).all()
    sx,sy,sm = seq.batch([0,1,2,3,4])
    assert sx.shape == (5,5,3000,2) and sy.shape == (5,) and not sm[0,:-1].any()
    assert (sx[~sm]==0).all()
    for role in ("validation","test"):
        assert np.array_equal(EpochDataset(role=role).indices,EpochDataset(role=role,scenario="wake30").indices)
    # Warm-cache sequential timing, excluding CSV parse and dataset initialization.
    start = time.perf_counter()
    for b in range(64):
        two.batch(np.arange(32*b,32*(b+1)))
    seconds = time.perf_counter()-start
    quality = metadata.groupby("final_role").agg(epochs=("row","size"),
        invalid_epochs=("valid",lambda x: (~x).sum()), rail_fpz=("rail_fpz","sum"),rail_pz=("rail_pz","sum")).reset_index()
    quality["rail_epochs"] = metadata.assign(hit=(metadata.rail_fpz+metadata.rail_pz)>0).groupby("final_role").hit.sum().reindex(quality.final_role).to_numpy()
    distribution = pd.DataFrame(class_rows)
    participants = pd.DataFrame(person_rows)
    for name, frame in (("class_distribution",distribution),("participants",participants),("signal_quality",quality)):
        frame.to_csv(OUT/f"{name}.csv",index=False,encoding="utf-8-sig")
    figures = OUT/"figures"
    figures.mkdir(exist_ok=True)
    def plot(name, frame, title, ylabel):
        ax=frame.plot.bar(figsize=(8,4),rot=0)
        ax.set(title=title,ylabel=ylabel)
        fig=ax.figure
        fig.tight_layout()
        fig.savefig(figures/f"{name}.png",dpi=140)
        plt.close(fig)
    final=distribution[distribution.pool.eq("final")]
    plot("01_kume_siniflari",final[final.scenario.eq("full")].pivot(index="label",columns="role",values="epochs").reindex(CLASSES),
         "Tam geçerli epoch · nihai kümeler","Epoch")
    final_people=participants[participants.pool.eq("final")]
    ages=pd.cut(final_people.age,[0,34,49,64,79,110],labels=["≤34","35–49","50–64","65–79","80–101"])
    plot("02_katilimci_yas",pd.crosstab(ages,final_people.role),"Yaş gruplarına göre katılımcılar","Katılımcı")
    plot("03_egitim_senaryolari",final[final.role.eq("train")].pivot(index="label",columns="scenario",values="epochs").reindex(CLASSES),
         "Nihai eğitim · tam ve ±30 dk","Epoch")
    row=int(two.indices[0])
    raw=signal[row,0]
    standardized=standardize(signal[row],two.parameters,(0,1))[0]
    fig,axes=plt.subplots(2,1,figsize=(9,5),sharex=True)
    for ax,y,label in zip(axes,(raw,standardized),("EEG (µV)","Z-skor")):
        ax.plot(np.arange(SAMPLES)/100,y,lw=.7)
        ax.set_ylabel(label)
    axes[0].set_title(f"Fpz–Cz · {metadata.recording.iloc[row]} · epoch {metadata.epoch_index.iloc[row]}")
    axes[1].set_xlabel("Saniye")
    fig.tight_layout()
    fig.savefig(figures/"04_standardizasyon.png",dpi=140)
    plt.close(fig)
    plot("05_sinif_agirliklari",pd.DataFrame({k:v["class_weight"] for k,v in configs["final"].items()}),
         "Nihai eğitim · sınıf ağırlıkları","Kayıp çarpanı")
    plot("06_sinyal_kalitesi",quality.set_index("final_role")[["invalid_epochs","rail_epochs"]].rename(
        columns={"invalid_epochs":"Geçersiz epoch","rail_epochs":"EEG sınır teması bayraklı"}),
        "Kalite bayrakları · nihai kümeler","Epoch")
    comparison = pd.read_csv(OUT/"quality_before_after.csv")
    overview = comparison.groupby("scenario")[["before","after"]].sum().rename(
        columns={"before":"Kalite öncesi","after":"Kalite sonrası"})
    plot("07_kalite_oncesi_sonrasi",overview,"EEG kalite kapısı · geçerli epoch","Epoch")
    metrics = {"participants": {pool:{r:len(ids) for r,ids in roles.items()} for pool,roles in assignments.items()},
               "participant_overlaps":0,"pilot_in_final_test":0,"trained_statistics_audited":4,
               "raw_sha256_after":306,"test_model_evaluated":False,
               "signal_bytes":(STORE/"eeg.npy").stat().st_size,
               "metadata_bytes":(STORE/"epochs.csv").stat().st_size,
               "free_disk_after_bytes":psutil.disk_usage(str(STORE)).free,
               "audit_rss_sample_bytes":psutil.Process().memory_info().rss,
               "batch32_sequential_seconds":seconds/64,"epoch_per_second":2048/seconds,
               "batch_benchmark_windows":64}
    save_json(OUT/"leakage_and_resources.json",metrics)
    print(json.dumps(metrics,ensure_ascii=False))


if __name__=="__main__":
    audit()

