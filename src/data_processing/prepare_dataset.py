"""Kalibre EEG deposu, grup ayrımları ve yalnız eğitimden öğrenilen parametreler."""
from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

import numpy as np
import pandas as pd
import psutil

from dataset_inventory import ROOT, RAW, META, REPORT, EPOCH, FIVE, LABELS, digest, epoch_grid
from validate_dataset import digital_records, header, inspect_pair, physical

STORE = ROOT / "data/processed"
SPLITS = ROOT / "data/splits"
OUT = ROOT / "reports/data_preparation"
EDA = REPORT / "full_sleep_cassette"
CHANNELS = ("EEG Fpz-Cz", "EEG Pz-Oz")
CLASSES = ("W", "N1", "N2", "N3", "REM")
SAMPLES = 3000
SEED = 20261210
BLOCK = 128


def save_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def read_signal_epochs(path, channels=CHANNELS, info=None):
    """Hipnogramsız, doğal 100 Hz EEG. Her blok (epoch, kanal, örnek)."""
    info = header(path) if info is None else info
    offsets = {}
    position = 0
    for channel in info["channels"]:
        stop = position + channel["samples"]
        offsets[channel["channel"]] = (position, stop, channel)
        position = stop
    if len(offsets) != len(info["channels"]) or not channels or len(set(channels)) != len(channels):
        raise ValueError("Belirsiz EDF veya istenen kanal sırası.")
    selected = [offsets[name] for name in channels]
    for _, _, channel in selected:
        if (channel["hz"] != 100
                or channel["unit"].lower().replace("µ", "u") != "uv"
                or channel["digital_min"] >= channel["digital_max"]
                or channel["physical_min"] >= channel["physical_max"]):
            raise ValueError(f"Beklenmeyen EEG kalibrasyonu: {channel}")
    raw = digital_records(path, info)
    epochs = int(info["duration_seconds"] // EPOCH)
    for start in range(0, epochs, BLOCK):
        stop = min(start + BLOCK, epochs)
        data = np.empty((stop-start, len(selected), SAMPLES), dtype=np.float32)
        rails = np.empty((stop-start, len(selected)), dtype=np.int32)
        valid = np.ones(stop-start, dtype=bool)
        for i, (left, right, channel) in enumerate(selected):
            per_record = channel["samples"]
            first = start*SAMPLES
            begin, skip = divmod(first,per_record)
            end = (stop*SAMPLES+per_record-1)//per_record
            values = raw[begin:end,left:right].reshape(-1)[skip:skip+(stop-start)*SAMPLES]
            values = values.reshape(stop-start,SAMPLES)
            low, high = channel["digital_min"], channel["digital_max"]
            data[:, i] = physical(values, channel)
            rails[:, i] = ((values == low) | (values == high)).sum(axis=1)
            valid &= ((values >= low) & (values <= high) & np.isfinite(data[:, i])).all(axis=1)
        yield start, data, rails, valid


def group_assignment(subjects, pilot_ids):
    rng = np.random.default_rng(SEED)
    class_cols = [f"Beş sınıf / {c}" for c in CLASSES]
    indexed = subjects.set_index("subject")
    # Balance age brackets, aggregate class support, per-class presence and night counts.
    features = pd.concat([
        pd.get_dummies(pd.cut(indexed.age, [0, 34, 49, 64, 79, 110]), dtype=float),
        indexed[class_cols].fillna(0), indexed[class_cols].fillna(0).gt(0).astype(float),
        indexed[["recordings"]]
    ], axis=1)

    def allocate(ids, sizes, fixed=()):
        ids = sorted(ids)
        values = features.loc[ids].to_numpy()
        fixed_total = features.loc[list(fixed)].to_numpy().sum(axis=0) if fixed else np.zeros(values.shape[1])
        total = values.sum(axis=0) + fixed_total
        counts = np.array(sizes)
        targets = (counts + np.array([len(fixed), *([0] * (len(sizes)-1))]))[:, None] / (len(ids)+len(fixed)) * total
        best, best_cost = None, np.inf
        for _ in range(6000):
            perm = rng.permutation(len(ids))
            groups = np.split(perm, counts.cumsum()[:-1])
            observed = np.array([values[group].sum(axis=0) for group in groups])
            observed[0] += fixed_total
            if (observed[:, 5:10] <= 0).any():
                continue
            cost = ((observed-targets)**2 / np.maximum(targets, 1)**2).sum()
            if cost < best_cost:
                best, best_cost = groups, cost
        if best is None:
            raise RuntimeError("Beş sınıfı kapsayan grup ayrımı bulunamadı.")
        lists = [[ids[i] for i in group] for group in best]
        lists[0].extend(fixed)
        return {role: sorted(group) for role, group in zip(("train", "validation", "test"), lists)}

    return {
        "pilot": allocate(pilot_ids, (16, 4)),
        "final": allocate(set(indexed.index)-set(pilot_ids), (34, 12, 12), fixed=pilot_ids),
    }


def load_roles(people, pilot_ids):
    split_paths = {name: SPLITS / f"{name}_subjects.json" for name in ("pilot", "final")}
    if not any(path.exists() for path in split_paths.values()):
        return group_assignment(people, pilot_ids)

    roles = {}
    for name, expected, sizes in (
        ("pilot", set(pilot_ids), {"train": 16, "validation": 4}),
        ("final", set(people.subject), {"train": 54, "validation": 12, "test": 12}),
    ):
        path = split_paths[name]
        if not path.is_file():
            raise FileNotFoundError(f"Katılımcı ayrımı eksik: {path}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        split = payload["roles"]
        assigned = [subject for group in split.values() for subject in group]
        if (payload["seed"] != SEED or {role: len(ids) for role, ids in split.items()} != sizes
                or len(assigned) != len(set(assigned)) or set(assigned) != expected):
            raise ValueError(f"Katılımcı ayrımı veri kümesiyle uyuşmuyor: {path}")
        roles[name] = split
    if not set(pilot_ids).issubset(roles["final"]["train"]):
        raise ValueError("Pilot katılımcıları final eğitim kümesinde olmalıdır.")
    return roles


def prepare():
    if (STORE / "eeg.npy").exists():
        raise FileExistsError("Mevcut depo veya hazırlık dosyası var.")
    OUT.mkdir(parents=True, exist_ok=True)
    STORE.mkdir(parents=True, exist_ok=True)
    SPLITS.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((META / "manifest_full_cassette.json").read_text())
    baseline = json.loads((META / "manifest.json").read_text())
    pilot_ids = sorted({r["psg"][:5] for r in baseline})
    expected = json.loads((EDA / "dataset_summary.json").read_text(encoding="utf-8"))
    people = pd.read_csv(EDA / "subject_statistics.csv")
    roles = load_roles(people, pilot_ids)
    recs = pd.read_csv(EDA / "recording_statistics.csv").set_index("recording")
    rows_total = expected["epochs"]
    shape = (rows_total, 2, SAMPLES)
    free = shutil.disk_usage(STORE).free
    if free < np.prod(shape).item()*4 + 500_000_000:
        raise OSError("Sinyal deposu için boş alan yetersiz.")
    # Incomplete staging files are overwritten on a fresh preparation run.
    eeg = np.lib.format.open_memmap(STORE / "eeg.build.npy", mode="w+", dtype="float32", shape=shape)
    tables = []
    # Aggregate population moments only for each designated training pool and selection.
    moments = {(pool, scenario): [np.zeros(2), np.zeros(2), np.zeros(5, dtype=np.int64), hashlib.sha256()]
               for pool in roles for scenario in ("full", "wake30")}
    offset = 0
    rss_peak = 0
    timer = time.perf_counter()
    for number, pair in enumerate(manifest, 1):
        psg, hyp = [RAW / pair[k] for k in ("psg", "hypnogram")]
        if any(digest(RAW / pair[k]) != pair[f"{k}_sha256"] for k in ("psg", "hypnogram")):
            raise ValueError(f"SHA-256 uyuşmazlığı: {psg.name}")
        info, annotations = inspect_pair(psg, hyp)
        stage, mixed, remainder = epoch_grid(info["duration_seconds"], annotations)
        recording, subject = psg.name[:6], psg.name[:5]
        if mixed or remainder or info["offset_seconds"] or info["gap_seconds"] or info["overlap_seconds"]:
            raise ValueError(f"Beklenmeyen zaman hizalama kusuru: {recording}")
        stage_id = np.array([CLASSES.index(FIVE[label]) if label in FIVE else -1 for label in stage], dtype=np.int8)
        asleep = np.flatnonzero(np.isin(stage, LABELS[1:6]))
        keep = np.ones(len(stage), dtype=bool)
        if asleep.size:
            keep[:max(0, asleep[0]-60)] = False
            keep[asleep[-1]+61:] = False
        role_names = {pool: next((role for role, ids in split.items() if subject in ids), "outside")
                      for pool, split in roles.items()}
        for start, data, rail, signal_ok in read_signal_epochs(psg, info=info):
            stop = start+len(data)
            ix = np.arange(start, stop)
            indices = offset+ix
            labels = stage_id[ix]
            valid = (labels >= 0) & signal_ok
            cropped = valid & keep[ix]
            eeg[offset+start:offset+stop] = data
            for pool, role in role_names.items():
                if role != "train":
                    continue
                for scenario, mask in (("full", valid), ("wake30", cropped)):
                    total, squares, classes, fingerprint = moments[pool, scenario]
                    choice = data[mask].astype(np.float64)
                    total += choice.sum(axis=(0,2))
                    squares += np.einsum("ncs,ncs->c", choice, choice)
                    classes += np.bincount(labels[mask], minlength=5)
                    fingerprint.update(indices[mask].astype("<i8").tobytes())
            tables.append(pd.DataFrame({
                "row": indices, "subject": subject, "recording": recording, "night": int(recording[-1]),
                "epoch_index": ix, "onset_seconds": ix*EPOCH,
                "start_local": [str(info["start"]+timedelta(seconds=int(i)*EPOCH)) for i in ix],
                "original_label": stage[ix], "label_id": labels, "valid": valid, "signal_valid": signal_ok,
                "wake30_eligible": cropped, "rail_fpz": rail[:,0], "rail_pz": rail[:,1],
                "pilot_role": role_names["pilot"], "final_role": role_names["final"],
            }))
        offset += len(stage)
        rss_peak = max(rss_peak, psutil.Process().memory_info().rss)
        if offset > rows_total or len(stage) != recs.loc[recording,"epochs"]:
            raise ValueError(f"Epoch sayısı uyuşmuyor: {recording}")
        if number % 25 == 0:
            print(f"PSG {number}/{len(manifest)}", flush=True)
    metadata = pd.concat(tables, ignore_index=True)
    assert offset == rows_total == len(metadata)
    for scenario, mask, name in (("full",metadata.valid,"Beş sınıf"),
                                 ("wake30",metadata.wake30_eligible,"Beş sınıf + 30 dk")):
        measured = metadata.loc[mask,"label_id"].value_counts()
        previous = {CLASSES.index(r["label"]): r["epochs"] for r in expected["classes"] if r["scenario"] == name}
        assert measured.to_dict() == previous, scenario
    assert int((metadata.rail_fpz+metadata.rail_pz).sum()) == 167912
    eeg.flush()
    del eeg
    metadata.to_csv(STORE / "epochs.csv", index=False)
    for name, split in roles.items():
        path = SPLITS / f"{name}_subjects.json"
        if not path.exists():
            save_json(path, {"seed": SEED, "roles": split})
    params = {}
    for (pool, scenario), (total, squares, counts, fingerprint) in moments.items():
        n = int(counts.sum())
        if (counts == 0).any():
            raise ValueError("Eğitimde eksik sınıf.")
        mean = total/(n*SAMPLES)
        std = np.sqrt(squares/(n*SAMPLES)-mean**2)
        params.setdefault(pool,{})[scenario] = {
            "fit_role": "train", "subjects": roles[pool]["train"], "epochs": n,
            "row_sha256": fingerprint.hexdigest(), "mean": mean.tolist(), "std": std.tolist(),
            "class_counts": dict(zip(CLASSES, counts.tolist())),
            "class_weight": dict(zip(CLASSES,(n/(5*counts)).tolist())),
        }
    save_json(ROOT / "configs/stage03_training_statistics.json",
              {"channels": CHANNELS, "units": "uV", "ddof": 0, "status": "provisional_before_quality_gate", "runs": params})
    save_json(OUT / "preparation.json", {"shape": shape, "dtype": "float32", "unit":"uV",
              "valid_epochs": int(metadata.valid.sum()), "wake30_epochs": int(metadata.wake30_eligible.sum()),
              "raw_sha256_verified": 2*len(manifest), "free_before_bytes": free,
              "record_end_rss_peak_bytes": rss_peak, "preparation_seconds": time.perf_counter()-timer})
    os.rename(STORE / "eeg.build.npy", STORE / "eeg.npy")


if __name__ == "__main__":
    prepare()

