"""Aşama 02: kişi kapsamı ve ham dijital uç değerlerin süre analizi."""
from collections import Counter
import json
from pathlib import Path

import numpy as np
import pandas as pd

from dataset_inventory import RAW, REPORT, ROOT
from validate_dataset import header, digital_records

OUT = ROOT / "reports/methodology"
LABELS = ["W", "N1", "N2", "N3", "REM"]


def read(name):
    return pd.read_csv(REPORT / f"{name}.csv")


def scan_rails(path, recording):
    info = header(path)
    raw = digital_records(path, info)
    start = 0
    for channel in info["channels"]:
        stop = start + channel["samples"]
        values = raw[:, start:stop].reshape(-1)
        start = stop
        for side in ("min", "max"):
            hits = values == channel[f"digital_{side}"]
            edges = np.flatnonzero(np.diff(hits, prepend=False, append=False))
            lengths = edges[1::2] - edges[::2]
            hist = Counter(lengths.tolist())
            yield {
                "recording": recording, "channel": channel["channel"], "side": side,
                "hz": channel["hz"], "samples": int(len(hits)),
                "hits": int(lengths.sum()), "runs": int(len(lengths)),
                "longest_seconds": float(lengths.max(initial=0) / channel["hz"]),
                "runs_at_least_100ms": int((lengths >= .1 * channel["hz"]).sum()),
                "run_length_samples_histogram": json.dumps(dict(sorted(hist.items()))),
            }


def run():
    OUT.mkdir(exist_ok=True)
    subjects = read("subject_statistics").set_index("subject")
    recordings = read("recording_statistics")
    inventory = read("dataset_inventory")
    counts = read("recording_class_distribution")
    classes = read("class_distribution")
    annotations = read("annotation_inventory")
    previous = json.loads((REPORT / "dataset_summary.json").read_text(encoding="utf-8"))
    assert inventory.present.all() and inventory.sha256_ok.all()
    assert len(inventory) == 78 and len(recordings) == 39 and len(subjects) == 20
    assert set(inventory.name) == {path.name for path in RAW.glob("*.edf")}
    assert int(inventory.bytes.sum()) == previous["total_bytes"] == 1958854882
    assert int(recordings.seconds.sum()) == 3221400
    assert int(recordings.epochs.sum()) == 107380 and int(recordings.usable_epochs.sum()) == 106414
    assert annotations.known.all() and (annotations.onset_seconds % 30 == 0).all()
    original = classes[classes.scenario == "Orijinal"].set_index("label").epochs.to_dict()
    assert original == dict(zip(
        ["Sleep stage W", "Sleep stage 1", "Sleep stage 2", "Sleep stage 3", "Sleep stage 4",
         "Sleep stage R", "Movement time", "Sleep stage ?"],
        [72391, 2804, 17799, 3370, 2333, 7717, 61, 905]))
    subject_rows, support = [], []
    for scenario in ("Beş sınıf", "Beş sınıf + 30 dk"):
        pivot = counts[counts.scenario == scenario].pivot_table(
            index="subject", columns="label", values="epochs", aggfunc="sum", fill_value=0
        ).reindex(index=subjects.index, columns=LABELS, fill_value=0)
        measured = classes[classes.scenario == scenario].set_index("label").epochs
        assert pivot.sum().to_dict() == measured.to_dict()
        assert int(pivot.sum().sum()) == (106414 if scenario == "Beş sınıf" else 42307)
        for label in LABELS:
            values = pivot[label].astype(int)
            support.append(dict(scenario=scenario, label=label, people=int((values > 0).sum()),
                                min=int(values.min()), median=float(values.median()),
                                max=int(values.max()), total=int(values.sum()),
                                absent=" ".join(values.index[values == 0])))
        detail = pivot.assign(total=pivot.sum(axis=1)).join(subjects[["recordings", "age"]])
        for label in LABELS:
            detail[f"{label}_pct"] = 100 * detail[label] / detail.total
        subject_rows.append(detail.assign(scenario=scenario).reset_index())
    people = pd.concat(subject_rows, ignore_index=True)
    stage_support = pd.DataFrame(support)
    assert recordings.wake_removed.sum() == 64107
    rails = pd.DataFrame(row for item in inventory[inventory.role == "psg"].itertuples()
                         for row in scan_rails(RAW / item.name, item.recording))
    rail_group = rails.groupby(["recording", "channel"]).hits.sum()
    prior_rail = read("channel_statistics").set_index(["recording", "channel"])
    assert rail_group.to_dict() == prior_rail.rail_samples.to_dict()
    assert int((rail_group > 0).sum()) == 44
    assert prior_rail.reset_index().groupby("channel").hz.unique().map(list).to_dict() == {
        "EEG Fpz-Cz": [100.0], "EEG Pz-Oz": [100.0], "EOG horizontal": [100.0],
        "EMG submental": [1.0], "Event marker": [1.0], "Resp oro-nasal": [1.0], "Temp rectal": [1.0]}
    by_channel = rails.groupby("channel").agg(
        hits=("hits", "sum"), samples_both_sides=("samples", "sum"),
        runs=("runs", "sum"), longest_seconds=("longest_seconds", "max"),
        runs_at_least_100ms=("runs_at_least_100ms", "sum"))
    by_channel["samples"] = by_channel.pop("samples_both_sides") // 2
    by_channel["hit_percent"] = 100 * by_channel.hits / by_channel.samples
    by_channel["affected_nights"] = (rail_group > 0).groupby("channel").sum()
    rails["side_hit_percent"] = 100 * rails.hits / rails.samples
    for name, frame in (("subject_stage_support", people), ("stage_support", stage_support),
                        ("digital_rail_runs", rails), ("digital_rail_summary", by_channel.reset_index())):
        frame.to_csv(OUT / f"{name}.csv", index=False, encoding="utf-8-sig")
    return people, stage_support, by_channel


if __name__ == "__main__":
    people, stage_support, by_channel = run()
    print(people.groupby("scenario").total.agg(["min", "median", "max"]).to_string())
    print(stage_support.to_string(index=False))
    print(by_channel.to_string())

