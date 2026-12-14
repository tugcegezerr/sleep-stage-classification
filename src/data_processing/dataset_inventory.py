"""Ham EDF dosyalarından tekrarlanabilir Aşama 01 envanteri ve EDA."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import welch

from validate_dataset import LABELS, digital_records, inspect_pair, physical

ROOT = Path(__file__).resolve().parents[2]
CONFIG = json.loads((ROOT / "configs/dataset_config.json").read_text())
RAW = ROOT / CONFIG["raw_dir"]
META = ROOT / "data/interim"
REPORT = ROOT / "reports/eda"
FIGURES = ROOT / "reports/figures"
EPOCH = CONFIG["epoch_seconds"]
FIVE = dict(zip(LABELS[:6], ("W", "N1", "N2", "N3", "N3", "REM")))
MEANING = dict(zip(LABELS, ("Uyanıklık", "Evre 1", "Evre 2", "Evre 3", "Evre 4",
                          "REM", "Hareket zamanı", "Puanlanmamış")))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def epoch_grid(seconds, annotations):
    count = int(seconds // EPOCH)
    start = np.arange(count) * EPOCH
    covered = np.zeros(count, dtype=np.int32)
    touched = np.zeros(count, dtype=np.int32)
    labels = np.full(count, "<eksik/örtüşen>", dtype=object)
    for onset, duration, label in annotations:
        if duration <= 0:
            continue
        first = max(0, int(np.floor(onset / EPOCH)))
        last = min(count, int(np.ceil((onset + duration) / EPOCH)))
        if last <= first:
            continue
        sl = slice(first, last)
        touched[sl] += 1
        whole = (start[sl] >= onset) & (start[sl] + EPOCH <= onset + duration)
        covered[sl] += whole
        labels[start[sl][whole] // EPOCH] = label
    labels[(covered != 1) | (touched != 1)] = "<eksik/örtüşen>"
    return labels, int((touched > 1).sum()), int(seconds % EPOCH)


def signal_statistics(path, info, epochs, examples):
    data = digital_records(path, info)
    rows, spectra = [], {}
    start = 0
    usable = np.ones(len(epochs), dtype=bool)
    for channel in info["channels"]:
        end = start + channel["samples"]
        digital = data[:, start:end].reshape(-1)
        start = end
        values = physical(digital, channel)
        good = np.isfinite(values) & (digital >= channel["digital_min"]) & (digital <= channel["digital_max"])
        width = round(channel["hz"] * EPOCH)
        if width and len(good) >= width * len(epochs):
            usable &= good[:width * len(epochs)].reshape(len(epochs), width).all(axis=1)
        selected = values[good]
        if not len(selected):
            rows.append(channel | {"invalid_samples": int(len(values)), "constant": False})
            continue
        q25, median, q75 = np.percentile(selected, [25, 50, 75])
        iqr = q75 - q25
        rails = (digital == channel["digital_min"]) | (digital == channel["digital_max"])
        rails_fraction = float(rails.mean())
        rows.append(channel | dict(
            min=float(selected.min()), max=float(selected.max()), mean=float(selected.mean()),
            std=float(selected.std()), peak_to_peak=float(np.ptp(selected)), median=float(median),
            invalid_samples=int((~good).sum()), constant=bool(np.ptp(selected) == 0),
            rail_samples=int(rails.sum()), rail_percent=100 * rails_fraction,
            extreme_iqr_samples=int(((selected < q25 - 6 * iqr) |
                                     (selected > q75 + 6 * iqr)).sum()) if iqr else None))
        if channel["type"] in ("EEG", "EOG", "EMG", "Solunum", "Sıcaklık") and good.all():
            hz = channel["hz"]
            frequency, power = welch(values, fs=hz, nperseg=min(len(values), round(8 * hz)))
            spectra[channel["channel"]] = (frequency, power, channel["unit"])
            if np.any(frequency > 0):
                rows[-1]["dominant_hz_excluding_dc"] = float(frequency[1 + power[1:].argmax()])
        if channel["channel"] == "EEG Fpz-Cz":
            for label in LABELS[:6]:
                positions = np.flatnonzero((epochs == label) & usable)
                if label not in examples and len(positions):
                    i = positions[len(positions) // 2]
                    examples[label] = (path.name[:6], int(i) * EPOCH, channel["hz"],
                                       values[i * width:(i + 1) * width].copy())
    return rows, spectra, usable


def distribution(frame, key, name):
    grouped = frame.groupby(key)["epochs"].sum()
    return [dict(scenario=name, label=label, meaning=MEANING.get(label, label),
                 epochs=int(count), hours=count * EPOCH / 3600,
                 percent=100 * count / grouped.sum()) for label, count in grouped.items()]


def inspect_signals(psg, hyp, examples):
    info, annotations = inspect_pair(psg, hyp)
    epochs, mixed, partial = epoch_grid(info["duration_seconds"], annotations)
    rows, spectra, signal_ok = signal_statistics(psg, info, epochs, examples)
    return info, annotations, epochs, mixed, partial, rows, spectra, signal_ok


def run(figures=True, *, full_cassette=False):
    report = REPORT / "full_sleep_cassette" if full_cassette else REPORT
    figure_dir = report / "figures" if full_cassette else FIGURES
    manifest_name = "manifest_full_cassette.json" if full_cassette else "manifest.json"
    manifest = json.loads((META / manifest_name).read_text(encoding="utf-8"))
    report.mkdir(exist_ok=True)
    cache = {}
    if full_cassette:
        keys = ("recording_statistics", "channel_statistics", "annotation_inventory",
                "recording_class_distribution")
        frames = [pd.read_csv(REPORT / f"{key}.csv", keep_default_na=False) for key in keys]
        prior = pd.read_csv(REPORT / "dataset_inventory.csv")
        for recording, rows in prior.groupby("recording"):
            if len(rows) == 2 and rows.sha256_ok.all() and all(
                    (frame.recording == recording).any() for frame in frames):
                hashes = dict(zip(rows.name, rows.sha256))
                cache[recording] = (hashes, [frame[frame.recording == recording].to_dict("records")
                                             for frame in frames])
    reused = 0
    analysis_pool = ThreadPoolExecutor(max_workers=4) if full_cassette else None
    if analysis_pool:
        def analyze(row):
            examples = {}
            result = inspect_signals(RAW / row["psg"], RAW / row["hypnogram"], examples)
            return result, examples

        pending = {row["psg"]: analysis_pool.submit(analyze, row) for row in manifest
                   if row["psg"][:6] not in cache and all((RAW / row[role]).exists()
                                                         for role in ("psg", "hypnogram"))}
    else:
        pending = {}
    example_recording = None
    files, nights, channels, annotations_all, per_night, issues = [], [], [], [], [], []
    examples, pilot_spectra, pilot_annotations, hashes = {}, {}, [], {}
    expected = {row[role] for row in manifest for role in ("psg", "hypnogram")}
    unexpected = sorted(path.name for path in RAW.glob("*.edf") if path.name not in expected)
    if unexpected and full_cassette:
        issues.append(f"Manifest dışı EDF: {', '.join(unexpected)}")
    for row in manifest:
        psg, hyp = (RAW / row[role] for role in ("psg", "hypnogram"))
        recording, subject = psg.name[:6], psg.name[:5]
        checked = []
        for role, path in zip(("psg", "hypnogram"), (psg, hyp)):
            checksum = digest(path) if path.is_file() else None
            ok = checksum == row[f"{role}_sha256"]
            checked.append(ok)
            files.append(dict(recording=recording, subject=subject, night=int(recording[-1]),
                              role=role, name=path.name, bytes=path.stat().st_size if checksum else 0,
                              present=bool(checksum), sha256_ok=ok, sha256=checksum,
                              url=row[f"{role}_url"]))
            if not ok:
                issues.append(f"{path.name}: {'SHA-256 farklı' if checksum else 'eksik'}")
            if checksum and checksum in hashes:
                issues.append(f"Aynı SHA-256: {path.name}, {hashes[checksum]}")
            if checksum:
                hashes[checksum] = path.name
        if not all(checked):
            continue
        cached = cache.get(recording)
        if cached and cached[0] == {psg.name: row["psg_sha256"], hyp.name: row["hypnogram_sha256"]}:
            rec_rows, chan_rows, ann_rows, count_rows = cached[1]
            nights.extend(rec_rows)
            channels.extend(chan_rows)
            annotations_all.extend(ann_rows)
            per_night.extend(count_rows)
            reused += 1
            continue
        try:
            future = pending.pop(psg.name, None)
            if future:
                result, found_examples = future.result()
                for label, example in found_examples.items():
                    examples.setdefault(label, example)
            else:
                result = inspect_signals(psg, hyp, examples)
            info, annotations, epochs, mixed, partial, rows, spectra, signal_ok = result
        except (OSError, ValueError, RuntimeError, IndexError) as error:
            issues.append(f"{recording}: {error}")
            continue
        if not pilot_annotations:
            pilot_spectra, pilot_annotations = spectra, annotations
            example_recording = recording
        for onset, duration, label in annotations:
            annotations_all.append(dict(subject=subject, recording=recording, onset_seconds=onset,
                                        duration_seconds=duration, label=label, known=label in LABELS))
        unknown = sorted(set(epochs) - set(LABELS) - {"<eksik/örtüşen>"})
        odd = sum(a % EPOCH != 0 or d % EPOCH != 0 or d <= 0 for a, d, _ in annotations)
        if unknown or odd or not info["aligned"] or info["gap_seconds"] or info["overlap_seconds"]:
            issues.append(f"{recording}: bilinmeyen={unknown}, hizasız anotasyon={odd}, "
                          f"boşluk={info['gap_seconds']} s, örtüşme={info['overlap_seconds']} s, "
                          f"kayıt dışı={info['outside_seconds']} s.")
        for channel in rows:
            channels.append(dict(recording=recording, subject=subject, **channel))
        if full_cassette and (len(nights) + 1) % 10 == 0:
            print(f"EDA: {len(nights) + 1}/{len(manifest)} PSG", flush=True)
        asleep = np.flatnonzero(np.isin(epochs, LABELS[1:6]))
        margin = CONFIG["wake_margin_minutes"] * 60 // EPOCH
        keep = np.ones(len(epochs), dtype=bool)
        if len(asleep):
            keep[:max(0, asleep[0] - margin)] = False
            keep[asleep[-1] + 1 + margin:] = False
        wake_removed = int(((epochs == LABELS[0]) & ~keep).sum())
        valid = np.isin(epochs, tuple(FIVE)) & signal_ok
        nights.append(dict(subject=subject, recording=recording, night=int(recording[-1]),
                           start=str(info["start"]), seconds=info["duration_seconds"],
                           hours=info["duration_seconds"] / 3600, annotation_count=len(annotations),
                           offset_seconds=info["offset_seconds"], gap_seconds=info["gap_seconds"],
                           overlap_seconds=info["overlap_seconds"], outside_seconds=info["outside_seconds"],
                           mixed_epochs=mixed, partial_seconds=partial, epochs=len(epochs),
                           usable_epochs=int(valid.sum()), invalid_signal_epochs=int((~signal_ok).sum()),
                           stage_grid_anomalies=odd, wake_before_sleep=int((epochs[:asleep[0]] == LABELS[0]).sum()) if len(asleep) else 0,
                           wake_after_sleep=int((epochs[asleep[-1] + 1:] == LABELS[0]).sum()) if len(asleep) else 0,
                           wake_removed=wake_removed))
        scenarios = {"Orijinal": epochs, "Beş sınıf": [FIVE[label] for label in epochs[valid]],
                     "Beş sınıf + 30 dk": [FIVE[label] for label in epochs[valid & keep]],
                     "Etiket geçerliliği": np.where(np.isin(epochs, tuple(FIVE)), "Evre atanmış", epochs)}
        for scenario, labels in scenarios.items():
            per_night.extend(dict(subject=subject, recording=recording, scenario=scenario,
                                  label=label, epochs=count) for label, count in Counter(labels).items())
    if analysis_pool:
        analysis_pool.shutdown()
    inventory = pd.DataFrame(files)
    inventory.to_csv(report / "dataset_inventory.csv", index=False, encoding="utf-8-sig")
    if not nights:
        raise RuntimeError("Analiz edilebilir kayıt yok. Envanteri ve indirme günlüğünü inceleyin.")
    rec, chan, ann, counts = map(pd.DataFrame, (nights, channels, annotations_all, per_night))
    labels = pd.DataFrame([row for name, frame in counts.groupby("scenario")
                           for row in distribution(frame, "label", name)])
    annotation_stats = ann.groupby("label").agg(annotation_runs=("label", "size"),
                                                annotation_seconds=("duration_seconds", "sum")).reset_index()
    missing_labels = set(ann.label) - set(labels.loc[labels.scenario == "Orijinal", "label"])
    labels = pd.concat([labels, pd.DataFrame([
        dict(scenario="Orijinal", label=label, meaning=MEANING.get(label, label),
             epochs=0, hours=0, percent=0) for label in sorted(missing_labels)
    ])], ignore_index=True)
    labels = labels.merge(annotation_stats.assign(scenario="Orijinal"),
                          on=["scenario", "label"], how="left")
    subjects = rec.groupby("subject").agg(recordings=("recording", "size"), hours=("hours", "sum"),
                                          usable_epochs=("usable_epochs", "sum")).reset_index()
    metadata = META / "SC-subjects.xls"
    if metadata.is_file():
        demo = pd.read_excel(metadata)
        demo.columns = demo.columns.astype(str).str.strip().str.lower()
        demo = demo.rename(columns={"sex (f=1)": "sex_code_f1"})
        for field in ("age", "sex_code_f1"):
            if {"subject", field} <= set(demo.columns):
                values = demo.dropna(subset=["subject"]).drop_duplicates("subject")
                mapping = {f"SC4{int(number):02d}": value for number, value in
                           zip(values["subject"], values[field])}
                subjects[field] = subjects.subject.map(mapping)
    for scenario in ("Orijinal", "Beş sınıf", "Beş sınıf + 30 dk"):
        pivot = counts[counts.scenario == scenario].pivot_table(index="subject", columns="label",
                                                               values="epochs", aggfunc="sum", fill_value=0)
        subjects = subjects.merge(pivot.add_prefix(f"{scenario} / "), on="subject", how="left")
    for name, frame in (("recording_statistics", rec), ("subject_statistics", subjects),
                        ("class_distribution", labels), ("channel_statistics", chan),
                        ("annotation_inventory", ann), ("recording_class_distribution", counts)):
        frame.to_csv(report / f"{name}.csv", index=False, encoding="utf-8-sig")
    imbalance = {}
    for scenario in ("Orijinal", "Beş sınıf", "Beş sınıf + 30 dk"):
        group = labels[(labels.scenario == scenario) & (labels.epochs > 0)].sort_values("epochs")
        if len(group):
            low, high = group.iloc[0], group.iloc[-1]
            imbalance[scenario] = {"smallest": low.label, "largest": high.label,
                                   "max_min_ratio": float(high.epochs / low.epochs)}
    summary = dict(subjects=len(subjects), expected_recordings=len(manifest), recordings=len(rec),
                   files=int(inventory.present.sum()), sha256_ok=int(inventory.sha256_ok.sum()),
                   total_bytes=int(inventory.bytes.sum()), hours=float(rec.hours.sum()),
                   epochs=int(rec.epochs.sum()), usable_epochs=int(rec.usable_epochs.sum()),
                   wake_removed=int(rec.wake_removed.sum()), wake_before=int(rec.wake_before_sleep.sum()),
                   wake_after=int(rec.wake_after_sleep.sum()), mixed_epochs=int(rec.mixed_epochs.sum()),
                   invalid_signal_epochs=int(rec.invalid_signal_epochs.sum()), imbalance=imbalance,
                   constant_channels=int(chan.constant.sum()), invalid_samples=int(chan.invalid_samples.sum()),
                   issues=issues, classes=labels.fillna("").to_dict("records"))
    if full_cassette:
        summary["reused_recordings"] = reused
    if figures:
        from plot_eda import render
        figure_dir.mkdir(exist_ok=True)
        render(figure_dir, rec, subjects, chan, counts, labels, examples, pilot_spectra, pilot_annotations,
               example_recording=example_recording)
    (report / "dataset_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--full-cassette", action="store_true")
    args = parser.parse_args()
    result = run(full_cassette=args.full_cassette)
    print(json.dumps({key: value for key, value in result.items() if key != "classes"}, ensure_ascii=True))
