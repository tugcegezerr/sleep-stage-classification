"""EDF başlığını ve eşleşen EDF+ hipnogramın zaman çizelgesini doğrula."""
from datetime import datetime
from pathlib import Path

import mne
import numpy as np

LABELS = ("Sleep stage W", "Sleep stage 1", "Sleep stage 2", "Sleep stage 3",
          "Sleep stage 4", "Sleep stage R", "Movement time", "Sleep stage ?")
TYPES = {"EEG": "EEG", "EOG": "EOG", "EMG": "EMG", "Resp": "Solunum",
         "Temp": "Sıcaklık", "Event": "İşaretçi"}


def header(path, waveform=True):
    with path.open("rb") as file:
        fixed = file.read(256).decode("latin1")
        count = int(fixed[252:256])
        length = int(fixed[184:192])
        records = int(fixed[236:244])
        seconds = float(fixed[244:252])
        start = datetime.strptime(fixed[168:184], "%d.%m.%y%H.%M.%S")
        if length != 256 * (count + 1) or records <= 0 or (waveform and seconds <= 0):
            raise ValueError(f"Geçersiz EDF başlığı: {path}")
        columns = []
        for width in (16, 80, 8, 8, 8, 8, 8, 80, 8, 32):
            data = file.read(width * count).decode("latin1")
            columns.append([data[i:i + width].strip() for i in range(0, len(data), width)])
    if not waveform:
        return start
    channels = []
    for label, _, unit, p_min, p_max, d_min, d_max, prefilter, n, _ in zip(*columns):
        channels.append(dict(channel=label, unit=unit, type=TYPES.get(label.split()[0], "Diğer"),
                             physical_min=float(p_min), physical_max=float(p_max),
                             digital_min=int(d_min), digital_max=int(d_max),
                             prefilter=prefilter, samples=int(n), hz=int(n) / seconds))
    width = sum(c["samples"] for c in channels)
    if path.stat().st_size != length + 2 * width * records:
        raise ValueError(f"EDF veri uzunluğu uyuşmuyor: {path}")
    return dict(start=start, records=records, record_seconds=seconds, header_bytes=length,
                record_width=width, duration_seconds=records * seconds, channels=channels)


def inspect_pair(psg, hyp):
    if psg.name[:6] != hyp.name[:6]:
        raise ValueError(f"PSG ve hipnogram kimliği farklı: {psg.name}, {hyp.name}")
    info = header(psg)
    raw = mne.io.read_raw_edf(psg, preload=False, verbose="ERROR")
    raw.get_data(picks=[0], start=0, stop=1)
    if raw.n_times / raw.info["sfreq"] != info["duration_seconds"]:
        raise ValueError(f"MNE ve EDF süreleri uyuşmuyor: {psg.name}")
    raw.close()
    offset = (header(hyp, waveform=False) - info["start"]).total_seconds()
    annotations = sorted((float(onset) + offset, float(duration), str(label))
                         for onset, duration, label in zip_annotations(hyp))
    end = 0
    gap = overlap = outside = 0
    for a, duration, _ in annotations:
        b = a + duration
        if duration <= 0:
            continue
        outside += max(0, min(0, b) - a) + max(0, b - max(a, info["duration_seconds"]))
        a, b = max(0, a), min(info["duration_seconds"], b)
        if b <= a:
            continue
        gap += max(0, a - end)
        overlap += max(0, min(end, b) - a)
        end = max(end, b)
    info.update(offset_seconds=offset, aligned=bool(annotations and offset == 0 and not outside),
                gap_seconds=gap + info["duration_seconds"] - end, overlap_seconds=overlap,
                outside_seconds=outside)
    return info, annotations


def zip_annotations(path):
    annotations = mne.read_annotations(path)
    return zip(annotations.onset, annotations.duration, annotations.description)


def digital_records(path, info):
    return np.memmap(path, dtype="<i2", mode="r", offset=info["header_bytes"],
                     shape=(info["records"], info["record_width"]))


def physical(values, channel):
    scale = ((channel["physical_max"] - channel["physical_min"]) /
             (channel["digital_max"] - channel["digital_min"]))
    return (values.astype(np.float64) - channel["digital_min"]) * scale + channel["physical_min"]


def main():
    import argparse
    import json
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("psg", nargs="?", type=Path)
    parser.add_argument("hypnogram", nargs="?", type=Path)
    args = parser.parse_args()
    if bool(args.psg) != bool(args.hypnogram):
        parser.error("İki dosya yolu birlikte verilmelidir.")
    if args.psg:
        info, annotations = inspect_pair(args.psg, args.hypnogram)
        print(json.dumps({"header": info, "annotations": len(annotations)}, default=str))
    else:
        from dataset_inventory import run
        run(figures=False)


if __name__ == "__main__":
    main()
