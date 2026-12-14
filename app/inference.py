"""Live inference for the Streamlit demo with the locked Stage 07 model.

Input contract (same as training): EEG Fpz-Cz, 100 Hz, 30 s epochs (3,000 samples),
standardised with the final/wake30 training mean and std, causal context of at most
five consecutive signal-valid epochs of the same night. Future epochs are never used.
"""
from functools import lru_cache
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src/training"), str(ROOT / "src/data_processing"), str(ROOT / "src/evaluation")]
LABELS = ["W", "N1", "N2", "N3", "REM"]
SIGNAL = ROOT / "data/processed/eeg.npy"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def lock():
    return read(ROOT / "configs/stage07_final.json")


@lru_cache(maxsize=1)
def model():
    import train_cnn_lstm_stage06_6 as s6
    from train_cnn_lstm_stage06_5 import sha256

    cfg = lock()
    path = ROOT / cfg["final_checkpoint"]
    if sha256(path) != cfg["final_checkpoint_sha256"]:
        raise RuntimeError("Final checkpoint does not match the Stage 07 lock")
    ck = torch.load(path, weights_only=True, map_location="cpu")
    net, _ = s6.initialize(cfg["final_seed"], ck)
    return net.eval()


@lru_cache(maxsize=1)
def normalization():
    stats = read(ROOT / "configs/stage03_training_statistics.json")
    params = stats["runs"]["final"]["wake30"]
    return float(params["mean"][0]), float(params["std"][0])


@lru_cache(maxsize=1)
def signal():
    return np.load(SIGNAL, mmap_mode="r", allow_pickle=False)


def missing_archive_files():
    return [p.name for p in (SIGNAL, ROOT / "data/processed/epochs.csv") if not p.is_file()]


def available():
    return not missing_archive_files()


@lru_cache(maxsize=1)
def metadata():
    return pd.read_csv(ROOT / "data/processed/epochs.csv",
                       usecols=["row", "subject", "recording", "epoch_index", "signal_valid", "valid",
                                "label_id", "final_role"])


def night(recording):
    frame = metadata()
    return frame[frame.recording.eq(recording)].sort_values("epoch_index").reset_index(drop=True)


def context_rows(rows, position, length=5):
    """Causal rows ending at `position`: consecutive, signal-valid, same night."""
    out = [int(rows.row[position])]
    for back in range(1, length):
        p = position - back
        if p < 0 or not rows.signal_valid[p] or rows.epoch_index[p] != rows.epoch_index[position] - back:
            break
        out.insert(0, int(rows.row[p]))
    return out


def raw_epoch(row):
    return np.asarray(signal()[row, 0, :], dtype=np.float32)


def predict(rows, position):
    mean, std = normalization()
    ids = context_rows(rows, position)
    x = np.zeros((1, 5, 1, 3000), dtype=np.float32)
    mask = np.zeros((1, 5), dtype=bool)
    for k, row in enumerate(ids, start=5 - len(ids)):
        x[0, k, 0] = (raw_epoch(row) - mean) / std
        mask[0, k] = True
    with torch.inference_mode():
        logits = model()(torch.from_numpy(x), torch.from_numpy(mask))
        probs = torch.softmax(logits, 1)[0].numpy()
    return probs, len(ids)


# ------------------------------------------------------------------ whole-night EDF scoring (demo input)
RAW = next((d for d in (ROOT / "data/raw/sleep_edf", ROOT.parents[1] / "data/raw/sleep_edf") if d.is_dir()),
           ROOT / "data/raw/sleep_edf")
STAGE = {"Sleep stage W": 0, "Sleep stage 1": 1, "Sleep stage 2": 2, "Sleep stage 3": 3,
         "Sleep stage 4": 3, "Sleep stage R": 4}


def archive_pair(recording):
    """PSG and hypnogram EDF of a Sleep-EDF night in the local raw archive, if present."""
    psg = sorted(RAW.glob(f"{recording}*-PSG.edf"))
    hyp = sorted(RAW.glob(f"{recording[:6]}*-Hypnogram.edf"))
    return (psg[0] if psg else None), (hyp[0] if hyp else None)


def read_night(psg, hyp=None):
    """Raw Fpz-Cz epochs (uV), per-epoch signal validity and optional expert labels (-1 = unscored).

    Uses the project's own EDF reader, so the calibration and 30 s grid match training exactly."""
    from prepare_dataset import read_signal_epochs
    from validate_dataset import header, inspect_pair
    from dataset_inventory import epoch_grid

    info = header(psg)
    chunks, valid = [], []
    for _, data, _, ok in read_signal_epochs(psg, channels=("EEG Fpz-Cz",), info=info):
        chunks.append(data[:, 0])
        valid.append(ok)
    x, ok = np.concatenate(chunks), np.concatenate(valid)
    labels = None
    if hyp is not None:
        _, annotations = inspect_pair(psg, hyp)
        grid, _, _ = epoch_grid(info["duration_seconds"], annotations)
        labels = np.array([STAGE.get(g, -1) for g in grid[:len(x)]], dtype=np.int64)
    return x, ok, labels


def context_mask(ok, position, length=5):
    """Causal context ending at `position` inside one night: consecutive signal-valid epochs."""
    idx = [position]
    for back in range(1, length):
        p = position - back
        if p < 0 or not ok[p]:
            break
        idx.insert(0, p)
    return idx


def predict_epochs(x, ok, positions, length=5, transform=None):
    """Class probabilities for target epochs `positions` of one night (raw uV array `x`)."""
    mean, std = normalization()
    out = np.zeros((len(positions), 5), dtype=np.float32)
    for start in range(0, len(positions), 512):
        batch = positions[start:start + 512]
        xb = np.zeros((len(batch), 5, 1, 3000), dtype=np.float32)
        mb = np.zeros((len(batch), 5), dtype=bool)
        for i, p in enumerate(batch):
            ids = context_mask(ok, int(p), length)
            for k, q in enumerate(ids, start=5 - len(ids)):
                sig = x[q] if transform is None else transform(x[q], q == p)
                xb[i, k, 0] = (sig - mean) / std
                mb[i, k] = True
        with torch.inference_mode():
            out[start:start + len(batch)] = torch.softmax(model()(torch.from_numpy(xb), torch.from_numpy(mb)), 1).numpy()
    return out


def explain_epoch(x, ok, position, length=5):
    """Exact band SHAP of the locked model for one target epoch (same causal context as predict_epochs)."""
    import band_shap
    mean, std = normalization()
    raw = np.zeros((5, 3000), dtype=np.float64)
    valid = np.zeros(5, dtype=bool)
    ids = context_mask(ok, int(position), length)
    for k, q in enumerate(ids, start=5 - len(ids)):
        raw[k] = x[q]
        valid[k] = True
    return band_shap.explain(model(), raw, valid, mean, std)
