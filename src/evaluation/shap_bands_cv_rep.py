"""SHAP explanation of the cross-validated CNN-LSTM models with frequency bands as players.

Features ("players") are six EEG frequency bands: delta 0.5-4, theta 4-8, alpha 8-12, sigma 12-15,
beta 15-30, gamma 30-50 Hz. Removing a band means zeroing its Fourier coefficients in all five context
epochs before standardisation (content below 0.5 Hz is always kept). With six players all 2^6 = 64
coalitions are evaluated, so the Shapley values are exact (KernelSHAP with full enumeration gives the same
numbers); efficiency, sum(phi) = f(all bands) - f(no bands), is checked for every explained epoch.

For each fold, a fixed random sample of held-out test epochs per expert class (full five-epoch context)
is explained with that fold's own model, which never saw these subjects.

Usage:  python shap_bands_cv_rep.py [--per-class 40]
"""
import argparse
from itertools import combinations
import json
from math import factorial
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src/training"), str(ROOT / "src/data_processing")]

import numpy as np
import pandas as pd
import torch

from train_cnn_lstm_cv_rep import CONFIG, FoldDataset, read
from train_cnn_lstm_stage06_1 import create_model

LABELS = ["W", "N1", "N2", "N3", "REM"]
BANDS = {"delta": (0.5, 4), "theta": (4, 8), "alpha": (8, 12), "sigma": (12, 15), "beta": (15, 30),
         "gamma": (30, 50.1)}
OUT = ROOT / "experiments/shap_cv_rep"


def coalitions(n):
    masks = np.array([[(c >> i) & 1 for i in range(n)] for c in range(2 ** n)], dtype=bool)
    return masks


def shapley(values, masks):
    """values: (2^n, C) model outputs per coalition -> (n, C) exact Shapley values."""
    n = masks.shape[1]
    index = {tuple(m): i for i, m in enumerate(masks)}
    phi = np.zeros((n, values.shape[1]))
    for i in range(n):
        for c, m in enumerate(masks):
            if m[i]:
                continue
            s = int(m.sum())
            w = factorial(s) * factorial(n - s - 1) / factorial(n)
            with_i = m.copy(); with_i[i] = True
            phi[i] += w * (values[index[tuple(with_i)]] - values[c])
    return phi


def main(per_class):
    cfg = read(CONFIG)
    base = read(ROOT / cfg["base_config"])
    torch.set_num_threads(2)
    OUT.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(ROOT / "data/processed/epochs.csv",
                        usecols=["subject", "recording", "epoch_index", "valid", "signal_valid", "wake30_eligible",
                                 "label_id"])
    signal = np.load(ROOT / "data/processed/eeg.npy", mmap_mode="r", allow_pickle=False)
    freq = np.fft.rfftfreq(3000, 1 / 100)
    band_bins = np.stack([(freq >= lo) & (freq < hi) for lo, hi in BANDS.values()])  # (6, bins)
    masks = coalitions(len(BANDS))
    keep = np.ones((len(masks), len(freq)), dtype=np.float32)
    for c, m in enumerate(masks):
        for b in range(len(BANDS)):
            if not m[b]:
                keep[c, band_bins[b]] = 0.0
    rows_out = []
    for k in range(cfg["folds"]):
        path = ROOT / cfg["output"] / f"fold_{k}"
        if not (path / "evaluation.json").is_file():
            print(f"fold {k}: not finished; skipped", flush=True)
            continue
        ev = json.loads((path / "evaluation.json").read_text(encoding="utf-8"))
        # best.pt also stores the normalisation as numpy scalars; read only the tensors under the
        # safe loader and take the normalisation from evaluation.json.
        with torch.serialization.safe_globals([np._core.multiarray.scalar, np.dtype, np.dtypes.Float64DType]):
            ck = torch.load(path / "best.pt", weights_only=True, map_location="cpu")
        ck["params"] = ev["normalisation"]
        model = create_model(base, cfg["seed"]).configure_encoder("full")
        model.load_state_dict(ck["state"])
        model.eval()
        mean, std = ck["params"]["mean"][0], ck["params"]["std"][0]
        test = FoldDataset(frame, signal, ev["test_subjects"], ck["params"], False)
        full = np.flatnonzero(test.available >= 5)
        rng = np.random.default_rng([cfg["split_seed"], k, 7])
        for cls in range(5):
            pool = full[test.labels[full] == cls]
            chosen = rng.choice(pool, min(per_class, len(pool)), replace=False)
            for pos in chosen:
                rows, _ = test.context_rows(np.array([pos]))
                raw = np.asarray(signal[rows[0], 0, :], dtype=np.float64)  # (5, 3000) microvolts
                spec = np.fft.rfft(raw, axis=1)  # (5, bins)
                variants = np.fft.irfft(spec[None] * keep[:, None, :], n=3000, axis=2)  # (64, 5, 3000)
                x = torch.from_numpy(((variants - mean) / std).astype(np.float32))[:, :, None, :]
                mask = torch.ones(len(masks), 5, dtype=torch.bool)
                with torch.inference_mode():
                    prob = torch.softmax(model(x, mask), 1).numpy()
                phi = shapley(prob, masks)  # (6, 5)
                gap = prob[-1] - prob[0]
                assert np.allclose(phi.sum(0), gap, atol=1e-5), "efficiency violated"
                pred = int(prob[-1].argmax())
                for b, name in enumerate(BANDS):
                    rows_out.append({"fold": k, "subject": test.subjects[pos], "recording": test.recordings[pos],
                                     "epoch_index": int(test.epoch_indices[pos]), "label": LABELS[cls],
                                     "prediction": LABELS[pred], "band": name,
                                     **{f"phi_{LABELS[c]}": float(phi[b, c]) for c in range(5)},
                                     "p_full_label": float(prob[-1, cls]), "p_empty_label": float(prob[0, cls])})
        print(f"fold {k}: explained {len(rows_out) // len(BANDS)} epochs so far", flush=True)
    table = pd.DataFrame(rows_out)
    table.to_csv(OUT / "shap_values.csv", index=False)
    # Mean SHAP value of each band toward the probability of the expert's class, per class.
    own = table.assign(phi_own=[r[f"phi_{r['label']}"] for _, r in table.iterrows()])
    summary = own.pivot_table(index="label", columns="band", values="phi_own", aggfunc="mean").reindex(
        index=LABELS, columns=list(BANDS))
    summary.to_csv(OUT / "mean_shap_by_class.csv")
    correct = own.drop_duplicates(["fold", "recording", "epoch_index"])
    meta = {"method": "exact Shapley values over 6 frequency bands (64 coalitions), removal = zeroing FFT bins "
                      "in all 5 context epochs; output = softmax probability",
            "bands_hz": BANDS, "folds_explained": sorted(table.fold.unique().tolist()),
            "epochs_explained": int(len(correct)), "per_class_per_fold": per_class,
            "accuracy_on_explained": float((correct.label == correct.prediction).mean()),
            "top_band_by_class": {c: summary.loc[c].idxmax() for c in LABELS if c in summary.index}}
    (OUT / "summary.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(summary.round(3).to_string())
    print(meta["top_band_by_class"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-class", type=int, default=40)
    main(parser.parse_args().per_class)
