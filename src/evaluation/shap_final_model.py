"""Band-level SHAP for the locked Stage 07 model (the model used in the Streamlit demo).

Explains a fixed random sample of VALIDATION epochs (the 12 validation subjects; the test set is not opened
again). Sample: up to 80 epochs per expert class with a full five-epoch causal context.

Usage:  python shap_final_model.py
"""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "app"), str(ROOT / "src/evaluation"), str(ROOT / "src/training"),
                str(ROOT / "src/data_processing")]

import numpy as np
import pandas as pd
import torch

import band_shap as bs
import inference
from epoch_dataset import EpochDataset

OUT = ROOT / "experiments/shap_final_model"
PER_CLASS = 80


def main():
    torch.set_num_threads(2)
    OUT.mkdir(parents=True, exist_ok=True)
    model = inference.model()
    mean, std = inference.normalization()
    val = EpochDataset(role="validation", scenario="wake30", sequence_length=5)
    signal = np.load(ROOT / "data/processed/eeg.npy", mmap_mode="r", allow_pickle=False)
    full = np.flatnonzero(val.available >= 5)
    rng = np.random.default_rng(20261213)
    rows = []
    for cls in range(5):
        pool = full[val.labels[full] == cls]
        for pos in rng.choice(pool, min(PER_CLASS, len(pool)), replace=False):
            ctx, _ = val.context_rows(np.array([pos]))
            phi, p_full, p_empty = bs.explain(model, signal[ctx[0], 0, :], np.ones(5, bool), mean, std)
            pred = int(p_full.argmax())
            for b, band in enumerate(bs.BANDS):
                rows.append({"subject": val.subjects[pos], "recording": val.recordings[pos],
                             "epoch_index": int(val.epoch_indices[pos]), "label": bs.LABELS[cls],
                             "prediction": bs.LABELS[pred], "band": band, "phi_label": float(phi[b, cls]),
                             **{f"phi_{bs.LABELS[c]}": float(phi[b, c]) for c in range(5)}})
        print(f"class {bs.LABELS[cls]} done", flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "shap_values.csv", index=False)
    mean_by_class = table.pivot_table(index="label", columns="band", values="phi_label", aggfunc="mean").reindex(
        index=bs.LABELS, columns=list(bs.BANDS))
    mean_by_class.to_csv(OUT / "mean_shap_by_class.csv")
    epochs = table.drop_duplicates(["recording", "epoch_index"])
    summary = {"model": "locked Stage 07 E06 c5 checkpoint (seed 20261212)",
               "data": "validation subjects (12); test set not used", "per_class": PER_CLASS,
               "epochs_explained": int(len(epochs)),
               "accuracy_on_explained": float((epochs.label == epochs.prediction).mean()),
               "top_band_by_class": {c: mean_by_class.loc[c].idxmax() for c in bs.LABELS},
               "mean_by_class": mean_by_class.round(4).to_dict(orient="index")}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(mean_by_class.round(3).to_string())


if __name__ == "__main__":
    main()
