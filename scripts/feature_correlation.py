"""Pearson correlation between the 20 hand-crafted EEG features of the classical baseline.

Computed on the final training subjects' Wake30 target epochs (what the model trains on), so no
validation or test subject is touched. Output: reports/data_preparation/feature_correlation.csv

Usage:  python scripts/feature_correlation.py
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src/training"), str(ROOT / "src/data_processing")]

import numpy as np
import pandas as pd

from train_baseline_cv_rep import epoch_features, feature_names

OUT = ROOT / "reports/data_preparation/feature_correlation.csv"


def main():
    meta = pd.read_csv(ROOT / "data/processed/epochs.csv", usecols=["row", "final_role", "valid", "wake30_eligible"])
    rows = meta.row[meta.final_role.eq("train") & meta.valid & meta.wake30_eligible].to_numpy()
    signal = np.load(ROOT / "data/processed/eeg.npy", mmap_mode="r", allow_pickle=False)
    feats = np.concatenate([epoch_features(np.asarray(signal[rows[k:k + 8192], 0, :], dtype=np.float64))
                            for k in range(0, len(rows), 8192)])
    names = [n.split("@")[0] for n in feature_names()[:feats.shape[1]]]
    corr = pd.DataFrame(np.corrcoef(feats, rowvar=False), index=names, columns=names)
    corr.round(4).to_csv(OUT, index_label="feature")
    print(f"{len(rows)} epochs, {len(names)} features -> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
