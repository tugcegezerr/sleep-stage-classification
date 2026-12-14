"""Kayıtlı CNN–LSTM pilot sonuçlarından grafik ve tablo üret."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from report_cnn_stage05_1 import save_fig

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "experiments/cnn_lstm_stage06"
LABELS = ("W", "N1", "N2", "N3", "REM")


def main():
    result = json.loads((OUT / "evaluation.json").read_text(encoding="utf-8"))
    history = pd.read_csv(OUT / "history.csv")
    initial, final, cnn = (result[key] for key in ("initial", "final", "cnn_reference"))
    figures = OUT / "figures"
    figures.mkdir(exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    axes[0].plot(history.step, history.train_loss.rolling(50, min_periods=1).mean())
    axes[0].set(xlabel="Optimizer adımı", ylabel="Eğitim loss (50 adım ortalaması)")
    axes[1].scatter((0, result["steps"]), (initial["macro_f1"], final["macro_f1"]), label="CNN–LSTM")
    axes[1].axhline(cnn["macro_f1"], linestyle="--", color="gray", label="CNN E02 (seçili)")
    axes[1].set(xlabel="Optimizer adımı", ylabel="Doğrulama Macro-F1")
    axes[1].legend()
    save_fig(figures, "01_loss_ve_macro_f1", fig)

    fig, ax = plt.subplots(figsize=(5.8, 5))
    matrix = np.asarray(final["confusion"])
    ax.imshow(matrix, cmap="Blues")
    for (i, j), count in np.ndenumerate(matrix):
        ax.text(j, i, f"{count:,}", ha="center", va="center",
                color="white" if count > matrix.max() / 2 else "black")
    ax.set(xticks=range(5), xticklabels=LABELS, yticks=range(5), yticklabels=LABELS,
           xlabel="Tahmin", ylabel="Gerçek", title="Pilot doğrulama karışıklık matrisi")
    save_fig(figures, "02_karisiklik_matrisi", fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    indices = np.arange(5)
    for offset, item, title in ((-.18, cnn, "CNN E02 (seçili)"), (.18, final, "CNN–LSTM pilot")):
        ax.bar(indices + offset, [c["f1"] for c in item["classes"]], .36, label=title)
    ax.set(xticks=indices, xticklabels=LABELS, ylim=(0, 1), ylabel="Doğrulama F1")
    ax.legend()
    save_fig(figures, "03_sinif_f1", fig)

    matched = pd.DataFrame(final["participants"]).merge(pd.DataFrame(cnn["participants"]),
                                                       on=["subject", "epochs"], suffixes=("_pilot", "_cnn"),
                                                       validate="one_to_one")
    matched["delta"] = matched["macro_f1_pilot"] - matched["macro_f1_cnn"]
    matched.to_csv(OUT / "participant_comparison.csv", index=False)


if __name__ == "__main__":
    main()
