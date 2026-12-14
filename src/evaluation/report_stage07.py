"""Stage 07 tables and projector-friendly figures from the one-time test results."""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "experiments/stage07_final_test"
FIG = OUT / "figures"
LABELS = ["W", "N1", "N2", "N3", "REM"]
# Light, saturated colours only (no black, navy or other dark fills); text stays black.
PALETTE = {"W": "#FFB000", "N1": "#FE6100", "N2": "#22A884", "N3": "#3FA9F5", "REM": "#DC267F"}
VAL, TEST = "#7FC8F8", "#FF9F43"
HEAT = LinearSegmentedColormap.from_list("light", ["#FFFFFF", "#FFE3C2", "#FFB36B", "#FF8C42"])
plt.rcParams.update({"font.size": 15, "axes.titlesize": 18, "axes.labelsize": 16, "text.color": "black",
                     "axes.labelcolor": "black", "xtick.color": "black", "ytick.color": "black",
                     "axes.edgecolor": "#BBBBBB", "figure.facecolor": "white", "axes.facecolor": "white",
                     "savefig.facecolor": "white", "axes.spines.top": False, "axes.spines.right": False})


def confusion_figure(confusion, title, path):
    cm = np.asarray(confusion, dtype=float)
    rates = cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.imshow(rates, cmap=HEAT, vmin=0, vmax=1)
    for i in range(5):
        for j in range(5):
            ax.text(j, i, f"{rates[i, j]:.0%}\n{int(cm[i, j]):,}".replace(",", "."), ha="center", va="center",
                    fontsize=13, color="black", fontweight="bold" if i == j else "normal")
    ax.set_xticks(range(5), LABELS)
    ax.set_yticks(range(5), LABELS)
    ax.set_xlabel("Model tahmini")
    ax.set_ylabel("Uzman etiketi")
    ax.set_title(title)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    res = json.loads((OUT / "test_results.json").read_text(encoding="utf-8"))
    FIG.mkdir(exist_ok=True)
    seed = str(res["final_seed"])
    test, val = res["test"][seed], res["validation"][seed]
    confusion_figure(test["confusion"], f"Bağımsız test · karışıklık matrisi (seed {seed})",
                     FIG / "01_test_karisiklik.png")

    f1_val = [c["f1"] for c in val["classes"]]
    f1_test = [c["f1"] for c in test["classes"]]
    x = np.arange(5)
    fig, ax = plt.subplots(figsize=(10, 6))
    a = ax.bar(x - 0.2, f1_val, 0.4, color=VAL, label="Doğrulama")
    b = ax.bar(x + 0.2, f1_test, 0.4, color=TEST, label="Test")
    ax.bar_label(a, fmt="%.2f", fontsize=13)
    ax.bar_label(b, fmt="%.2f", fontsize=13)
    ax.set_xticks(x, LABELS)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("F1")
    ax.set_title("Evre bazında F1: doğrulama ve bağımsız test")
    ax.legend(frameon=False, loc="upper right", ncols=2)
    fig.tight_layout()
    fig.savefig(FIG / "02_sinif_f1.png", dpi=150)
    plt.close(fig)

    people = pd.DataFrame(test["participants"]).sort_values("macro_f1")
    people.to_csv(OUT / "test_participants.csv", index=False)
    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(people.subject, people.macro_f1, color=TEST)
    ax.bar_label(bars, fmt="%.2f", fontsize=12, padding=3)
    ax.axvline(test["macro_f1"], color="#DC267F", lw=2.5, ls="--", label=f"Tüm test: {test['macro_f1']:.3f}")
    ax.set_xlim(0, 1)
    ax.set_xlabel("Macro-F1")
    ax.set_title("Test katılımcıları (eğitimde ve seçimde hiç görülmedi)")
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "03_test_katilimcilar.png", dpi=150)
    plt.close(fig)

    rows = []
    for split in ("validation", "test"):
        for s, scores in res[split].items():
            rows.append({"seed": int(s), "split": split, **{k: scores[k] for k in
                         ("macro_f1", "accuracy", "balanced_accuracy", "weighted_f1", "kappa")}})
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "summary_by_seed.csv", index=False)
    fig, ax = plt.subplots(figsize=(10, 6))
    seeds = sorted(res["test"])
    x = np.arange(len(seeds))
    v = ax.bar(x - 0.2, [res["validation"][s]["macro_f1"] for s in seeds], 0.4, color=VAL, label="Doğrulama")
    t = ax.bar(x + 0.2, [res["test"][s]["macro_f1"] for s in seeds], 0.4, color=TEST, label="Test")
    ax.bar_label(v, fmt="%.3f", fontsize=13)
    ax.bar_label(t, fmt="%.3f", fontsize=13)
    ax.set_xticks(x, [f"seed {s}" + (" (nihai)" if s == seed else "") for s in seeds])
    ax.set_ylim(0.6, 0.82)
    ax.set_ylabel("Macro-F1")
    ax.set_title("Üç seed: doğrulama ve test Macro-F1")
    ax.legend(frameon=False, loc="upper right", ncols=2)
    fig.tight_layout()
    fig.savefig(FIG / "04_seed_karsilastirma.png", dpi=150)
    plt.close(fig)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
