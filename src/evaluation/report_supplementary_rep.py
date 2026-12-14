"""Figures and key numbers for the replication branch's supplementary experiments.

Reads whatever is finished among: CV CNN-LSTM, classical baseline, band SHAP, hyperparameter sweep.
Writes figures to reports/figures/supplementary/ and numbers to experiments/supplementary_rep.json.
Light colours only (projector-friendly).
"""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src/training"), str(ROOT / "src/data_processing")]

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

FIG = ROOT / "reports/figures/supplementary"
ORANGE, SKY, GREEN, PINK, YELLOW, LILAC = "#FF8C42", "#5BC0EB", "#7BD389", "#F7A1C4", "#FFD166", "#C3A6FF"
LABELS = ["W", "N1", "N2", "N3", "REM"]
plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False})


def load(path):
    p = ROOT / path
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def cv_vs_baseline(out):
    cv_dir, bl_dir = ROOT / "experiments/cnn_lstm_cv_rep", ROOT / "experiments/baseline_cv_rep"
    if not (cv_dir / "folds.csv").is_file() or not (bl_dir / "folds.csv").is_file():
        return
    cv, bl = pd.read_csv(cv_dir / "folds.csv"), pd.read_csv(bl_dir / "folds.csv")
    if len(cv) < 4:
        return
    metrics = ["macro_f1", "accuracy", "kappa"] + [f"{c}_f1" for c in LABELS]
    out["cv"] = {m: [float(cv[m].mean()), float(cv[m].std(ddof=1))] for m in metrics}
    out["baseline"] = {m: [float(bl[m].mean()), float(bl[m].std(ddof=1))] for m in metrics}
    pc = pd.read_csv(cv_dir / "participants.csv")[["subject", "macro_f1"]]
    pb = pd.read_csv(bl_dir / "participants.csv")[["subject", "macro_f1"]]
    paired = pc.merge(pb, on="subject", suffixes=("_cnn_lstm", "_baseline"))
    diff = paired.macro_f1_cnn_lstm - paired.macro_f1_baseline
    stat = wilcoxon(paired.macro_f1_cnn_lstm, paired.macro_f1_baseline)
    out["paired_subjects"] = {"n": int(len(paired)), "mean_diff": float(diff.mean()),
                              "cnn_lstm_better": int((diff > 0).sum()), "wilcoxon_p": float(stat.pvalue),
                              "cv_subject_range": [float(pc.macro_f1.min()), float(pc.macro_f1.max())]}
    paired.to_csv(ROOT / "experiments/cnn_lstm_cv_rep/paired_vs_baseline.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    x = np.arange(len(LABELS) + 1)
    names = ["Macro-F1"] + LABELS
    a = [cv.macro_f1.mean()] + [cv[f"{c}_f1"].mean() for c in LABELS]
    b = [bl.macro_f1.mean()] + [bl[f"{c}_f1"].mean() for c in LABELS]
    axes[0].bar(x - 0.2, a, 0.4, color=ORANGE, label="CNN–LSTM")
    axes[0].bar(x + 0.2, b, 0.4, color=SKY, label="Klasik (bant gücü + LR)")
    for i, (u, v) in enumerate(zip(a, b)):
        axes[0].text(i - 0.2, u + 0.01, f"{u:.2f}", ha="center", fontsize=10)
        axes[0].text(i + 0.2, v + 0.01, f"{v:.2f}", ha="center", fontsize=10)
    axes[0].set_xticks(x, names); axes[0].set_ylim(0, 1.08); axes[0].set_ylabel("F1 (4 kat ortalaması)")
    axes[0].legend(frameon=False, loc="upper right"); axes[0].set_title("4 katlı çapraz doğrulama, test katları")
    axes[1].scatter(paired.macro_f1_baseline, paired.macro_f1_cnn_lstm, color=ORANGE, edgecolor="#333333", s=45)
    axes[1].plot([0.3, 0.95], [0.3, 0.95], color=PINK, ls="--", lw=2)
    axes[1].set_xlabel("Klasik model Macro-F1"); axes[1].set_ylabel("CNN–LSTM Macro-F1")
    axes[1].set_title(f"Kişi bazında (n={len(paired)}): {int((diff > 0).sum())} kişide CNN–LSTM üstün")
    fig.tight_layout(); fig.savefig(FIG / "01_cv_cnn_lstm_vs_klasik.png", dpi=150); plt.close(fig)


def shap_fig(out):
    path = ROOT / "experiments/shap_cv_rep/mean_shap_by_class.csv"
    if not path.is_file():
        return
    table = pd.read_csv(path, index_col=0)
    out["shap"] = {"mean_by_class": table.round(4).to_dict(orient="index"),
                   "summary": load("experiments/shap_cv_rep/summary.json")}
    fig, ax = plt.subplots(figsize=(9, 4.8))
    v = np.abs(table.to_numpy()).max()
    from matplotlib.colors import LinearSegmentedColormap
    light = LinearSegmentedColormap.from_list("light", [PINK, "#FFFFFF", GREEN])
    im = ax.imshow(table.to_numpy(), cmap=light, vmin=-v, vmax=v, aspect="auto")
    ax.set_xticks(range(table.shape[1]), [f"{b}" for b in table.columns])
    ax.set_yticks(range(table.shape[0]), table.index)
    for i in range(table.shape[0]):
        for j in range(table.shape[1]):
            ax.text(j, i, f"{table.iat[i, j]:+.2f}", ha="center", va="center", fontsize=11, color="#000000")
    ax.set_xlabel("Frekans bandı"); ax.set_ylabel("Uzman etiketi")
    ax.set_title("SHAP: her bandın, doğru evrenin olasılığına ortalama katkısı")
    fig.colorbar(im, ax=ax, fraction=0.04)
    fig.tight_layout(); fig.savefig(FIG / "02_shap_bant_sinif.png", dpi=150); plt.close(fig)


def sweep_fig(out):
    s, c = ROOT / "experiments/hparam_sweep_rep/summary.csv", ROOT / "experiments/hparam_sweep_rep/curves.csv"
    if not s.is_file():
        return
    table, curves = pd.read_csv(s), pd.read_csv(c)
    out["sweep"] = table.round(4).to_dict(orient="records")
    colors = dict(zip(table.arm, [ORANGE, SKY, GREEN, PINK, YELLOW, LILAC, "#9AD1D4"]))
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for arm, g in curves.groupby("arm", sort=False):
        axes[0].plot(g.epoch, g.train_loss, color=colors[arm], ls="--", lw=2)
        axes[0].plot(g.epoch, g.val_loss, color=colors[arm], lw=2.5, marker="o", label=arm)
        axes[1].plot(g.epoch, g.val_macro_f1, color=colors[arm], lw=2.5, marker="o", label=arm)
    axes[0].set_title("Kayıp (kesikli: eğitim, düz: doğrulama)"); axes[0].set_xlabel("epoch")
    axes[1].set_title("Doğrulama Macro-F1"); axes[1].set_xlabel("epoch")
    axes[1].legend(frameon=False, ncol=2, loc="lower left")
    for ax in axes:
        ax.set_xticks(sorted(curves.epoch.unique()))
    fig.tight_layout(); fig.savefig(FIG / "03_hiperparametre_egrileri.png", dpi=150); plt.close(fig)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    out = {}
    cv_vs_baseline(out)
    shap_fig(out)
    sweep_fig(out)
    (ROOT / "experiments/supplementary_rep.json").write_text(json.dumps(out, indent=2, ensure_ascii=False),
                                                             encoding="utf-8")
    print(json.dumps(out, indent=1, ensure_ascii=False)[:4000])


if __name__ == "__main__":
    main()
