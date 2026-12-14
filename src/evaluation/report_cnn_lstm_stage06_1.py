"""Summarize paired-context and adaptation runs from saved validation results."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from report_cnn_stage05_1 import save_fig

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "experiments/cnn_lstm_stage06_1"
METRICS = ("macro_f1", "accuracy", "balanced_accuracy", "weighted_f1", "kappa")
LABELS = ("W", "N1", "N2", "N3", "REM")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    protocol = read(ROOT / "configs/cnn_lstm_stage06_1.json")
    arms = ("E04-A", "E04-B", "E05", "E06")
    seeds = protocol["paired_seeds"]
    names = [f"{arm}_s{seed}" for seed in seeds for arm in arms[:2]] + list(arms[2:])
    runs = {name: read(OUT / name / "evaluation.json") for name in names}
    assert all(r["checkpoint_reload_verified"] for r in runs.values())
    assert len({r["validation_row_sha256"] for r in runs.values()}) == 1

    rows, classes, people = [], [], []
    for name, run in runs.items():
        arm = name.split("_")[0]
        final = run["final"]
        rows.append({
            "run": name, "arm": arm, "seed": run["seed"], "steps": run["steps"], "seen_fraction": run["seen_fraction"],
            "initial_macro_f1": run["initial"]["macro_f1"], "initial_loss": run["initial"]["loss"],
            "validation_loss": final["loss"], **{m: final[m] for m in METRICS},
            "optimizer_seconds": run["optimizer_seconds"], "validation_seconds": final["seconds"],
            "rss_gib": run["peak_sampled_rss_bytes"] / 2**30, "parameters": run["parameters"],
            "trainable_parameters": run["trainable_parameters"],
        })
        classes.extend({"run": name, "arm": arm, "seed": run["seed"], **item} for item in final["classes"])
        people.extend({"run": name, "arm": arm, "seed": run["seed"], **item} for item in final["participants"])

    summary = pd.DataFrame(rows)
    class_metrics = pd.DataFrame(classes)
    person_metrics = pd.DataFrame(people)
    paired_runs = summary[summary.arm.isin(arms[:2])]
    means = paired_runs.groupby("arm")[list(METRICS)].agg(["mean", "std"])
    means.columns = [f"{metric}_{stat}" for metric, stat in means.columns]
    paired_seed = paired_runs.pivot(index="seed", columns="arm", values=list(METRICS))
    seed_diffs = pd.DataFrame({m: paired_seed[m]["E04-B"] - paired_seed[m]["E04-A"] for m in METRICS})
    paired_people = person_metrics[person_metrics.arm.isin(arms[:2])].pivot(
        index=["subject", "seed", "epochs"], columns="arm", values="macro_f1").reset_index()
    paired_people["delta"] = paired_people["E04-B"] - paired_people["E04-A"]
    same_seed_people = person_metrics[person_metrics.seed.eq(protocol["adaptation_seed"])].pivot(
        index=["subject", "epochs"], columns="arm", values="macro_f1").reset_index()
    same_seed_people["E05_minus_E04-B"] = same_seed_people["E05"] - same_seed_people["E04-B"]
    same_seed_people["E05_minus_E06"] = same_seed_people["E05"] - same_seed_people["E06"]
    paired_class = class_metrics[class_metrics.arm.isin(arms[:2])]
    class_summary = paired_class.groupby(["arm", "label"])[["precision", "recall", "f1"]].agg(["mean", "std"])
    class_summary.columns = [f"{metric}_{stat}" for metric, stat in class_summary.columns]
    for filename, frame in (
        ("runs", summary), ("classes", class_metrics), ("class_summary", class_summary.reset_index()),
        ("paired_summary", means.reset_index()), ("paired_seeds", seed_diffs.reset_index()),
        ("participants", person_metrics), ("paired_participants", paired_people),
        ("adaptation_participants", same_seed_people),
    ):
        frame.to_csv(OUT / f"{filename}.csv", index=False)

    figure_dir = OUT / "figures"
    figure_dir.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for seed in seeds:
        values = paired_runs[paired_runs.seed.eq(seed)].set_index("arm").loc[list(arms[:2]), "macro_f1"]
        axes[0].plot(arms[:2], values, marker="o", label=str(seed))
    axes[0].set(ylabel="Doğrulama Macro-F1", title="Eşleştirilmiş seed'ler")
    axes[0].legend()
    per_person = paired_people.groupby("subject").delta.mean().sort_values()
    axes[1].barh(per_person.index, per_person)
    axes[1].axvline(0, color="black", linewidth=.8)
    axes[1].set(xlabel="E04-B − E04-A Macro-F1", title="Katılımcı başına ortalama fark")
    save_fig(figure_dir, "01_eslestirilmis_baglam", fig)

    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True, sharey=True)
    for ax, arm in zip(axes.flat, arms):
        group = [run for name, run in runs.items() if name.split("_")[0] == arm]
        matrix = np.mean([r["final"]["confusion"] for r in group], axis=0)
        rate = matrix / matrix.sum(axis=1, keepdims=True)
        ax.imshow(rate, cmap="Blues", vmin=0, vmax=1)
        for (i, j), value in np.ndenumerate(rate):
            ax.text(j, i, f"{value:.0%}", ha="center", va="center", color="white" if value > .5 else "black")
        ax.set(xticks=range(5), xticklabels=LABELS, yticks=range(5), yticklabels=LABELS,
               title=f"{arm} ({len(group)} seed)")
    fig.supxlabel("Tahmin")
    fig.supylabel("Gerçek")
    save_fig(figure_dir, "02_karisiklik_matrisleri", fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for arm in arms:
        group = class_metrics[class_metrics.arm.eq(arm)].groupby("label").f1.mean().loc[list(LABELS)]
        axes[0].plot(LABELS, group, marker="o", label=arm)
        subset = [name for name in names if name.split("_")[0] == arm]
        history = pd.concat([pd.read_csv(OUT / name / "history.csv").set_index("step").train_loss
                             for name in subset], axis=1)
        axes[1].plot(history.index, history.mean(axis=1).rolling(30, min_periods=1).mean(), label=arm)
    axes[0].set(ylabel="Doğrulama F1", ylim=(0, 1))
    axes[1].set(xlabel="Optimizer adımı", ylabel="Eğitim loss (30 adım ortalaması)")
    for ax in axes:
        ax.legend()
    save_fig(figure_dir, "03_sinif_ve_kayip", fig)


if __name__ == "__main__":
    main()
