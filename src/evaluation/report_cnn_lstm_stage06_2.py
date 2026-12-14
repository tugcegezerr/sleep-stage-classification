"""Generate Stage 06.2 plots and comparison tables from recorded runs."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from report_cnn_stage05_1 import save_fig
from report_cnn_lstm_stage06_1 import METRICS, LABELS, read

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "experiments/cnn_lstm_stage06_2"
ARMS = ("E04-B", "E05", "E06")


def main():
    data = {arm: read(OUT / arm / "evaluation.json") for arm in ARMS}
    assert len({r["provenance"]["validation_sha256"] for r in data.values()}) == 1
    assert all(r["checkpoint_reload_verified"] for r in data.values())
    summaries, classes, people, histories = [], [], [], []
    for arm, run in data.items():
        best = next(h for h in run["history"] if h["step"] == run["selection"]["best_step"])
        last = run["history"][-1]
        for kind, metrics in (("best", best), ("last", last)):
            summaries.append({
                "arm": arm, "checkpoint": kind, "step": metrics["step"], "epoch": metrics["epoch"],
                **{m: metrics[m] for m in (*METRICS, "loss")},
                "validation_seconds": metrics["seconds"],
                "epochs_run": run["epochs"], "seen_unique": run["seen_unique"], "train_seconds": run["train_seconds"],
                "wall_seconds": run["wall_seconds"], "rss_gib": run["peak_sampled_rss_bytes"] / 2**30,
                "parameters": run["parameters"], "trainable_parameters": run["trainable_parameters"], "stop": run["stop"],
            })
            classes.extend({"arm": arm, "checkpoint": kind, **record} for record in metrics["classes"])
            people.extend({"arm": arm, "checkpoint": kind, **record} for record in metrics["participants"])
        history = []
        for check in run["history"]:
            history.append({"arm": arm, **{k: check[k] for k in ("step", "epoch", "kind", *METRICS, "loss", "seconds")},
                            **{f"{row['label']}_f1": row["f1"] for row in check["classes"]}})
        histories.extend(history)
    summary = pd.DataFrame(summaries)
    class_table = pd.DataFrame(classes)
    participants = pd.DataFrame(people)
    validation = pd.DataFrame(histories)
    paired = participants[participants.checkpoint.eq("best")].pivot(
        index=["subject", "epochs"], columns="arm", values="macro_f1").reset_index()
    for arm in ("E05", "E06"):
        paired[f"{arm}_minus_E04-B"] = paired[arm] - paired["E04-B"]
    for name, table in (("comparison", summary), ("class_metrics", class_table),
                        ("participants", participants), ("paired_participants", paired), ("validation_history", validation)):
        table.to_csv(OUT / f"{name}.csv", index=False)

    figure_dir = OUT / "figures"
    figure_dir.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for arm in ARMS:
        training = pd.read_csv(OUT / arm / "train_history.csv")
        val = validation[validation.arm.eq(arm)]
        axes[0].plot(training.step, training.loss.rolling(200, min_periods=1).mean(), label=arm)
        axes[1].plot(val.step, val.loss, marker="o", label=arm)
        axes[2].plot(val.step, val.macro_f1, marker="o", label=arm)
    axes[0].set(ylabel="Eğitim loss (200 adım ort.)")
    axes[1].set(ylabel="Doğrulama loss")
    axes[2].set(ylabel="Doğrulama Macro-F1")
    for ax in axes:
        ax.set_xlabel("Global optimizer adımı")
        ax.legend()
    save_fig(figure_dir, "01_ogrenme_egrileri", fig)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, label in zip(axes, ("N1", "N3", "REM")):
        for arm in ARMS:
            val = validation[validation.arm.eq(arm)]
            ax.plot(val.step, val[f"{label}_f1"], marker="o", label=arm)
        ax.set(xlabel="Global optimizer adımı", ylabel=f"{label} F1", ylim=(0, 1))
        ax.legend()
    save_fig(figure_dir, "02_n1_n3_rem", fig)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    for ax, arm in zip(axes, ARMS):
        run = data[arm]
        best = next(h for h in run["history"] if h["step"] == run["selection"]["best_step"])
        raw = np.asarray(best["confusion"])
        rate = raw / raw.sum(axis=1, keepdims=True)
        ax.imshow(rate, cmap="Blues", vmin=0, vmax=1)
        for (i, j), value in np.ndenumerate(rate):
            ax.text(j, i, f"{value:.0%}", ha="center", va="center", color="white" if value > .5 else "black")
        ax.set(xticks=range(5), xticklabels=LABELS, yticks=range(5), yticklabels=LABELS,
               xlabel="Tahmin", title=f"{arm} · {best['step']} adım")
    axes[0].set_ylabel("Gerçek")
    save_fig(figure_dir, "03_karisiklik_matrisleri", fig)


if __name__ == "__main__":
    main()
