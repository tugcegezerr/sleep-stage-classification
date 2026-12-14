"""Summarize Stage 06.3 without starting any training."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from report_cnn_stage05_1 import save_fig
from report_cnn_lstm_stage06_1 import LABELS, METRICS, read

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "experiments/cnn_lstm_stage06_3"


def best_artifacts(arm, seed, reused):
    directory = (ROOT / "experiments/cnn_lstm_stage06_2" / arm if reused
                 else OUT / f"{arm}_s{seed}")
    checkpoint = (f"models/stage06_2_{arm}_best.pt" if reused
                  else f"models/stage06_3_{arm}_s{seed}_best.pt")
    return directory, checkpoint


def main():
    protocol = read(ROOT / "configs/cnn_lstm_stage06_3.json")
    stage61 = ROOT / "experiments/cnn_lstm_stage06_1"
    config = read(ROOT / protocol["parent"])
    base = read(ROOT / config["base_config"])
    source_id = Path(base["cnn_checkpoint"]).stem.removeprefix("stage05_1_").removesuffix("_best")
    cnn_elapsed = read(ROOT / f"experiments/cnn_stage05_1/{source_id}/evaluation.json")["elapsed_seconds"]
    runs, classes, people, curves = [], [], [], []
    latest, hashes, keys = {}, None, None
    for seed in protocol["seeds"]:
        for arm in protocol["arms"]:
            reused = seed == protocol["reuse_seed"]
            directory, checkpoint = best_artifacts(arm, seed, reused)
            experiment = read(directory / "evaluation.json")
            provenance = experiment["provenance"]
            assert experiment["checkpoint_reload_verified"] and experiment["seen_unique"] == 133309
            assert provenance["config"]["seed"] == seed
            for key in ("max_epochs", "patience", "base_config", "evaluation_batch_size"):
                assert provenance["config"][key] == config[key]
            pair = tuple(provenance[key] for key in ("train_sha256", "validation_sha256", "metadata_sha256"))
            if hashes is None:
                hashes = pair
            assert pair == hashes
            best = max(experiment["history"], key=lambda item: item["macro_f1"])
            assert best["step"] == experiment["selection"]["best_step"]
            matrix = np.asarray(best["confusion"])
            assert matrix.shape == (5, 5) and matrix.sum() == 65082
            prediction_path = directory / "validation_predictions_best.csv"
            if prediction_path.is_file():
                pred = pd.read_csv(prediction_path)
                targets = pred[["subject", "recording", "epoch_index", "label_id"]]
                if keys is None:
                    keys = targets
                pd.testing.assert_frame_equal(keys, targets)
                actual = np.bincount(5 * pred.label_id + pred.prediction_id, minlength=25).reshape(5, 5)
                np.testing.assert_array_equal(actual, matrix)
            latest[arm, seed] = matrix
            if arm == "E04-B":
                pilot = read(stage61 / f"E04-B_s{seed}/evaluation.json")
                prior_optimizer = pilot["optimizer_seconds"]
                cnn_source_seconds = cnn_elapsed
            else:
                pilot = read(stage61 / "E06/evaluation.json") if reused else None
                prior_optimizer = pilot["optimizer_seconds"] if pilot else 0.0
                cnn_source_seconds = 0.0
            runs.append({"arm": arm, "seed": seed, "reused": reused, "checkpoint": checkpoint,
                         "best_step": best["step"], "epochs": experiment["epochs"], "stop": experiment["stop"],
                         **{metric: best[metric] for metric in (*METRICS, "loss")},
                         "new_optimizer_seconds": experiment["train_seconds"], "new_wall_seconds": experiment["wall_seconds"],
                         "prior_same_seed_optimizer_seconds": prior_optimizer, "shared_cnn_source_seconds": cnn_source_seconds,
                         "rss_gib": experiment["peak_sampled_rss_bytes"] / 2**30,
                         "parameters": experiment["parameters"], "trainable_parameters": experiment["trainable_parameters"],
                         "validation_examples": int(matrix.sum())})
            classes.extend({"arm": arm, "seed": seed, **item} for item in best["classes"])
            people.extend({"arm": arm, "seed": seed, **item} for item in best["participants"])
            curves.extend({"arm": arm, "seed": seed, "epoch": row["epoch"], "step": row["step"],
                           "loss": row["loss"], **{m: row[m] for m in METRICS},
                           **{f"{c['label']}_f1": c["f1"] for c in row["classes"]}}
                          for row in experiment["history"])
    runs, classes, people, curves = map(pd.DataFrame, (runs, classes, people, curves))
    aggregate = runs.groupby("arm")[list(METRICS)].agg(["mean", "std"])
    aggregate.columns = [f"{metric}_{stat}" for metric, stat in aggregate.columns]
    class_stats = classes.groupby(["arm", "label"])[["precision", "recall", "f1"]].agg(["mean", "std"])
    class_stats.columns = [f"{metric}_{stat}" for metric, stat in class_stats.columns]
    pairs = runs.pivot(index="seed", columns="arm", values=list(METRICS))
    diffs = pd.DataFrame({metric: pairs[metric]["E06"] - pairs[metric]["E04-B"] for metric in METRICS})
    people_pair = people.pivot(index=["subject", "seed", "epochs"], columns="arm", values="macro_f1").reset_index()
    people_pair["delta"] = people_pair["E06"] - people_pair["E04-B"]
    for name, frame in (("runs", runs), ("summary", aggregate.reset_index()), ("paired_seeds", diffs.reset_index()),
                        ("class_metrics", classes), ("class_summary", class_stats.reset_index()),
                        ("participants", people), ("paired_participants", people_pair), ("validation_history", curves)):
        frame.to_csv(OUT / f"{name}.csv", index=False)

    figures = OUT / "figures"
    figures.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for seed in protocol["seeds"]:
        axes[0].plot(protocol["arms"], pairs.loc[seed, "macro_f1"].loc[protocol["arms"]], "o-", label=str(seed))
    axes[0].set(ylabel="Doğrulama Macro-F1", title="Seed bazında eşleştirme")
    axes[0].legend()
    people_means = people_pair.groupby("subject").delta.mean().sort_values()
    axes[1].barh(people_means.index, people_means)
    axes[1].axvline(0, linewidth=.8, color="black")
    axes[1].set(xlabel="E06 − E04-B Macro-F1", title="Katılımcı başına üç seed ortalaması")
    save_fig(figures, "01_seed_ve_katilimci", fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for arm in protocol["arms"]:
        for _, curve in curves[curves.arm.eq(arm)].groupby("seed"):
            axes[0].plot(curve.epoch, curve.macro_f1, marker="o", alpha=.6,
                         color="tab:blue" if arm == "E04-B" else "tab:orange")
        group = class_stats.loc[arm].loc[list(LABELS)]
        axes[1].errorbar(LABELS, group.f1_mean, yerr=group.f1_std, marker="o", capsize=3, label=arm)
    axes[0].set(xlabel="Tam epoch", ylabel="Doğrulama Macro-F1", title="E04-B mavi · E06 turuncu")
    axes[1].set(ylabel="Sınıf F1", ylim=(0, 1))
    axes[1].legend()
    save_fig(figures, "02_egri_ve_siniflar", fig)

    fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True)
    for ax, arm in zip(axes, protocol["arms"]):
        mean = np.mean([latest[arm, seed] for seed in protocol["seeds"]], axis=0)
        normalized = mean / mean.sum(1, keepdims=True)
        ax.imshow(normalized, vmin=0, vmax=1, cmap="Blues")
        for (i, j), value in np.ndenumerate(normalized):
            ax.text(j, i, f"{value:.0%}", ha="center", va="center", color="white" if value > .5 else "black")
        ax.set(xticks=range(5), yticks=range(5), xticklabels=LABELS, yticklabels=LABELS, xlabel="Tahmin", title=arm)
    axes[0].set_ylabel("Gerçek")
    save_fig(figures, "03_karisiklik", fig)


if __name__ == "__main__":
    main()
