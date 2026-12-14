"""Aşama 05.1: 40.000 optimizer adımı ve 3 seed ile E01/E02 sonuçlarını denetle, özetle ve görselleştir."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "experiments/cnn_stage05_1"
STAGE05_OUT = ROOT / "experiments/cnn_stage05"
CLASSES = ("W", "N1", "N2", "N3", "REM")
COND_NAMES = {"E01": "Tam kayıt (E01)", "E02": "Wake kırpma (E02)"}
COLORS = {"E01": "#1f77b4", "E02": "#d95f02"}
METRICS = ("accuracy", "macro_f1", "weighted_f1", "balanced_accuracy", "kappa")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def agg_stats(values: pd.Series) -> dict:
    arr = values.to_numpy(dtype=float)
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def save_fig(directory: Path, name: str, fig) -> None:
    fig.tight_layout()
    fig.savefig(directory / f"{name}.png", dpi=150)
    plt.close(fig)


def main() -> None:
    cfg = read_json(ROOT / "configs/cnn_stage05_1.json")
    reference = read_json(OUT / "reference.json")
    seeds = cfg["seeds"]
    conditions = [c["id"] for c in cfg["conditions"]]
    run_ids = [f"{cid}_s{seed}" for seed in seeds for cid in conditions]

    evaluations = [read_json(OUT / rid / "evaluation.json") for rid in run_ids]
    configs = {rid: read_json(OUT / rid / "config.json") for rid in run_ids}
    histories = {rid: pd.read_csv(OUT / rid / "history.csv") for rid in run_ids}

    # --- Doğrulama kontrolleri ---
    assert len({ev["validation_row_sha256"] for ev in evaluations} | {reference["validation_row_sha256"]}) == 1
    assert all(ev["test_rows_loaded_for_model"] == 0 for ev in evaluations)
    assert all(ev["best_checkpoint_reload_verified"] and ev["last_checkpoint_reload_verified"] for ev in evaluations)
    assert all(ev["class_weights"] is None for ev in evaluations)
    assert all(ev["total_steps"] == cfg["total_steps"] for ev in evaluations)
    assert all(ev["validation_examples"] == cfg["validation_examples"] for ev in evaluations)

    # Başlangıç ağırlığı eşleşmesi: aynı seed için E01 == E02, seed'ler arası farklı
    by_seed = {}
    for ev in evaluations:
        by_seed.setdefault(ev["seed"], {})[ev["id"]] = ev["initial_state_sha256"]
    seed_init_hashes = set()
    for seed in seeds:
        assert by_seed[seed]["E01"] == by_seed[seed]["E02"], f"Seed {seed} başlangıç ağırlığı uyuşmuyor!"
        seed_init_hashes.add(by_seed[seed]["E01"])
    assert len(seed_init_hashes) == len(seeds)

    # Aşama 05 seed 20261210 başlangıç ağırlığı ile çapraz doğrulama
    s05_e01_cfg = read_json(STAGE05_OUT / "E01/config.json")
    assert by_seed[20261210]["E01"] == s05_e01_cfg["initial_state_sha256"]

    # Fit satır parmak izi doğrulaması
    e01_fits = {ev["fit_row_sha256"] for ev in evaluations if ev["id"] == "E01"}
    e02_fits = {ev["fit_row_sha256"] for ev in evaluations if ev["id"] == "E02"}
    assert len(e01_fits) == 1 and len(e02_fits) == 1 and e01_fits != e02_fits

    expected_steps = list(range(cfg["eval_every_steps"], cfg["total_steps"] + 1, cfg["eval_every_steps"]))
    pred_key = None
    for ev in evaluations:
        rid = ev["run_id"]
        h = histories[rid]
        assert h["step"].tolist() == expected_steps
        assert np.isfinite(h.select_dtypes("number")).all().all()
        assert int(h.loc[h["val_macro_f1"].idxmax(), "step"]) == ev["best_step"]
        for ckpt_type, val_key in (("best", "validation_best"), ("last", "validation_last")):
            pred_df = pd.read_csv(OUT / rid / f"validation_predictions_{ckpt_type}.csv")
            key = pred_df[["subject", "recording", "epoch_index", "label_id", "quality_flag"]]
            if pred_key is not None:
                pd.testing.assert_frame_equal(key, pred_key)
            pred_key = key
            cm = np.bincount(5 * pred_df["label_id"] + pred_df["prediction_id"], minlength=25).reshape(5, 5)
            assert cm.tolist() == ev[val_key]["confusion"] and cm.sum() == cfg["validation_examples"]

    # --- Tabloları üret ---
    run_rows = []
    ckpt_rows = []
    class_rows = []
    subject_rows = []
    quality_rows = []

    for ev in evaluations:
        rid = ev["run_id"]
        cid = ev["id"]
        seed = ev["seed"]
        p_best_f1 = [p["macro_f1"] for p in ev["participants_best"]]
        p_last_f1 = [p["macro_f1"] for p in ev["participants_last"]]
        vb = ev["validation_best"]
        vl = ev["validation_last"]

        run_rows.append(
            {
                "run_id": rid,
                "id": cid,
                "seed": seed,
                "scenario": ev["scenario"],
                "train_examples": ev["train_examples"],
                "total_steps": ev["total_steps"],
                "best_step": ev["best_step"],
                "best_epochs_completed": ev["best_epochs_completed"],
                "last_epochs_completed": ev["last_epochs_completed"],
                "examples_processed": ev["examples_processed"],
                "seconds": ev["elapsed_seconds"],
                "train_total_seconds": ev["train_total_seconds"],
                "val_total_seconds": ev["val_total_seconds"],
                "cpu_seconds": ev["cpu_seconds"],
                "cpu_host_percent": ev["cpu_host_percent"],
                "peak_rss_gib": ev["peak_rss_bytes"] / 2**30,
                "resume_count": ev["resume_count"],
                "best_accuracy": vb["accuracy"],
                "best_macro_f1": vb["macro_f1"],
                "best_weighted_f1": vb["weighted_f1"],
                "best_balanced_accuracy": vb["balanced_accuracy"],
                "best_kappa": vb["kappa"],
                "best_n1_precision": vb["classes"][1]["precision"],
                "best_n1_recall": vb["classes"][1]["recall"],
                "best_n1_f1": vb["classes"][1]["f1"],
                "best_participant_mean_f1": float(np.mean(p_best_f1)),
                "best_participant_median_f1": float(np.median(p_best_f1)),
                "last_accuracy": vl["accuracy"],
                "last_macro_f1": vl["macro_f1"],
                "last_weighted_f1": vl["weighted_f1"],
                "last_balanced_accuracy": vl["balanced_accuracy"],
                "last_kappa": vl["kappa"],
                "last_n1_precision": vl["classes"][1]["precision"],
                "last_n1_recall": vl["classes"][1]["recall"],
                "last_n1_f1": vl["classes"][1]["f1"],
                "last_participant_mean_f1": float(np.mean(p_last_f1)),
                "last_participant_median_f1": float(np.median(p_last_f1)),
            }
        )

        for ckpt_type, val_key, part_key, qual_key, step_val, ep_val in (
            ("best", "validation_best", "participants_best", "quality_groups_best", ev["best_step"], ev["best_epochs_completed"]),
            ("last", "validation_last", "participants_last", "quality_groups_last", ev["last_step"], ev["last_epochs_completed"]),
        ):
            v = ev[val_key]
            pf1 = [p["macro_f1"] for p in ev[part_key]]
            ckpt_rows.append(
                {
                    "run_id": rid,
                    "id": cid,
                    "seed": seed,
                    "checkpoint_type": ckpt_type,
                    "checkpoint_step": step_val,
                    "epochs_completed": ep_val,
                    "examples_processed": ev["examples_processed"],
                    **{m: v[m] for m in METRICS},
                    "val_loss": v["loss"],
                    "n1_precision": v["classes"][1]["precision"],
                    "n1_recall": v["classes"][1]["recall"],
                    "n1_f1": v["classes"][1]["f1"],
                    "participant_mean_macro_f1": float(np.mean(pf1)),
                    "participant_median_macro_f1": float(np.median(pf1)),
                    "seconds": ev["elapsed_seconds"],
                    "resume_count": ev["resume_count"],
                    "cpu_seconds": ev["cpu_seconds"],
                    "cpu_host_percent": ev["cpu_host_percent"],
                    "peak_rss_gib": ev["peak_rss_bytes"] / 2**30,
                }
            )
            for c in v["classes"]:
                class_rows.append(
                    {"run_id": rid, "id": cid, "seed": seed, "checkpoint_type": ckpt_type, **c}
                )
            for p in ev[part_key]:
                subject_rows.append(
                    {
                        "run_id": rid,
                        "id": cid,
                        "seed": seed,
                        "checkpoint_type": ckpt_type,
                        "subject": p["subject"],
                        "epochs": p["epochs"],
                        **{m: p[m] for m in METRICS},
                        "n1_precision": p["classes"][1]["precision"],
                        "n1_recall": p["classes"][1]["recall"],
                        "n1_f1": p["classes"][1]["f1"],
                    }
                )
            for qg_name, qg in ev[qual_key].items():
                quality_rows.append(
                    {
                        "run_id": rid,
                        "id": cid,
                        "seed": seed,
                        "checkpoint_type": ckpt_type,
                        "group": qg_name,
                        "epochs": qg["epochs"],
                        **{m: qg[m] for m in METRICS},
                        "n1_support": qg["classes"][1]["support"],
                        "n1_recall": qg["classes"][1]["recall"],
                        "n1_f1": qg["classes"][1]["f1"],
                    }
                )

    runs_df = pd.DataFrame(run_rows)
    ckpt_df = pd.DataFrame(ckpt_rows)
    classes_df = pd.DataFrame(class_rows)
    subjects_df = pd.DataFrame(subject_rows)
    quality_df = pd.DataFrame(quality_rows)

    # Koşul bazında özet (3 seed üzerinden mean, std, min, max)
    cond_metric_cols = [
        "accuracy",
        "macro_f1",
        "weighted_f1",
        "balanced_accuracy",
        "kappa",
        "val_loss",
        "n1_precision",
        "n1_recall",
        "n1_f1",
        "participant_mean_macro_f1",
        "participant_median_macro_f1",
        "checkpoint_step",
        "epochs_completed",
        "seconds",
        "cpu_seconds",
        "cpu_host_percent",
        "peak_rss_gib",
    ]
    cond_rows = []
    for ckpt_type in ("best", "last"):
        for cid in conditions:
            sub = ckpt_df[(ckpt_df["id"] == cid) & (ckpt_df["checkpoint_type"] == ckpt_type)]
            row = {"id": cid, "checkpoint_type": ckpt_type, "n_seeds": len(sub)}
            uninterrupted = sub[sub["resume_count"].eq(0)]
            row["n_uninterrupted_runs"] = len(uninterrupted)
            for col in cond_metric_cols:
                values = uninterrupted[col] if col in ("seconds", "cpu_host_percent") else sub[col]
                st = agg_stats(values) if len(values) else dict.fromkeys(("mean", "std", "min", "max"))
                for stat_name, val in st.items():
                    row[f"{col}_{stat_name}"] = val
            cond_rows.append(row)
    cond_df = pd.DataFrame(cond_rows)

    # Sınıf bazlı özet
    class_summary_rows = []
    for ckpt_type in ("best", "last"):
        for cid in conditions:
            for label in CLASSES:
                sub = classes_df[
                    (classes_df["id"] == cid)
                    & (classes_df["checkpoint_type"] == ckpt_type)
                    & (classes_df["label"] == label)
                ]
                row = {
                    "id": cid,
                    "checkpoint_type": ckpt_type,
                    "label": label,
                    "support": int(sub["support"].iloc[0]),
                }
                for col in ("precision", "recall", "f1"):
                    st = agg_stats(sub[col])
                    for stat_name, val in st.items():
                        row[f"{col}_{stat_name}"] = val
                class_summary_rows.append(row)
    class_summary_df = pd.DataFrame(class_summary_rows)

    # Katılımcı bazlı eşleştirilmiş farklar (E02 - E01)
    paired_rows = []
    for ckpt_type in ("best", "last"):
        sub_c = subjects_df[subjects_df["checkpoint_type"] == ckpt_type]
        piv_f1 = sub_c.pivot(index=["subject", "seed"], columns="id", values="macro_f1").reset_index()
        piv_f1["diff"] = piv_f1["E02"] - piv_f1["E01"]
        piv_acc = sub_c.pivot(index=["subject", "seed"], columns="id", values="accuracy").reset_index()
        piv_acc["diff"] = piv_acc["E02"] - piv_acc["E01"]
        piv_n1 = sub_c.pivot(index=["subject", "seed"], columns="id", values="n1_f1").reset_index()
        piv_n1["diff"] = piv_n1["E02"] - piv_n1["E01"]

        for subject in sorted(sub_c["subject"].unique()):
            sf1 = piv_f1[piv_f1["subject"] == subject]
            sacc = piv_acc[piv_acc["subject"] == subject]
            sn1 = piv_n1[piv_n1["subject"] == subject]
            epochs_n = int(sub_c[sub_c["subject"] == subject]["epochs"].iloc[0])
            row = {
                "checkpoint_type": ckpt_type,
                "subject": subject,
                "epochs": epochs_n,
                "e01_macro_f1_mean": float(sf1["E01"].mean()),
                "e01_macro_f1_std": float(sf1["E01"].std(ddof=1)),
                "e02_macro_f1_mean": float(sf1["E02"].mean()),
                "e02_macro_f1_std": float(sf1["E02"].std(ddof=1)),
                "diff_macro_f1_mean": float(sf1["diff"].mean()),
                "diff_macro_f1_std": float(sf1["diff"].std(ddof=1)),
                "diff_macro_f1_min": float(sf1["diff"].min()),
                "diff_macro_f1_max": float(sf1["diff"].max()),
                "diff_accuracy_mean": float(sacc["diff"].mean()),
                "diff_n1_f1_mean": float(sn1["diff"].mean()),
            }
            for s in seeds:
                row[f"diff_macro_f1_s{s}"] = float(sf1.loc[sf1["seed"] == s, "diff"].iloc[0])
            paired_rows.append(row)
    paired_df = pd.DataFrame(paired_rows)

    # Öğrenme eğrisi özeti (adım bazında 3 seed ortalaması)
    all_hist = []
    for rid, h in histories.items():
        cid, s_str = rid.split("_s")
        all_hist.append(h.assign(run_id=rid, id=cid, seed=int(s_str)))
    hist_df = pd.concat(all_hist, ignore_index=True)

    lc_cols = [
        "train_loss",
        "val_loss",
        "train_accuracy",
        "val_accuracy",
        "train_macro_f1",
        "val_macro_f1",
        "val_n1_recall",
        "val_n1_f1",
        "epochs_completed",
        "cumulative_examples",
        "interval_seconds",
    ]
    lc_rows = []
    for cid in conditions:
        for step_val in expected_steps:
            sub = hist_df[(hist_df["id"] == cid) & (hist_df["step"] == step_val)]
            row = {"id": cid, "step": step_val}
            for col in lc_cols:
                values = sub[col]
                if col == "interval_seconds":
                    uninterrupted_ids = runs_df.loc[runs_df["resume_count"].eq(0), "run_id"]
                    values = sub.loc[sub["run_id"].isin(uninterrupted_ids), col]
                st = agg_stats(values) if len(values) else {"mean": None, "std": None}
                row[f"{col}_mean"] = st["mean"]
                row[f"{col}_std"] = st["std"]
            lc_rows.append(row)
    lc_df = pd.DataFrame(lc_rows)

    # CSV dosyalarını kaydet
    for name, frame in (
        ("comparison_runs", runs_df),
        ("comparison_best_vs_last", ckpt_df),
        ("comparison_conditions", cond_df),
        ("class_metrics", classes_df),
        ("class_metrics_summary", class_summary_df),
        ("participant_metrics", subjects_df),
        ("participant_paired_diffs", paired_df),
        ("quality_metrics", quality_df),
        ("learning_curve_summary", lc_df),
    ):
        frame.to_csv(OUT / f"{name}.csv", index=False)

    # Öğrenme eğrisi son 3 aralık eğim / plato tanısı
    curve_diagnostics = {}
    for cid in conditions:
        sub = lc_df[lc_df["id"] == cid].sort_values("step")
        f1_vals = sub["val_macro_f1_mean"].to_numpy()
        loss_vals = sub["val_loss_mean"].to_numpy()
        steps_arr = sub["step"].to_numpy()
        curve_diagnostics[cid] = {
            "val_macro_f1_at_4k": float(f1_vals[0]),
            "val_macro_f1_at_20k": float(f1_vals[4]),
            "val_macro_f1_at_32k": float(f1_vals[7]),
            "val_macro_f1_at_36k": float(f1_vals[8]),
            "val_macro_f1_at_40k": float(f1_vals[9]),
            "delta_20k_to_40k": float(f1_vals[9] - f1_vals[4]),
            "delta_32k_to_40k": float(f1_vals[9] - f1_vals[7]),
            "val_loss_at_4k": float(loss_vals[0]),
            "val_loss_at_20k": float(loss_vals[4]),
            "val_loss_at_40k": float(loss_vals[9]),
            "peak_mean_curve_step": int(steps_arr[int(np.argmax(f1_vals))]),
            "peak_mean_curve_val_macro_f1": float(np.max(f1_vals)),
        }

    # --- Grafikler ---
    fig_dir = OUT / "figures"
    fig_dir.mkdir(exist_ok=True)

    # 01, 02, 03: Adım bazlı Loss, Accuracy, Macro-F1
    for num, key, ylabel, title_prefix in (
        ("01", "loss", "Çapraz entropi kaybı", "Loss"),
        ("02", "accuracy", "Accuracy", "Accuracy"),
        ("03", "macro_f1", "Macro-F1", "Macro-F1"),
    ):
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharex=True)
        for ax, role, role_title in zip(axes, ("train", "val"), ("Eğitim", "Doğrulama")):
            for cid in conditions:
                color = COLORS[cid]
                for seed in seeds:
                    s_sub = hist_df[(hist_df["id"] == cid) & (hist_df["seed"] == seed)]
                    ax.plot(s_sub["step"], s_sub[f"{role}_{key}"], color=color, alpha=0.28, linewidth=1.0)
                c_sub = lc_df[lc_df["id"] == cid]
                mean_y = c_sub[f"{role}_{key}_mean"]
                std_y = c_sub[f"{role}_{key}_std"]
                ax.plot(
                    c_sub["step"],
                    mean_y,
                    color=color,
                    marker="o",
                    markersize=4,
                    linewidth=2.0,
                    label=f"{COND_NAMES[cid]} (ort ± ss)",
                )
                ax.fill_between(c_sub["step"], mean_y - std_y, mean_y + std_y, color=color, alpha=0.14)
            ax.set(
                title=f"{role_title} · {title_prefix} (40.000 adım)",
                xlabel="Optimizer adımı",
                ylabel=ylabel,
                xticks=expected_steps,
            )
            ax.tick_params(axis="x", rotation=35)
            ax.grid(alpha=0.25)
            ax.legend(fontsize=8.5)
        save_fig(fig_dir, f"{num}_{key}_steps", fig)

    # 04: Seed bazlı performans (Best ve Last)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3))
    x = np.arange(len(seeds))
    w = 0.20
    for ax, metric, title in zip(
        axes,
        ("macro_f1", "accuracy", "n1_f1"),
        ("Doğrulama Macro-F1", "Doğrulama Accuracy", "N1 F1"),
    ):
        for offset, (cid, ckpt_t, hatch, alpha) in enumerate(
            [
                ("E01", "best", "", 0.90),
                ("E01", "last", "//", 0.50),
                ("E02", "best", "", 0.90),
                ("E02", "last", "//", 0.50),
            ]
        ):
            vals = [
                float(
                    ckpt_df[
                        (ckpt_df["id"] == cid)
                        & (ckpt_df["checkpoint_type"] == ckpt_t)
                        & (ckpt_df["seed"] == s)
                    ][metric].iloc[0]
                )
                for s in seeds
            ]
            ax.bar(
                x + (offset - 1.5) * w,
                vals,
                width=w,
                color=COLORS[cid],
                alpha=alpha,
                hatch=hatch,
                edgecolor="black",
                linewidth=0.5,
                label=f"{cid} ({ckpt_t})",
            )
        ax.set(title=title, xlabel="Seed", ylabel="Skor", xticks=x, xticklabels=[str(s) for s in seeds])
        ax.grid(axis="y", alpha=0.25)
        if metric != "n1_f1":
            ax.set_ylim(0.55, 0.95)
        else:
            ax.set_ylim(0.0, 0.50)
    axes[0].legend(fontsize=8, ncol=2)
    save_fig(fig_dir, "04_seed_performans", fig)

    # 05: Ortalama ve standart sapma karşılaştırması
    metric_keys = ["accuracy", "macro_f1", "weighted_f1", "balanced_accuracy", "kappa", "n1_recall", "n1_f1"]
    metric_labels = ["Accuracy", "Macro-F1", "Weighted-F1", "Balanced Acc", "Kappa", "N1 Recall", "N1 F1"]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6), sharey=True)
    xm = np.arange(len(metric_keys))
    bw = 0.36
    for ax, ckpt_t, title in zip(axes, ("best", "last"), ("En iyi checkpoint", "Son checkpoint (40.000 adım)")):
        for idx, cid in enumerate(conditions):
            row = cond_df[(cond_df["id"] == cid) & (cond_df["checkpoint_type"] == ckpt_t)].iloc[0]
            means = [row[f"{k}_mean"] for k in metric_keys]
            stds = [row[f"{k}_std"] for k in metric_keys]
            ax.bar(
                xm + (idx - 0.5) * bw,
                means,
                yerr=stds,
                capsize=3,
                width=bw,
                color=COLORS[cid],
                alpha=0.88,
                label=COND_NAMES[cid],
            )
        ax.set(title=title, ylabel="Skor (3 seed ort ± ss)", xticks=xm, xticklabels=metric_labels, ylim=(0, 1.0))
        ax.tick_params(axis="x", rotation=22)
        ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=9)
    save_fig(fig_dir, "05_ortalama_ve_ss", fig)

    # 06: Sınıf bazlı performans (Best checkpoint, 3 seed ort ± ss)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4), sharey=True)
    xc = np.arange(len(CLASSES))
    for ax, key, title in zip(axes, ("precision", "recall", "f1"), ("Precision", "Recall", "F1")):
        for idx, cid in enumerate(conditions):
            sub = class_summary_df[
                (class_summary_df["id"] == cid) & (class_summary_df["checkpoint_type"] == "best")
            ].set_index("label").reindex(CLASSES)
            ax.bar(
                xc + (idx - 0.5) * bw,
                sub[f"{key}_mean"],
                yerr=sub[f"{key}_std"],
                capsize=3,
                width=bw,
                color=COLORS[cid],
                alpha=0.88,
                label=COND_NAMES[cid],
            )
        ax.set(title=f"Evre bazlı {title} (En iyi ckpt)", xlabel="Evre", ylabel="Skor", xticks=xc, xticklabels=CLASSES, ylim=(0, 1.05))
        ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=8)
    save_fig(fig_dir, "06_sinif_metrikleri", fig)

    # 07: N1 karşılaştırması (Best ve Last, mean ± std + seed noktaları)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), sharey=True)
    n1_keys = ["n1_precision", "n1_recall", "n1_f1"]
    n1_labels = ["N1 Precision", "N1 Recall", "N1 F1"]
    xn = np.arange(len(n1_keys))
    for ax, ckpt_t, title in zip(axes, ("best", "last"), ("N1 performansı · En iyi checkpoint", "N1 performansı · Son checkpoint")):
        for idx, cid in enumerate(conditions):
            row = cond_df[(cond_df["id"] == cid) & (cond_df["checkpoint_type"] == ckpt_t)].iloc[0]
            means = [row[f"{k}_mean"] for k in n1_keys]
            stds = [row[f"{k}_std"] for k in n1_keys]
            pos = xn + (idx - 0.5) * bw
            ax.bar(pos, means, yerr=stds, capsize=4, width=bw, color=COLORS[cid], alpha=0.75, label=COND_NAMES[cid])
            sub_runs = ckpt_df[(ckpt_df["id"] == cid) & (ckpt_df["checkpoint_type"] == ckpt_t)]
            for k_idx, k_name in enumerate(n1_keys):
                ax.scatter(
                    np.full(len(sub_runs), pos[k_idx]),
                    sub_runs[k_name],
                    color="black",
                    s=18,
                    zorder=5,
                )
        ax.set(title=title, ylabel="Skor", xticks=xn, xticklabels=n1_labels, ylim=(0, 0.60))
        ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=8.5)
    save_fig(fig_dir, "07_n1_karsilastirma", fig)

    # 08: Katılımcı bazlı eşleştirilmiş farklar (Best checkpoint)
    p_best = paired_df[paired_df["checkpoint_type"] == "best"].sort_values("subject")
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6))
    xs = np.arange(len(p_best))
    axes[0].bar(
        xs - 0.19,
        p_best["e01_macro_f1_mean"],
        yerr=p_best["e01_macro_f1_std"],
        capsize=2.5,
        width=0.38,
        color=COLORS["E01"],
        label="E01 (ort ± ss)",
    )
    axes[0].bar(
        xs + 0.19,
        p_best["e02_macro_f1_mean"],
        yerr=p_best["e02_macro_f1_std"],
        capsize=2.5,
        width=0.38,
        color=COLORS["E02"],
        label="E02 (ort ± ss)",
    )
    axes[0].set(
        title="12 doğrulama katılımcısı · Macro-F1 (En iyi ckpt)",
        xlabel="Katılımcı",
        ylabel="Macro-F1",
        xticks=xs,
        xticklabels=p_best["subject"],
        ylim=(0, 0.90),
    )
    axes[0].tick_params(axis="x", rotation=40)
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend(fontsize=8.5)

    diff_colors = [COLORS["E02"] if v >= 0 else COLORS["E01"] for v in p_best["diff_macro_f1_mean"]]
    axes[1].bar(
        xs,
        p_best["diff_macro_f1_mean"],
        yerr=p_best["diff_macro_f1_std"],
        capsize=3,
        color=diff_colors,
        alpha=0.85,
    )
    axes[1].axhline(0.0, color="black", linewidth=1.0, linestyle="--")
    for s in seeds:
        axes[1].scatter(xs, p_best[f"diff_macro_f1_s{s}"], color="black", s=14, alpha=0.7, zorder=5)
    axes[1].set(
        title="Eşleştirilmiş fark: E02 − E01 Macro-F1 (ort ± ss ve 3 seed)",
        xlabel="Katılımcı",
        ylabel="Δ Macro-F1 (E02 − E01)",
        xticks=xs,
        xticklabels=p_best["subject"],
    )
    axes[1].tick_params(axis="x", rotation=40)
    axes[1].grid(axis="y", alpha=0.25)
    save_fig(fig_dir, "08_katilimci_eslestirilmis_farklar", fig)

    # 09: Confusion Matrix (3 seed ortalama satır-normalize ve ortalama adet, En iyi ckpt)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), sharey=True)
    mean_cms = {}
    for cid in conditions:
        cms = [
            np.asarray(ev["validation_best"]["confusion"], dtype=float)
            for ev in evaluations
            if ev["id"] == cid
        ]
        mean_cms[cid] = np.mean(cms, axis=0)
    for ax, cid in zip(axes, conditions):
        cm = mean_cms[cid]
        row_pct = 100.0 * cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(row_pct, vmin=0, vmax=100, cmap="Blues")
        for i, j in np.ndindex(cm.shape):
            ax.text(
                j,
                i,
                f"{row_pct[i, j]:.1f}%\n({cm[i, j]:.0f})",
                ha="center",
                va="center",
                fontsize=7.5,
                color="white" if row_pct[i, j] > 50 else "black",
            )
        ax.set(
            title=f"{COND_NAMES[cid]} · Ort. Karışıklık Matrisi (En iyi ckpt)",
            xlabel="Tahmin",
            xticks=range(5),
            yticks=range(5),
            xticklabels=CLASSES,
            yticklabels=CLASSES,
        )
    axes[0].set_ylabel("Gerçek")
    save_fig(fig_dir, "09_karisiklik_matrisleri", fig)

    # 10: Kaynak tüketimi ve eğitim süresi (6 koşu)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3))
    xr = np.arange(len(runs_df))
    r_colors = [COLORS[cid] for cid in runs_df["id"]]
    r_labels = [f"{r.id}\n{r.seed}" for r in runs_df.itertuples()]
    for ax, col, title, ylabel in zip(
        axes,
        ("seconds", "peak_rss_gib", "cpu_host_percent"),
        ("Toplam duvar süresi", "Tepe bellek (RSS)", "Ortalama CPU kapasitesi"),
        ("Süre (dk)", "Tepe RSS (GiB)", "CPU (%)"),
    ):
        vals = runs_df[col]
        if col in ("seconds", "cpu_host_percent"):
            vals = vals.where(runs_df["resume_count"].eq(0))
        if col == "seconds":
            vals = vals / 60.0
        ax.bar(xr, vals, color=r_colors, alpha=0.88)
        for pos in xr[vals.isna()]:
            ax.text(pos, 0, "Kesinti", rotation=90, ha="center", va="bottom", fontsize=8)
        ax.set(title=title, xlabel="Koşu", ylabel=ylabel, xticks=xr, xticklabels=r_labels)
        ax.tick_params(axis="x", labelsize=8)
        ax.grid(axis="y", alpha=0.25)
    save_fig(fig_dir, "10_kaynak_ve_sure", fig)

    # JSON özeti kaydet
    comparison_payload = {
        "reference": reference,
        "config": cfg,
        "validation_examples": cfg["validation_examples"],
        "validation_row_sha256": reference["validation_row_sha256"],
        "seed_initial_state_sha256": {str(k): by_seed[k]["E01"] for k in seeds},
        "runs": run_rows,
        "condition_summary": cond_rows,
        "class_summary": class_summary_rows,
        "paired_subject_diffs": paired_rows,
        "curve_diagnostics": curve_diagnostics,
    }
    (OUT / "comparison.json").write_text(
        json.dumps(comparison_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("=== KOŞUL ÖZETİ (3 SEED) ===")
    cols_show = [
        "id",
        "checkpoint_type",
        "macro_f1_mean",
        "macro_f1_std",
        "accuracy_mean",
        "n1_recall_mean",
        "n1_f1_mean",
        "participant_median_macro_f1_mean",
        "seconds_mean",
        "peak_rss_gib_mean",
    ]
    print(cond_df[cols_show].to_string(index=False))


if __name__ == "__main__":
    main()
