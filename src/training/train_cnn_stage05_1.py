"""Aşama 05.1: Eşit optimizer adımı (40.000 adım) ve çoklu seed ile E01/E02 1D-CNN eğitimi."""
import argparse
from datetime import datetime
import gc
import hashlib
import json
import random
import sys
from threading import Event, Thread
from time import perf_counter

import numpy as np
import pandas as pd
import psutil
import torch
from torch import nn

from train_pilot_cnn import (
    CLASSES,
    EpochDataset,
    PilotCNN,
    ROOT,
    SPLITS,
    STORE,
    confusion,
    run_epoch,
    save_json,
    scores,
)
from train_cnn_experiments import fingerprint, subject_results

OUT = ROOT / "experiments/cnn_stage05_1"
LOG_FILE = ROOT / "logs/stage05_1_training.log"
CHANNEL = ("EEG Fpz-Cz",)


def log_line(message: str) -> None:
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{stamp}] {message}"
    print(line, flush=True)
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    with LOG_FILE.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def save_torch_atomic(payload: dict, target) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(target)


def init_seeded_model(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = PilotCNN().cpu()
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert n_params == 6245, f"Beklenen parametre 6245, bulunan {n_params}"
    initial = hashlib.sha256()
    for tensor in model.state_dict().values():
        initial.update(tensor.detach().numpy().tobytes())
    return model, n_params, initial.hexdigest()


def verify_seed_initial_hashes(seeds: list[int]) -> dict[int, str]:
    hashes = {}
    for seed in seeds:
        _, _, h1 = init_seeded_model(seed)
        _, _, h2 = init_seeded_model(seed)
        assert h1 == h2, f"Aynı seed ({seed}) için deterministik başlangıç ağırlığı uyuşmadı."
        hashes[seed] = h1
    assert len(set(hashes.values())) == len(seeds), "Farklı seed'ler aynı başlangıç ağırlığını üretti."
    return hashes


def evaluate_saved_checkpoint(path, val_loader, val_loss, batch_size, expected_fit_hash, expected_init_hash, expected_f1):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    assert saved["fit_row_sha256"] == expected_fit_hash
    assert saved["initial_state_sha256"] == expected_init_hash
    restored = PilotCNN().cpu()
    restored.load_state_dict(saved["model_state"], strict=True)
    result, preds = run_epoch(restored, val_loader, val_loss, batch_size)
    assert abs(result["macro_f1"] - expected_f1) < 1e-12, (
        f"Checkpoint Macro-F1 uyuşmazlığı: {result['macro_f1']} != {expected_f1}"
    )
    pred = np.concatenate(preds)
    return saved, result, pred


def run_single(
    *,
    run_id: str,
    condition: dict,
    seed: int,
    config: dict,
    meta: pd.DataFrame,
    roles: dict,
    val_indices: np.ndarray,
    targets: pd.DataFrame,
    flags: np.ndarray,
    labels: np.ndarray,
    expected_init_hash: str,
) -> None:
    folder = OUT / run_id
    folder.mkdir(parents=True, exist_ok=True)
    eval_path = folder / "evaluation.json"
    if eval_path.is_file():
        existing = json.loads(eval_path.read_text(encoding="utf-8"))
        if (
            existing.get("total_steps") == config["total_steps"]
            and existing.get("best_checkpoint_reload_verified")
            and existing.get("last_checkpoint_reload_verified")
        ):
            log_line(f"{run_id}: tamamlanmış ve doğrulanmış çıktı mevcut, atlanıyor.")
            return

    name = condition["id"]
    scenario = condition["scenario"]
    batch_size = config["batch_size"]
    total_steps = config["total_steps"]
    eval_every = config["eval_every_steps"]
    ckpt_every = config["checkpoint_every_steps"]

    train = EpochDataset("final", "train", scenario, CHANNEL)
    val = EpochDataset("final", "validation", scenario, CHANNEL)
    assert len(train.indices) == condition["train_examples"]
    assert np.array_equal(val.indices, val_indices) and np.array_equal(val.labels, labels)
    assert not np.intersect1d(train.indices, val.indices).size
    assert set(meta.subject.iloc[train.indices]) == set(roles["train"])
    assert all(meta.final_role.iloc[train.indices] == "train")
    assert np.array_equal(
        train.indices,
        meta.index[
            meta.valid
            & meta.final_role.eq("train")
            & (meta.wake30_eligible if scenario == "wake30" else True)
        ].to_numpy(),
    )
    stats = train.parameters
    assert stats == val.parameters and stats["subjects"] == roles["train"]
    assert stats["fit_role"] == "train" and stats["certified_after_quality_gate"]
    assert stats["row_sha256"] == fingerprint(train.indices)

    model, n_params, init_hash = init_seeded_model(seed)
    assert init_hash == expected_init_hash
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"]
    )
    train_loss = nn.CrossEntropyLoss()
    val_loss = nn.CrossEntropyLoss()

    save_json(
        folder / "config.json",
        {
            "run_id": run_id,
            "id": name,
            "seed": seed,
            "scenario": scenario,
            "weighted": False,
            "train_examples": len(train.indices),
            "validation_examples": len(val.indices),
            "batch_size": batch_size,
            "cpu_threads": config["cpu_threads"],
            "learning_rate": config["learning_rate"],
            "weight_decay": config["weight_decay"],
            "total_steps": total_steps,
            "eval_every_steps": eval_every,
            "checkpoint_every_steps": ckpt_every,
            "selection": config["selection"],
            "channel": config["channel"],
            "fit_row_sha256": stats["row_sha256"],
            "validation_row_sha256": fingerprint(val.indices),
            "initial_state_sha256": init_hash,
            "applied_class_weights": None,
            "normalization": scenario,
            "train_mean": stats["mean"][0],
            "train_std": stats["std"][0],
        },
    )

    best_path = ROOT / "models" / f"stage05_1_{run_id}_best.pt"
    last_path = ROOT / "models" / f"stage05_1_{run_id}_last.pt"
    resume_path = folder / "checkpoint_resume.pt"

    if resume_path.is_file():
        ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        assert ckpt["run_id"] == run_id
        assert ckpt["fit_row_sha256"] == stats["row_sha256"]
        assert ckpt["initial_state_sha256"] == init_hash
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        torch.set_rng_state(ckpt["torch_rng_state"])
        random.setstate(ckpt["py_rng_state"])
        np.random.set_state(ckpt["np_rng_state"])

        step = int(ckpt["step"])
        epoch = int(ckpt["epoch"])
        batch_in_epoch = int(ckpt["batch_in_epoch"])
        examples_processed = int(ckpt["examples_processed"])
        best_val_macro_f1 = float(ckpt["best_val_macro_f1"])
        best_step = int(ckpt["best_step"])
        best_epochs_completed = float(ckpt["best_epochs_completed"])
        history = list(ckpt["history"])
        interval_matrix = np.array(ckpt["interval_matrix"], dtype=np.int64)
        interval_loss = float(ckpt["interval_loss"])
        interval_examples = int(ckpt["interval_examples"])
        interval_batch_times = list(ckpt["interval_batch_times"])
        interval_train_seconds = float(ckpt["interval_train_seconds"])
        prior_elapsed = float(ckpt["prior_elapsed"])
        prior_cpu = float(ckpt["prior_cpu"])
        prior_train_seconds = float(ckpt["prior_train_seconds"])
        prior_val_seconds = float(ckpt["prior_val_seconds"])
        prior_peak_rss = int(ckpt["prior_peak_rss"])
        resume_count = int(ckpt["resume_count"]) + 1
        log_line(f"{run_id}: checkpoint'ten devam ediliyor (adım {step}/{total_steps}, devam #{resume_count})")
    else:
        step = 0
        epoch = 1
        batch_in_epoch = 0
        examples_processed = 0
        best_val_macro_f1 = -1.0
        best_step = 0
        best_epochs_completed = 0.0
        history = []
        interval_matrix = np.zeros((5, 5), dtype=np.int64)
        interval_loss = 0.0
        interval_examples = 0
        interval_batch_times = []
        interval_train_seconds = 0.0
        prior_elapsed = 0.0
        prior_cpu = 0.0
        prior_train_seconds = 0.0
        prior_val_seconds = 0.0
        prior_peak_rss = 0
        resume_count = 0
        log_line(f"{run_id}: sıfırdan başlatılıyor (init_sha256={init_hash[:12]}, train={len(train.indices)})")

    proc = psutil.Process()
    cpu_start = proc.cpu_times()
    rss_samples = [max(prior_peak_rss, proc.memory_info().rss)]
    stop_event = Event()

    def monitor():
        while not stop_event.wait(0.5):
            rss_samples.append(proc.memory_info().rss)

    monitor_thread = Thread(target=monitor, daemon=True)
    monitor_thread.start()
    session_started = perf_counter()

    try:
        while step < total_steps:
            order = np.random.default_rng(seed + epoch).permutation(len(train.indices))
            n_batches_in_epoch = (len(order) + batch_size - 1) // batch_size
            while batch_in_epoch < n_batches_in_epoch and step < total_steps:
                model.train(True)
                t_batch = perf_counter()
                start_idx = batch_in_epoch * batch_size
                x, y, _ = train.batch(order[start_idx : start_idx + batch_size])
                labels_t = torch.from_numpy(y)
                optimizer.zero_grad(set_to_none=True)
                logits = model(torch.from_numpy(x))
                loss = train_loss(logits, labels_t)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"{run_id}: sonlu olmayan kayıp (adım {step + 1}).")
                loss.backward()
                optimizer.step()
                batch_dt = perf_counter() - t_batch

                guesses = logits.detach().argmax(dim=1).numpy()
                interval_matrix += confusion(y, guesses)
                interval_loss += loss.item() * len(y)
                interval_examples += len(y)
                interval_batch_times.append(batch_dt)
                interval_train_seconds += batch_dt

                step += 1
                batch_in_epoch += 1
                examples_processed += len(y)
                epoch_at_step = epoch

                if step % eval_every == 0:
                    t_val = perf_counter()
                    val_metrics, _ = run_epoch(model, val, val_loss, batch_size)
                    val_dt = perf_counter() - t_val
                    prior_val_seconds += val_dt
                    prior_train_seconds += interval_train_seconds

                    epochs_completed = examples_processed / len(train.indices)
                    train_scores = scores(interval_matrix)
                    train_loss_avg = interval_loss / interval_examples
                    batch_med_ms = 1000.0 * float(np.median(interval_batch_times))

                    is_best = val_metrics["macro_f1"] > best_val_macro_f1
                    if is_best:
                        best_val_macro_f1 = val_metrics["macro_f1"]
                        best_step = step
                        best_epochs_completed = epochs_completed
                        save_torch_atomic(
                            {
                                "model_state": model.state_dict(),
                                "step": step,
                                "epoch": epoch_at_step,
                                "epochs_completed": epochs_completed,
                                "validation_macro_f1": best_val_macro_f1,
                                "scenario": scenario,
                                "seed": seed,
                                "classes": list(CLASSES),
                                "fit_row_sha256": stats["row_sha256"],
                                "initial_state_sha256": init_hash,
                            },
                            best_path,
                        )

                    row = {
                        "step": step,
                        "interval_steps": eval_every,
                        "epoch_end": epoch_at_step,
                        "epochs_completed": epochs_completed,
                        "examples_in_interval": interval_examples,
                        "cumulative_examples": examples_processed,
                        "interval_seconds": interval_train_seconds + val_dt,
                        "train_seconds": interval_train_seconds,
                        "val_seconds": val_dt,
                        "batch_median_ms": batch_med_ms,
                        "train_loss": train_loss_avg,
                        "train_accuracy": train_scores["accuracy"],
                        "train_macro_f1": train_scores["macro_f1"],
                        "val_loss": val_metrics["loss"],
                        "val_accuracy": val_metrics["accuracy"],
                        "val_macro_f1": val_metrics["macro_f1"],
                        "val_weighted_f1": val_metrics["weighted_f1"],
                        "val_balanced_accuracy": val_metrics["balanced_accuracy"],
                        "val_kappa": val_metrics["kappa"],
                        "val_n1_recall": val_metrics["classes"][1]["recall"],
                        "val_n1_f1": val_metrics["classes"][1]["f1"],
                        "is_best": bool(is_best),
                    }
                    history.append(row)
                    save_json(folder / "history.json", history)
                    pd.DataFrame(history).to_csv(folder / "history.csv", index=False)

                    log_line(
                        f"{run_id} | adım {step:5d}/{total_steps} | epoch {epochs_completed:.2f} | "
                        f"{row['interval_seconds']:.1f} sn | train_loss {train_loss_avg:.4f} | "
                        f"val_loss {val_metrics['loss']:.4f} | val_acc {val_metrics['accuracy']:.4f} | "
                        f"val_macro_f1 {val_metrics['macro_f1']:.4f} | n1_f1 {row['val_n1_f1']:.4f}"
                        + (" *BEST*" if is_best else "")
                    )

                    interval_matrix = np.zeros((5, 5), dtype=np.int64)
                    interval_loss = 0.0
                    interval_examples = 0
                    interval_batch_times = []
                    interval_train_seconds = 0.0

                if batch_in_epoch >= n_batches_in_epoch:
                    epoch += 1
                    batch_in_epoch = 0

                if step % ckpt_every == 0 or step == total_steps:
                    now_cpu = proc.cpu_times()
                    cur_elapsed = prior_elapsed + (perf_counter() - session_started)
                    cur_cpu = prior_cpu + ((now_cpu.user + now_cpu.system) - (cpu_start.user + cpu_start.system))
                    cur_peak_rss = max(rss_samples)
                    save_torch_atomic(
                        {
                            "run_id": run_id,
                            "condition": name,
                            "scenario": scenario,
                            "seed": seed,
                            "fit_row_sha256": stats["row_sha256"],
                            "initial_state_sha256": init_hash,
                            "step": step,
                            "epoch": epoch,
                            "batch_in_epoch": batch_in_epoch,
                            "examples_processed": examples_processed,
                            "best_val_macro_f1": best_val_macro_f1,
                            "best_step": best_step,
                            "best_epochs_completed": best_epochs_completed,
                            "history": history,
                            "interval_matrix": interval_matrix.tolist(),
                            "interval_loss": interval_loss,
                            "interval_examples": interval_examples,
                            "interval_batch_times": interval_batch_times,
                            "interval_train_seconds": interval_train_seconds,
                            "prior_elapsed": cur_elapsed,
                            "prior_cpu": cur_cpu,
                            "prior_train_seconds": prior_train_seconds,
                            "prior_val_seconds": prior_val_seconds,
                            "prior_peak_rss": cur_peak_rss,
                            "resume_count": resume_count,
                            "model_state": model.state_dict(),
                            "optimizer_state": optimizer.state_dict(),
                            "torch_rng_state": torch.get_rng_state(),
                            "py_rng_state": random.getstate(),
                            "np_rng_state": np.random.get_state(),
                        },
                        resume_path,
                    )
    finally:
        stop_event.set()
        monitor_thread.join()

    total_elapsed = prior_elapsed + (perf_counter() - session_started)
    cpu_end = proc.cpu_times()
    total_cpu = prior_cpu + ((cpu_end.user + cpu_end.system) - (cpu_start.user + cpu_start.system))
    peak_rss_bytes = max(rss_samples)

    last_epochs_completed = examples_processed / len(train.indices)
    save_torch_atomic(
        {
            "model_state": model.state_dict(),
            "step": step,
            "epoch": history[-1]["epoch_end"],
            "epochs_completed": last_epochs_completed,
            "validation_macro_f1": history[-1]["val_macro_f1"],
            "scenario": scenario,
            "seed": seed,
            "classes": list(CLASSES),
            "fit_row_sha256": stats["row_sha256"],
            "initial_state_sha256": init_hash,
        },
        last_path,
    )

    saved_best, best_result, best_pred = evaluate_saved_checkpoint(
        best_path, val, val_loss, batch_size, stats["row_sha256"], init_hash, best_val_macro_f1
    )
    saved_last, last_result, last_pred = evaluate_saved_checkpoint(
        last_path, val, val_loss, batch_size, stats["row_sha256"], init_hash, history[-1]["val_macro_f1"]
    )
    assert saved_best["step"] == best_step and saved_last["step"] == total_steps

    targets.assign(prediction_id=best_pred, quality_flag=flags).to_csv(
        folder / "validation_predictions_best.csv", index=False
    )
    targets.assign(prediction_id=last_pred, quality_flag=flags).to_csv(
        folder / "validation_predictions_last.csv", index=False
    )

    best_quality = {
        key: scores(confusion(labels[mask], best_pred[mask])) | {"epochs": int(mask.sum())}
        for key, mask in (("flagged", flags), ("unflagged", ~flags))
        if mask.any()
    }
    last_quality = {
        key: scores(confusion(labels[mask], last_pred[mask])) | {"epochs": int(mask.sum())}
        for key, mask in (("flagged", flags), ("unflagged", ~flags))
        if mask.any()
    }

    interval_secs = [row["interval_seconds"] for row in history]
    median_interval_sec = float(np.median(interval_secs))
    anomalies = [
        {
            "step": row["step"],
            "interval_seconds": row["interval_seconds"],
            "median_interval_seconds": median_interval_sec,
            "ratio": row["interval_seconds"] / median_interval_sec,
        }
        for row in history
        if median_interval_sec > 0 and row["interval_seconds"] > 2.0 * median_interval_sec
    ]

    logical_cpus = psutil.cpu_count() or 1
    save_json(
        eval_path,
        {
            "run_id": run_id,
            "id": name,
            "seed": seed,
            "scenario": scenario,
            "class_weights": None,
            "total_steps": total_steps,
            "eval_every_steps": eval_every,
            "best_step": best_step,
            "best_epochs_completed": best_epochs_completed,
            "last_step": total_steps,
            "last_epochs_completed": last_epochs_completed,
            "examples_processed": examples_processed,
            "validation_best": best_result,
            "validation_last": last_result,
            "participants_best": subject_results(targets, best_pred),
            "participants_last": subject_results(targets, last_pred),
            "quality_groups_best": best_quality,
            "quality_groups_last": last_quality,
            "validation_row_sha256": fingerprint(val.indices),
            "fit_row_sha256": stats["row_sha256"],
            "initial_state_sha256": init_hash,
            "parameters": n_params,
            "train_examples": len(train.indices),
            "validation_examples": len(val.indices),
            "train_subjects": 54,
            "validation_subjects": 12,
            "test_rows_loaded_for_model": 0,
            "best_checkpoint_reload_verified": True,
            "last_checkpoint_reload_verified": True,
            "elapsed_seconds": total_elapsed,
            "train_total_seconds": prior_train_seconds,
            "val_total_seconds": prior_val_seconds,
            "peak_rss_bytes": peak_rss_bytes,
            "cpu_seconds": total_cpu,
            "cpu_host_percent": 100.0 * total_cpu / (total_elapsed * logical_cpus),
            "resume_count": resume_count,
            "interval_anomalies": anomalies,
            "stop_reason": f"Eşit optimizer adım bütçesi ({total_steps:,} adım).",
        },
    )

    log_line(
        f"{run_id} TAMAMLANDI | best@{best_step} Macro-F1={best_result['macro_f1']:.4f} "
        f"| last@{total_steps} Macro-F1={last_result['macro_f1']:.4f} "
        f"| süre={total_elapsed/60:.2f} dk | tepe RSS={peak_rss_bytes/2**30:.2f} GiB"
    )

    del train, val, model, optimizer, saved_best, saved_last
    gc.collect()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", help="Yalnız belirli bir koşuyu çalıştır (ör. E01_s20261210).")
    args = parser.parse_args()

    config = json.loads((ROOT / "configs/cnn_stage05_1.json").read_text(encoding="utf-8"))
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(config["cpu_threads"])
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)

    seed_hashes = verify_seed_initial_hashes(config["seeds"])

    columns = [
        "subject",
        "recording",
        "epoch_index",
        "label_id",
        "valid",
        "wake30_eligible",
        "final_role",
        "rail_fpz",
        "qc_large_amplitude_fpz",
        "qc_abrupt_step_fpz",
        "qc_low_range_fpz",
    ]
    meta = pd.read_csv(STORE / "epochs.csv", usecols=columns)
    roles = json.loads((SPLITS / "final_subjects.json").read_text(encoding="utf-8"))["roles"]
    assert list(map(len, (roles["train"], roles["validation"], roles["test"]))) == [54, 12, 12]
    assert len(set().union(*map(set, roles.values()))) == 78
    for role in ("train", "validation"):
        assert set(meta.loc[meta.final_role.eq(role), "subject"]) == set(roles[role])

    val_indices = meta.index[meta.valid & meta.final_role.eq("validation")].to_numpy()
    targets = meta.iloc[val_indices].reset_index(drop=True)
    assert len(targets) == config["validation_examples"]
    flags = targets[
        ["rail_fpz", "qc_large_amplitude_fpz", "qc_abrupt_step_fpz", "qc_low_range_fpz"]
    ].gt(0).any(axis=1).to_numpy()
    labels = targets.label_id.to_numpy()

    counts = meta.loc[meta.valid & meta.final_role.eq("train"), "label_id"].value_counts()
    mode = int(counts.idxmax())
    reference = scores(confusion(labels, np.full(len(labels), mode)))
    save_json(
        OUT / "reference.json",
        {
            "majority_class": CLASSES[mode],
            "validation_row_sha256": fingerprint(val_indices),
            "metrics": reference,
        },
    )

    for seed in config["seeds"]:
        for condition in config["conditions"]:
            run_id = f"{condition['id']}_s{seed}"
            if args.run_id and args.run_id != run_id:
                continue
            run_single(
                run_id=run_id,
                condition=condition,
                seed=seed,
                config=config,
                meta=meta,
                roles=roles,
                val_indices=val_indices,
                targets=targets,
                flags=flags,
                labels=labels,
                expected_init_hash=seed_hashes[seed],
            )


if __name__ == "__main__":
    main()
