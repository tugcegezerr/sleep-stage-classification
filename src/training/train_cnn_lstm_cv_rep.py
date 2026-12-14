"""Subject-level K-fold cross-validation of the final E06 c5 recipe (replication branch).

All 78 Sleep Cassette subjects are split into K disjoint folds. For each fold:
  * test   = the fold's subjects (never used for training, normalisation or early stopping),
  * inner validation = a fixed number of the remaining subjects (early stopping / checkpoint choice),
  * train  = everything else, Wake30 targets, Fpz-Cz, 5 causal epochs.
Normalisation is re-fitted on each fold's training subjects. The recipe is E06 (CNN-LSTM from scratch,
AdamW 1e-3, wd 1e-4, clip 1.0, batch 32) with a reduced, documented budget so all folds fit one afternoon on CPU.

Usage:  python train_cnn_lstm_cv_rep.py fold K   |   python train_cnn_lstm_cv_rep.py summary
"""
import argparse
import json
import math
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src/training"), str(ROOT / "src/data_processing")]

import numpy as np
import pandas as pd
import torch
from torch import nn

from epoch_dataset import EpochDataset
from train_cnn_lstm_stage06_1 import Memory, create_model, evaluate_adaptation, raw_batch, read
from train_cnn_lstm_stage06_2 import epoch_order

CONFIG = ROOT / "configs/cnn_lstm_cv_rep.json"


def folds(cfg):
    frame = pd.read_csv(ROOT / "data/processed/epochs.csv", usecols=["subject"])
    subjects = sorted(frame.subject.unique())
    assert len(subjects) == 78
    order = np.random.default_rng(cfg["split_seed"]).permutation(len(subjects))
    return [sorted(subjects[i] for i in part) for part in np.array_split(order, cfg["folds"])]


class FoldDataset(EpochDataset):
    """EpochDataset with explicit subject sets and fold-specific normalisation."""

    def __init__(self, frame, signal, subjects, parameters, train):
        self.channel_indices = (0,)
        self.sequence_length = 5
        self.parameters = parameters
        self.signal = signal
        member = frame.subject.isin(subjects)
        selected = frame.valid & member & (frame.wake30_eligible if train else True)
        context = selected if train else frame.signal_valid & member
        positions = frame.index[context].to_numpy()
        nights, people, epochs = frame.recording.to_numpy(), frame.subject.to_numpy(), frame.epoch_index.to_numpy()
        boundaries = np.r_[True, (np.diff(positions) != 1) | (nights[positions[1:]] != nights[positions[:-1]])
                           | (people[positions[1:]] != people[positions[:-1]]) | (np.diff(epochs[positions]) != 1)]
        self.indices = frame.index[selected].to_numpy()
        self.labels = frame.label_id.to_numpy(dtype=np.int64)[self.indices]
        where = np.searchsorted(positions, self.indices)
        starts = np.maximum.accumulate(np.where(boundaries, np.arange(len(positions)), 0))
        self.available = where - starts[where] + 1
        self.recordings, self.subjects, self.epoch_indices = nights[self.indices], people[self.indices], epochs[self.indices]


def fit_normalisation(signal, rows):
    total = total_sq = 0.0
    count = 0
    for start in range(0, len(rows), 4096):
        x = np.asarray(signal[rows[start:start + 4096], 0, :], dtype=np.float64)
        total += x.sum()
        total_sq += np.square(x).sum()
        count += x.size
    mean = total / count
    std = math.sqrt(total_sq / count - mean ** 2)
    return {"mean": [mean, 0.0], "std": [std, 1.0]}


def run_fold(k):
    cfg = read(CONFIG)
    base = read(ROOT / cfg["base_config"])
    out = ROOT / cfg["output"] / f"fold_{k}"
    if (out / "evaluation.json").is_file():
        print(f"fold {k}: complete; skipped", flush=True)
        return
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(cfg["cpu_threads"])
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    seed = cfg["seed"]
    started = perf_counter()
    parts = folds(cfg)
    test_subjects = parts[k]
    rest = sorted(set().union(*map(set, parts)) - set(test_subjects))
    rng = np.random.default_rng([cfg["split_seed"], k])
    inner = sorted(rng.choice(rest, cfg["inner_validation_subjects"], replace=False).tolist())
    train_subjects = sorted(set(rest) - set(inner))
    frame = pd.read_csv(ROOT / "data/processed/epochs.csv",
                        usecols=["subject", "recording", "epoch_index", "valid", "signal_valid",
                                 "wake30_eligible", "label_id"])
    signal = np.load(ROOT / "data/processed/eeg.npy", mmap_mode="r", allow_pickle=False)
    train_rows = frame.index[frame.valid & frame.subject.isin(train_subjects) & frame.wake30_eligible].to_numpy()
    params = fit_normalisation(signal, train_rows)
    print(f"fold {k}: train {len(train_subjects)} / inner val {len(inner)} / test {len(test_subjects)} subjects; "
          f"norm mean {params['mean'][0]:.4f} std {params['std'][0]:.4f}", flush=True)
    train = FoldDataset(frame, signal, train_subjects, params, True)
    val = FoldDataset(frame, signal, inner, params, False)
    test = FoldDataset(frame, signal, test_subjects, params, False)
    assert not (set(train.subjects) & set(test.subjects)) and not (set(val.subjects) & set(test.subjects))
    memory = Memory()
    model = create_model(base, seed).configure_encoder("full")
    optimizer = torch.optim.AdamW(model.parameters(), lr=base["learning_rate"], weight_decay=base["weight_decay"])
    params_ = [p for p in model.parameters() if p.requires_grad]
    steps = math.ceil(len(train.indices) / base["batch_size"])
    best, best_state, stale, history = -1.0, None, 0, []
    for epoch in range(cfg["max_epochs"]):
        order = epoch_order(len(train.indices), seed, epoch)
        model.train()
        t = perf_counter()
        for b in range(steps):
            idx = order[b * base["batch_size"]:(b + 1) * base["batch_size"]]
            x, mask, y = raw_batch(train, idx)
            loss = nn.functional.cross_entropy(model(x, mask), y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(params_, base["gradient_clip"], error_if_nonfinite=True)
            optimizer.step()
            if (b + 1) % 500 == 0:
                print(f"fold {k} epoch {epoch + 1} step {b + 1}/{steps} loss {float(loss):.4f} "
                      f"steps/s {(b + 1) / (perf_counter() - t):.2f}", flush=True)
        scores, _ = evaluate_adaptation(model, val, cfg["evaluation_batch_size"], memory)
        improved = scores["macro_f1"] > best
        if improved:
            best, stale = scores["macro_f1"], 0
            best_state = {n: v.detach().clone() for n, v in model.state_dict().items()}
            torch.save({"state": best_state, "epoch": epoch + 1, "params": params}, out / "best.pt")
        else:
            stale += 1
        history.append({"epoch": epoch + 1, "inner_val_macro_f1": scores["macro_f1"], "seconds": perf_counter() - t})
        print(f"fold {k} epoch {epoch + 1}: inner val Macro-F1 {scores['macro_f1']:.4f}{' best' if improved else ''}",
              flush=True)
        if stale >= cfg["patience"]:
            break
    model.load_state_dict(best_state)
    result, pred = evaluate_adaptation(model, test, cfg["evaluation_batch_size"], memory)
    pd.DataFrame({"subject": test.subjects, "recording": test.recordings, "epoch_index": test.epoch_indices,
                  "label_id": test.labels, "prediction_id": pred}).to_csv(out / "test_predictions.csv", index=False)
    payload = {"fold": k, "seed": seed, "test_subjects": test_subjects, "inner_validation_subjects": inner,
               "train_subjects": train_subjects, "normalisation": params, "history": history,
               "best_inner_val_macro_f1": best, "test": result, "train_targets": int(len(train.indices)),
               "test_targets": int(len(test.indices)), "seconds": perf_counter() - started,
               "torch": str(torch.__version__)}
    (out / "evaluation.json").write_text(json.dumps(payload, indent=2, default=float), encoding="utf-8")
    print(f"fold {k}: TEST Macro-F1 {result['macro_f1']:.4f} accuracy {result['accuracy']:.4f} "
          f"kappa {result['kappa']:.4f}", flush=True)


def summary():
    cfg = read(CONFIG)
    rows, people = [], []
    for k in range(cfg["folds"]):
        path = ROOT / cfg["output"] / f"fold_{k}" / "evaluation.json"
        if not path.is_file():
            continue
        d = json.loads(path.read_text(encoding="utf-8"))
        t = d["test"]
        row = {"fold": k, "test_subjects": len(d["test_subjects"]), "test_epochs": d["test_targets"],
               "epochs_trained": len(d["history"]), "inner_val_macro_f1": d["best_inner_val_macro_f1"],
               **{m: t[m] for m in ("macro_f1", "accuracy", "balanced_accuracy", "kappa")}}
        row.update({f"{c['label']}_f1": c["f1"] for c in t["classes"]})
        rows.append(row)
        people += [{"fold": k, **p} for p in t["participants"]]
    table = pd.DataFrame(rows)
    out = ROOT / cfg["output"]
    table.to_csv(out / "folds.csv", index=False)
    pd.DataFrame(people).to_csv(out / "participants.csv", index=False)
    stats = {m: {"mean": float(table[m].mean()), "sd": float(table[m].std(ddof=1))}
             for m in table.columns if m not in ("fold", "test_subjects", "test_epochs", "epochs_trained")}
    (out / "summary.json").write_text(json.dumps({"folds": len(table), "metrics": stats}, indent=2), encoding="utf-8")
    print(table.round(4).to_string(index=False))
    print({m: (round(v["mean"], 4), round(v["sd"], 4)) for m, v in stats.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["fold", "summary"])
    parser.add_argument("k", nargs="?", type=int)
    args = parser.parse_args()
    run_fold(args.k) if args.mode == "fold" else summary()
