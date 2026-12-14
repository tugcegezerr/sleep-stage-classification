"""Classical baseline on the same subject-level folds as train_cnn_lstm_cv_rep.py.

Hand-crafted features per 30 s Fpz-Cz epoch (log band powers, relative band powers, Hjorth
parameters, amplitude statistics), with the same causal context as the CNN-LSTM: the features of the
previous four epochs of the same night are appended (zeros where unavailable). A multinomial logistic
regression (PyTorch; scikit-learn's DLLs are blocked by this machine's application-control policy) is trained
on each fold's training subjects (Wake30 targets), early-stopped on the same inner-validation subjects as the
deep model, and evaluated on the fold's held-out subjects with the same target rule (all valid epochs).

Usage:  python train_baseline_cv_rep.py
"""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src/training"), str(ROOT / "src/data_processing")]

import numpy as np
import pandas as pd
import torch

from train_cnn_lstm_cv_rep import CONFIG, folds, read
from train_pilot_cnn import confusion, scores

FS = 100
BANDS = {"delta": (0.5, 4), "theta": (4, 8), "alpha": (8, 12), "sigma": (12, 15), "beta": (15, 30), "gamma": (30, 49)}
CONTEXT = 5
OUT = ROOT / "experiments/baseline_cv_rep"


def epoch_features(x):
    """x: (n, 3000) microvolts -> (n, f) features."""
    x = x - x.mean(1, keepdims=True)
    spec = np.abs(np.fft.rfft(x * np.hanning(x.shape[1]), axis=1)) ** 2
    freq = np.fft.rfftfreq(x.shape[1], 1 / FS)
    power = np.stack([spec[:, (freq >= lo) & (freq < hi)].sum(1) for lo, hi in BANDS.values()], 1)
    total = power.sum(1, keepdims=True) + 1e-12
    d1, d2 = np.diff(x, axis=1), np.diff(x, n=2, axis=1)
    v0, v1, v2 = x.var(1) + 1e-12, d1.var(1) + 1e-12, d2.var(1) + 1e-12
    mobility = np.sqrt(v1 / v0)
    complexity = np.sqrt(v2 / v1) / mobility
    peak = freq[np.argmax(np.where((freq >= 0.5) & (freq < 30), spec, 0), axis=1)]
    return np.column_stack([np.log(power + 1e-12), power / total, np.log(v0), mobility, complexity,
                            np.abs(d1).mean(1), np.percentile(np.abs(x), 95, axis=1), peak,
                            np.log(power[:, 0] / (power[:, 4] + 1e-12)), np.log(power[:, 1] / (power[:, 2] + 1e-12))]).astype(np.float32)


def feature_names():
    base = ([f"log_{b}" for b in BANDS] + [f"rel_{b}" for b in BANDS] +
            ["log_var", "hjorth_mobility", "hjorth_complexity", "line_length", "amp_p95", "peak_freq",
             "log_delta_beta", "log_theta_alpha"])
    return [f"{n}@t-{lag}" for lag in range(CONTEXT) for n in base]


def all_features(frame):
    cache = OUT / "features.npy"
    if cache.is_file():
        return np.load(cache)
    signal = np.load(ROOT / "data/processed/eeg.npy", mmap_mode="r", allow_pickle=False)
    feats = np.zeros((len(frame), 20), np.float32)
    ok = frame.signal_valid.to_numpy()
    rows = np.flatnonzero(ok)
    for start in range(0, len(rows), 8192):
        r = rows[start:start + 8192]
        feats[r] = epoch_features(np.asarray(signal[r, 0, :], dtype=np.float64))
        print(f"features {start + len(r)}/{len(rows)}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    np.save(cache, feats)
    return feats


def with_context(frame, feats):
    """Append causal context: features of the previous CONTEXT-1 consecutive signal-valid epochs."""
    ok = frame.signal_valid.to_numpy()
    rec = frame.recording.to_numpy()
    idx = frame.epoch_index.to_numpy()
    blocks = [feats]
    for lag in range(1, CONTEXT):
        shifted = np.zeros_like(feats)
        src = np.arange(len(frame)) - lag
        good = (src >= 0)
        s = np.clip(src, 0, None)
        good &= (rec[s] == rec) & (idx - idx[s] == lag)
        # every epoch between must also be signal-valid (context resets at gaps)
        chain = good.copy()
        for k in range(1, lag + 1):
            sk = np.clip(np.arange(len(frame)) - k, 0, None)
            chain &= ok[sk]
        shifted[chain] = feats[s[chain]]
        blocks.append(shifted)
    return np.concatenate(blocks, 1)


def fit_logistic(xtr, ytr, xva, yva, xte, seed, epochs=30, batch=1024):
    mu, sd = xtr.mean(0), xtr.std(0) + 1e-6
    t = lambda a: torch.from_numpy(((a - mu) / sd).astype(np.float32))
    xtr_, xva_, xte_ = t(xtr), t(xva), t(xte)
    ytr_ = torch.from_numpy(ytr.astype(np.int64))
    torch.manual_seed(seed)
    model = torch.nn.Linear(xtr.shape[1], 5)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    gen = np.random.default_rng(seed)
    best, best_epoch, best_state = -1.0, 0, None
    for epoch in range(1, epochs + 1):
        order = gen.permutation(len(xtr_))
        for i in range(0, len(order), batch):
            j = torch.from_numpy(order[i:i + batch])
            loss = torch.nn.functional.cross_entropy(model(xtr_[j]), ytr_[j])
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            f1 = scores(confusion(yva, model(xva_).argmax(1).numpy()))["macro_f1"]
        if f1 > best:
            best, best_epoch = f1, epoch
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        elif epoch - best_epoch >= 5:
            break
    model.load_state_dict(best_state)
    with torch.no_grad():
        return model(xte_).argmax(1).numpy(), best, best_epoch


def main():
    cfg = read(CONFIG)
    OUT.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(ROOT / "data/processed/epochs.csv",
                        usecols=["subject", "recording", "epoch_index", "valid", "signal_valid", "wake30_eligible",
                                 "label_id"])
    X = with_context(frame, all_features(frame))
    y = frame.label_id.to_numpy()
    parts = folds(cfg)
    rows, people, imp = [], [], []
    for k, test_subjects in enumerate(parts):
        cv = json.loads((ROOT / cfg["output"] / f"fold_{k}" / "evaluation.json").read_text(encoding="utf-8")) \
            if (ROOT / cfg["output"] / f"fold_{k}" / "evaluation.json").is_file() else None
        rest = sorted(set().union(*map(set, parts)) - set(test_subjects))
        rng = np.random.default_rng([cfg["split_seed"], k])
        inner = sorted(rng.choice(rest, cfg["inner_validation_subjects"], replace=False).tolist())
        train_subjects = sorted(set(rest) - set(inner))
        if cv is not None:
            assert cv["train_subjects"] == train_subjects and cv["test_subjects"] == test_subjects
        tr = (frame.valid & frame.wake30_eligible & frame.subject.isin(train_subjects)).to_numpy()
        va = (frame.valid & frame.subject.isin(inner)).to_numpy()
        te = (frame.valid & frame.subject.isin(test_subjects)).to_numpy()
        pred, best, best_iter = fit_logistic(X[tr], y[tr], X[va], y[va], X[te], cfg["seed"])
        res = scores(confusion(y[te], pred))
        row = {"fold": k, "test_subjects": len(test_subjects), "test_epochs": int(te.sum()), "epochs": best_iter,
               "inner_val_macro_f1": best, **{m: res[m] for m in ("macro_f1", "accuracy", "balanced_accuracy", "kappa")}}
        row.update({f"{c['label']}_f1": c["f1"] for c in res["classes"]})
        rows.append(row)
        sub = frame.subject.to_numpy()[te]
        for s in test_subjects:
            m = sub == s
            people.append({"fold": k, "subject": s, "epochs": int(m.sum()),
                           "macro_f1": scores(confusion(y[te][m], pred[m]))["macro_f1"]})
        pd.DataFrame({"subject": sub, "recording": frame.recording.to_numpy()[te],
                      "epoch_index": frame.epoch_index.to_numpy()[te], "label_id": y[te],
                      "prediction_id": pred}).to_csv(OUT / f"test_predictions_fold_{k}.csv", index=False)
        print(f"fold {k}: baseline TEST Macro-F1 {res['macro_f1']:.4f} acc {res['accuracy']:.4f} "
              f"kappa {res['kappa']:.4f} (epochs {best_iter})", flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "folds.csv", index=False)
    pd.DataFrame(people).to_csv(OUT / "participants.csv", index=False)
    stats = {m: {"mean": float(table[m].mean()), "sd": float(table[m].std(ddof=1))}
             for m in ("macro_f1", "accuracy", "balanced_accuracy", "kappa", "W_f1", "N1_f1", "N2_f1", "N3_f1", "REM_f1")}
    (OUT / "summary.json").write_text(json.dumps({"model": "Multinomial logistic regression, 20 features x 5 causal epochs",
                                                  "features": feature_names(), "folds": len(table),
                                                  "metrics": stats}, indent=2), encoding="utf-8")
    print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
