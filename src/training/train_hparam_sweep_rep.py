"""One-factor-at-a-time hyperparameter sweep for the E06 c5 recipe (replication branch).

The teammate's stages varied data scenario, context, encoder training, scheduler, channels and loss,
but kept learning rate, LSTM width and dropout fixed. This sweep varies exactly those three around the
reference (lr 1e-3, hidden 32, dropout 0.15) on the original 54/12 train/validation split, with one seed
and a short fixed budget, and records train loss, validation loss and validation Macro-F1 per epoch
(learning curves for the overfitting check). The test subjects are not touched.

Usage:  python train_hparam_sweep_rep.py ARM   |   python train_hparam_sweep_rep.py summary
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

OUT = ROOT / "experiments/hparam_sweep_rep"
SEED = 20261212
EPOCHS = 3
ARMS = {
    "ref": {},
    "lr3e-4": {"learning_rate": 3e-4},
    "lr3e-3": {"learning_rate": 3e-3},
    "h16": {"hidden_size": 16},
    "h64": {"hidden_size": 64},
    "drop0": {"dropout": 0.0},
    "drop0.3": {"dropout": 0.3},
}


def run(arm):
    base = read(ROOT / "configs/cnn_lstm_stage06.json") | ARMS[arm]
    out = OUT / arm
    if (out / "evaluation.json").is_file():
        print(f"{arm}: complete; skipped", flush=True)
        return
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    train, val = [EpochDataset(role=r, scenario="wake30", sequence_length=5) for r in ("train", "validation")]
    assert len(train.indices) == 133309 and len(val.indices) == 65082
    model = create_model(base, SEED).configure_encoder("full")
    opt = torch.optim.AdamW(model.parameters(), lr=base["learning_rate"], weight_decay=base["weight_decay"])
    params = [p for p in model.parameters() if p.requires_grad]
    steps = math.ceil(len(train.indices) / base["batch_size"])
    memory, history, started = Memory(), [], perf_counter()
    for epoch in range(EPOCHS):
        order = epoch_order(len(train.indices), SEED, epoch)
        model.train()
        total, t = 0.0, perf_counter()
        for b in range(steps):
            x, mask, y = raw_batch(train, order[b * base["batch_size"]:(b + 1) * base["batch_size"]])
            loss = nn.functional.cross_entropy(model(x, mask), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(params, base["gradient_clip"], error_if_nonfinite=True)
            opt.step()
            total += float(loss.detach()) * len(y)
            if (b + 1) % 1000 == 0:
                print(f"{arm} epoch {epoch + 1} step {b + 1}/{steps}", flush=True)
        scores, _ = evaluate_adaptation(model, val, 48, memory)
        history.append({"epoch": epoch + 1, "train_loss": total / len(train.indices), "val_loss": scores["loss"],
                        "val_macro_f1": scores["macro_f1"], "val_accuracy": scores["accuracy"],
                        "seconds": perf_counter() - t})
        print(f"{arm} epoch {epoch + 1}: train loss {history[-1]['train_loss']:.4f} val loss {scores['loss']:.4f} "
              f"val Macro-F1 {scores['macro_f1']:.4f}", flush=True)
    payload = {"arm": arm, "overrides": ARMS[arm], "seed": SEED, "epochs": EPOCHS,
               "parameters": sum(p.numel() for p in model.parameters()), "history": history,
               "best_val_macro_f1": max(h["val_macro_f1"] for h in history), "seconds": perf_counter() - started}
    (out / "evaluation.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def summary():
    rows, curves = [], []
    for arm in ARMS:
        path = OUT / arm / "evaluation.json"
        if not path.is_file():
            continue
        d = json.loads(path.read_text(encoding="utf-8"))
        best = max(d["history"], key=lambda h: h["val_macro_f1"])
        last = d["history"][-1]
        rows.append({"arm": arm, **{k: d["overrides"].get(k, v) for k, v in
                                    {"learning_rate": 1e-3, "hidden_size": 32, "dropout": 0.15}.items()},
                     "parameters": d["parameters"], "best_epoch": best["epoch"], "best_val_macro_f1": best["val_macro_f1"],
                     "final_train_loss": last["train_loss"], "final_val_loss": last["val_loss"],
                     "gap_val_minus_train_loss": last["val_loss"] - last["train_loss"],
                     "minutes": d["seconds"] / 60})
        curves += [{"arm": arm, **h} for h in d["history"]]
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "summary.csv", index=False)
    pd.DataFrame(curves).to_csv(OUT / "curves.csv", index=False)
    print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=[*ARMS, "summary"])
    a = parser.parse_args().arm
    summary() if a == "summary" else run(a)
