"""Summarise the independent 06.4/06.5 replication runs (_rep) against the teammate's published results."""
from pathlib import Path
import json

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RUNS = {"C10": "cnn_lstm_stage06_4_rep", "P10": "cnn_lstm_stage06_4_rep", "D2": "cnn_lstm_stage06_5_rep"}
SEEDS = (20261210, 20261211, 20261212)


def main():
    rows = []
    for arm, folder in RUNS.items():
        for seed in SEEDS:
            path = ROOT / "experiments" / folder / f"{arm}_s{seed}" / "evaluation.json"
            if not path.exists():
                continue
            d = json.loads(path.read_text(encoding="utf-8"))
            epochs = [h for h in d["history"] if h.get("kind") == "epoch"]
            best = max(epochs, key=lambda h: h["macro_f1"])
            rows.append({"arm": arm, "seed": seed, "best_macro_f1": best["macro_f1"], "best_epoch": best["epoch"],
                         "epochs": d["epochs"], "stop": d["stop"],
                         "n1_f1": next(c["f1"] for c in best["classes"] if c["label"] == "N1"),
                         "train_minutes": d["train_seconds"] / 60})
    table = pd.DataFrame(rows)
    out = ROOT / "experiments/cnn_lstm_stage06_5_rep"
    table.to_csv(out / "replication_runs.csv", index=False)
    summary = table.groupby("arm", sort=False).agg(mean=("best_macro_f1", "mean"), sd=("best_macro_f1", "std"),
                                                    n1_mean=("n1_f1", "mean"), runs=("seed", "count"))
    summary.to_csv(out / "replication_summary.csv")
    print(table.round(4).to_string(index=False))
    print(summary.round(4).to_string())


if __name__ == "__main__":
    main()
