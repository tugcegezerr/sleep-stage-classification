"""Stage 07: one-time independent test evaluation of the locked E06 c5 model.

The protocol, final checkpoint and reporting rules are fixed in
configs/stage07_final.json before this script reads any test label or signal.
Each retained checkpoint first reproduces its recorded validation Macro-F1 and
confusion matrix on this machine; only then is the test set scored, once.
"""
from copy import copy
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src/training"), str(ROOT / "src/data_processing")]

import numpy as np
import pandas as pd
import torch

import train_cnn_lstm_stage06_5 as s5
import train_cnn_lstm_stage06_6 as s6
from train_cnn_lstm_stage06_5 import ChannelView, read, require, sha256
from train_pilot_cnn import CLASSES

LOCK = ROOT / "configs/stage07_final.json"
OUT = ROOT / "experiments/stage07_final_test"


class TestView(ChannelView):
    """ChannelView's target and causal-context rules, opened for the test role after the lock."""

    def __init__(self, frame, params, signal):
        self.parameters = params
        self.channel_indices = (0, 1)
        self.sequence_length = 5
        self.signal = signal
        selected = frame.valid & frame.final_role.eq("test")
        context = frame.signal_valid & frame.final_role.eq("test")
        allowed = frame.loc[context]
        starts = (allowed.row.diff().ne(1) | allowed.subject.ne(allowed.subject.shift())
                  | allowed.recording.ne(allowed.recording.shift()) | allowed.epoch_index.diff().ne(1))
        available = allowed.groupby(starts.cumsum(), sort=False).cumcount() + 1
        targets = frame.loc[selected]
        self.indices = targets.row.to_numpy(dtype=np.int64)
        self.labels = targets.label_id.to_numpy(dtype=np.int64)
        self.subjects = targets.subject.to_numpy()
        self.recordings = targets.recording.to_numpy()
        self.epoch_indices = targets.epoch_index.to_numpy()
        self.available = available.loc[targets.index].to_numpy()
        require(np.isin(self.labels, range(5)).all(), "invalid stage")
        rows, mask = self.context_rows(np.arange(len(targets)))
        valid = allowed.loc[rows[mask]]
        require(mask[:, -1].all() and (rows <= self.indices[:, None]).all()
                and np.array_equal(valid.recording, np.broadcast_to(self.recordings[:, None], rows.shape)[mask])
                and np.array_equal(valid.subject, np.broadcast_to(self.subjects[:, None], rows.shape)[mask])
                and np.array_equal(valid.epoch_index, (self.epoch_indices[:, None] - np.arange(4, -1, -1))[mask]),
                "invalid causal context or night crossing")


def single(view):
    out = copy(view)
    out.channel_indices = (0,)
    return out


def load_frame(lock):
    roles = read(ROOT / "data/splits/final_subjects.json")["roles"]
    require([len(roles[k]) for k in ("train", "validation", "test")] == [54, 12, 12]
            and len(set().union(*map(set, roles.values()))) == 78, "split")
    frame = pd.read_csv(ROOT / "data/processed/epochs.csv",
                        usecols=["row", "subject", "recording", "epoch_index", "valid", "signal_valid",
                                 "wake30_eligible", "label_id", "final_role"]).set_index("row", drop=False)
    mapping = {p: k for k, people in roles.items() for p in people}
    require(frame.subject.map(mapping).eq(frame.final_role).all(), "split mismatch")
    stats = read(ROOT / "configs/stage03_training_statistics.json")
    params = stats["runs"]["final"]["wake30"]
    require(params["fit_role"] == "train" and params["subjects"] == roles["train"]
            and params["certified_after_quality_gate"], "normalization provenance")
    return frame, params, roles


def metrics_row(seed, split, scores):
    row = {"seed": seed, "split": split}
    row.update({k: scores[k] for k in ("macro_f1", "accuracy", "balanced_accuracy", "weighted_f1", "kappa", "loss")})
    for c in scores["classes"]:
        for key in ("precision", "recall", "f1", "support"):
            row[f"{c['label']}_{key}"] = c[key]
    return row


def main():
    lock = read(LOCK)
    require(sha256(ROOT / lock["candidate"]) == lock["candidate_sha256"], "candidate changed after lock")
    candidate = read(ROOT / lock["candidate"])
    winner = max(candidate["seeds"], key=lambda s: candidate["seeds"][s]["macro_f1"])
    require(int(winner) == lock["final_seed"], "final seed is not the validation winner")
    require(sha256(ROOT / lock["final_checkpoint"]) == lock["final_checkpoint_sha256"], "final checkpoint hash")
    result_path = OUT / "test_results.json"
    require(not result_path.exists(), "test set already evaluated once; refusing to re-run")
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(lock["cpu_threads"])
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    started = perf_counter()
    frame, params, roles = load_frame(lock)
    store = s5.mmap()

    # 1) Validation reproduction on this machine, before touching test.
    val = single(ChannelView(frame, "validation", params, store))
    require(len(val.indices) == 65082 and set(val.subjects) == set(roles["validation"]), "validation targets")
    models, rows, validation = {}, [], {}
    for seed in map(int, sorted(candidate["seeds"])):
        item = candidate["seeds"][str(seed)]
        require(sha256(ROOT / item["path"]) == item["sha256"], f"checkpoint hash {seed}")
        ck = torch.load(ROOT / item["path"], weights_only=True, map_location="cpu")
        model, _ = s6.initialize(seed, ck)
        scores, _ = s6.evaluate(model, val)
        require(scores["macro_f1"] == item["macro_f1"] and scores["confusion"] == ck["scores"]["confusion"],
                f"validation reproduction failed for seed {seed}")
        validation[seed] = scores
        rows.append(metrics_row(seed, "validation", scores))
        models[seed] = model
        print(f"seed {seed}: validation Macro-F1 {scores['macro_f1']:.6f} reproduced", flush=True)

    # 2) One-time test evaluation.
    test = single(TestView(frame, params, store))
    require(set(test.subjects) == set(roles["test"]) and not set(test.subjects) & set(roles["train"])
            and not set(test.subjects) & set(roles["validation"]), "test subjects")
    print(f"test targets: {len(test.indices)} epochs, {len(set(test.subjects))} subjects, "
          f"{len(set(test.recordings))} nights", flush=True)
    results = {}
    for seed, model in models.items():
        scores, pred = s6.evaluate(model, test)
        results[seed] = scores
        rows.append(metrics_row(seed, "test", scores))
        pd.DataFrame({"subject": test.subjects, "recording": test.recordings, "epoch_index": test.epoch_indices,
                      "label_id": test.labels, "prediction_id": pred}).to_csv(
            OUT / f"test_predictions_s{seed}.csv", index=False)
        print(f"seed {seed}: TEST Macro-F1 {scores['macro_f1']:.4f} accuracy {scores['accuracy']:.4f} "
              f"kappa {scores['kappa']:.4f}", flush=True)

    table = pd.DataFrame(rows)
    table.to_csv(OUT / "metrics.csv", index=False)
    tests = table[table.split == "test"]
    summary = {k: {"mean": float(tests[k].mean()), "sd": float(tests[k].std(ddof=1))}
               for k in tests.columns if k not in ("seed", "split")}
    final = results[lock["final_seed"]]
    payload = {"lock": lock, "lock_sha256": sha256(LOCK), "final_seed": lock["final_seed"],
               "final_test": final, "test": {str(k): v for k, v in results.items()},
               "validation": {str(k): v for k, v in validation.items()},
               "three_seed_test_summary": summary, "labels": list(CLASSES),
               "test_counts": {"epochs": int(len(test.indices)), "subjects": len(set(test.subjects)),
                               "nights": len(set(test.recordings)),
                               "class_support": np.bincount(test.labels, minlength=5).tolist()},
               "seconds": perf_counter() - started, "torch": str(torch.__version__)}
    s6.save(result_path, payload)
    print(f"FINAL (seed {lock['final_seed']}): test Macro-F1 {final['macro_f1']:.4f}; "
          f"three-seed mean {summary['macro_f1']['mean']:.4f} +- {summary['macro_f1']['sd']:.4f}", flush=True)


if __name__ == "__main__":
    main()
