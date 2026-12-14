"""Stage 06.4: E06 with a 10-epoch cap, constant LR (C10) against ReduceLROnPlateau (P10).

Both arms train the full CNN-LSTM from the same seeded random start, with the same
epoch orders, checkpoint selection (validation Macro-F1) and early stopping. With a
constant LR the plateau arm is bit-identical to C10 until the scheduler first lowers
the LR, so P10 forks from C10's epoch-end snapshot at that epoch instead of
retraining the shared prefix. The snapshot holds model, optimizer, RNG, progress and
best-so-far checkpoint; the fork is recorded in the provenance.
"""
import argparse
import copy
import math
import random
import shutil
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn

from train_cnn_experiments import fingerprint
from train_cnn_lstm_pilot import sha256
from train_cnn_lstm_stage06_1 import Memory, create_model, evaluate_adaptation, raw_batch, read, state_fingerprint
from train_cnn_lstm_stage06_2 import atomic_save, epoch_order, make_optimizer, update_selection
from train_pilot_cnn import ROOT, EpochDataset, save_json
from cnn_lstm_multichannel import create_multichannel_model

OUT = ROOT / "experiments/cnn_lstm_stage06_4_rep"
CONFIG = ROOT / "configs/cnn_lstm_stage06_4_rep.json"


def make_scheduler(optimizer, spec):
    if spec["type"] == "constant":
        return None
    assert spec["type"] == "plateau"
    return torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode=spec["mode"], factor=spec["factor"], patience=spec["patience"],
        threshold=spec["threshold"], threshold_mode=spec["threshold_mode"], min_lr=spec["min_lr"])


def learning_rates(optimizer):
    return [group["lr"] for group in optimizer.param_groups]


def first_reduction(scores, spec, lr):
    """Epoch (1-based) after which the plateau scheduler first lowers the LR, else None."""
    dummy = torch.optim.SGD([torch.zeros(1, requires_grad=True)], lr=lr)
    scheduler = make_scheduler(dummy, spec)
    for epoch, score in enumerate(scores, start=1):
        scheduler.step(score)
        if dummy.param_groups[0]["lr"] < lr:
            return epoch
    return None


def run_paths(arm, seed, cfg=None):
    # Later stages reuse this loop with their own output folder and model tag.
    cfg = cfg or {}
    run_id = f"{arm}_s{seed}"
    directory = (ROOT / cfg["output"] if "output" in cfg else OUT) / run_id
    model_path = ROOT / "models" / f"{cfg.get('tag', 'stage06_4_rep')}_{run_id}"
    return run_id, directory, model_path.with_name(model_path.name + "_best.pt"), \
        model_path.with_name(model_path.name + "_last.pt")


def arm_channels(base, spec):
    return tuple(spec.get("channels", [base["channel"]]))


def build_model(base, seed, spec):
    channels = arm_channels(base, spec)
    if len(channels) == 1:
        model = create_model(base, seed)
    else:
        model = create_multichannel_model(base, seed, len(channels))
    return model.configure_encoder(spec["mode"])


def reference_comparison(cfg, seed, history):
    if str(seed) not in cfg.get("reference", {}):
        return None
    path = ROOT / cfg["reference"][str(seed)]
    if not path.is_file():
        return None
    reference = [h for h in read(path)["history"] if h["kind"] == "epoch"]
    ours = [h for h in history if h["kind"] == "epoch"]
    rows = []
    for old, new in zip(reference, ours):
        rows.append({"epoch": new["epoch"], "reference_macro_f1": old["macro_f1"], "macro_f1": new["macro_f1"],
                     "confusion_identical": old["confusion"] == new["confusion"]})
    return {"reference": cfg["reference"][str(seed)], "epochs": rows}


def main(arm, seed, cfg=None):
    cfg = read(CONFIG) if cfg is None else cfg
    assert seed in cfg["seeds"]
    base = read(ROOT / cfg["base_config"])
    spec = cfg["arms"][arm]
    batch_size = base["batch_size"]
    run_id, directory, best_path, last_path = run_paths(arm, seed, cfg)
    if (directory / "evaluation.json").is_file():
        print(f"{run_id}: complete; skipped", flush=True)
        return
    torch.set_num_threads(base["cpu_threads"])
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:  # already fixed by an earlier run in this process
        pass
    torch.use_deterministic_algorithms(True)
    random.seed(seed)
    wall_start = perf_counter()
    memory = Memory()
    train, val = [EpochDataset(role=role, scenario=base["scenario"], channels=arm_channels(base, spec),
                               sequence_length=5) for role in ("train", "validation")]
    roles = read(ROOT / "data/splits/final_subjects.json")["roles"]
    assert [len(roles[k]) for k in ("train", "validation", "test")] == [54, 12, 12]
    assert set(train.subjects) == set(roles["train"]) and set(val.subjects) == set(roles["validation"])
    assert len(train.indices) == 133309 and len(val.indices) == 65082 and train.parameters == val.parameters
    steps_per_epoch = math.ceil(len(train.indices) / batch_size)
    total = cfg["max_epochs"] * steps_per_epoch

    model = build_model(base, seed, spec)
    initial_sha = state_fingerprint(model)
    optimizer = make_optimizer(model, base, cfg, arm)
    scheduler = make_scheduler(optimizer, spec["scheduler"])
    directory.mkdir(parents=True, exist_ok=True)
    snapshots = directory / "snapshots"
    resume_path = directory / "checkpoint_resume.pt"
    provenance = {"arm": arm, "seed": seed, "config": cfg, "base": base, "initial_state_sha256": initial_sha,
                  "train_sha256": fingerprint(train.indices), "validation_sha256": fingerprint(val.indices),
                  "normalization": train.parameters,
                  "metadata_sha256": sha256(ROOT / "data/processed/epochs.csv"),
                  "torch": str(torch.__version__), "fork": None}
    progress = {"epoch": 0, "batch": 0, "step": 0,
                "selection": {"best": -1.0, "best_step": 0, "stale_epochs": 0},
                "history": [], "train_log": [], "train_seconds": 0.0, "wall_seconds": 0.0, "seen": 0,
                "inherited_train_seconds": 0.0, "inherited_wall_seconds": 0.0}

    def payload():
        order = epoch_order(len(train.indices), seed, progress["epoch"])
        return {"state": model.state_dict(), "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict() if scheduler is not None else None,
                "rng_state": torch.get_rng_state(), "python_rng": random.getstate(),
                "order_sha256": fingerprint(train.indices[order]), "progress": progress, "provenance": provenance}

    def restore(saved):
        model.load_state_dict(saved["state"])
        optimizer.load_state_dict(saved["optimizer"])
        if scheduler is not None and saved["scheduler"] is not None:
            scheduler.load_state_dict(saved["scheduler"])
        torch.set_rng_state(saved["rng_state"])
        random.setstate(saved["python_rng"])
        order = epoch_order(len(train.indices), seed, saved["progress"]["epoch"])
        assert saved["order_sha256"] == fingerprint(train.indices[order])

    forked_complete = False
    if resume_path.is_file():
        saved = torch.load(resume_path, weights_only=True, map_location="cpu")
        provenance["fork"] = saved["provenance"]["fork"]
        assert saved["provenance"] == provenance
        progress = saved["progress"]
        restore(saved)
        print(f"{run_id}: resumed at step {progress['step']}", flush=True)
    elif "fork_from" in spec:
        # Rebuild the shared prefix from the constant-LR arm's epoch-end snapshot.
        parent_id, parent_dir, parent_best, _ = run_paths(spec["fork_from"], seed, cfg)
        parent = read(parent_dir / "evaluation.json")
        assert parent["provenance"]["initial_state_sha256"] == initial_sha
        scores = [h["macro_f1"] for h in parent["history"] if h["kind"] == "epoch"]
        fork_epoch = first_reduction(scores, spec["scheduler"], base["learning_rate"])
        last_epoch = len(scores)
        at = fork_epoch if fork_epoch is not None else last_epoch
        snapshot_path = parent_dir / "snapshots" / f"epoch_{at}.pt"
        saved = torch.load(snapshot_path, weights_only=True, map_location="cpu")
        assert saved["provenance"]["initial_state_sha256"] == initial_sha
        progress = copy.deepcopy(saved["progress"])
        restore(saved)
        for score in scores[:at]:
            scheduler.step(score)
        progress["inherited_train_seconds"] = progress["train_seconds"]
        progress["inherited_wall_seconds"] = progress["wall_seconds"]
        for entry in progress["history"]:
            if entry["kind"] == "epoch" and entry["epoch"] == at:
                entry["lr_after"] = learning_rates(optimizer)
            shutil.copyfile(parent_dir / f"predictions_{entry['step']}.npy", directory / f"predictions_{entry['step']}.npy")
        atomic_save(saved["best"], best_path)
        provenance["fork"] = {"from": parent_id, "epoch": at, "reduced": fork_epoch is not None,
                              "snapshot_sha256": sha256(snapshot_path)}
        forked_complete = fork_epoch is None
        print(f"{run_id}: forked from {parent_id} at epoch {at} "
              f"({'LR reduced' if fork_epoch else 'no reduction in parent; identical run'})", flush=True)

    def persist():
        atomic_save(payload(), resume_path)

    wall_before = progress["wall_seconds"]

    def validate(kind):
        scores, prediction = evaluate_adaptation(model, val, cfg["evaluation_batch_size"], memory)
        step = progress["step"]
        entry = {"step": step, "epoch": progress["epoch"], "kind": kind, "lr": learning_rates(optimizer), **scores}
        progress["history"].append(entry)
        improved = update_selection(progress["selection"], scores["macro_f1"], step, kind == "epoch")
        if improved:
            atomic_save({"state": model.state_dict(), "step": step, "scores": scores, "provenance": provenance}, best_path)
        temporary = directory / f"predictions_{step}.tmp"
        with temporary.open("wb") as stream:
            np.save(stream, prediction)
        temporary.replace(directory / f"predictions_{step}.npy")
        print(f"{run_id} {kind} epoch={progress['epoch']} step={step}/{total} progress={step / total:.1%} "
              f"lr={entry['lr'][0]:.2e} loss={scores['loss']:.4f} Macro-F1={scores['macro_f1']:.4f} "
              f"{'best' if improved else ''}", flush=True)
        return entry

    if not progress["history"]:
        validate("initial")
        persist()
    params = [p for p in model.parameters() if p.requires_grad]
    while not forked_complete and progress["epoch"] < cfg["max_epochs"] \
            and progress["selection"]["stale_epochs"] < cfg["patience"]:
        order = epoch_order(len(train.indices), seed, progress["epoch"])
        model.train()
        window = perf_counter()
        for batch in range(progress["batch"], steps_per_epoch):
            started = perf_counter()
            indices = order[batch * batch_size:(batch + 1) * batch_size]
            x, mask, y = raw_batch(train, indices)
            loss = nn.functional.cross_entropy(model(x, mask), y)
            if not torch.isfinite(loss):
                raise FloatingPointError("Sonlu olmayan eğitim kaybı")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm = nn.utils.clip_grad_norm_(params, base["gradient_clip"], error_if_nonfinite=True)
            optimizer.step()
            memory.sample()
            progress["train_seconds"] += perf_counter() - started
            progress["step"] += 1
            progress["batch"] = batch + 1
            progress["seen"] = min(len(train.indices), max(progress["seen"], (batch + 1) * batch_size))
            step = progress["step"]
            progress["train_log"].append({"step": step, "loss": float(loss.detach()), "norm": float(norm)})
            if step % cfg["save_every_steps"] == 0:
                progress["wall_seconds"] = wall_before + perf_counter() - wall_start
                persist()
                rate = cfg["save_every_steps"] / (perf_counter() - window)
                window = perf_counter()
                print(f"{run_id} train epoch={progress['epoch'] + 1} step={step}/{total} progress={step / total:.1%} "
                      f"loss={float(loss.detach()):.4f} steps/s={rate:.2f} "
                      f"eta_epoch_min={(steps_per_epoch - batch - 1) / rate / 60:.1f}", flush=True)
        progress["epoch"] += 1
        progress["batch"] = 0
        entry = validate("epoch")
        if scheduler is not None:
            scheduler.step(entry["macro_f1"])
        entry["lr_after"] = learning_rates(optimizer)
        progress["wall_seconds"] = wall_before + perf_counter() - wall_start
        persist()
        if "fork_from" not in spec:
            snapshots.mkdir(exist_ok=True)
            best = torch.load(best_path, weights_only=True, map_location="cpu")
            atomic_save(payload() | {"best": best}, snapshots / f"epoch_{progress['epoch']}.pt")

    if forked_complete:
        _, parent_dir, _, parent_last = run_paths(spec["fork_from"], seed, cfg)
        shutil.copyfile(parent_last, last_path)
        shutil.copyfile(parent_dir / "train_history.csv", directory / "train_history.csv")
    else:
        last = progress["history"][-1]
        atomic_save({"state": model.state_dict(), "step": last["step"], "scores": last, "provenance": provenance},
                    last_path)
        pd.DataFrame(progress["train_log"]).to_csv(directory / "train_history.csv", index=False)
    for kind, checkpoint in (("best", best_path), ("last", last_path)):
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        restored = build_model(base, seed, spec)
        restored.load_state_dict(saved["state"])
        _, actual = evaluate_adaptation(restored, val, cfg["evaluation_batch_size"], memory)
        np.testing.assert_array_equal(actual, np.load(directory / f"predictions_{saved['step']}.npy", allow_pickle=False))
        pd.DataFrame({"subject": val.subjects, "recording": val.recordings, "epoch_index": val.epoch_indices,
                      "label_id": val.labels, "prediction_id": actual}).to_csv(
            directory / f"validation_predictions_{kind}.csv", index=False)
    stale = progress["selection"]["stale_epochs"] >= cfg["patience"]
    save_json(directory / "evaluation.json", {
        "arm": arm, "seed": seed, "global_step": progress["step"], "steps_per_epoch": steps_per_epoch,
        "epochs": progress["epoch"], "seen_unique": progress["seen"],
        "parameters": sum(p.numel() for p in model.parameters()), "trainable_parameters": sum(p.numel() for p in params),
        "train_seconds": progress["train_seconds"], "wall_seconds": wall_before + perf_counter() - wall_start,
        "inherited_train_seconds": progress["inherited_train_seconds"],
        "inherited_wall_seconds": progress["inherited_wall_seconds"],
        "peak_sampled_rss_bytes": memory.peak, "history": progress["history"], "selection": progress["selection"],
        "checkpoint_reload_verified": True, "provenance": provenance,
        "reference_comparison": reference_comparison(cfg, seed, progress["history"]),
        "stop": "patience" if stale else "cap"})
    print(f"{run_id}: complete best={progress['selection']['best']:.4f} "
          f"at step {progress['selection']['best_step']}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=("C10", "P10", "all"))
    parser.add_argument("--seed", type=int, choices=(20261210, 20261211, 20261212))
    args = parser.parse_args()
    config = read(CONFIG)
    if args.arm == "all":
        # C10 must finish before its P10 fork; seeds run in order.
        for seed in ([args.seed] if args.seed else config["seeds"]):
            for arm in ("C10", "P10"):
                main(arm, seed, config)
    else:
        if args.seed is None:
            parser.error("--seed is required")
        main(args.arm, args.seed, config)
