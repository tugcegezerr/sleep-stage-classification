"""Deterministic, resumable single-seed expansion of the three pilot arms."""
import argparse
import math
import random
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn

from train_cnn_experiments import fingerprint
from train_cnn_lstm_pilot import FeatureCache, sha256
from train_cnn_lstm_stage06_1 import (Memory, cached_batch, create_model, evaluate, evaluate_adaptation,
                                     raw_batch, read)
from train_pilot_cnn import ROOT, EpochDataset, save_json

OUT = ROOT / "experiments/cnn_lstm_stage06_2"
CONFIG = ROOT / "configs/cnn_lstm_stage06_2.json"


def epoch_order(count, seed, epoch):
    generator = np.random.default_rng(seed if epoch == 0 else np.random.SeedSequence([seed, epoch]))
    return generator.permutation(count)


def source_progress(source, policy, dataset, seed, batch_size):
    if policy == "restart":
        return 0
    step = source["steps"]
    order = epoch_order(len(dataset.indices), seed, 0)
    assert 0 < step * batch_size < len(order)
    assert source["target_order_sha256"] == fingerprint(dataset.indices[order[:step * batch_size]])
    return step


def update_selection(selection, score, step, full_epoch):
    # Extra checks may win selection, but only full epochs consume patience.
    improved = score > selection["best"]
    if improved:
        selection.update(best=score, best_step=step, stale_epochs=0)
    elif full_epoch:
        selection["stale_epochs"] += 1
    return improved


def atomic_save(payload, path):
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def make_optimizer(model, base, cfg, arm):
    head = [*model.lstm.parameters(), *model.head.parameters()]
    encoder = [p for p in model.encoder.parameters() if p.requires_grad]
    groups = [{"params": head}]
    if arm == "E05":
        groups[0]["lr"] = cfg["fine_tuning_head_lr"]
    if encoder:
        groups.append({"params": encoder, "lr": cfg["fine_tuning_encoder_lr"] if arm == "E05" else base["learning_rate"]})
    return torch.optim.AdamW(groups, lr=base["learning_rate"], weight_decay=base["weight_decay"])


def restore_training(state, model, optimizer, scheduler):
    model.load_state_dict(state["state"])
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    torch.set_rng_state(state["rng_state"])
    random.setstate(state["python_rng"])


def main(arm, cfg=None, output=OUT, tag="stage06_2", run_id=None):
    cfg = read(CONFIG) if cfg is None else cfg
    run_id = arm if run_id is None else run_id
    base = read(ROOT / cfg["base_config"])
    spec = cfg["arms"][arm]
    seed, batch_size = cfg["seed"], base["batch_size"]
    torch.set_num_threads(base["cpu_threads"])
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    random.seed(seed)
    wall_start = perf_counter()
    memory = Memory()
    train, val = [EpochDataset(role=role, scenario=base["scenario"], channels=(base["channel"],),
                               sequence_length=5) for role in ("train", "validation")]
    roles = read(ROOT / "data/splits/final_subjects.json")["roles"]
    assert [len(roles[k]) for k in ("train", "validation", "test")] == [54, 12, 12]
    assert len(set().union(*map(set, roles.values()))) == 78
    assert set(train.subjects) == set(roles["train"]) and set(val.subjects) == set(roles["validation"])
    assert len(train.indices) == 133309 and len(val.indices) == 65082 and train.parameters == val.parameters
    steps_per_epoch = math.ceil(len(train.indices) / batch_size)
    train_hash, val_hash = fingerprint(train.indices), fingerprint(val.indices)
    source_path = ROOT / spec["source"] if spec["policy"] != "scratch" else None
    source = torch.load(source_path, weights_only=True, map_location="cpu") if source_path else None
    model = create_model(base, seed).configure_encoder(spec["mode"])
    if source is not None:
        assert source.get("validation_row_sha256", source.get("provenance", {}).get("validation_row_sha256")) == val_hash
        model.load_state_dict(source["state"])
    optimizer = make_optimizer(model, base, cfg, arm)
    if spec["policy"] == "continue":
        optimizer.load_state_dict(source["optimizer"])
        torch.set_rng_state(source["rng_state"])
    # Constant schedule preserves E06's current LR and keeps E05 adaptation controlled.
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda _: 1.0)
    initial_step = source_progress(source, spec["policy"], train, seed, batch_size) if source is not None else 0
    directory = output / run_id
    directory.mkdir(parents=True, exist_ok=True)
    model_path = ROOT / "models" / f"{tag}_{run_id}"
    best_path = model_path.with_name(model_path.name + "_best.pt")
    last_path = model_path.with_name(model_path.name + "_last.pt")
    resume_path = directory / "checkpoint_resume.pt"
    if (directory / "evaluation.json").is_file():
        print(f"{run_id}: complete; skipped", flush=True)
        return
    provenance = {"arm": arm, "config": cfg, "base": base,
                  "source_sha256": sha256(source_path) if source_path else None,
                  "train_sha256": train_hash, "validation_sha256": val_hash, "normalization": train.parameters,
                  "metadata_sha256": sha256(ROOT / "data/processed/epochs.csv"),
                  "signal_mtime_ns": (ROOT / "data/processed/eeg.npy").stat().st_mtime_ns}
    progress = {"epoch": 0, "batch": initial_step, "step": initial_step,
                "selection": {"best": -1.0, "best_step": initial_step, "stale_epochs": 0},
                "history": [], "train_log": [], "train_seconds": 0.0, "wall_seconds": 0.0,
                "seen": initial_step * batch_size}
    if resume_path.is_file():
        saved = torch.load(resume_path, weights_only=True, map_location="cpu")
        assert saved["provenance"] == provenance
        progress = saved["progress"]
        offset_order = epoch_order(len(train.indices), seed, progress["epoch"])
        assert saved["order_sha256"] == fingerprint(train.indices[offset_order])
        restore_training(saved, model, optimizer, scheduler)
        print(f"{run_id}: resumed at {progress['step']}", flush=True)

    def persist():
        order = epoch_order(len(train.indices), seed, progress["epoch"])
        payload = {"state": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                   "rng_state": torch.get_rng_state(), "python_rng": random.getstate(),
                   "order_sha256": fingerprint(train.indices[order]), "progress": progress, "provenance": provenance}
        atomic_save(payload, resume_path)

    cache_start = perf_counter()
    train_cache = val_cache = None
    if spec["mode"] == "frozen":
        train_cache = FeatureCache(model, train, base["encode_batch_size"], memory.sample)
        val_cache = FeatureCache(model, val, base["encode_batch_size"], memory.sample)
    cache_seconds = perf_counter() - cache_start if train_cache is not None else 0.0
    wall_before = progress["wall_seconds"]

    def predict(candidate):
        if val_cache is None:
            return evaluate_adaptation(candidate, val, cfg["evaluation_batch_size"], memory)
        val_cache.verify()
        assert all(torch.equal(candidate.encoder.state_dict()[key], value)
                   for key, value in val_cache.encoder.state_dict().items())
        return evaluate(candidate, val, lambda ix: cached_batch(val_cache, ix, 5), base["encode_batch_size"], memory)

    def validate(kind):
        scores, prediction = predict(model)
        step = progress["step"]
        if kind == "initial" and source is not None:
            prior = ROOT / spec.get("source_evaluation", (
                "experiments/cnn_lstm_stage06_1/E06/evaluation.json" if spec["policy"] == "continue"
                else "experiments/cnn_lstm_stage06/evaluation.json"))
            assert scores["confusion"] == read(prior)["final"]["confusion"]
        progress["history"].append({"step": step, "epoch": progress["epoch"], "kind": kind, **scores})
        improved = update_selection(progress["selection"], scores["macro_f1"], step, kind == "epoch")
        if improved:
            atomic_save({"state": model.state_dict(), "step": step, "scores": scores, "provenance": provenance}, best_path)
        if kind == "initial":
            atomic_save({"state": model.state_dict(), "step": step, "scores": scores, "provenance": provenance},
                        directory / "initial.pt")
        with (directory / f"predictions_{step}.tmp").open("wb") as stream:
            np.save(stream, prediction)
        (directory / f"predictions_{step}.tmp").replace(directory / f"predictions_{step}.npy")
        total = cfg["max_epochs"] * steps_per_epoch
        print(f"{run_id} {kind} epoch={progress['epoch']} step={step}/{total} progress={step / total:.1%} "
              f"loss={scores['loss']:.4f} "
              f"Macro-F1={scores['macro_f1']:.4f} {'best' if improved else ''}", flush=True)

    if not progress["history"]:
        validate("initial")
        persist()
    params = [p for p in model.parameters() if p.requires_grad]
    while progress["epoch"] < cfg["max_epochs"] and progress["selection"]["stale_epochs"] < cfg["patience"]:
        order = epoch_order(len(train.indices), seed, progress["epoch"])
        model.train()
        if train_cache is not None:
            train_cache.verify()
        for batch in range(progress["batch"], steps_per_epoch):
            started = perf_counter()
            indices = order[batch * batch_size:(batch + 1) * batch_size]
            if train_cache is None:
                x, mask, y = raw_batch(train, indices)
                logits = model(x, mask)
            else:
                x, mask, y = cached_batch(train_cache, indices, 5)
                logits = model.classify(x, mask)
            loss = nn.functional.cross_entropy(logits, y)
            if not torch.isfinite(loss):
                raise FloatingPointError("Sonlu olmayan eğitim kaybı")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm = nn.utils.clip_grad_norm_(params, base["gradient_clip"], error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            memory.sample()
            progress["train_seconds"] += perf_counter() - started
            progress["step"] += 1
            progress["batch"] = batch + 1
            progress["seen"] = min(len(train.indices), max(progress["seen"], (batch + 1) * batch_size))
            step = progress["step"]
            progress["train_log"].append({"step": step, "loss": float(loss.detach()), "norm": float(norm)})
            if arm == "E05" and step in cfg["fine_tuning_checks"]:
                validate("adaptation")
                model.train()
                persist()
            if step % cfg["save_every_steps"] == 0:
                progress["wall_seconds"] = wall_before + perf_counter() - wall_start
                persist()
                total = cfg["max_epochs"] * steps_per_epoch
                last_f1 = progress["history"][-1]["macro_f1"]
                print(f"{run_id} train epoch={progress['epoch'] + 1} step={step}/{total} progress={step / total:.1%} "
                      f"loss={float(loss.detach()):.4f} last_validation_Macro-F1={last_f1:.4f}", flush=True)
        progress["epoch"] += 1
        progress["batch"] = 0
        validate("epoch")
        progress["wall_seconds"] = wall_before + perf_counter() - wall_start
        persist()

    last = progress["history"][-1]
    atomic_save({"state": model.state_dict(), "step": last["step"], "scores": last, "provenance": provenance}, last_path)
    for kind, checkpoint in (("best", best_path), ("last", last_path)):
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        restored = create_model(base, seed).configure_encoder(spec["mode"])
        restored.load_state_dict(saved["state"])
        _, actual = predict(restored)
        np.testing.assert_array_equal(actual, np.load(directory / f"predictions_{saved['step']}.npy", allow_pickle=False))
        pd.DataFrame({"subject": val.subjects, "recording": val.recordings, "epoch_index": val.epoch_indices,
                      "label_id": val.labels, "prediction_id": actual}).to_csv(
            directory / f"validation_predictions_{kind}.csv", index=False)
    pd.DataFrame(progress["train_log"]).to_csv(directory / "train_history.csv", index=False)
    save_json(directory / "evaluation.json", {"arm": arm, "initial_step": initial_step, "global_step": progress["step"],
              "steps_per_epoch": steps_per_epoch, "epochs": progress["epoch"], "seen_unique": progress["seen"],
              "parameters": sum(p.numel() for p in model.parameters()), "trainable_parameters": sum(p.numel() for p in params),
              "train_seconds": progress["train_seconds"], "wall_seconds": wall_before + perf_counter() - wall_start,
              "cache_seconds_this_session": cache_seconds, "peak_sampled_rss_bytes": memory.peak,
              "history": progress["history"], "selection": progress["selection"], "checkpoint_reload_verified": True,
              "provenance": provenance, "stop": "patience" if progress["selection"]["stale_epochs"] >= cfg["patience"] else "cap"})
    print(f"{run_id}: complete best={progress['selection']['best']:.4f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=("E04-B", "E05", "E06"))
    main(parser.parse_args().arm)
