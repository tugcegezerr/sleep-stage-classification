"""Paired E06 extensions. Only explicit --run starts a full arm."""
import argparse
from copy import deepcopy
import hashlib
import json
import math
from time import perf_counter
from datetime import datetime

import numpy as np
import pandas as pd
import psutil
import torch
from torch import nn

from train_cnn_lstm_stage06_1 import (ROOT, EpochDataset, Memory, create_model,
    evaluate_adaptation, fingerprint, raw_batch, read, sha256, state_fingerprint)
from train_cnn_lstm_stage06_2 import atomic_save, epoch_order, make_optimizer

CFG = read(ROOT / "configs/cnn_lstm_stage06_4.json")
BASE = read(ROOT / "configs/cnn_lstm_stage06.json")
INDEX = read(ROOT / "configs/cnn_lstm_stage06_3_selection.json")
OUT = ROOT / "experiments/cnn_lstm_stage06_4"
SIZE = BASE["batch_size"]
STEPS = math.ceil(133309 / SIZE)


def check(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def peak():
    info = psutil.Process().memory_info()
    return getattr(info, "peak_wset", info.rss)


def datasets():
    path = ROOT / "data/splits/final_subjects.json"
    roles = read(path)["roles"]
    check(hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
          == CFG["split_hash"], "split changed")
    check([len(roles[k]) for k in ("train", "validation", "test")] == [54, 12, 12]
          and len(set().union(*roles.values())) == 78, "subject overlap")
    result = []
    for role, count in (("train", 133309), ("validation", 65082)):
        data = EpochDataset(role=role, scenario="wake30", channels=("EEG Fpz-Cz",), sequence_length=5)
        check(isinstance(data.signal, np.memmap) and data.signal.mode == "r"
              and data.signal.shape == (416424, 2, 3000), "expected read-only EEG mapping")
        check(set(data.subjects) == set(roles[role]) and len(data.indices) == count, role)
        result.append(data)
    return result


def start(seed, arm, train, val):
    run = next(r for r in INDEX["runs"] if r["arm"] == "E06" and r["seed"] == seed)
    path = ROOT / run["best"]
    check(sha256(path) == INDEX["sha256"][run["best"]], "source hash")
    src = torch.load(path, weights_only=True, map_location="cpu")
    p = src["provenance"]
    check(src["step"] == CFG["prior_epochs"] * STEPS and BASE == p["base"]
          and p["train_sha256"] == fingerprint(train.indices)
          and p["validation_sha256"] == fingerprint(val.indices)
          and p["normalization"] == train.parameters == val.parameters, "E06 protocol mismatch")
    model = create_model(BASE, seed).configure_encoder("full")
    model.load_state_dict(src["state"], strict=True)
    opt = make_optimizer(model, BASE, {}, "E06")
    check(not opt.state, "optimizer must start fresh")
    sched = None
    if arm == "plateau":
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, **CFG["scheduler"])
        sched.step(src["scores"]["macro_f1"])
    return model, opt, sched, src, run["best"]


def order_for(train, seed, extra):
    return epoch_order(len(train.indices), seed, CFG["prior_epochs"] + extra)


def update(model, opt, train, ids):
    model.train()
    x, mask, y = raw_batch(train, ids)
    opt.zero_grad(set_to_none=True)
    loss = nn.functional.cross_entropy(model(x, mask), y)

    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), BASE["gradient_clip"], error_if_nonfinite=True)
    opt.step()
    return loss.item()


def smoke(train, val, started):
    records = []
    for seed in CFG["seeds"]:
        pair = []
        for arm in CFG["arms"]:
            model, opt, sched, src, name = start(seed, arm, train, val)
            orders = [order_for(train, seed, i) for i in range(CFG["extra_epochs"])]
            trace = []
            opt.register_step_pre_hook(lambda o, args, kwargs:
                                       trace.append([g["lr"] for g in o.param_groups]))
            baseline = (state_fingerprint(model), torch.get_rng_state().tolist(),
                        [fingerprint(train.indices[o]) for o in orders],
                        [{k: v for k, v in g.items() if k != "params"} for g in opt.param_groups])
            losses, times = [], []
            for i in range(12):
                t = perf_counter()
                losses.append(update(model, opt, train, orders[0][i*SIZE:(i+1)*SIZE]))
                times.append(perf_counter()-t)
            pair.append((baseline, losses, state_fingerprint(model)))
            # Two synthetic non-improvements, only in this disposable probe.
            if sched:
                for _ in range(2):
                    sched.step(0.0)
            update(model, opt, train, orders[0][12*SIZE:13*SIZE])
            expected = 0.0005 if sched else 0.001
            check(trace == [[0.001]*2]*12 + [[expected]*2], "wrong applied LR")
            records.append(dict(seed=seed, arm=arm, source=name, initial=baseline[0],
                                order_hashes=baseline[2], common_state=pair[-1][-1],
                                loss=losses, applied_lr=trace, step_seconds=times))
        check(pair[0] == pair[1], "paired runs diverged before LR change")
        print(seed, "paired PASS", flush=True)
    # Time the same evaluation path on a contiguous validation slice.
    import copy
    sample = copy.copy(val)
    for field in ("indices", "labels", "subjects", "recordings", "available", "epoch_indices"):
        setattr(sample, field, getattr(val, field)[:2400])
    scores, _ = evaluate_adaptation(model, sample, CFG["validation_batch"], Memory())
    # Unseen batches, avoiding a second pass over warm pages in the paired test.
    t = perf_counter()
    for i in range(13, 141):
        update(model, opt, train, orders[0][i*SIZE:(i+1)*SIZE])
    step = (perf_counter()-t)/128
    estimate = 30*(STEPS*step + scores["seconds"]*len(val.indices)/len(sample.indices))
    check(peak() < train.signal.nbytes, "unexpected working set")
    info = dict(seconds=perf_counter()-started, peak_bytes=peak(), mapped_bytes=train.signal.nbytes,
                step_seconds=step, validation_2400_seconds=scores["seconds"], six_hours=estimate/3600)
    print(info)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / datetime.now().strftime("smoke_%Y%m%d_%H%M%S.json")).open("x") as f:
        json.dump(dict(info=info, records=records), f, indent=2)


def run_arm(seed, arm, train, val):
    name = f"E06_{arm}_s{seed}"
    folder = OUT / name
    done = folder / "evaluation.json"
    if done.exists():
        print(name, "complete, skipped")
        return
    model, opt, sched, src, source = start(seed, arm, train, val)
    config = dict(protocol=CFG, base=BASE, seed=seed, arm=arm, source=source,
                  source_hash=INDEX["sha256"][source], optimizer="fresh AdamW",
                  normalization=train.parameters, train=fingerprint(train.indices),
                  validation=fingerprint(val.indices), metadata=sha256(ROOT/"data/processed/epochs.csv"),
                  signal_version=(ROOT/"data/processed/eeg.npy").stat().st_mtime_ns)
    resume = folder / "resume.pt"
    best = folder / "best.pt"
    last = folder / "last.pt"
    progress = dict(epoch=0, batch=0, stale=0, best=src["scores"]["macro_f1"],
                    best_epoch=5, history=[], loss_sum=0., seconds=0., wall=0., peak=0)
    clock = perf_counter()

    def persist():
        nonlocal clock
        progress["wall"] += perf_counter()-clock
        clock = perf_counter()
        progress["peak"] = max(progress["peak"], peak())
        atomic_save(dict(state=model.state_dict(), optimizer=opt.state_dict(),
                         scheduler=sched.state_dict() if sched else None,
                         rng=torch.get_rng_state(), config=config, progress=progress), resume)

    def log(message):
        print(name, message, flush=True)
        with (folder/"run.log").open("a") as f:
            print(name, message, file=f)

    if resume.exists():
        saved = torch.load(resume, weights_only=True, map_location="cpu")
        check(saved["config"] == config, "resume mismatch")
        model.load_state_dict(saved["state"])
        opt.load_state_dict(saved["optimizer"])
        if sched:
            sched.load_state_dict(saved["scheduler"])
        torch.set_rng_state(saved["rng"])
        progress = saved["progress"]
    else:
        folder.mkdir(parents=True, exist_ok=False)
        (folder/"config.json").write_text(json.dumps(config, indent=2))
        atomic_save(dict(state=model.state_dict(), epoch=5, scores=src["scores"]), best)
        persist()

    limit = CFG["extra_epochs"]*STEPS
    while progress["epoch"] < CFG["extra_epochs"] and progress["stale"] < CFG["patience"]:
        extra = progress["epoch"]
        epoch = CFG["prior_epochs"] + extra + 1
        order = order_for(train, seed, extra)
        lr = opt.param_groups[0]["lr"]
        for i in range(progress["batch"], STEPS):
            ids = order[i*SIZE:(i+1)*SIZE]
            t = perf_counter()
            loss = update(model, opt, train, ids)
            progress["seconds"] += perf_counter()-t
            progress["loss_sum"] += loss*len(ids)
            progress["batch"] = i+1
            step = extra*STEPS+i+1
            if step % CFG["save_interval"] == 0 or i+1 == STEPS:
                persist()
                previous = progress["history"][-1] if extra else src["scores"]
                log(f"epoch={epoch} step={step}/{limit} {step/limit:.1%} loss={loss:.5f} "
                    f"lr={lr} last_val_F1={previous['macro_f1']:.5f}")
        scores, pred = evaluate_adaptation(model, val, CFG["validation_batch"], Memory())
        score = scores["macro_f1"]
        if sched:
            sched.step(score)
        snapshot = dict(state=model.state_dict(), epoch=epoch, scores=scores)
        atomic_save(snapshot, last)
        np.save(folder/f"validation_{epoch}.npy", pred)
        if score > progress["best"]:
            progress.update(best=score, best_epoch=epoch, stale=0)
            atomic_save(snapshot, best)
        else:
            progress["stale"] += 1
        progress["history"].append(dict(epoch=epoch, lr=lr, next_lr=opt.param_groups[0]["lr"],
            train_loss=progress["loss_sum"]/len(order), order_hash=fingerprint(train.indices[order]), **scores))
        progress.update(epoch=extra+1, batch=0, loss_sum=0.)
        pd.DataFrame(progress["history"]).drop(columns=["classes","participants","confusion"]).to_csv(
            folder/"history.csv", index=False)
        persist()
        log(f"epoch={epoch} validation_F1={score:.5f} next_lr={opt.param_groups[0]['lr']}")

    # Replay must never overwrite the live parameters paired with AdamW.
    replay = deepcopy(model)
    training_rng = torch.get_rng_state()
    for path in (last, best):
        saved = torch.load(path, weights_only=True, map_location="cpu")
        replay.load_state_dict(saved["state"], strict=True)
        if path == last:
            check(state_fingerprint(replay) == state_fingerprint(model), "last state mismatch")
        check(saved["epoch"] == (progress["best_epoch"] if path == best else 5+progress["epoch"]),
              "checkpoint epoch mismatch")
    scores, pred = evaluate_adaptation(replay, val, CFG["validation_batch"], Memory())
    check(torch.equal(training_rng, torch.get_rng_state()), "replay changed training RNG")
    check(scores["confusion"] == saved["scores"]["confusion"], "best replay mismatch")
    if saved["epoch"] > 5:
        check(np.array_equal(pred, np.load(folder/f"validation_{saved['epoch']}.npy")), "prediction mismatch")
    np.save(folder/"validation_best.npy", pred)
    progress.update(final=scores, parameters=sum(p.numel() for p in model.parameters()))
    persist()
    temp = done.with_suffix(".tmp")
    temp.write_text(json.dumps(progress, indent=2))
    temp.replace(done)
    log(f"complete best_epoch={progress['best_epoch']} F1={progress['best']:.5f}")


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--smoke", action="store_true")
    group.add_argument("--run", choices=CFG["arms"])
    parser.add_argument("--seed", type=int, choices=CFG["seeds"])
    args = parser.parse_args()
    if bool(args.run) != bool(args.seed):
        parser.error("--run requires --seed, --smoke checks all seeds")
    started = perf_counter()
    torch.set_num_threads(BASE["cpu_threads"])
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    train, val = datasets()
    if args.smoke:
        smoke(train, val, started)
    else:
        run_arm(args.seed, args.run, train, val)


if __name__ == "__main__":
    main()
