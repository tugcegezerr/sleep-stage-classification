"""Paired one- vs two-lead E06 transfer. Full training needs explicit --run and --seed."""
import argparse
from copy import copy, deepcopy
from datetime import datetime
import hashlib
import json
import math
from time import perf_counter

import numpy as np
import pandas as pd
import psutil
import torch
from torch import nn

from train_cnn_lstm_stage06_1 import (
    ROOT, EpochDataset, Memory, PilotCNN, SleepCNNLSTM, evaluate_adaptation, fingerprint,
    raw_batch, read, sha256, state_fingerprint,
)
from train_cnn_lstm_stage06_2 import atomic_save, make_optimizer

CFG = read(ROOT / "configs/cnn_lstm_stage06_5.json")
OUT = ROOT / "experiments/cnn_lstm_stage06_5"
SIGNAL = ROOT / "data/processed/eeg.npy"
SIZE = CFG["batch_size"]


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def peak():
    info = psutil.Process().memory_info()
    return getattr(info, "peak_wset", info.rss)


def pinned(path, digest):
    require(hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() == digest,
            f"changed input: {path}")
    return read(path)


def mmap():
    x = np.load(SIGNAL, mmap_mode="r", allow_pickle=False)
    require(isinstance(x, np.memmap) and x.mode == "r" and x.dtype == np.float32
            and x.shape == (416424, 2, 3000), "unexpected EEG store")
    return x


class ChannelView(EpochDataset):
    """Reuse the original batch and context logic, without loading held-out labels."""
    def __init__(self, frame, role, params, signal):
        require(role in ("train", "validation"), "forbidden role")
        self.parameters = params
        self.channel_indices = (0, 1)
        self.sequence_length = CFG["sequence_length"]
        self.signal = signal
        selected = frame.valid & frame.final_role.eq(role)
        if role == "train":
            selected &= frame.wake30_eligible
        context = selected if role == "train" else frame.signal_valid & frame.final_role.eq(role)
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
        # Audit all five positions, including padding, against actual recording metadata.
        rows, mask = self.context_rows(np.arange(len(targets)))
        valid = allowed.loc[rows[mask]]
        require(mask[:, -1].all() and (rows <= self.indices[:, None]).all()
                and np.array_equal(valid.recording, np.broadcast_to(self.recordings[:, None], rows.shape)[mask])
                and np.array_equal(valid.subject, np.broadcast_to(self.subjects[:, None], rows.shape)[mask])
                and np.array_equal(valid.epoch_index, (self.epoch_indices[:, None] - np.arange(4,-1,-1))[mask]),
                "invalid causal context or night crossing")

    def for_arm(self, arm):
        view = copy(self)
        view.channel_indices = tuple(range(len(CFG["arms"][arm])))
        return view


def datasets():
    roles = pinned(ROOT/"data/splits/final_subjects.json", CFG["split_sha256"])["roles"]
    require([len(roles[k]) for k in ("train", "validation", "test")] == [54, 12, 12]
            and len(set().union(*roles.values())) == 78, "split count or overlap")
    path = ROOT/"data/processed/epochs.csv"
    meta = pd.read_csv(path, usecols=["row", "subject", "recording", "epoch_index", "final_role"])
    mapping = {person: k for k, people in roles.items() for person in people}
    require(np.array_equal(meta.row, np.arange(416424))
            and meta.subject.map(mapping).eq(meta.final_role).all()
            and meta.groupby("recording").subject.nunique().eq(1).all()
            and meta.recording.nunique() == 153, "role/recording mismatch")
    # Only the first pass sees test IDs. Skip those lines before parsing labels.
    excluded = meta.final_role.eq("test")
    labels = pd.read_csv(path, skiprows=meta.index[excluded]+1,
                         usecols=["row", "valid", "label_id", "signal_valid", "wake30_eligible"])
    frame = meta.loc[~excluded].set_index("row", drop=False)
    require(np.array_equal(frame.index, labels.row), "filtered metadata misalignment")
    frame = frame.join(labels.set_index("row"))
    stats = read(ROOT/"configs/stage03_training_statistics.json")
    params = stats["runs"]["final"][CFG["scenario"]]
    require(stats["channels"] == CFG["arms"]["dual"] == ["EEG Fpz-Cz", "EEG Pz-Oz"]
            and CFG["arms"]["single"] == stats["channels"][:1] and stats["ddof"] == 0
            and params["fit_role"] == "train" and params["subjects"] == roles["train"]
            and params["certified_after_quality_gate"], "normalization source")
    signal = mmap()
    train, val = [ChannelView(frame, role, params, signal) for role in ("train", "validation")]
    require(len(train.indices) == params["epochs"] == 133309 and len(val.indices) == 65082
            and set(train.subjects) == set(roles["train"]) and set(val.subjects) == set(roles["validation"])
            and fingerprint(train.indices) == params["row_sha256"], "target set mismatch")
    return train, val


def audit_moments(train):
    """Recompute both population moments from training targets only, in bounded blocks."""
    sums, squares = np.zeros(2), np.zeros(2)
    for start in range(0, len(train.indices), 4096):
        # Release mapped pages between blocks on low-memory machines.
        signal = mmap()
        block = train.indices[start:start+4096]
        for offset in range(0, len(block), 128):
            x = signal[block[offset:offset+128]].astype(np.float64)
            sums += x.sum(axis=(0, 2))
            squares += np.square(x).sum(axis=(0, 2))
        del signal
    n = 3000*len(train.indices)
    mean = sums/n
    std = np.sqrt(squares/n - mean**2)
    np.testing.assert_allclose(mean, train.parameters["mean"], atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(std, train.parameters["std"], atol=1e-10, rtol=1e-10)
    return dict(mean=mean.tolist(), std=std.tolist(), samples_per_channel=n,
                row_sha256=fingerprint(train.indices))


def source(seed, train, val):
    selection = pinned(ROOT/CFG["selection"], CFG["selection_sha256"])
    item = selection[str(seed)]
    path = ROOT/item["path"]
    require(sha256(path) == item["sha256"], "06.4 weight hash mismatch")
    origin = read(path.parent/"config.json")
    require(origin["seed"] == seed and origin["normalization"] == train.parameters == val.parameters
            and origin["train"] == fingerprint(train.indices)
            and origin["validation"] == fingerprint(val.indices), "06.4 provenance mismatch")
    ck = torch.load(path, weights_only=True, map_location="cpu")
    require(ck["epoch"] == item["epoch"] and ck["scores"]["macro_f1"] ==
            read(path.parent/"evaluation.json")["best"], "06.4 selection mismatch")
    return item, ck


class ChannelCNNLSTM(SleepCNNLSTM):
    """Same packed classifier and valid-only encoder, accepting the fitted channel count."""
    def forward(self, x, mask):
        if (x.ndim != 4 or x.shape[2:] != (self.encoder[0].in_channels, 3000)
                or mask.shape != x.shape[:2] or mask.dtype != torch.bool):
            raise ValueError("Expected (N,T,C,3000) with an aligned boolean mask")
        encoded = self.encode(x[mask])
        features = encoded.new_zeros((*mask.shape, encoded.shape[-1]))
        features[mask] = encoded
        return self.classify(features, mask)


def initialize(seed, arm, ck):
    torch.manual_seed(seed)
    model = ChannelCNNLSTM(PilotCNN(), CFG["hidden_size"], CFG["dropout"]).configure_encoder("full")
    model.load_state_dict(ck["state"], strict=True)
    if arm == "dual":
        # Do not shift the subsequent dropout stream by constructing an extra layer.
        first = model.encoder[0]
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            wide = nn.Conv1d(2, first.out_channels, first.kernel_size, first.stride,
                             first.padding, first.dilation, bias=first.bias is not None)
            wide.weight.zero_()
            wide.weight[:, :1].copy_(first.weight)
            if first.bias is not None:
                wide.bias.copy_(first.bias)
            model.encoder[0] = wide
        require(torch.count_nonzero(wide.weight[:, 1]).item() == 0, "nonzero Pz initialization")
    for key, value in model.state_dict().items():
        original = value[:, :1] if key == "encoder.0.weight" else value
        require(torch.equal(original, ck["state"][key]), f"transfer failed: {key}")
    opt = make_optimizer(model, CFG, {}, "E06")
    require(not opt.state and all(p.requires_grad for p in model.parameters())
            and all(g["lr"] == CFG["learning_rate"] for g in opt.param_groups)
            and {id(p) for g in opt.param_groups for p in g["params"]} == {id(p) for p in model.parameters()},
            "optimizer mismatch")
    return model, opt


def order_for(data, seed, extra):
    # Separate 06.5 permutations from 06.4, independent of arm and source epoch.
    return np.random.default_rng([seed, 605, extra]).permutation(len(data.indices))


def update(model, opt, data, ids):
    model.train()
    x, mask, y = raw_batch(data, ids)
    opt.zero_grad(set_to_none=True)
    loss = nn.functional.cross_entropy(model(x, mask), y)
    require(torch.isfinite(loss).item(), "non-finite loss")
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), CFG["gradient_clip"], error_if_nonfinite=True)
    opt.step()
    return loss.item()


def compare_initial(models, train, val, seed):
    tolerance = CFG["smoke"]
    errors = []
    for model in models:
        model.eval()
    with torch.inference_mode():
        for data in (train, val):
            groups = (order_for(data, seed, 0)[:SIZE], np.flatnonzero(data.available < 5)[:SIZE],
                      np.linspace(0, len(data.indices)-1, SIZE, dtype=int))
            for ids in groups:
                x1, mask1, y1 = raw_batch(data.for_arm("single"), ids)
                x2, mask2, y2 = raw_batch(data.for_arm("dual"), ids)
                require(torch.equal(x1, x2[:, :, :1]) and torch.equal(mask1, mask2)
                        and torch.equal(y1, y2), "different examples or temporal masks")
                a, b = models[0](x1, mask1), models[1](x2, mask2)
                torch.testing.assert_close(a, b, atol=tolerance["atol"], rtol=tolerance["rtol"])
                require(torch.equal(a.argmax(1), b.argmax(1)), "initial predictions differ")
                errors.extend((a-b).abs().amax(1).tolist())
    return dict(examples=len(errors), max_abs=max(errors), same_argmax=True)


def validation_sample(val, arm):
    sample = val.for_arm(arm)
    for name in ("indices", "labels", "subjects", "recordings", "available", "epoch_indices"):
        setattr(sample, name, getattr(val, name)[:CFG["smoke"]["validation_examples"]])
    return sample


def smoke(train, val, started):
    settings = CFG["smoke"]
    audit_start = perf_counter()
    moments = audit_moments(train)
    audit_seconds = perf_counter()-audit_start
    results = []
    for i, seed in enumerate(CFG["seeds"]):
        item, ck = source(seed, train, val)
        arms = {}
        for arm in ("single", "dual"):
            model, opt = initialize(seed, arm, ck)
            data = train.for_arm(arm)
            order_hashes = [fingerprint(data.indices[order_for(data, seed, e)])
                            for e in range(CFG["extra_epochs"])]
            arms[arm] = model, opt, data, torch.get_rng_state(), order_hashes
        require(torch.equal(arms["single"][3], arms["dual"][3])
                and arms["single"][4] == arms["dual"][4], "RNG or permutation mismatch")
        match = compare_initial([arms[k][0] for k in ("single", "dual")], train, val, seed)
        result = dict(seed=seed, source=item, initial=match, order_sha256=arms["single"][4])
        # Alternate which arm is timed first to reduce page-cache bias.
        for arm in (("dual", "single") if i%2 else ("single", "dual")):
            model, opt, data, rng, _ = arms[arm]
            torch.set_rng_state(rng)
            order = order_for(data, seed, 0)
            first_loss = update(model, opt, data, order[:SIZE])
            info = dict(parameters=sum(p.numel() for p in model.parameters()), first_loss=first_loss)
            if arm == "dual":
                w = model.encoder[0].weight
                info.update(pz_nonzero=int(torch.count_nonzero(w[:, 1])),
                            pz_max_update=w[:, 1].detach().abs().max().item(),
                            pz_gradient_norm=w.grad[:, 1].norm().item())
                require(info["pz_nonzero"] > 0 and info["pz_gradient_norm"] > 0, "Pz not learning")
            t = perf_counter()
            for batch in range(1, settings["timed_batches"]+1):
                update(model, opt, data, order[batch*SIZE:(batch+1)*SIZE])
            info["step_seconds"] = (perf_counter()-t)/settings["timed_batches"]
            sample = validation_sample(val, arm)
            metrics, _ = evaluate_adaptation(model, sample, CFG["validation_batch"], Memory())
            info["validation_seconds_est"] = metrics["seconds"]*len(val.indices)/len(sample.indices)
            info["epoch_seconds_est"] = math.ceil(len(train.indices)/SIZE)*info["step_seconds"] + info["validation_seconds_est"]
            result[arm] = info
        require([result[k]["parameters"] for k in ("single","dual")] == [15605,15977], "parameter count")
        results.append(result)
        print(seed, match, result["dual"]["pz_nonzero"], "PASS", flush=True)
    timings = {k:float(np.mean([r[k]["epoch_seconds_est"] for r in results])) for k in ("single","dual")}
    # Include initial validation and independent final replay in each run.
    overhead = 2*sum(r[k]["validation_seconds_est"] for r in results for k in timings)
    estimates = {str(n): (3*n*sum(timings.values())+overhead)/60 for n in (3, CFG["extra_epochs"])}
    summary = dict(seconds=perf_counter()-started, peak_bytes=peak(), signal_bytes=train.signal.nbytes,
                   normalization_seconds=audit_seconds, epoch_seconds=timings, six_run_minutes=estimates)
    require(summary["peak_bytes"] < train.signal.nbytes, "unexpected working set")
    OUT.mkdir(exist_ok=True, parents=True)
    path = OUT/datetime.now().strftime("smoke_%Y%m%d_%H%M%S_%f.json")
    with path.open("x", encoding="utf-8") as f:
        json.dump(dict(summary=summary, protocol=CFG, normalization=moments, results=results), f, indent=2)
    print(summary, path, flush=True)


def run_arm(seed, arm, train, val, folder=None):
    name = f"E06_{arm}_s{seed}"
    folder = OUT/name if folder is None else folder
    done, resume = folder/"evaluation.json", folder/"resume.pt"
    if done.exists():
        print(name, "complete, skipped", flush=True)
        return
    item, ck = source(seed, train, val)
    model, opt = initialize(seed, arm, ck)
    train, val = train.for_arm(arm), val.for_arm(arm)
    steps = math.ceil(len(train.indices)/SIZE)
    limit = CFG["extra_epochs"]*steps
    config = dict(seed=seed, arm=arm, source=item, protocol=CFG, normalization=train.parameters,
                  train=fingerprint(train.indices), validation=fingerprint(val.indices),
                  optimizer="fresh AdamW", loss="unweighted cross entropy",
                  signal_version=SIGNAL.stat().st_mtime_ns,
                  metadata_version=(ROOT/"data/processed/epochs.csv").stat().st_mtime_ns)
    best, last = folder/"best.pt", folder/"last.pt"
    clock = perf_counter()

    def log(message):
        print(name, message, flush=True)
        with (folder/"run.log").open("a") as f:
            print(name, message, file=f)

    def persist():
        nonlocal clock
        p["wall"] += perf_counter()-clock
        clock = perf_counter()
        p["peak"] = max(p["peak"], peak())
        atomic_save(dict(state=model.state_dict(), optimizer=opt.state_dict(), rng=torch.get_rng_state(),
                         config=config, progress=p), resume)

    def snapshot(epoch, metrics):
        return dict(state=model.state_dict(), extra_epoch=epoch, scores=metrics, config=config)

    if resume.exists():
        saved = torch.load(resume, weights_only=True, map_location="cpu")
        require(saved["config"] == config, "resume mismatch")
        model.load_state_dict(saved["state"], strict=True)
        opt.load_state_dict(saved["optimizer"])
        p = saved["progress"]
        require(p["step"] == p["epoch"]*steps+p["batch"] and len(p["history"]) == p["epoch"]
                and (not p["step"] or len(opt.state) == len(list(model.parameters())))
                and all(int(v["step"]) == p["step"] for v in opt.state.values()), "resume step mismatch")
        torch.set_rng_state(saved["rng"])
    else:
        # The zero-padded two-lead model is evaluated as a genuine epoch-zero candidate.
        initial, pred = evaluate_adaptation(model, val, CFG["validation_batch"], Memory())
        reference = np.load((ROOT/item["path"]).parent/"validation_best.npy", allow_pickle=False)
        require(initial["confusion"] == ck["scores"]["confusion"] and np.array_equal(pred, reference),
                "initial validation differs from 06.4")
        folder.mkdir(parents=True, exist_ok=False)
        (folder/"config.json").write_text(json.dumps(config, indent=2))
        np.save(folder/"validation_0.npy", pred)
        atomic_save(snapshot(0, initial), best)
        p = dict(epoch=0, step=0, batch=0, initial=initial, best=initial["macro_f1"], best_epoch=0,
                 stale=0, history=[], loss_sum=0., seconds=0., wall=0., peak=0)
        persist()

    while p["epoch"] < CFG["extra_epochs"] and p["stale"] < CFG["patience"]:
        epoch = p["epoch"]+1
        order = order_for(train, seed, epoch-1)
        lr = opt.param_groups[0]["lr"]
        for i in range(p["batch"], steps):
            ids = order[i*SIZE:(i+1)*SIZE]
            t = perf_counter()
            loss = update(model, opt, train, ids)
            p["seconds"] += perf_counter()-t
            p["loss_sum"] += loss*len(ids)
            p["batch"] = i+1
            p["step"] += 1
            if p["step"] % CFG["save_interval"] == 0 or i+1 == steps:
                persist()
                previous = p["history"][-1] if p["history"] else p["initial"]
                log(f"new_epoch={epoch} step={p['step']}/{limit} {p['step']/limit:.1%} "
                    f"loss={loss:.5f} lr={lr} last_val_F1={previous['macro_f1']:.5f}")
        metrics, pred = evaluate_adaptation(model, val, CFG["validation_batch"], Memory())
        atomic_save(snapshot(epoch, metrics), last)
        np.save(folder/f"validation_{epoch}.npy", pred)
        if metrics["macro_f1"] > p["best"]:
            p.update(best=metrics["macro_f1"], best_epoch=epoch, stale=0)
            atomic_save(snapshot(epoch, metrics), best)
        else:
            p["stale"] += 1
        p["history"].append(dict(extra_epoch=epoch, lr=lr, train_loss=p["loss_sum"]/len(order),
                                 order_hash=fingerprint(train.indices[order]), **metrics))
        p.update(epoch=epoch, batch=0, loss_sum=0.)
        pd.DataFrame(p["history"]).drop(columns=["classes","participants","confusion"]).to_csv(
            folder/"history.csv", index=False)
        persist()
        log(f"new_epoch={epoch} validation_F1={metrics['macro_f1']:.5f} stale={p['stale']}")

    # No writes to resume after loading the selected weights into the replay copy.
    replay = deepcopy(model)
    for path, expected in ((last, p["epoch"]), (best, p["best_epoch"])):
        saved = torch.load(path, weights_only=True, map_location="cpu")
        require(saved["extra_epoch"] == expected and saved["config"] == config, "wrong checkpoint")
        replay.load_state_dict(saved["state"], strict=True)
        if path == last:
            require(state_fingerprint(replay) == state_fingerprint(model), "last state mismatch")
    final, pred = evaluate_adaptation(replay, val, CFG["validation_batch"], Memory())
    require(np.array_equal(pred, np.load(folder/f"validation_{p['best_epoch']}.npy"))
            and final["macro_f1"] == p["best"], "selected prediction mismatch")
    np.save(folder/"validation_best.npy", pred)
    result = dict(p, final=final, parameters=sum(param.numel() for param in model.parameters()),
                  best_new_epoch=max(p["history"], key=lambda r:r["macro_f1"])["extra_epoch"],
                  peak=max(peak(), p["peak"]), wall=p["wall"]+perf_counter()-clock,
                  hashes={path.name:sha256(path) for path in (best,last,resume)})
    temp = done.with_suffix(".tmp")
    temp.write_text(json.dumps(result, indent=2))
    temp.replace(done)
    log(f"complete best_new_or_source={p['best_epoch']} F1={p['best']:.5f}")


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--run", choices=CFG["arms"])
    parser.add_argument("--seed", type=int, choices=CFG["seeds"])
    args = parser.parse_args()
    if bool(args.run) != bool(args.seed):
        parser.error("use --smoke alone or --run with --seed")
    started = perf_counter()
    torch.set_num_threads(CFG["cpu_threads"])
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    train, val = datasets()
    if args.smoke:
        smoke(train, val, started)
    else:
        run_arm(args.seed, args.run, train, val)


if __name__ == "__main__":
    main()
