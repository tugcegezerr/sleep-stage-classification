"""E04 eşleştirilmiş bağlam deneyi ve sınırlı E05/E06 adaptasyon pilotları."""
import argparse
import json
from math import ceil
from time import perf_counter

import numpy as np
import pandas as pd
import psutil
import torch
from torch import nn

from cnn_lstm import SleepCNNLSTM
from train_cnn_experiments import fingerprint
from train_cnn_lstm_pilot import FeatureCache, sha256, summarize
from train_pilot_cnn import ROOT, EpochDataset, PilotCNN, save_json

OUT = ROOT / "experiments/cnn_lstm_stage06_1"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


class Memory:
    def __init__(self):
        self.process = psutil.Process()
        self.peak = 0

    def sample(self):
        self.peak = max(self.peak, self.process.memory_info().rss)


def state_fingerprint(model):
    from hashlib import sha256 as digest

    value = digest()
    for tensor in model.state_dict().values():
        value.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return value.hexdigest()


def create_model(base, seed, cnn_state=None):
    torch.manual_seed(seed)
    cnn = PilotCNN()
    if cnn_state is not None:
        cnn.load_state_dict(cnn_state)
    return SleepCNNLSTM(cnn, base["hidden_size"], base["dropout"])


def cached_batch(cache, indices, context):
    x, mask, y = cache.batch(indices)
    return x[:, -context:], mask[:, -context:], y


def raw_batch(dataset, indices):
    x, y, mask = dataset.batch(indices)
    return torch.from_numpy(x.swapaxes(-1, -2)), torch.from_numpy(mask), torch.from_numpy(y)


def evaluate(model, dataset, batch, size, memory):
    model.eval()
    start = perf_counter()
    predictions, loss = [], 0.0
    with torch.inference_mode():
        for indices in np.array_split(np.arange(len(dataset.indices)), ceil(len(dataset.indices) / size)):
            x, mask, y = batch(indices)
            logits = model.classify(x, mask)
            loss += float(nn.functional.cross_entropy(logits, y, reduction="sum"))
            predictions.append(logits.argmax(1).numpy())
            memory.sample()
    elapsed = perf_counter() - start
    pred = np.concatenate(predictions)
    return summarize(dataset, pred) | {"loss": loss / len(pred), "seconds": elapsed}, pred


def evaluate_adaptation(model, dataset, size, memory):
    # Each evaluation batch encodes its distinct rows with the current weights.
    # No features survive the batch, including across optimizer updates.
    def features(indices):
        rows, mask = dataset.context_rows(indices)
        unique, inverse = np.unique(rows, return_inverse=True)
        encoded = model.encode(torch.from_numpy(dataset.signal_rows(unique)))
        return encoded[inverse.reshape(rows.shape)], torch.from_numpy(mask), torch.from_numpy(dataset.labels[indices])

    return evaluate(model, dataset, features, size, memory)


class Run:
    def __init__(self, model, base, seed, train, memory, *, cache=None, context=5, encoder_lr=None):
        self.model, self.base, self.seed, self.memory = model, base, seed, memory
        self.cache, self.context = cache, context
        self.train = train
        self.order = np.random.default_rng(seed).permutation(len(train.indices))
        self.generator = torch.Generator()
        self.generator.set_state(torch.get_rng_state())
        encoder = [p for p in model.encoder.parameters() if p.requires_grad]
        head = [*model.lstm.parameters(), *model.head.parameters()]
        self.parameters = head + encoder
        groups = [{"params": head}]
        if encoder:
            groups.append({"params": encoder, "lr": encoder_lr})
        self.optimizer = torch.optim.AdamW(groups, lr=base["learning_rate"], weight_decay=base["weight_decay"])
        self.history, self.optimizer_seconds = [], 0.0
        self.initial_hash = state_fingerprint(model)

    def advance(self, steps, stop_seconds=None):
        if self.cache is not None:
            self.cache.verify()
        self.model.train()
        start = perf_counter()
        torch.set_rng_state(self.generator.get_state())
        for step in range(len(self.history) + 1, steps + 1):
            n = self.base["batch_size"]
            indices = self.order[(step - 1) * n:step * n]
            if len(indices) != n:
                raise ValueError("Bu kontrollü protokol ilk permütasyonu aşamaz.")
            if self.cache is None:
                x, mask, y = raw_batch(self.train, indices)
                logits = self.model(x, mask)
            else:
                x, mask, y = cached_batch(self.cache, indices, self.context)
                logits = self.model.classify(x, mask)
            loss = nn.functional.cross_entropy(logits, y)
            if not torch.isfinite(loss):
                raise FloatingPointError("Sonlu olmayan loss")
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm = nn.utils.clip_grad_norm_(self.parameters, self.base["gradient_clip"], error_if_nonfinite=True)
            self.optimizer.step()
            self.memory.sample()
            self.history.append({"step": step, "train_loss": float(loss.detach()), "grad_norm": float(norm)})
            if stop_seconds is not None and self.optimizer_seconds + perf_counter() - start >= stop_seconds:
                break
        self.generator.set_state(torch.get_rng_state())
        self.optimizer_seconds += perf_counter() - start


def paths(run_id):
    return OUT / run_id, ROOT / f"models/stage06_1_{run_id}.pt"


def save_run(run_id, run, initial, final, prediction, val, evaluate_reload, extra, *, imported=None):
    directory, checkpoint = paths(run_id)
    directory.mkdir(parents=True, exist_ok=True)
    history = pd.DataFrame(run.history) if imported is None else imported
    steps = len(history)
    order = run.order[:steps * run.base["batch_size"]]
    metadata = extra | {
        "seed": run.seed, "context": run.context, "steps": steps, "target_order_sha256": fingerprint(run.train.indices[order]),
        "fit_row_sha256": fingerprint(run.train.indices), "validation_row_sha256": fingerprint(val.indices),
        "initial_state_sha256": run.initial_hash, "examples": len(order), "training_targets": len(run.train.indices),
        "seen_fraction": len(order) / len(run.train.indices),
        "parameters": sum(p.numel() for p in run.model.parameters()),
        "trainable_parameters": sum(p.numel() for p in run.parameters),
        "peak_sampled_rss_bytes": run.memory.peak, "optimizer_seconds": run.optimizer_seconds,
        "initial": initial, "final": final,
    }
    if imported is None:
        temporary = checkpoint.with_suffix(".tmp")
        torch.save({"state": run.model.state_dict(), "optimizer": run.optimizer.state_dict(),
                    "rng_state": run.generator.get_state(), "steps": steps,
                    "base_config": run.base, "protocol": extra,
                    "target_order_sha256": metadata["target_order_sha256"],
                    "validation_row_sha256": metadata["validation_row_sha256"]}, temporary)
        restored = create_model(run.base, run.seed).configure_encoder(run.model.update_mode)
        saved = torch.load(temporary, map_location="cpu", weights_only=True)
        restored.load_state_dict(saved["state"])
        scored, verified = evaluate_reload(restored)
        np.testing.assert_array_equal(prediction, verified)
        assert abs(final["macro_f1"] - scored["macro_f1"]) < 1e-12
        temporary.replace(checkpoint)
        metadata["checkpoint"] = checkpoint.relative_to(ROOT).as_posix()
    else:
        metadata["checkpoint"] = "models/stage06_cnn_lstm_pilot.pt"
    if imported is not None:
        metadata["peak_sampled_rss_bytes"] = extra["original_peak_sampled_rss_bytes"]
    else:
        metadata["peak_sampled_rss_bytes"] = run.memory.peak
    metadata["checkpoint_sha256"] = sha256(ROOT / metadata["checkpoint"])
    metadata["checkpoint_reload_verified"] = True
    history.to_csv(directory / "history.csv", index=False)
    pd.DataFrame({"subject": val.subjects, "recording": val.recordings, "epoch_index": val.epoch_indices,
                  "label_id": val.labels, "prediction_id": prediction}).to_csv(
                      directory / "validation_predictions.csv", index=False)
    save_json(directory / "evaluation.json", metadata)
    print(f"{run_id}: {steps} steps, Macro-F1 {final['macro_f1']:.4f}", flush=True)


def reuse_pilot(run, source, val, initial, predictor, provenance):
    """Reuse only when checkpoints, data, recipe, metrics and predictions agree."""
    old = ROOT / "experiments/cnn_lstm_stage06"
    result = read(old / "evaluation.json")
    checkpoint = torch.load(ROOT / "models/stage06_cnn_lstm_pilot.pt", weights_only=True, map_location="cpu")
    history = pd.read_csv(old / "history.csv")
    assert run.seed == 20261210 and run.context == 5 and result["config"] == run.base
    assert checkpoint["config"] == run.base and result["steps"] == checkpoint["step"] == len(history) == 2000
    for key, value in provenance.items():
        assert result["provenance"][key] == checkpoint["provenance"][key] == value
    assert checkpoint["provenance"]["normalization"] == val.parameters
    assert result["test_examples"] == 0 and result["initial"]["confusion"] == initial["confusion"]
    restored = create_model(run.base, run.seed)
    restored.load_state_dict(checkpoint["state"])
    assert all(torch.equal(t, source[f"features.{key}"]) for key, t in restored.encoder.state_dict().items())
    final, prediction = predictor(restored)
    archived = pd.read_csv(old / "validation_predictions.csv")
    for key, values in (("subject", val.subjects), ("recording", val.recordings), ("epoch_index", val.epoch_indices),
                        ("label_id", val.labels), ("prediction_id", prediction)):
        np.testing.assert_array_equal(archived[key], values)
    assert final["confusion"] == result["final"]["confusion"]
    run.optimizer_seconds = result["optimizer_seconds"]
    return final, prediction, history, result


def run_paired(cfg, base, train, val, source, provenance):
    memory = Memory()
    canonical = create_model(base, base["seed"], source)
    t = perf_counter()
    train_cache = FeatureCache(canonical, train, base["encode_batch_size"], memory.sample)
    train_cache_seconds = perf_counter() - t
    t = perf_counter()
    val_cache = FeatureCache(canonical, val, base["encode_batch_size"], memory.sample)
    val_cache_seconds = perf_counter() - t
    old = ROOT / "experiments/cnn_lstm_stage06"
    pilot_available = all(path.is_file() for path in (
        old / "evaluation.json", old / "history.csv", old / "validation_predictions.csv",
        ROOT / "models/stage06_cnn_lstm_pilot.pt",
    ))
    for seed in cfg["paired_seeds"]:
        for run_id, context in (("E04-A", 1), ("E04-B", 5)):
            name = f"{run_id}_s{seed}"
            if (paths(name)[0] / "evaluation.json").is_file():
                continue
            model = create_model(base, seed, source)
            model.encoder = canonical.encoder
            run = Run(model, base, seed, train, memory, cache=train_cache, context=context)

            def predict(candidate):
                val_cache.verify()
                if candidate.encoder is not val_cache.encoder:
                    assert all(torch.equal(candidate.encoder.state_dict()[key], value)
                               for key, value in val_cache.encoder.state_dict().items())
                return evaluate(candidate, val, lambda ix: cached_batch(val_cache, ix, context),
                                base["encode_batch_size"], memory)

            initial, _ = predict(model)
            extra = {"encoder_mode": "frozen", "cache_shared": True, "train_cache_seconds": train_cache_seconds,
                     "validation_cache_seconds": val_cache_seconds, "cnn_sha256": provenance["cnn_sha256"],
                     "reused_pilot": False}
            history = None
            if pilot_available and seed == base["seed"] and context == 5 and cfg["paired_steps"] == 2000:
                final, pred, history, original = reuse_pilot(run, source, val, initial, predict, provenance)
                extra.update(reused_pilot=True, original_peak_sampled_rss_bytes=original["peak_sampled_rss_bytes"],
                             train_cache_seconds=original["train_encode_seconds"],
                             validation_cache_seconds=original["val_encode_seconds"])
                final["seconds"] = original["final"]["head_seconds"]
                initial["seconds"] = original["initial"]["head_seconds"]
            else:
                run.advance(cfg["paired_steps"])
                final, pred = predict(model)
            save_run(name, run, initial, final, pred, val, predict, extra, imported=history)
    for seed in cfg["paired_seeds"]:
        a, b = [read(paths(f"E04-{arm}_s{seed}")[0] / "evaluation.json") for arm in ("A", "B")]
        for field in ("initial_state_sha256", "target_order_sha256", "fit_row_sha256",
                      "validation_row_sha256", "steps", "cnn_sha256"):
            assert a[field] == b[field], (seed, field)


def run_adaptation(cfg, base, train, val, provenance):
    seed = cfg["adaptation_seed"]
    paired_record = read(paths(f"E04-B_s{seed}")[0] / "evaluation.json")
    pending, shared_budget = [], cfg["adaptation_max_steps"]
    for name, mode in (("E05", "partial"), ("E06", "full")):
        if (paths(name)[0] / "evaluation.json").is_file():
            raise FileExistsError("Adaptasyon çıktıları mevcut; bunları arşivlemeden tekrar çalıştırmayın.")
        memory = Memory()
        model = create_model(base, seed).configure_encoder(mode)
        if name == "E05":
            saved = torch.load(ROOT / paired_record["checkpoint"], weights_only=True, map_location="cpu")
            model.load_state_dict(saved["state"])

        def predict(candidate, memory=memory):
            return evaluate_adaptation(candidate, val, cfg["raw_evaluation_batch_size"], memory)

        initial, _ = predict(model)
        # Evaluation consumes no dropout RNG. Both pilot schedules use the same target permutation.
        run = Run(model, base, seed, train, memory, encoder_lr=(
            cfg["encoder_learning_rate"] if name == "E05" else base["learning_rate"]))
        run.advance(base["benchmark_steps"])
        bench_seconds = run.optimizer_seconds
        bench_rss = memory.peak
        print(f"{name} benchmark: {bench_seconds:.2f}s, sampled peak {bench_rss/2**30:.2f} GiB", flush=True)
        if bench_rss > base["memory_budget_gib"] * 2**30:
            shared_budget = base["benchmark_steps"]
        shared_budget = min(shared_budget, max(base["benchmark_steps"], int(
            .85 * cfg["adaptation_seconds_per_run"] * base["benchmark_steps"] / bench_seconds)))
        pending.append((name, mode, run, initial, predict, bench_seconds, bench_rss))
    for name, mode, run, initial, predict, bench_seconds, bench_rss in pending:
        run.advance(shared_budget)
        final, pred = predict(run.model)
        extra = {"encoder_mode": mode, "uses_feature_cache": False, "benchmark_steps": base["benchmark_steps"],
                 "benchmark_seconds": bench_seconds, "benchmark_phase_peak_rss_bytes": bench_rss,
                 "shared_step_budget": shared_budget,
                 "encoder_learning_rate": cfg["encoder_learning_rate"] if name == "E05" else base["learning_rate"],
                 "adaptation_source": paired_record["checkpoint"] if name == "E05" else None,
                 "adaptation_source_sha256": paired_record["checkpoint_sha256"] if name == "E05" else None,
                 "cnn_sha256": provenance["cnn_sha256"] if name == "E05" else None}
        save_run(name, run, initial, final, pred, val, predict, extra)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("paired", "adaptation"))
    phase = parser.parse_args().phase
    cfg = read(ROOT / "configs/cnn_lstm_stage06_1.json")
    base = read(ROOT / cfg["base_config"])
    torch.set_num_threads(base["cpu_threads"])
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    datasets = [EpochDataset(role=role, scenario=base["scenario"], channels=(base["channel"],),
                             sequence_length=base["sequence_length"]) for role in ("train", "validation")]
    train, val = datasets
    roles = read(ROOT / "data/splits/final_subjects.json")["roles"]
    assert [len(roles[k]) for k in ("train", "validation", "test")] == [54, 12, 12]
    assert len(set().union(*map(set, roles.values()))) == 78
    assert set(train.subjects) == set(roles["train"]) and set(val.subjects) == set(roles["validation"])
    assert len(train.indices) == 133309 and len(val.indices) == 65082 and train.parameters == val.parameters
    checkpoint = ROOT / base["cnn_checkpoint"]
    cnn = torch.load(checkpoint, weights_only=True, map_location="cpu")
    metadata = ROOT / "data/processed/epochs.csv"
    signal = ROOT / "data/processed/eeg.npy"
    provenance = {"cnn_sha256": sha256(checkpoint), "metadata_sha256": sha256(metadata),
                  "fit_row_sha256": fingerprint(train.indices), "validation_row_sha256": fingerprint(val.indices),
                  "signal_store_bytes": int(train.signal.nbytes), "signal_store_mtime_ns": signal.stat().st_mtime_ns}
    assert cnn["fit_row_sha256"] == provenance["fit_row_sha256"] == train.parameters["row_sha256"]
    if phase == "paired":
        run_paired(cfg, base, train, val, cnn["model_state"], provenance)
    else:
        run_adaptation(cfg, base, train, val, provenance)


if __name__ == "__main__":
    main()
