"""Tek seed ile E02 CNN–LSTM pilotu. Bağımsız test rolünü yüklemez."""
import hashlib
import json
from time import perf_counter

import numpy as np
import pandas as pd
import psutil
import torch
from torch import nn

from cnn_lstm import SleepCNNLSTM
from train_cnn_experiments import fingerprint
from train_pilot_cnn import CLASSES, ROOT, EpochDataset, PilotCNN, confusion, save_json, scores

OUTPUT = ROOT / "experiments/cnn_lstm_stage06"
MODEL_PATH = ROOT / "models/stage06_cnn_lstm_pilot.pt"
CONFIG = ROOT / "configs/cnn_lstm_stage06.json"


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class FeatureCache:
    """One process, one frozen encoder and one dataset view. No persisted cache."""

    def __init__(self, model, dataset, batch_size, sample_memory):
        if model.encoder.training or any(p.requires_grad for p in model.encoder.parameters()):
            raise ValueError("Önbellek için encoder dondurulmuş ve eval modunda olmalı.")
        self.dataset = dataset
        self.encoder = model.encoder
        self.encoder_versions = self._versions()
        self.parameters = json.dumps(dataset.parameters, sort_keys=True)
        rows, mask = dataset.context_rows(np.arange(len(dataset.indices)))
        self.rows = np.unique(rows[mask])
        self.positions = np.searchsorted(self.rows, rows)
        if not np.array_equal(self.rows[self.positions], rows):
            raise ValueError("Önbellek satır eşleşmesi geçersiz.")
        self.mask = torch.from_numpy(mask)
        self.values = torch.empty((len(self.rows), 48), dtype=torch.float32)
        for offset in range(0, len(self.rows), batch_size):
            subset = self.rows[offset:offset + batch_size]
            features = model.encode(torch.from_numpy(dataset.signal_rows(subset)))
            self.values[offset:offset + len(subset)] = features
            sample_memory()
        if not torch.isfinite(self.values).all():
            raise ValueError("Sonlu olmayan CNN özelliği.")

    def _versions(self):
        return tuple((id(tensor), tensor._version) for tensor in
                     (*self.encoder.parameters(), *self.encoder.buffers()))

    def verify(self):
        if (self.encoder.training or any(p.requires_grad for p in self.encoder.parameters())
                or self.encoder_versions != self._versions()
                or self.parameters != json.dumps(self.dataset.parameters, sort_keys=True)):
            raise ValueError("Önbellek ile encoder veya normalizasyon uyuşmuyor.")

    def batch(self, indices):
        return (self.values[self.positions[indices]], self.mask[indices],
                torch.from_numpy(self.dataset.labels[indices]))


def evaluate(model, cache, batch_size, sample_memory):
    model.eval()
    cache.verify()
    results, losses = [], []
    start = perf_counter()
    with torch.inference_mode():
        for indices in np.array_split(np.arange(len(cache.dataset.indices)),
                                      int(np.ceil(len(cache.dataset.indices) / batch_size))):
            x, mask, y = cache.batch(indices)
            logits = model.classify(x, mask)
            losses.append(float(nn.functional.cross_entropy(logits, y, reduction="sum")))
            results.append(logits.argmax(1).numpy())
            sample_memory()
    elapsed = perf_counter() - start
    pred = np.concatenate(results)
    report = summarize(cache.dataset, pred)
    report.update(loss=sum(losses) / len(pred), head_seconds=elapsed)
    return report, pred


def summarize(dataset, predictions):
    metric = scores(confusion(dataset.labels, predictions))
    metric["participants"] = [
        {"subject": subject, "epochs": int(mask.sum()),
         "macro_f1": scores(confusion(dataset.labels[mask], predictions[mask]))["macro_f1"]}
        for subject in np.unique(dataset.subjects)
        if (mask := (dataset.subjects == subject)).any()
    ]
    return metric


def load_reference(cnn, cache, batch_size):
    dataset = cache.dataset
    path = ROOT / "experiments/cnn_stage05_1/E02_s20261210/validation_predictions_best.csv"
    if not path.is_file():
        cnn.eval()
        with torch.inference_mode():
            predictions = torch.cat([
                cnn.head(cache.values[positions[:, -1]]).argmax(1)
                for positions in np.array_split(cache.positions, int(np.ceil(len(dataset.indices) / batch_size)))
            ]).numpy()
        return summarize(dataset, predictions)
    reference = pd.read_csv(path)
    for key, actual in (("subject", dataset.subjects), ("recording", dataset.recordings),
                        ("epoch_index", dataset.epoch_indices), ("label_id", dataset.labels)):
        np.testing.assert_array_equal(actual, reference[key])
    return summarize(dataset, reference.prediction_id.to_numpy())


def main():
    if MODEL_PATH.exists() or (OUTPUT / "evaluation.json").exists():
        raise FileExistsError("Aşama 06 pilotu mevcut. Ayrı çalışma kopyası kullanın.")
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    if not 100 <= cfg["benchmark_steps"] <= 200 or not cfg["benchmark_steps"] <= cfg["max_steps"] <= 2000:
        raise ValueError("Pilot adım bütçesi geçersiz.")
    torch.set_num_threads(cfg["cpu_threads"])
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    process = psutil.Process()
    peak_rss = 0

    def sample_memory():
        nonlocal peak_rss
        peak_rss = max(peak_rss, process.memory_info().rss)

    started = perf_counter()
    setup = dict(scenario=cfg["scenario"], channels=(cfg["channel"],), sequence_length=cfg["sequence_length"])
    train, val = (EpochDataset(role=role, **setup) for role in ("train", "validation"))
    assert set(train.subjects).isdisjoint(val.subjects)
    assert train.parameters == val.parameters
    assert set(train.subjects) == set(train.parameters["subjects"])
    assert len(train.indices) == 133309 and len(val.indices) == 65082
    checkpoint = ROOT / cfg["cnn_checkpoint"]
    source = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert source["fit_row_sha256"] == train.parameters["row_sha256"] == fingerprint(train.indices)
    assert source["scenario"] == cfg["scenario"] and source["seed"] == cfg["seed"]
    assert source["classes"] == list(CLASSES)
    cnn = PilotCNN()
    cnn.load_state_dict(source["model_state"])
    model = SleepCNNLSTM(cnn, cfg["hidden_size"], cfg["dropout"])
    trainable = [param for param in model.parameters() if param.requires_grad]
    caches = {}
    data_setup_seconds = perf_counter() - started
    for role, dataset in (("train", train), ("validation", val)):
        t = perf_counter()
        cache = FeatureCache(model, dataset, cfg["encode_batch_size"], sample_memory)
        caches[role] = cache, perf_counter() - t
        print(f"{role}: {len(cache.rows)} unique epochs, {caches[role][1]:.2f}s", flush=True)
    train_cache, train_encode_seconds = caches["train"]
    val_cache, val_encode_seconds = caches["validation"]
    reference = load_reference(cnn, val_cache, cfg["encode_batch_size"])
    initial, _ = evaluate(model, val_cache, cfg["encode_batch_size"], sample_memory)
    train_cache.verify()
    optimizer = torch.optim.AdamW(trainable, lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    model.train()
    order = rng.permutation(len(train.indices))
    records = []
    budget = cfg["max_steps"]
    benchmark_seconds = None
    begun = perf_counter()
    for step in range(1, cfg["max_steps"] + 1):
        n = cfg["batch_size"]
        x, mask, y = train_cache.batch(order[(step - 1) * n:step * n])
        optimizer.zero_grad(set_to_none=True)
        loss = nn.functional.cross_entropy(model.classify(x, mask), y)
        loss.backward()
        grad_norm = nn.utils.clip_grad_norm_(trainable, cfg["gradient_clip"], error_if_nonfinite=True)
        optimizer.step()
        if not torch.isfinite(loss):
            raise FloatingPointError("Sonlu olmayan eğitim kaybı.")
        sample_memory()
        records.append({"step": step, "train_loss": float(loss.detach()), "grad_norm": float(grad_norm)})
        if step == cfg["benchmark_steps"]:
            benchmark_seconds = perf_counter() - begun
            budget = min(budget, int(step * cfg["optimizer_budget_seconds"] / benchmark_seconds))
            if peak_rss > cfg["memory_budget_gib"] * 2**30:
                raise MemoryError("Benchmark bellek bütçesini aştı.")
            print(f"Benchmark: {step} steps / {benchmark_seconds:.2f}s; pilot limit={budget}", flush=True)
        if benchmark_seconds is not None and (step >= budget or perf_counter() - begun >= cfg["optimizer_budget_seconds"]):
            break
    optimizer_seconds = perf_counter() - begun
    final, predictions = evaluate(model, val_cache, cfg["encode_batch_size"], sample_memory)

    provenance = {
        "cnn_sha256": sha256(checkpoint), "metadata_sha256": sha256(ROOT / "data/processed/epochs.csv"),
        "fit_row_sha256": fingerprint(train.indices), "validation_row_sha256": fingerprint(val.indices),
        "signal_store_bytes": int(train.signal.nbytes),
        "signal_store_mtime_ns": (ROOT / "data/processed/eeg.npy").stat().st_mtime_ns,
        "normalization": train.parameters,
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    MODEL_PATH.parent.mkdir(exist_ok=True)
    temporary = MODEL_PATH.with_suffix(".tmp")
    torch.save({"state": model.state_dict(), "config": cfg, "provenance": provenance,
                "step": step, "validation_macro_f1": final["macro_f1"]}, temporary)
    restored = SleepCNNLSTM(PilotCNN(), cfg["hidden_size"], cfg["dropout"])
    restored.load_state_dict(torch.load(temporary, weights_only=True, map_location="cpu")["state"])
    restored.eval()
    # Verify the complete checkpoint against the saved predictions and raw-input path.
    with torch.inference_mode():
        x, mask, _ = val_cache.batch(np.arange(32))
        raw, _, _ = val.batch(np.arange(32))
        torch.testing.assert_close(restored(torch.from_numpy(raw.swapaxes(-1, -2)), mask),
                                   restored.classify(x, mask), atol=1e-5, rtol=1e-5)
        reloaded = np.concatenate([
            restored.classify(*val_cache.batch(indices)[:2]).argmax(1).numpy()
            for indices in np.array_split(np.arange(len(val.indices)), 509)
        ])
        np.testing.assert_array_equal(predictions, reloaded)
    temporary.replace(MODEL_PATH)
    pd.DataFrame(records).to_csv(OUTPUT / "history.csv", index=False)
    pd.DataFrame({"subject": val.subjects, "recording": val.recordings, "epoch_index": val.epoch_indices,
                  "label_id": val.labels, "prediction_id": predictions}).to_csv(
        OUTPUT / "validation_predictions.csv", index=False)
    report = {
        "config": cfg, "provenance": provenance, "steps": step,
        "benchmark_steps": cfg["benchmark_steps"], "benchmark_seconds": benchmark_seconds,
        "peak_sampled_rss_bytes": peak_rss, "optimizer_seconds": optimizer_seconds,
        "data_setup_seconds": data_setup_seconds, "train_encode_seconds": train_encode_seconds,
        "val_encode_seconds": val_encode_seconds, "wall_seconds": perf_counter() - started,
        "parameters": sum(p.numel() for p in model.parameters()), "trainable_parameters": sum(p.numel() for p in trainable),
        "validation_examples": len(val.indices), "test_examples": 0,
        "train_context_histogram": np.bincount(np.minimum(train.available, cfg["sequence_length"])).tolist(),
        "validation_context_histogram": np.bincount(np.minimum(val.available, cfg["sequence_length"])).tolist(),
        "initial": initial, "final": final, "cnn_reference": reference, "checkpoint_reload_verified": True,
    }
    save_json(OUTPUT / "evaluation.json", report)
    print(f"Pilot complete: {step} steps, Macro-F1 {initial['macro_f1']:.4f} -> {final['macro_f1']:.4f}", flush=True)


if __name__ == "__main__":
    main()
