"""Bellek eşlemeli uyku epoch ve nedensel dizi yükleyicisi."""
import json

import numpy as np
import pandas as pd

from prepare_dataset import CHANNELS, ROOT, STORE


def standardize(data, parameters, channel_indices):
    """Son iki eksen kanal ve örnektir. Canlı PSG blokları ile ortak dönüşüm."""
    mean = np.asarray(parameters["mean"], dtype=np.float32)[list(channel_indices), None]
    std = np.asarray(parameters["std"], dtype=np.float32)[list(channel_indices), None]
    if not np.isfinite(std).all() or (std <= 0).any():
        raise ValueError("Geçersiz eğitim ölçeği.")
    return (data-mean)/std


class EpochDataset:
    def __init__(self, pool="final", role="train", scenario="full", channels=CHANNELS[:1],
                 sequence_length=1):
        if role not in ("train", "validation", "test") or (pool == "pilot" and role == "test"):
            raise ValueError("Geçersiz katılımcı rolü.")
        if not isinstance(sequence_length, int) or sequence_length < 1:
            raise ValueError("Dizi uzunluğu pozitif bir tamsayı olmalı.")
        if not channels or len(set(channels)) != len(channels):
            raise ValueError("Kanal seçimi boş veya tekrarlı.")
        self.channel_indices = tuple(CHANNELS.index(name) for name in channels)
        self.sequence_length = sequence_length
        configs = json.loads((ROOT / "configs/stage03_training_statistics.json").read_text())
        self.parameters = configs["runs"][pool][scenario]
        if not self.parameters.get("certified_after_quality_gate"):
            raise RuntimeError("Kalite kapısı sonrası eğitim istatistikleri henüz onaylanmadı.")
        self.signal = np.load(STORE / "eeg.npy", mmap_mode="r", allow_pickle=False)
        frame = pd.read_csv(STORE / "epochs.csv")
        selected = frame.valid & frame[f"{pool}_role"].eq(role)
        if role == "train" and scenario == "wake30":
            selected &= frame.wake30_eligible
        # In evaluation, build context from signal quality alone. Expert M/? affect
        # target eligibility only, so inference cannot infer the reference labels.
        context = selected if role == "train" else frame.signal_valid & frame[f"{pool}_role"].eq(role)
        positions = frame.index[context].to_numpy()
        nights = frame.recording.to_numpy()
        people = frame.subject.to_numpy()
        epochs = frame.epoch_index.to_numpy()
        boundaries = np.r_[True, (np.diff(positions) != 1) |
                           (nights[positions[1:]] != nights[positions[:-1]]) |
                           (people[positions[1:]] != people[positions[:-1]]) |
                           (np.diff(epochs[positions]) != 1)]
        self.indices = frame.index[selected].to_numpy()
        self.labels = frame.label_id.to_numpy(dtype=np.int64)[self.indices]
        position_in_context = np.searchsorted(positions, self.indices)
        starts = np.maximum.accumulate(np.where(boundaries, np.arange(len(positions)), 0))
        self.available = position_in_context - starts[position_in_context] + 1
        self.recordings = nights[self.indices]
        self.subjects = people[self.indices]
        self.epoch_indices = epochs[self.indices]

    def context_rows(self, positions):
        positions = np.asarray(positions, dtype=np.int64)
        if positions.ndim != 1 or (positions < 0).any() or (positions >= len(self.indices)).any():
            raise IndexError("Batch indeksleri aralık dışında.")
        offsets = np.arange(self.sequence_length-1, -1, -1)
        valid = offsets[None, :] < self.available[positions, None]
        return self.indices[positions, None] - np.where(valid, offsets, 0), valid

    def signal_rows(self, rows):
        signal = self.signal[rows[..., None], np.asarray(self.channel_indices), :]
        return standardize(signal, self.parameters, self.channel_indices)

    def batch(self, positions):
        """Dönüş (x, y, context_mask). İlk kısa diziler sol taraftan maskeli."""
        rows, valid = self.context_rows(positions)
        signal = self.signal_rows(rows)
        signal[~valid] = 0
        signal = signal.swapaxes(-1,-2)
        if self.sequence_length == 1:
            return signal[:,0], self.labels[positions], valid[:,0]
        return signal, self.labels[positions], valid

    def batches(self, batch_size=32, *, seed=None):
        if batch_size <= 0:
            raise ValueError("Batch boyutu pozitif olmalı.")
        order = np.arange(len(self.indices)) if seed is None else np.random.default_rng(seed).permutation(len(self.indices))
        for start in range(0, len(order), batch_size):
            yield self.batch(order[start:start+batch_size])

