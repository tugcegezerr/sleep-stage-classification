import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src/training"), str(ROOT / "src/data_processing")]
import epoch_dataset
from cnn_lstm import SleepCNNLSTM
from pilot_cnn import PilotCNN
from train_cnn_lstm_pilot import FeatureCache


class Stage06Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def datasets(self, root):
        (root / "configs").mkdir()
        params = {"mean": [2.0, 0.0], "std": [2.0, 1.0], "certified_after_quality_gate": True}
        (root / "configs/stage03_training_statistics.json").write_text(
            json.dumps({"runs": {"final": {"wake30": params}}}), encoding="utf-8")
        signal = np.broadcast_to(np.arange(12, dtype=np.float32)[:, None, None], (12, 2, 3000))
        np.save(root / "eeg.npy", signal)
        pd.DataFrame({
            "final_role": ["train"] * 7 + ["validation"] * 4 + ["test"],
            "subject": ["A"] * 6 + ["B"] + ["C"] * 4 + ["D"],
            "recording": ["a"] * 5 + ["b"] * 2 + ["c"] * 5,
            "epoch_index": [0, 1, 2, 4, 5, 0, 1, 0, 1, 2, 3, 4],
            "valid": [True] * 8 + [False, True, True, True],
            "signal_valid": [True] * 10 + [False, True],
            "wake30_eligible": [True, False] + [True] * 10,
            "label_id": [0, 0, 1, 2, 3, 4, 0, 1, -1, 2, 3, 4],
        }).assign(valid=lambda frame: frame.valid & frame.signal_valid).to_csv(root / "epochs.csv", index=False)
        with patch.multiple(epoch_dataset, ROOT=root, STORE=root):
            return [epoch_dataset.EpochDataset(role=role, scenario="wake30", sequence_length=5)
                    for role in ("train", "validation")]

    def test_boundaries_targets_padding_and_normalization(self):
        with tempfile.TemporaryDirectory() as directory:
            train, val = self.datasets(Path(directory))
            np.testing.assert_array_equal(train.indices, [0, 2, 3, 4, 5, 6])
            np.testing.assert_array_equal(train.available, [1, 1, 1, 2, 1, 1])
            np.testing.assert_array_equal(val.indices, [7, 9])
            np.testing.assert_array_equal(val.available, [1, 3])
            self.assertTrue(set(train.subjects).isdisjoint(val.subjects))
            rows, mask = val.context_rows([1])
            np.testing.assert_array_equal(rows[mask], [7, 8, 9])
            x, y, mask = val.batch([1])
            self.assertEqual(x.shape, (1, 5, 3000, 1))
            np.testing.assert_array_equal(y, [2])
            np.testing.assert_array_equal(x[0, :, 0, 0], [0, 0, 2.5, 3, 3.5])
            np.testing.assert_array_equal(mask, [[False, False, True, True, True]])
            del train, val

    def test_frozen_encoder_gradients_padding_and_checkpoint(self):
        torch.manual_seed(20261210)
        model = SleepCNNLSTM(PilotCNN()).train()
        x = torch.randn(2, 5, 1, 3000)
        mask = torch.tensor([[False, False, True, True, True], [True] * 5])
        running_mean = model.encoder[1].running_mean.clone()
        logits = model(x, mask)
        self.assertEqual(logits.shape, (2, 5))
        loss = nn.functional.cross_entropy(logits, torch.tensor([1, 4]))
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(all(p.grad is None for p in model.encoder.parameters()))
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.lstm.parameters()))
        torch.testing.assert_close(running_mean, model.encoder[1].running_mean)
        model.eval()
        with tempfile.TemporaryDirectory() as directory, torch.no_grad():
            checkpoint = Path(directory) / "model.pt"
            expected = model(x, mask)
            x[~mask] = 999
            torch.testing.assert_close(model(x, mask), expected)
            torch.save(model.state_dict(), checkpoint)
            restored = SleepCNNLSTM(PilotCNN()).eval()
            restored.load_state_dict(torch.load(checkpoint, weights_only=True))
            torch.testing.assert_close(restored(x, mask), expected, atol=0, rtol=0)

    def test_cache_alignment_and_staleness(self):
        with tempfile.TemporaryDirectory() as directory:
            train, val = self.datasets(Path(directory))
            model = SleepCNNLSTM(PilotCNN()).eval()
            cache = FeatureCache(model, val, 2, lambda: None)
            x, y, mask = val.batch([0, 1])
            features, cached_mask, cached_y = cache.batch([0, 1])
            torch.testing.assert_close(model(torch.from_numpy(x.swapaxes(-1, -2)), torch.from_numpy(mask)),
                                       model.classify(features, cached_mask))
            np.testing.assert_array_equal(cached_y, y)
            cache.verify()
            with torch.no_grad():
                next(model.encoder.parameters()).add_(1)
            with self.assertRaises(ValueError):
                cache.verify()
            del cache, train, val
