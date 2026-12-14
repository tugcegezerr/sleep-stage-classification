from pathlib import Path
from types import SimpleNamespace
import random
import sys
import tempfile
import unittest

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/training"))
from train_cnn_experiments import fingerprint
from train_cnn_lstm_stage06_2 import (atomic_save, epoch_order, restore_training, source_progress,
                                     update_selection)


class ExtendedTrainingTests(unittest.TestCase):
    def test_epoch_permutations_cover_every_target_and_include_tail(self):
        count, seed, batch = 133309, 20261210, 32
        first = epoch_order(count, seed, 0)
        second = epoch_order(count, seed, 1)
        np.testing.assert_array_equal(first, np.random.default_rng(seed).permutation(count))
        np.testing.assert_array_equal(second, epoch_order(count, seed, 1))
        np.testing.assert_array_equal(np.sort(second), np.arange(count))
        self.assertFalse(np.array_equal(first, second))
        self.assertEqual(len(second[4165 * batch:]), 29)

    def test_pilot_resume_requires_exact_prefix_but_restart_resets_it(self):
        seed = 20261210
        dataset = SimpleNamespace(indices=np.arange(80) + 100)
        steps = 4
        order = epoch_order(80, seed, 0)
        source = {"steps": steps, "target_order_sha256": fingerprint(dataset.indices[order[:32]])}
        self.assertEqual(source_progress(source, "continue", dataset, seed, 8), steps)
        self.assertEqual(source_progress({}, "restart", dataset, seed, 8), 0)
        with self.assertRaises(AssertionError):
            source_progress(source, "continue", dataset, seed + 1, 8)

    def test_only_completed_epoch_consumes_patience(self):
        selection = {"best": -1, "best_step": 0, "stale_epochs": 0}
        self.assertTrue(update_selection(selection, .75, 0, False))
        self.assertFalse(update_selection(selection, .74, 250, False))
        self.assertEqual(selection["stale_epochs"], 0)
        for step in (4166, 8332, 12498):
            self.assertFalse(update_selection(selection, .75, step, True))
        self.assertEqual(selection["stale_epochs"], 3)
        self.assertTrue(update_selection(selection, .76, 16664, True))
        self.assertEqual(selection, {"best": .76, "best_step": 16664, "stale_epochs": 0})

    def test_interrupted_dropout_optimizer_scheduler_and_sampler_are_exact(self):
        def setup():
            torch.manual_seed(4)
            random.seed(4)
            model = nn.Sequential(nn.Linear(3, 4), nn.Dropout(.2), nn.Linear(4, 2))
            opt = torch.optim.AdamW(model.parameters(), lr=.01)
            return model, opt, torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1.)

        x = torch.arange(33, dtype=torch.float32).reshape(11, 3) / 40
        order = epoch_order(len(x), 7, 0)

        def advance(model, opt, sched, start, stop):
            for step in range(start, stop):
                ix = order[step * 4:(step + 1) * 4]
                opt.zero_grad(set_to_none=True)
                (model(x[ix]).square().mean() * random.random()).backward()
                opt.step()
                sched.step()

        expected, optim, schedule = setup()
        advance(expected, optim, schedule, 0, 3)
        interrupted, opt, sched = setup()
        advance(interrupted, opt, sched, 0, 1)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "resume.pt"
            atomic_save({"state": interrupted.state_dict(), "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
                         "rng_state": torch.get_rng_state(), "python_rng": random.getstate(), "batch": 1}, path)
            restored, opt, sched = setup()
            state = torch.load(path, weights_only=True)
            restore_training(state, restored, opt, sched)
            advance(restored, opt, sched, state["batch"], 3)
        self.assertEqual(sched.state_dict(), schedule.state_dict())
        for key, value in expected.state_dict().items():
            torch.testing.assert_close(restored.state_dict()[key], value, atol=0, rtol=0)
