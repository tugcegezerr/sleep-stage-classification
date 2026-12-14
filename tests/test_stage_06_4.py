"""Exercise interruption and replay with disposable two-batch epochs only."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/training"))
import train_cnn_lstm_stage06_4 as stage


class ResumeTest(unittest.TestCase):
    def test_interrupted(self):
        torch.set_num_threads(4)
        train, val = stage.datasets()
        seed = stage.CFG["seeds"][0]
        original = stage.start
        update = stage.update

        def tiny_start(*args):
            # Source integrity checked against the complete target lists.
            with patch.object(stage, 'STEPS', 4166):
                model, opt, scheduler, src, source = original(seed, "plateau", train, val)
            src["scores"]["macro_f1"] = -1.0  # force a local best for replay
            return model, opt, scheduler, src, source

        def small(data, n):
            from copy import copy
            subset = copy(data)
            for key in ("indices", "labels", "subjects", "recordings", "available", "epoch_indices"):
                setattr(subset, key, getattr(data, key)[:n])
            return subset

        args = (seed, "plateau", small(train, 61), small(val, 240))
        calls = 0

        def interrupt(*args):
            nonlocal calls
            calls += 1
            if calls == 4:
                raise InterruptedError
            return update(*args)

        with tempfile.TemporaryDirectory() as tmp, patch.object(stage, "start", tiny_start):
            for name in ("direct", "resumed"):
                with patch.object(stage, "OUT", Path(tmp)/name), patch.object(stage, "STEPS", 2), \
                     patch.dict(stage.CFG, extra_epochs=3, save_interval=1):
                    if name == "resumed":
                        with patch.object(stage, "update", interrupt), self.assertRaises(InterruptedError):
                            stage.run_arm(*args)
                    stage.run_arm(*args)
                    with patch.object(stage, "start", side_effect=AssertionError):
                        stage.run_arm(*args)
            def load(name):
                return torch.load(next((Path(tmp)/name).glob("*/resume.pt")), weights_only=True)
            a, b = load("direct"), load("resumed")
            self.assertEqual(a["scheduler"], b["scheduler"])
            self.assertTrue(torch.equal(a["rng"], b["rng"]))
            for key in a["state"]:
                self.assertTrue(torch.equal(a["state"][key], b["state"][key]))

            torch.testing.assert_close(a["optimizer"], b["optimizer"], rtol=0, atol=0)
            for name, checkpoint in (("direct", a), ("resumed", b)):
                folder = next((Path(tmp)/name).iterdir())
                best = torch.load(folder/"best.pt", weights_only=True)
                last = torch.load(folder/"last.pt", weights_only=True)
                self.assertLess(best["epoch"], last["epoch"])
                self.assertEqual(last["epoch"], 5 + checkpoint["progress"]["epoch"])
                self.assertEqual(checkpoint["progress"]["batch"], 0)
                self.assertTrue(any(not torch.equal(v, best["state"][k])
                                    for k, v in last["state"].items()))
                torch.testing.assert_close(checkpoint["state"], last["state"], rtol=0, atol=0)
                self.assertTrue(all(int(v["step"]) == 6 for v in checkpoint["optimizer"]["state"].values()))
