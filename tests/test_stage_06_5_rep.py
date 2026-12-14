from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/training"))
from cnn_lstm_multichannel import create_multichannel_model
from train_cnn_lstm_stage06_1 import create_model, read, state_fingerprint
from train_cnn_lstm_stage06_4_rep import build_model, run_paths
from train_cnn_lstm_stage06_5_rep import CONFIG, build_config
from train_pilot_cnn import ROOT

BASE = read(ROOT / "configs/cnn_lstm_stage06.json")


class DualChannelProtocolTests(unittest.TestCase):
    def setUp(self):
        self.cfg = read(CONFIG)
        self.stage = read(ROOT / self.cfg["control_stage"])

    def test_dual_arm_copies_the_control_schedule_and_budget(self):
        for winner in ("C10", "P10"):
            selection = {"stage": self.cfg["control_stage"], "winner": winner, "means": {},
                         "scheduler": self.stage["arms"][winner]["scheduler"]}
            spec = build_config(self.cfg, selection)["arms"]["D2"]
            self.assertEqual(spec["scheduler"], self.stage["arms"][winner]["scheduler"])
            self.assertEqual((spec["mode"], spec["policy"]), ("full", "scratch"))
            self.assertEqual(spec["channels"], ["EEG Fpz-Cz", "EEG Pz-Oz"])
        for key in ("seeds", "max_epochs", "patience", "base_config", "evaluation_batch_size"):
            self.assertEqual(self.cfg[key], self.stage[key])

    def test_outputs_do_not_overlap_stage_06_4(self):
        self.assertNotEqual(run_paths("D2", 20261210, self.cfg)[1], run_paths("C10", 20261210, self.stage)[1])
        self.assertIn("stage06_5_rep", run_paths("D2", 20261210, self.cfg)[2].name)

    def test_single_channel_model_is_unchanged(self):
        spec = {"mode": "full"}
        self.assertEqual(state_fingerprint(build_model(BASE, 20261210, spec)),
                         state_fingerprint(create_model(BASE, 20261210).configure_encoder("full")))

    def test_dual_model_reads_two_channels(self):
        model = create_multichannel_model(BASE, 20261210, 2).configure_encoder("full")
        x, mask = torch.randn(3, 5, 2, 3000), torch.ones(3, 5, dtype=torch.bool)
        mask[0, :2] = False
        self.assertEqual(tuple(model(x, mask).shape), (3, 5))
        with self.assertRaises(ValueError):
            model(torch.randn(3, 5, 1, 3000), mask)


if __name__ == "__main__":
    unittest.main()
