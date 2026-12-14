from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/training"))
from train_cnn_lstm_stage06_4_rep import CONFIG, first_reduction, make_scheduler, read


class SchedulerProtocolTests(unittest.TestCase):
    def setUp(self):
        self.cfg = read(CONFIG)
        self.plateau = self.cfg["arms"]["P10"]["scheduler"]

    def test_arms_differ_only_in_scheduler(self):
        c10, p10 = self.cfg["arms"]["C10"], self.cfg["arms"]["P10"]
        self.assertEqual((c10["mode"], c10["policy"]), (p10["mode"], p10["policy"]))
        self.assertEqual((c10["mode"], c10["policy"]), ("full", "scratch"))
        self.assertEqual(self.cfg["max_epochs"], 10)
        self.assertEqual(self.cfg["seeds"], [20261210, 20261211, 20261212])
        self.assertEqual((self.plateau["mode"], self.plateau["factor"], self.plateau["patience"]), ("max", 0.5, 1))

    def test_plateau_waits_for_two_consecutive_bad_epochs(self):
        self.assertEqual(first_reduction([0.70, 0.69, 0.68, 0.71], self.plateau, 1e-3), 3)
        self.assertEqual(first_reduction([0.70, 0.69, 0.72, 0.71, 0.70], self.plateau, 1e-3), 5)
        self.assertIsNone(first_reduction([0.70, 0.71, 0.72, 0.73], self.plateau, 1e-3))

    def test_relative_threshold_counts_tiny_gains_as_bad(self):
        # 0.70 -> 0.70005 is below the 1e-4 relative threshold.
        self.assertEqual(first_reduction([0.70, 0.70005, 0.70006], self.plateau, 1e-3), 3)

    def test_constant_arm_has_no_scheduler_and_plateau_halves(self):
        optimizer = torch.optim.SGD([torch.zeros(1, requires_grad=True)], lr=1e-3)
        self.assertIsNone(make_scheduler(optimizer, self.cfg["arms"]["C10"]["scheduler"]))
        scheduler = make_scheduler(optimizer, self.plateau)
        for score in (0.7, 0.6, 0.6):
            scheduler.step(score)
        self.assertAlmostEqual(optimizer.param_groups[0]["lr"], 5e-4)


if __name__ == "__main__":
    unittest.main()
