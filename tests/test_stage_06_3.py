from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/training"))
from train_cnn_lstm_stage06_2 import CONFIG, read
from train_cnn_lstm_stage06_3 import make_config


class MultiSeedProtocolTests(unittest.TestCase):
    def test_new_arms_keep_budget_and_do_not_mutate_parent(self):
        original = read(CONFIG)
        e04 = make_config(original, "E04-B", 20261211)
        e06 = make_config(original, "E06", 20261212)
        for config in (e04, e06):
            for key in ("max_epochs", "patience", "base_config", "evaluation_batch_size"):
                self.assertEqual(config[key], original[key])
        self.assertEqual(original, read(CONFIG))
        self.assertEqual(e04["arms"]["E04-B"]["policy"], "restart")
        self.assertIn("20261211", e04["arms"]["E04-B"]["source"])
        self.assertEqual(e06["arms"]["E06"], {"mode": "full", "policy": "scratch"})
