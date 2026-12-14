from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src/training"), str(ROOT / "src/evaluation"), str(ROOT / "src/data_processing")]
from train_cnn_lstm_cv_rep import CONFIG, folds, read
import train_baseline_cv_rep as baseline
import shap_bands_cv_rep as shap_bands
import train_hparam_sweep_rep as sweep


class CrossValidationSplitTests(unittest.TestCase):
    def test_folds_are_disjoint_and_cover_all_78_subjects(self):
        parts = folds(read(CONFIG))
        self.assertEqual(len(parts), 4)
        flat = [s for p in parts for s in p]
        self.assertEqual(len(flat), 78)
        self.assertEqual(len(set(flat)), 78)
        self.assertTrue(all(19 <= len(p) <= 20 for p in parts))

    def test_folds_are_deterministic(self):
        cfg = read(CONFIG)
        self.assertEqual(folds(cfg), folds(cfg))


class BaselineFeatureTests(unittest.TestCase):
    def test_feature_shape_and_names(self):
        x = np.random.default_rng(0).normal(0, 20, (3, 3000))
        self.assertEqual(baseline.epoch_features(x).shape, (3, 20))
        self.assertEqual(len(baseline.feature_names()), 20 * baseline.CONTEXT)

    def test_alpha_sine_puts_power_in_alpha_band(self):
        t = np.arange(3000) / 100
        f = baseline.epoch_features(np.sin(2 * np.pi * 10 * t)[None] * 30)
        relative = f[0, 6:12]
        self.assertEqual(int(np.argmax(relative)), list(baseline.BANDS).index("alpha"))

    def test_context_is_causal_and_resets_at_gaps(self):
        frame = pd.DataFrame({"recording": ["A"] * 4 + ["B"] * 2, "epoch_index": [0, 1, 2, 4, 0, 1],
                              "signal_valid": [True, True, True, True, True, True]})
        feats = np.arange(6, dtype=np.float32)[:, None] + 1
        out = baseline.with_context(frame, feats)
        self.assertEqual(out.shape, (6, baseline.CONTEXT))
        np.testing.assert_array_equal(out[2, :3], [3, 2, 1])  # own, t-1, t-2
        self.assertEqual(out[3, 1], 0)  # epoch 4 follows a gap after epoch 2
        self.assertEqual(out[4, 1], 0)  # night B never borrows from night A


class ShapleyTests(unittest.TestCase):
    def test_additive_game_returns_the_weights(self):
        masks = shap_bands.coalitions(6)
        w = np.array([0.5, -1.0, 2.0, 0.0, 3.0, -0.25])
        values = np.stack([(masks * w).sum(1), (masks * -w).sum(1)], 1)
        phi = shap_bands.shapley(values, masks)
        np.testing.assert_allclose(phi[:, 0], w)
        np.testing.assert_allclose(phi[:, 1], -w)

    def test_efficiency_for_a_nonlinear_game(self):
        masks = shap_bands.coalitions(6)
        values = np.prod(masks + 1.0, axis=1, keepdims=True) ** 0.5
        phi = shap_bands.shapley(values, masks)
        self.assertAlmostEqual(phi.sum(), values[-1, 0] - values[0, 0])

    def test_bands_partition_the_spectrum_without_overlap(self):
        edges = sorted(shap_bands.BANDS.values())
        for (lo1, hi1), (lo2, _) in zip(edges, edges[1:]):
            self.assertEqual(hi1, lo2)


class SweepTests(unittest.TestCase):
    def test_each_arm_changes_at_most_one_factor(self):
        for arm, overrides in sweep.ARMS.items():
            self.assertLessEqual(len(overrides), 1, arm)
            self.assertTrue(set(overrides) <= {"learning_rate", "hidden_size", "dropout"})


if __name__ == "__main__":
    unittest.main()
