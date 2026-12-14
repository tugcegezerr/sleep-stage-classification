"""Aşama 05.1 veri sızıntısı, başlangıç ağırlığı, standardizasyon, adım bütçesi ve checkpoint testleri."""
import json
from pathlib import Path
import random
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/data_processing"))
sys.path.insert(0, str(ROOT / "src/training"))

from epoch_dataset import EpochDataset, standardize
from train_cnn_experiments import fingerprint
from train_cnn_stage05_1 import init_seeded_model, verify_seed_initial_hashes
from train_pilot_cnn import PilotCNN


class Stage051PreAndInvariantTests(unittest.TestCase):
    def test_initial_weights_match_per_seed_and_differ_across_seeds(self):
        cfg = json.loads((ROOT / "configs/cnn_stage05_1.json").read_text(encoding="utf-8"))
        hashes = verify_seed_initial_hashes(cfg["seeds"])
        self.assertEqual(len(hashes), 3)
        s05_cfg = json.loads((ROOT / "experiments/cnn_stage05/E01/config.json").read_text(encoding="utf-8"))
        self.assertEqual(hashes[20261210], s05_cfg["initial_state_sha256"])

    def test_no_data_leakage_and_standardization(self):
        roles = json.loads((ROOT / "data/splits/final_subjects.json").read_text(encoding="utf-8"))["roles"]
        self.assertEqual([len(roles["train"]), len(roles["validation"]), len(roles["test"])], [54, 12, 12])
        self.assertEqual(len(set().union(*map(set, roles.values()))), 78)

        meta = pd.read_csv(ROOT / "data/processed/epochs.csv", usecols=["subject", "final_role", "valid"])
        tr_full = EpochDataset("final", "train", "full", ("EEG Fpz-Cz",))
        tr_wake = EpochDataset("final", "train", "wake30", ("EEG Fpz-Cz",))
        va_full = EpochDataset("final", "validation", "full", ("EEG Fpz-Cz",))
        va_wake = EpochDataset("final", "validation", "wake30", ("EEG Fpz-Cz",))

        self.assertEqual(len(tr_full.indices), 284502)
        self.assertEqual(len(tr_wake.indices), 133309)
        self.assertEqual(len(va_full.indices), 65082)
        self.assertTrue(np.array_equal(va_full.indices, va_wake.indices))
        self.assertTrue(np.array_equal(va_full.labels, va_wake.labels))

        test_subjects = set(roles["test"])
        for ds in (tr_full, tr_wake, va_full, va_wake):
            subj_set = set(meta.subject.iloc[ds.indices])
            self.assertFalse(subj_set & test_subjects)

        self.assertFalse(np.intersect1d(tr_full.indices, va_full.indices).size)
        self.assertFalse(np.intersect1d(tr_wake.indices, va_wake.indices).size)
        self.assertEqual(tr_full.parameters["row_sha256"], fingerprint(tr_full.indices))
        self.assertEqual(tr_wake.parameters["row_sha256"], fingerprint(tr_wake.indices))
        self.assertNotEqual(tr_full.parameters["mean"], tr_wake.parameters["mean"])
        self.assertNotEqual(tr_full.parameters["std"], tr_wake.parameters["std"])

        x_full, y_full, _ = va_full.batch([0, 1, 2, 3])
        x_wake, y_wake, _ = va_wake.batch([0, 1, 2, 3])
        self.assertTrue(np.array_equal(y_full, y_wake))
        self.assertFalse(np.allclose(x_full, x_wake))

        raw_slice = va_full.signal[va_full.indices[:4]][:, :1, :]
        expected_full = standardize(raw_slice, tr_full.parameters, (0,)).swapaxes(-1, -2)
        np.testing.assert_allclose(x_full, expected_full, rtol=1e-6, atol=1e-6)

    def test_checkpoint_resume_determinism(self):
        prev_det = torch.are_deterministic_algorithms_enabled()
        torch.use_deterministic_algorithms(True)
        try:
            ds = EpochDataset("pilot", "train", "wake30", ("EEG Fpz-Cz",))
            seed = 20261211
            order = np.random.default_rng(seed + 1).permutation(len(ds.indices))

            def run_steps(model, opt, start_step, end_step):
                crit = nn.CrossEntropyLoss()
                model.train(True)
                for s in range(start_step, end_step):
                    x, y, _ = ds.batch(order[s * 8 : (s + 1) * 8])
                    opt.zero_grad(set_to_none=True)
                    loss = crit(model(torch.from_numpy(x)), torch.from_numpy(y))
                    loss.backward()
                    opt.step()

            # Kesintisiz 10 adım
            m_full, _, _ = init_seeded_model(seed)
            o_full = torch.optim.AdamW(m_full.parameters(), lr=0.001, weight_decay=0.0001)
            run_steps(m_full, o_full, 0, 10)

            # 5 adım -> checkpoint -> devam -> 5 adım
            m_res, _, _ = init_seeded_model(seed)
            o_res = torch.optim.AdamW(m_res.parameters(), lr=0.001, weight_decay=0.0001)
            run_steps(m_res, o_res, 0, 5)

            with tempfile.TemporaryDirectory() as tmp:
                ckpt_file = Path(tmp) / "resume.pt"
                torch.save(
                    {
                        "model_state": m_res.state_dict(),
                        "optimizer_state": o_res.state_dict(),
                        "torch_rng_state": torch.get_rng_state(),
                        "py_rng_state": random.getstate(),
                        "np_rng_state": np.random.get_state(),
                    },
                    ckpt_file,
                )
                loaded = torch.load(ckpt_file, map_location="cpu", weights_only=False)

            m_cont = PilotCNN().cpu()
            o_cont = torch.optim.AdamW(m_cont.parameters(), lr=0.001, weight_decay=0.0001)
            m_cont.load_state_dict(loaded["model_state"])
            o_cont.load_state_dict(loaded["optimizer_state"])
            torch.set_rng_state(loaded["torch_rng_state"])
            random.setstate(loaded["py_rng_state"])
            np.random.set_state(loaded["np_rng_state"])
            run_steps(m_cont, o_cont, 5, 10)

            for k in m_full.state_dict():
                torch.testing.assert_close(m_full.state_dict()[k], m_cont.state_dict()[k], rtol=0, atol=0)
        finally:
            torch.use_deterministic_algorithms(prev_det)

    def test_stage05_1_outputs_and_stage05_preserved(self):
        s05_comp = json.loads((ROOT / "experiments/cnn_stage05/comparison.json").read_text(encoding="utf-8"))
        self.assertEqual([m["id"] for m in s05_comp["models"]], ["E01", "E02", "E03"])
        for eid in ("E01", "E02", "E03"):
            self.assertTrue((ROOT / f"models/stage05_{eid}_best.pt").is_file())

        out_dir = ROOT / "experiments/cnn_stage05_1"
        comp_path = out_dir / "comparison.json"
        if not comp_path.is_file():
            self.skipTest("Aşama 05.1 henüz tamamlanmadı.")

        comp = json.loads(comp_path.read_text(encoding="utf-8"))
        self.assertEqual(comp["validation_examples"], 65082)
        self.assertEqual(len(comp["runs"]), 6)

        cfg = json.loads((ROOT / "configs/cnn_stage05_1.json").read_text(encoding="utf-8"))
        expected_steps = list(range(cfg["eval_every_steps"], cfg["total_steps"] + 1, cfg["eval_every_steps"]))

        init_by_seed = {}
        for seed in cfg["seeds"]:
            for cond in cfg["conditions"]:
                rid = f"{cond['id']}_s{seed}"
                ev = json.loads((out_dir / rid / "evaluation.json").read_text(encoding="utf-8"))
                self.assertEqual(ev["total_steps"], 40000)
                self.assertEqual(ev["test_rows_loaded_for_model"], 0)
                self.assertTrue(ev["best_checkpoint_reload_verified"])
                self.assertTrue(ev["last_checkpoint_reload_verified"])
                self.assertTrue((ROOT / f"models/stage05_1_{rid}_best.pt").is_file())
                self.assertTrue((ROOT / f"models/stage05_1_{rid}_last.pt").is_file())

                hist = pd.read_csv(out_dir / rid / "history.csv")
                self.assertEqual(hist["step"].tolist(), expected_steps)
                init_by_seed.setdefault(seed, {})[cond["id"]] = ev["initial_state_sha256"]

        for seed, pair in init_by_seed.items():
            self.assertEqual(pair["E01"], pair["E02"])
        self.assertEqual(len({p["E01"] for p in init_by_seed.values()}), 3)

        for fname in (
            "comparison_runs.csv",
            "comparison_best_vs_last.csv",
            "comparison_conditions.csv",
            "class_metrics.csv",
            "class_metrics_summary.csv",
            "participant_metrics.csv",
            "participant_paired_diffs.csv",
            "learning_curve_summary.csv",
        ):
            self.assertTrue((out_dir / fname).is_file(), f"Eksik çıktı: {fname}")

        figs = list((out_dir / "figures").glob("*.png"))
        self.assertGreaterEqual(len(figs), 10)


if __name__ == "__main__":
    unittest.main()
