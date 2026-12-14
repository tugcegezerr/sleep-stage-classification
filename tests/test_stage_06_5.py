"""Read-only regression checks for completed 06.5 pairs. No model training."""
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src/evaluation"))
from verify_cnn_lstm_stage06_5 import s, OUT, inputs


class ChannelExperiment(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pairs = [(OUT/f"E06_single_s{seed}", OUT/f"E06_dual_s{seed}") for seed in s.CFG["seeds"]]

    def test_sources_unchanged(self):
        self.assertEqual(s.read(OUT/"preflight.json")["inputs"], inputs())

    def test_paired_targets_and_selections(self):
        for a, b in self.pairs:
            x,y = [s.read(p/"config.json") for p in (a,b)]
            self.assertEqual(x | {"arm":"dual"}, y)
            self.assertTrue(np.array_equal(np.load(a/"validation_0.npy"),np.load(b/"validation_0.npy")))
            ea,eb = [s.read(p/"evaluation.json") for p in (a,b)]
            for i,j in zip(ea["history"],eb["history"]):
                self.assertEqual(i["order_hash"], j["order_hash"])
            for folder,e in ((a,ea),(b,eb)):
                history=[e["initial"],*e["history"]]
                self.assertEqual(e["best_epoch"],int(np.argmax([r["macro_f1"] for r in history])))
                pred = np.load(folder/"validation_best.npy")
                self.assertEqual(len(pred),65082)
                self.assertTrue(np.array_equal(pred,np.load(folder/f"validation_{e['best_epoch']}.npy")))

    def test_distinct_best_and_last_resume(self):
        distinct=0
        for pair in self.pairs:
            for folder in pair:
                best,last,resume=[torch.load(folder/(k+".pt"),map_location="cpu",weights_only=True)
                                  for k in ("best","last","resume")]
                if best["extra_epoch"] != last["extra_epoch"]:
                    distinct+=1
                    self.assertTrue(any(not torch.equal(v,best["state"][k]) for k,v in last["state"].items()))
                torch.testing.assert_close(resume["state"],last["state"],atol=0,rtol=0)
                p=resume["progress"]
                self.assertEqual(p["epoch"],last["extra_epoch"])
                self.assertEqual(p["batch"],0)
                self.assertEqual(p["step"],4166*p["epoch"])
                self.assertTrue(all(int(v["step"])==p["step"] for v in resume["optimizer"]["state"].values()))
                audit=s.read(folder/"audit.json")
                self.assertTrue(audit["rng_match"])
                self.assertTrue(all(s.sha256(folder/k)==v for k,v in audit["hashes"].items()))
        self.assertGreater(distinct,0)

