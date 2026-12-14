"""Leakage and interruption regression for the stage 06.7-A loss comparison."""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src/training"))
import train_cnn_lstm_stage06_7a as s


class ContextTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(s.CFG["cpu_threads"])
        torch.use_deterministic_algorithms(True)
        cls.train,cls.val,cls.audit,cls.w=s.datasets()
        cls.seed=s.CFG["seeds"][0]
        cls.item,cls.ck=s.source(cls.seed)

    def test_train_only_scale(self):
        print("Training statistics",s.base.check_scale(self.train))

    def test_pair(self):
        s.compare(self.audit)

    def test_weights(self):
        counts=np.bincount(self.train.labels)
        np.testing.assert_allclose(self.w.numpy()*counts,133309/5,rtol=1e-6)
        self.assertFalse(set(self.train.subjects)&set(self.val.subjects))

    def test_real_batch_interruption_and_best_last(self):
        def load(folder,label):
            return torch.load(folder/(label+".pt"),map_location="cpu",weights_only=True)
        for arm in ('ce','weighted'):
            with self.subTest(arm=arm),tempfile.TemporaryDirectory() as tmp:
                # Same training path, 2 batches per mini epoch, tiny validation slice.
                train=s.base.subset(self.train,np.linspace(0,len(self.train.indices)-1,61,dtype=int))
                val=s.base.subset(self.val,slice(0,48))
                direct,paused=Path(tmp)/"direct",Path(tmp)/"paused"
                args=(self.seed,train,val,self.item,self.ck,arm,self.w)
                s.fit(direct,*args,mini=True)
                with self.assertRaises(InterruptedError):
                    s.fit(paused,*args,mini=True,interrupt_at=3)
                mid=load(paused,"resume")
                self.assertEqual([mid["progress"][k] for k in ("step","epoch","batch")],[3,1,1])
                self.assertTrue(all(int(v["step"])==3 for v in mid["optimizer"]["state"].values()))
                # Independently replay exactly three updates from the seed source.
                m,opt=s.initialize(self.seed,self.ck)
                for i in range(3):
                    p=s.order(train,self.seed,i//2)
                    first=(i%2)*s.SIZE
                    s.update(m,opt,train,p[first:first+s.SIZE],self.w if arm=='weighted' else None)
                torch.testing.assert_close(m.state_dict(),mid["state"],rtol=0,atol=0)
                torch.testing.assert_close(opt.state_dict(),mid["optimizer"],rtol=0,atol=0)
                self.assertTrue(torch.equal(torch.get_rng_state(),mid["rng"]))
                result=s.fit(paused,*args,mini=True)
                a,b=load(direct,"resume"),load(paused,"resume")
                for key in ("state","optimizer","rng"):
                    torch.testing.assert_close(a[key],b[key],rtol=0,atol=0)
                for key in ("step","batch","epoch","best","best_epoch","stale"):
                    self.assertEqual(a["progress"][key],b["progress"][key])
                best,last=load(paused,"best"),load(paused,"last")
                self.assertLess(best["extra_epoch"],last["extra_epoch"])
                self.assertTrue(any(not torch.equal(v,best["state"][k]) for k,v in last["state"].items()))
                torch.testing.assert_close(last["state"],b["state"],rtol=0,atol=0)
                self.assertEqual(result["step"],4)
                self.assertTrue(all(int(v["step"])==4 for v in b["optimizer"]["state"].values()))
                self.assertTrue(np.array_equal(np.load(direct/"validation_best.npy"),np.load(paused/"validation_best.npy")))
                print("arm",arm,"resume from 3/4, best",best["extra_epoch"],"last",last["extra_epoch"])
