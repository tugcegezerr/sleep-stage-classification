"""Leakage and interruption regression for the stage 06.6 causal datasets."""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src/training"))
import train_cnn_lstm_stage06_6 as s


class ContextTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(s.CFG["cpu_threads"])
        torch.use_deterministic_algorithms(True)
        cls.train,cls.val,cls.audit=s.datasets()
        cls.seed=s.CFG["seeds"][0]
        cls.item,cls.ck=s.source(cls.seed,cls.train,cls.val)

    def test_train_only_scale(self):
        print("Training statistics",s.check_scale(self.train))

    def test_all_targets_masks_and_orders(self):
        for data in (self.train,self.val):
            five,ten=(s.view(data,n) for n in (5,10))
            for key in ("indices","subjects","recordings","epoch_indices","labels"):
                np.testing.assert_array_equal(getattr(five,key),getattr(ten,key))
            ids=np.arange(len(data.indices))
            a,m=five.context_rows(ids)
            b,n=ten.context_rows(ids)
            np.testing.assert_array_equal(a,b[:,-5:])
            np.testing.assert_array_equal(m,n[:,-5:])
            for seed in s.CFG["seeds"]:
                for e in range(5):
                    p=s.order(five,seed,e)
                    np.testing.assert_array_equal(np.sort(p),ids)
                    np.testing.assert_array_equal(five.indices[p],ten.indices[s.order(ten,seed,e)])

    def test_boundaries_and_padding(self):
        model,_=s.initialize(self.seed,self.ck)
        for data in (self.train,self.val):
            for length in (5,10):
                sample=s.view(data,length)
                s.check_padding(model,sample,32)
                for keys in (data.subjects,data.recordings):
                    changed=np.flatnonzero(keys[1:]!=keys[:-1])+1
                    self.assertGreater(len(changed),0)
                    rows,mask=sample.context_rows(changed)
                    self.assertTrue((rows >= (data.indices[changed]-data.epoch_indices[changed])[:,None]).all())
                    self.assertTrue((rows<=data.indices[changed,None]).all())
                starts=np.flatnonzero(data.epoch_indices==0)
                self.assertGreater(len(starts),0)
                rows,mask=sample.context_rows(starts)
                self.assertTrue((mask.sum(1)==1).all())
                self.assertTrue(mask[:,-1].all())
                rows,mask=sample.context_rows(np.flatnonzero(data.available==1))
                self.assertFalse(mask[:,:-1].any())

    def test_real_batch_interruption_and_best_last(self):
        def load(folder,label):
            return torch.load(folder/(label+".pt"),map_location="cpu",weights_only=True)
        for length in (5,10):
            with self.subTest(length=length),tempfile.TemporaryDirectory() as tmp:
                # Same training path, 2 batches per mini epoch, tiny validation slice.
                train=s.subset(s.view(self.train,length),np.linspace(0,len(self.train.indices)-1,61,dtype=int))
                val=s.subset(s.view(self.val,length),slice(0,48))
                direct,paused=Path(tmp)/"direct",Path(tmp)/"paused"
                args=(self.seed,train,val,self.item,self.ck)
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
                    s.update(m,opt,train,p[first:first+s.SIZE])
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
                print("context",length,"resume from 3/4, best",best["extra_epoch"],"last",last["extra_epoch"])

