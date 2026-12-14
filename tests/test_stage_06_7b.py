"""Leakage and interruption regression for the stage 06.7-B loss comparison."""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src/training"))
import train_cnn_lstm_stage06_7b as s


class ContextTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(s.CFG["cpu_threads"])
        torch.use_deterministic_algorithms(True)
        cls.train,cls.val,cls.audit=s.datasets()
        cls.seed=s.CFG["seeds"][0]
        cls.item,cls.ck=s.source(cls.seed)

    def test_train_only_scale(self):
        print("Training statistics",s.base.check_scale(self.train))

    def test_pair(self):
        s.compare(self.audit)

    def test_gamma_zero_parameter_gradients(self):
        model,opt=s.initialize(self.seed,self.ck)
        self.assertFalse(opt.state)
        for group in opt.param_groups:
            self.assertEqual((group["lr"],group["weight_decay"],group["betas"],group["eps"]),
                             (0.001,0.0001,(0.9,0.999),1e-8))
        ids=s.order(self.train,self.seed,0)[:s.SIZE]
        x,mask,y=s.raw_batch(self.train,ids)
        logits=model.train()(x,mask)
        ce=torch.nn.functional.cross_entropy(logits,y)
        zero=s.focal_loss(logits,y,gamma=0)
        torch.testing.assert_close(ce,zero,atol=1e-6,rtol=1e-6)
        left=torch.autograd.grad(ce,tuple(model.parameters()),retain_graph=True)
        right=torch.autograd.grad(zero,tuple(model.parameters()))
        torch.testing.assert_close(left,right,atol=1e-6,rtol=1e-6)
        print("Max parameter gradient error",max((a-b).abs().max().item() for a,b in zip(left,right)))

    def test_split(self):
        self.assertEqual((len(self.train.indices), len(self.val.indices)), (133309,65082))
        self.assertFalse(set(self.train.subjects)&set(self.val.subjects))

    def test_real_batch_interruption_and_best_last(self):
        def load(folder,label):
            return torch.load(folder/(label+".pt"),map_location="cpu",weights_only=True)
        for arm in ('ce','focal'):
            with self.subTest(arm=arm),tempfile.TemporaryDirectory() as tmp:
                # Same training path, 2 batches per mini epoch, tiny validation slice.
                train=s.base.subset(self.train,np.linspace(0,len(self.train.indices)-1,61,dtype=int))
                val=s.base.subset(self.val,slice(0,48))
                direct,paused=Path(tmp)/"direct",Path(tmp)/"paused"
                args=(self.seed,train,val,self.item,self.ck,arm)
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
                    s.update(m,opt,train,p[first:first+s.SIZE],arm)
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
