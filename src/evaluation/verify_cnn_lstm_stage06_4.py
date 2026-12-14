"""Audit completed pairs without starting training or opening test signals."""
import argparse
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
import train_cnn_lstm_stage06_4 as s
from train_pilot_cnn import confusion, scores


def verify_end_state(model, src, ck, history, opt, scheduler, train):
    # The only stochastic training layer is head dropout. Epoch permutations
    # use a fresh NumPy generator keyed by seed and absolute epoch.
    assert ck["progress"]["batch"] == 0
    n = len(history)*s.STEPS
    assert len(ck["optimizer"]["state"]) == len(list(model.parameters()))
    assert all(int(x["step"]) == n for x in ck["optimizer"]["state"].values())
    assert ck["scheduler"] == (scheduler.state_dict() if scheduler else None)
    assert ck["optimizer"]["param_groups"] == opt.state_dict()["param_groups"]
    for key, value in ck["state"].items():
        if key.endswith("num_batches_tracked"):
            assert int(value) == int(src["state"][key])+n
    with torch.random.fork_rng(devices=[]):
        dummy = torch.ones(s.SIZE, s.BASE["hidden_size"])
        for _ in history:
            for i in range(0, len(train.indices), s.SIZE):
                model.head[0](dummy[:min(s.SIZE, len(train.indices)-i)])
        assert torch.equal(torch.get_rng_state(), ck["rng"]), "dropout RNG mismatch"


def check_pair(seed, train, val):
    paired = []
    for arm in s.CFG["arms"]:
        folder = s.OUT / f"E06_{arm}_s{seed}"
        e = s.read(folder/"evaluation.json")
        cfg = s.read(folder/"config.json")
        model, opt, scheduler, src, source = s.start(seed, arm, train, val)
        assert cfg["source"] == source and cfg["source_hash"] == s.sha256(s.ROOT/source)
        assert cfg["protocol"] == s.CFG and cfg["normalization"] == train.parameters
        history = e["history"]
        assert 1 <= len(history) <= 5 and e["epoch"] == len(history)
        assert e["wall"] >= e["seconds"] > 0 and 0 < e["peak"] < 8*2**30
        best = src["scores"]["macro_f1"]
        epoch, stale = 5, 0
        changes = []
        for i, row in enumerate(history):
            assert stale < 3 and row["epoch"] == 6+i
            assert row["order_hash"] == s.fingerprint(train.indices[s.order_for(train,seed,i)])
            assert all(g["lr"] == row["lr"] for g in opt.param_groups)
            pred = np.load(folder/f"validation_{6+i}.npy")
            assert pred.shape == (65082,) and np.isfinite([row["loss"],row["train_loss"]]).all()
            metrics = scores(confusion(val.labels, pred))
            assert all(row[k] == v for k,v in metrics.items())
            if scheduler:
                scheduler.step(row["macro_f1"])
            assert all(g["lr"] == row["next_lr"] for g in opt.param_groups)
            if row["lr"] != row["next_lr"]:
                changes.append(str(6+i))
            if row["macro_f1"] > best:
                best, epoch, stale = row["macro_f1"], 6+i, 0
            else:
                stale += 1
        assert len(history)==5 or stale==3
        assert e["best_epoch"]==epoch and e["best"]==best==e["final"]["macro_f1"]
        assert e["stale"]==stale
        hashes = {}
        for label in ("best","last","resume"):
            path = folder/f"{label}.pt"
            hashes[label+"_sha256"] = s.sha256(path)
            ck = torch.load(path, weights_only=True, map_location="cpu")
            model.load_state_dict(ck["state"], strict=True)
            if label=="resume":
                assert ck["progress"] == e and ck["config"] == cfg
                assert last == s.state_fingerprint(model)
                verify_end_state(model, src, ck, history, opt, scheduler, train)
                opt.load_state_dict(ck["optimizer"])
                assert all(int(x["step"]) == len(history)*s.STEPS for x in opt.state.values())
                assert ck["scheduler"] == (scheduler.state_dict() if scheduler else None)
                continue
            if label=="last":
                last = s.state_fingerprint(model)
            assert ck["epoch"] == (epoch if label=="best" else len(history)+5)
            if ck["epoch"]==5:
                assert all(torch.equal(v,src["state"][k]) for k,v in ck["state"].items())
            saved = np.load(folder/("validation_best.npy" if label=="best" else f"validation_{ck['epoch']}.npy"))
            assert scores(confusion(val.labels,saved))["confusion"]==ck["scores"]["confusion"]
            assert ck["scores"]["confusion"] == (e["final"] if label=="best" else history[-1])["confusion"]
        new = max(history,key=lambda x:x["macro_f1"])
        def n1(row):
            return next(c["f1"] for c in row["classes"] if c["label"]=="N1")
        result = dict(seed=seed,arm=arm,epochs=len(history),baseline=src["scores"]["macro_f1"],
                      new_epoch=new["epoch"],new_f1=new["macro_f1"],new_n1=n1(new),
                      selected_epoch=epoch,macro_f1=best,n1=n1(e["final"]),lr_after=",".join(changes),
                      wall=e["wall"],train_seconds=e["seconds"],peak_gib=e["peak"]/2**30,
                      inference=e["final"]["seconds"],parameters=e["parameters"])
        print(result, flush=True)
        result.update({k:e["final"][k] for k in ("accuracy","balanced_accuracy","weighted_f1","kappa")})
        yield result | hashes
        paired.append(({k:v for k,v in cfg.items() if k!="arm"},history))
    (a,h),(b,j) = paired
    assert a==b
    for x,y in zip(h,j):
        if x["lr"]!=y["lr"]:
            break
        assert x["train_loss"]==y["train_loss"] and x["confusion"]==y["confusion"]
    print(seed,"PASS",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--seed",type=int,choices=s.CFG["seeds"])
    args=parser.parse_args()
    torch.set_num_threads(4)
    train,val=s.datasets()
    rows=[r for seed in ([args.seed] if args.seed else s.CFG["seeds"]) for r in check_pair(seed,train,val)]
    if not args.seed:
        df=pd.DataFrame(rows)
        df.to_csv(s.OUT/"runs.csv",index=False)
        summary=df.groupby("arm")[["new_f1","new_n1","macro_f1","n1","accuracy","balanced_accuracy",
            "weighted_f1","kappa","wall","peak_gib","inference"]].agg(["mean","std"])
        summary.columns=["_".join(c) for c in summary.columns]
        summary.to_csv(s.OUT/"summary.csv")
