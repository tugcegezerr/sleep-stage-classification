"""Preflight and post-training checks for the stage 06.7-B validation pairs."""
import argparse
import hashlib
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"training"))
import train_cnn_lstm_stage06_7b as s
from train_pilot_cnn import confusion,scores

OUT=s.OUT


def verify(seed,arm):
    started=perf_counter()
    train,val,audit=s.datasets()
    s.compare(audit)
    pre=s.read(s.base.OUT/"preflight.json")
    item,ck=s.source(seed)
    model,opt=s.initialize(seed,ck)
    pilot=s.read(sorted((OUT/"smoke").glob(arm+"_*.json"))[-1])
    ref,=[r for r in pilot["results"] if r["seed"]==seed]
    length=5
    rng=torch.get_rng_state()
    folder=OUT/f"E06_{arm}_s{seed}"
    cfg=s.read(folder/"config.json")
    e=s.read(folder/"evaluation.json")
    assert cfg["length"]==length and cfg["seed"]==seed and cfg["protocol"]==s.CFG and not cfg["mini"]
    assert cfg["data_version"]==s.SIGNAL.stat().st_mtime_ns==pre["signal_version"]
    assert cfg["metadata_version"]==(s.SIGNAL.parent/"epochs.csv").stat().st_mtime_ns
    assert cfg["train"]==audit["train"]["ids"] and cfg["validation"]==audit["validation"]["ids"]
    assert cfg["normalization"]==train.parameters==val.parameters
    assert cfg["source"]==item and cfg["arm"]==arm
    assert s.state_fingerprint(model)==ref["state"] and hashlib.sha256(rng.numpy().tobytes()).hexdigest()==ref["rng"]
    assert e["reference_macro_f1"]==cfg["reference_macro_f1"]==item["macro_f1"]==e["initial"]["macro_f1"]
    assert s.fingerprint(np.load(folder/"validation_0.npy"))==ref["validation"]
    assert 3<=e["epoch"]<=5 and e["epoch"]==len(e["history"]) and e["parameters"]==15605
    assert e["wall"]>e["seconds"]>0 and e["peak"]>0
    steps=e["step"]
    assert steps==4166*e["epoch"] and e["batch"]==0
    assert set(e["hashes"])=={"best.pt","last.pt","resume.pt"}
    assert all(s.sha256(folder/k)==v for k,v in e["hashes"].items())
    rows=[e["initial"],*e["history"]]
    best,stale=0,0
    for i,row in enumerate(rows):
        pred=np.load(folder/f"validation_{i}.npy")
        assert pred.shape==(65082,) and np.isin(pred,range(5)).all()
        assert all(row[k]==v for k,v in scores(confusion(val.labels,pred)).items())
        if not i:
            continue
        assert row["order_hash"]==ref["orders"][i-1] and row["lr"]==0.001
        assert stale<3 and i==row["extra_epoch"] and np.isfinite([row["loss"],row["train_loss"]]).all()
        if row["macro_f1"]>rows[best]["macro_f1"]:
            best,stale=i,0
        else:
            stale+=1
    assert stale==e["stale"] and (stale==3 or e["epoch"]==5)
    assert e["best_epoch"]==best and e["best"]==rows[best]["macro_f1"]==e["final"]["macro_f1"]
    new=max(range(1,len(rows)),key=lambda i: rows[i]["macro_f1"])
    assert new==e["best_new_epoch"] and rows[new]["macro_f1"]==e["best_new_macro_f1"]
    if arm=="focal":
        control=OUT/f"E06_ce_s{seed}"
        other=s.read(control/"config.json")
        for k in cfg:
            if k!="arm":
                assert cfg[k]==other[k],k
        assert all(x["order_hash"]==y["order_hash"] for x,y in zip(e["history"],s.read(control/"evaluation.json")["history"]))

    def load(name):
        state=torch.load(folder/(name+".pt"),weights_only=True,map_location="cpu")
        assert state["config"]==cfg
        return state

    replay={}
    for name,index in (("best",best),("last",e["epoch"])):
        state=load(name)
        assert state["extra_epoch"]==index and state["scores"]["confusion"]==rows[index]["confusion"]
        model.load_state_dict(state["state"],strict=True)
        if index==0:
            assert s.state_fingerprint(model)==ref["state"]
        metrics,pred=s.evaluate(model,val)
        assert np.array_equal(pred,np.load(folder/f"validation_{index}.npy"))
        assert metrics["confusion"]==rows[index]["confusion"] and metrics["participants"]==rows[index]["participants"]
        if name=="best":
            assert np.array_equal(pred,np.load(folder/"validation_best.npy"))
        replay[name]=dict(matches=len(pred),extra_epoch=index,seconds=metrics["seconds"],
                          macro_f1=metrics["macro_f1"],state=s.state_fingerprint(model))

    resume=load("resume")
    torch.testing.assert_close(resume["state"],model.state_dict(),rtol=0,atol=0)
    assert resume["optimizer"]["param_groups"]==opt.state_dict()["param_groups"]
    opt.load_state_dict(resume["optimizer"])
    p=resume["progress"]
    s.check_progress(p,model,opt,4166)
    assert all(e[k]==v for k,v in p.items() if k not in ("peak","wall"))
    assert p["step"]==steps and p["batch"]==0 and p["epoch"]==e["epoch"]
    for param,v in opt.state.items():
        for key in ("exp_avg","exp_avg_sq"):
            assert param.shape==v[key].shape and torch.isfinite(v[key]).all()
    for k,v in resume["state"].items():
        if k.endswith("num_batches_tracked"):
            assert int(v)-int(ck["state"][k])==steps
    # Recreate all dropout draws from the source without doing further training.
    with torch.random.fork_rng(devices=[]):
        torch.set_rng_state(rng)
        dummy=torch.ones(s.SIZE,s.CFG["hidden_size"])
        model.head[0].train()
        for _ in e["history"]:
            for start in range(0,len(train.indices),s.SIZE):
                model.head[0](dummy[:min(s.SIZE,len(train.indices)-start)])
        assert torch.equal(torch.get_rng_state(),resume["rng"])
    result=dict(seed=seed,arm=arm,length=length,step=steps,epoch=e["epoch"],batch=0,replay=replay,
                rng_match=True,resume_equals_last=True,optimizer_steps_match=True,batchnorm_steps_match=True,
                hashes=e["hashes"],evaluation_sha256=s.sha256(folder/"evaluation.json"),
                peak_gib=e["peak"]/2**30,process_seconds=s.read(folder/"process.json")["process_seconds"],
                audit_seconds=perf_counter()-started)
    path=folder/"audit.json"
    if path.exists():
        old=s.read(path)
        assert all(old[k]==result[k] for k in ("hashes","evaluation_sha256","step","arm","seed"))
    else:
        s.save(path,result)
    print("AUDIT PASS",seed,arm,result["process_seconds"],result["peak_gib"],best,steps,flush=True)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser=argparse.ArgumentParser()
    parser.add_argument("--seed",type=int,choices=s.CFG["seeds"],required=True)
    parser.add_argument("--arm",choices=s.PLAN["arms"],required=True)
    args=parser.parse_args()
    torch.set_num_threads(s.CFG["cpu_threads"])
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    verify(args.seed,args.arm)
