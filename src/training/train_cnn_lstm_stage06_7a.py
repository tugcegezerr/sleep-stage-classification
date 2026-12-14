"""06.7-A. Paired E06 loss comparison on CPU."""
import argparse
from copy import deepcopy
from datetime import datetime
import hashlib
import math
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch.nn.functional import cross_entropy

import train_cnn_lstm_stage06_6 as base
from train_cnn_lstm_stage06_6 import (
    ROOT, SIGNAL, SIZE, atomic_save, baseline, check_progress, evaluate, fingerprint,
    initialize, peak, pinned, raw_batch, read, require, save, sha256, state_fingerprint,
)
from train_pilot_cnn import CLASSES

OUT = ROOT/"experiments/cnn_lstm_stage06_7a"
PLAN = read(ROOT/"configs/cnn_lstm_stage06_7a.json")
CFG = pinned(ROOT/"configs/cnn_lstm_stage06_6.json", PLAN["parent_sha256"])
require(CFG == base.CFG and all(CFG[k]==PLAN[k] for k in ("extra_epochs","patience"))
        and PLAN["labels"]==list(CLASSES) and PLAN["context"]==5
        and PLAN["arms"]==["ce","weighted"] and PLAN["formula"]=="N/(K*n_c)", "protocol drift")
CFG = dict(CFG,stage06_7a=PLAN)
CAND = pinned(base.OUT/"candidate.json", PLAN["candidate_sha256"])
INDEX = pinned(base.OUT/"checkpoints.json", PLAN["checkpoints_sha256"])


def source(seed):
    item = CAND["seeds"][str(seed)]
    row, = [r for r in INDEX if r["arm"]=="c5" and r["seed"]==seed]
    path = base.OUT/f"E06_c5_s{seed}/best.pt"
    require(CAND["context"]==5 and CAND["channels"]==[CFG["channel"]]
            and path.relative_to(ROOT).as_posix()==item["path"]==row["selected_path"]
            and sha256(path)==item["sha256"]==row["hashes"]["best.pt"], "source identity")
    ck = torch.load(path,weights_only=True,map_location="cpu")
    require(ck["config"]["seed"]==seed and ck["config"]["length"]==5
            and ck["extra_epoch"]==item["extra_epoch"]==row["selected_extra_epoch"]
            and item["source_epoch"]==row["source"]["epoch"]==item["epoch"]-item["extra_epoch"]
            and ck["scores"]["macro_f1"]==item["macro_f1"]
            and [c["label"] for c in ck["scores"]["classes"]]==PLAN["labels"], "source metadata")
    return item,ck


def datasets():
    train,val,audit = base.datasets()
    pre = read(base.OUT/"preflight.json")
    require(audit==pre["data"] and train.parameters==pre["normalization"]
            and SIGNAL.stat().st_mtime_ns==pre["signal_version"], "06.6 data changed")
    counts = np.bincount(train.labels,minlength=5)
    require(counts.tolist()==[train.parameters["class_counts"][k] for k in CLASSES]
            and counts.min()>0 and counts.sum()==133309, "training support")
    w = counts.sum()/(len(CLASSES)*counts)
    np.testing.assert_allclose(w@counts/counts.sum(),1.)
    audit.update(labels=list(CLASSES),counts=counts.tolist(),weights=w.tolist())
    return base.view(train,5),base.view(val,5),audit,torch.tensor(w,dtype=torch.float32)


def order(data,seed,epoch):
    return np.random.default_rng([seed,607,epoch]).permutation(len(data.indices))


def update(model,opt,data,ids,weight,probe=None):
    model.train()
    x,mask,y = raw_batch(data,ids)
    opt.zero_grad(set_to_none=True)
    logits = model(x,mask)
    loss = cross_entropy(logits,y,weight=weight)
    require(torch.isfinite(loss).item(),"invalid loss")
    if probe is not None:
        z = logits.detach()
        require(z.shape==(len(ids),5) and np.array_equal(y.numpy(),data.labels[ids]),"label alignment")
        torch.testing.assert_close(cross_entropy(z,y,weight=torch.ones(5)),cross_entropy(z,y))
        a = torch.ones(5) if weight is None else weight
        nll = torch.logsumexp(z.double(),1)-z.double()[torch.arange(len(y)),y]
        manual = (a[y]*nll).sum()/a[y].double().sum()
        torch.testing.assert_close(loss.double(),manual,atol=1e-6,rtol=1e-6)
        probe.update(logits=hashlib.sha256(z.numpy().tobytes()).hexdigest(),
                     predictions=z.argmax(1).tolist(),manual=manual.item(),loss=loss.item())
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(),CFG["gradient_clip"],error_if_nonfinite=True)
    opt.step()
    return loss.item()


def fit(folder,seed,train,val,item,ck,arm,weights,*,mini=False,interrupt_at=None):
    """Training engine shared with the small disposable interruption regression."""
    require(train.sequence_length==val.sequence_length, "train/validation length mismatch")
    length = train.sequence_length
    if mini:
        require(len(train.indices)<=96 and len(val.indices)<=96, "mini-test too large")
    else:
        require((len(train.indices),len(val.indices))==(133309,65082) and interrupt_at is None,
                "unexpected full experiment size")
    done = folder/"evaluation.json"
    if done.exists():
        print(folder.name,"complete, skipped")
        return read(done)
    model,opt = initialize(seed,ck)
    steps = math.ceil(len(train.indices)/SIZE)
    cap = 2 if mini else CFG["extra_epochs"]
    interval = 1 if mini else CFG["save_interval"]
    best,last,resume = [folder/(k+".pt") for k in ("best","last","resume")]
    cfg = dict(arm=arm,weights=weights.tolist(),seed=seed,length=length,source=item,protocol=CFG,mini=mini,epoch_limit=cap,
               reference_macro_f1=ck["scores"]["macro_f1"],train=fingerprint(train.indices),
               validation=fingerprint(val.indices),normalization=train.parameters,
               data_version=SIGNAL.stat().st_mtime_ns,metadata_version=(SIGNAL.parent/"epochs.csv").stat().st_mtime_ns)
    weight = weights if arm=="weighted" else None
    clock=perf_counter()

    def log(msg):
        if not mini:
            print(folder.name,msg,flush=True)
        with (folder/"run.log").open("a") as f:
            print(folder.name,msg,file=f)

    def persist():
        nonlocal clock
        check_progress(p,model,opt,steps)
        p["wall"] += perf_counter()-clock
        p["peak"] = max(peak(),p["peak"])
        clock=perf_counter()
        atomic_save(dict(state=model.state_dict(),optimizer=opt.state_dict(),rng=torch.get_rng_state(),
                         progress=p,config=cfg),resume)

    def snapshot(epoch,metrics):
        return dict(state=model.state_dict(),extra_epoch=epoch,scores=metrics,config=cfg)

    if resume.exists():
        stored = torch.load(resume,weights_only=True,map_location="cpu")
        require(stored["config"]==cfg,"resume config mismatch")
        model.load_state_dict(stored["state"],strict=True)
        opt.load_state_dict(stored["optimizer"])
        p = stored["progress"]
        check_progress(p,model,opt,steps)
        torch.set_rng_state(stored["rng"])
    else:
        if mini:
            initial,pred = evaluate(model,val)
        else:
            initial,pred,_ = baseline(model,val,item,ck)
        folder.mkdir(exist_ok=False,parents=True)
        save(folder/"config.json",cfg)
        np.save(folder/"validation_0.npy",pred)
        atomic_save(snapshot(0,initial),best)
        p=dict(initial=initial,best=initial["macro_f1"],best_epoch=0,stale=0,
               step=0,epoch=0,batch=0,history=[],loss_sum=0.,seconds=0.,wall=0.,peak=0)
        persist()
        log(f"initial_F1={p['best']:.6f}")

    while p["epoch"]<cap and p["stale"]<CFG["patience"]:
        epoch = p["epoch"]+1
        perm = order(train,seed,epoch-1)
        for i in range(p["batch"],steps):
            ids=perm[i*SIZE:(i+1)*SIZE]
            t=perf_counter()
            loss=update(model,opt,train,ids,weight)
            p["seconds"]+=perf_counter()-t
            p["loss_sum"]+=len(ids)*loss
            p["batch"]=i+1
            p["step"]+=1
            if p["step"]%interval==0 or i+1==steps:
                persist()
                previous=(p["history"] or [p["initial"]])[-1]["macro_f1"]
                log(f"extra_epoch={epoch} step={p['step']}/{steps*cap} {p['step']/(steps*cap):.1%} "
                    f"loss={loss:.5f} last_val_F1={previous:.6f}")
                if mini and p["step"]==interrupt_at:
                    raise InterruptedError("controlled checkpoint interruption")
        metrics,pred=evaluate(model,val)
        atomic_save(snapshot(epoch,metrics),last)
        np.save(folder/f"validation_{epoch}.npy",pred)
        if metrics["macro_f1"]>p["best"]:
            p.update(best=metrics["macro_f1"],best_epoch=epoch,stale=0)
            atomic_save(snapshot(epoch,metrics),best)
        else:
            p["stale"]+=1
        p["history"].append(dict(extra_epoch=epoch,order_hash=fingerprint(train.indices[perm]),
                                 lr=opt.param_groups[0]["lr"],train_loss=p["loss_sum"]/len(perm),**metrics))
        p.update(epoch=epoch,batch=0,loss_sum=0.)
        pd.DataFrame(p["history"]).drop(columns=["classes","participants","confusion"]).to_csv(
            folder/"history.csv",index=False)
        persist()
        log(f"extra_epoch={epoch} validation_F1={metrics['macro_f1']:.6f} stale={p['stale']}")

    # Replay separate weights without ever persisting the replay model as training state.
    replay = deepcopy(model)
    end = torch.load(resume,weights_only=True,map_location="cpu")
    require(torch.equal(torch.get_rng_state(),end["rng"]) and p==end["progress"], "resume progress mismatch")
    torch.testing.assert_close(end["optimizer"],opt.state_dict(),rtol=0,atol=0)
    for path,index in ((last,p["epoch"]),(best,p["best_epoch"])):
        snap=torch.load(path,weights_only=True,map_location="cpu")
        require(snap["extra_epoch"]==index and snap["config"]==cfg,"snapshot identity")
        replay.load_state_dict(snap["state"],strict=True)
        if path==last:
            torch.testing.assert_close(snap["state"],end["state"],rtol=0,atol=0)
            require(state_fingerprint(model)==state_fingerprint(replay),"last weights")
        result,pred=evaluate(replay,val)
        require(np.array_equal(pred,np.load(folder/f"validation_{index}.npy"))
                and result["confusion"]==snap["scores"]["confusion"],"prediction mismatch")
    require(p["best"]==result["macro_f1"],"wrong selected score")
    np.save(folder/"validation_best.npy",pred)
    new=max(p["history"],key=lambda r:r["macro_f1"])
    final=dict(p,reference_macro_f1=cfg["reference_macro_f1"],final=result,best_new_epoch=new["extra_epoch"],
               best_new_macro_f1=new["macro_f1"],parameters=sum(x.numel() for x in model.parameters()),
               peak=max(peak(),p["peak"]),wall=p["wall"]+perf_counter()-clock,
               hashes={path.name:sha256(path) for path in (best,last,resume)})
    save(done,final)
    log(f"complete best_epoch={p['best_epoch']} selected_F1={p['best']:.6f}")
    return final



def smoke(arm,train,val,audit,w,start):
    records = []
    for seed in CFG["seeds"]:
        item,ck = source(seed)
        model,opt = initialize(seed,ck)
        state = state_fingerprint(model)
        rng = hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest()
        initial,pred,_ = baseline(model,val,item,ck)
        orders = [fingerprint(train.indices[order(train,seed,i)]) for i in range(CFG["extra_epochs"])]
        perm = order(train,seed,0)
        weight = w if arm=="weighted" else None
        probe = {}
        update(model,opt,train,perm[:SIZE],weight,probe)
        t = perf_counter()
        n = CFG["timed_batches"]
        for i in range(1,n+1):
            update(model,opt,train,perm[i*SIZE:(i+1)*SIZE],weight)
        step = (perf_counter()-t)/n
        require(state_fingerprint(model)!=state and all(int(v["step"])==n+1 for v in opt.state.values()),
                "optimizer update failed")
        small,_ = evaluate(model,base.subset(val,slice(0,CFG["validation_examples"])))
        records.append(dict(seed=seed,source=item,state=state,rng=rng,orders=orders,
                            validation=fingerprint(pred),seconds=initial["seconds"],probe=probe,
                            step=step,short_loss=small["loss"],short_seconds=small["seconds"]))
        print(arm,seed,step,probe["loss"],flush=True)
    path = OUT/"smoke"/datetime.now().strftime(arm+"_%Y%m%d_%H%M%S_%f.json")
    path.parent.mkdir(exist_ok=True,parents=True)
    save(path,dict(protocol=CFG,data=audit,results=records,seconds=perf_counter()-start,peak=peak()))
    print(path)


def compare(audit):
    pair = []
    for arm in PLAN["arms"]:
        path = sorted((OUT/"smoke").glob(arm+"_*.json"))[-1]
        r = read(path)
        require(r["protocol"]==CFG and r["data"]==audit,"stale pilot")
        pair.append(r["results"])
        print(path.name,r["seconds"],r["peak"]/2**30)
    for seed,a,b in zip(CFG["seeds"],*pair,strict=True):
        require(a["seed"]==seed and a["source"]==source(seed)[0]
                and all(a[k]==b[k] for k in ("seed","source","state","rng","orders","validation"))
                and all(a["probe"][k]==b["probe"][k] for k in ("logits","predictions")),
                "unpaired pilot")
    print("PASS",audit["counts"],audit["weights"])


def main():
    start = perf_counter()
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    for name in ("smoke","compare","run"):
        mode.add_argument("--"+name,action="store_true")
    parser.add_argument("--arm",choices=PLAN["arms"])
    parser.add_argument("--seed",type=int,choices=CFG["seeds"])
    args = parser.parse_args()
    if args.run!=(args.seed is not None) or args.compare!=(args.arm is None):
        parser.error("--smoke needs arm, --run needs arm and seed, --compare needs neither")
    torch.set_num_threads(CFG["cpu_threads"])
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    train,val,audit,w = datasets()
    if args.smoke:
        smoke(args.arm,train,val,audit,w,start)
    else:
        compare(audit)
        if args.run:
            fit(OUT/f"E06_{args.arm}_s{args.seed}",args.seed,train,val,*source(args.seed),args.arm,w)


if __name__=="__main__":
    main()
