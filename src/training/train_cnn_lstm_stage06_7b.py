"""06.7-B. Paired E06 loss comparison on CPU."""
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

OUT = ROOT/"experiments/cnn_lstm_stage06_7b"
PLAN = read(ROOT/"configs/cnn_lstm_stage06_7b.json")
import train_cnn_lstm_stage06_7a as previous

parent = pinned(ROOT/"configs/cnn_lstm_stage06_7a.json", PLAN["parent_sha256"])
CAND = pinned(ROOT/PLAN["candidate"], PLAN["candidate_sha256"])
require(parent == previous.PLAN and CAND == previous.CAND
        and CAND["seeds"]["20261212"]["extra_epoch"] == 1
        and PLAN["arms"] == ["ce", "focal"] and PLAN["gamma"] == 2 and PLAN["alpha"] == 1
        and not any(PLAN[k] for k in ("class_weight", "weighted_sampling", "scheduler"))
        and PLAN["validation_loss"] == "ce"
        and all(PLAN[k] == parent[k] for k in ("extra_epochs", "patience")), "protocol drift")
CFG = dict(base.CFG, stage06_7b=PLAN)
order = previous.order


def source(seed):
    item, ck = previous.source(seed)
    require(item == CAND["seeds"][str(seed)], "unexpected source")
    for arm in parent["arms"]:
        ref = read(previous.OUT/f"E06_{arm}_s{seed}/config.json")
        require(ref["protocol"] == previous.CFG and ref["source"] == item
                and ref["length"] == 5 and ref["seed"] == seed, "06.7-A mismatch")
    return item, ck


def datasets():
    train,val,audit = base.datasets()
    pre = read(base.OUT/"preflight.json")
    require(audit==pre["data"] and train.parameters==pre["normalization"]
            and SIGNAL.stat().st_mtime_ns==pre["signal_version"], "06.6 data changed")
    counts = np.bincount(train.labels,minlength=5)
    require(counts.tolist()==[train.parameters["class_counts"][k] for k in CLASSES]
            and counts.min()>0 and counts.sum()==133309, "training support")
    audit.update(labels=list(CLASSES), counts=counts.tolist())
    return base.view(train,5),base.view(val,5),audit


def focal_loss(logits, targets, gamma=2):
    # -expm1(log p) preserves small 1-p for easy examples.
    log_pt = logits.log_softmax(1).gather(1, targets[:, None]).squeeze(1)
    return (-PLAN["alpha"] * (-log_pt.expm1()).pow(gamma) * log_pt).mean()


def check_loss(logits, y, loss, arm):
    z = logits.detach().requires_grad_()
    ce = cross_entropy(z, y)
    zero = focal_loss(z, y, gamma=0)
    g0, = torch.autograd.grad(zero, z)
    gc, = torch.autograd.grad(ce, z)
    tol = dict(atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(zero, ce, **tol)
    torch.testing.assert_close(g0, gc, **tol)
    # Independent float64 softmax and indexing, without autograd.
    a = z.detach().double().numpy()
    ex = np.exp(a - a.max(axis=1, keepdims=True))
    pt = (ex / ex.sum(axis=1, keepdims=True))[np.arange(len(y)), y.numpy()]
    manual = -np.mean((1-pt)**2 * np.log(pt))
    focal = focal_loss(z, y, PLAN["gamma"])
    np.testing.assert_allclose(focal.item(), manual, **tol)
    torch.testing.assert_close(loss, ce if arm == "ce" else focal, **tol)
    return dict(gamma0_loss_error=abs(zero.item()-ce.item()),
                gamma0_grad_error=(g0-gc).abs().max().item(), manual=manual.item(),
                focal=focal.item(), ce=ce.item(), loss=loss.item(), tolerance=tol)


def update(model,opt,data,ids,arm,probe=None):
    model.train()
    x,mask,y = raw_batch(data,ids)
    opt.zero_grad(set_to_none=True)
    logits = model(x,mask)
    require(arm in PLAN["arms"], "unknown objective")
    loss = cross_entropy(logits,y) if arm=="ce" else focal_loss(logits,y,PLAN["gamma"])
    require(torch.isfinite(loss).item(),"invalid loss")
    if probe is not None:
        z = logits.detach()
        require(z.shape==(len(ids),5) and np.array_equal(y.numpy(),data.labels[ids]),"label alignment")
        probe.update(check_loss(logits, y, loss, arm),
                     logits=hashlib.sha256(z.numpy().tobytes()).hexdigest(),
                     predictions=z.argmax(1).tolist())
        before = [p.detach().clone() for p in model.parameters()]
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(),CFG["gradient_clip"],error_if_nonfinite=True)
    opt.step()
    if probe is not None:
        delta = max((a-b.detach()).abs().max().item() for a,b in zip(before,model.parameters()))
        require(math.isfinite(delta) and delta>0 and norm.item()>0, "invalid update")
        probe.update(grad_norm=norm.item(), max_update=delta)
    return loss.item()


def fit(folder,seed,train,val,item,ck,arm,*,mini=False,interrupt_at=None):
    """Training engine shared with the small disposable interruption regression."""
    require(train.sequence_length==val.sequence_length, "train/validation length mismatch")
    length = train.sequence_length
    if mini:
        require(len(train.indices)<=96 and len(val.indices)<=96, "mini-test too large")
    else:
        require((len(train.indices),len(val.indices))==(133309,65082) and interrupt_at is None,
                "unexpected full experiment size")
    if not mini:
        require(folder == OUT/f"E06_{arm}_s{seed}", "wrong destination")
    done = folder/"evaluation.json"
    if done.exists():
        print(folder.name,"complete, skipped")
        return read(done)
    model,opt = initialize(seed,ck)
    steps = math.ceil(len(train.indices)/SIZE)
    cap = 2 if mini else CFG["extra_epochs"]
    interval = 1 if mini else CFG["save_interval"]
    best,last,resume = [folder/(k+".pt") for k in ("best","last","resume")]
    cfg = dict(arm=arm,seed=seed,length=length,source=item,protocol=CFG,mini=mini,epoch_limit=cap,
               reference_macro_f1=ck["scores"]["macro_f1"],train=fingerprint(train.indices),
               validation=fingerprint(val.indices),normalization=train.parameters,
               data_version=SIGNAL.stat().st_mtime_ns,metadata_version=(SIGNAL.parent/"epochs.csv").stat().st_mtime_ns)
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
            loss=update(model,opt,train,ids,arm)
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



def smoke(arm,train,val,audit,start):
    records = []
    for seed in CFG["seeds"]:
        item,ck = source(seed)
        model,opt = initialize(seed,ck)
        state = state_fingerprint(model)
        rng = hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest()
        initial,pred,_ = baseline(model,val,item,ck)
        orders = [fingerprint(train.indices[order(train,seed,i)]) for i in range(CFG["extra_epochs"])]
        perm = order(train,seed,0)
        probe = {}
        update(model,opt,train,perm[:SIZE],arm,probe)
        t = perf_counter()
        n = CFG["timed_batches"]
        for i in range(1,n+1):
            update(model,opt,train,perm[i*SIZE:(i+1)*SIZE],arm)
        step = (perf_counter()-t)/n
        require(state_fingerprint(model)!=state and all(int(v["step"])==n+1 for v in opt.state.values()),
                "optimizer update failed")
        small,_ = evaluate(model,base.subset(val,slice(0,CFG["validation_examples"])))
        records.append(dict(seed=seed,source=item,state=state,rng=rng,orders=orders,
                            validation=fingerprint(pred),initial_f1=initial["macro_f1"],seconds=initial["seconds"],probe=probe,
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
    print("PASS",audit["counts"])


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
    train,val,audit = datasets()
    if args.smoke:
        smoke(args.arm,train,val,audit,start)
    else:
        compare(audit)
        if args.run:
            fit(OUT/f"E06_{args.arm}_s{args.seed}",args.seed,train,val,*source(args.seed),args.arm)


if __name__=="__main__":
    main()
