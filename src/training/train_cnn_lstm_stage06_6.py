"""E06 causal-context comparison. Only --run enables a full training arm."""
import argparse
from copy import copy, deepcopy
from datetime import datetime
import hashlib
import json
import math
from time import perf_counter

import numpy as np
import pandas as pd
import torch

import train_cnn_lstm_stage06_5 as prev
from train_cnn_lstm_stage06_5 import (
    ROOT, SIGNAL, Memory, atomic_save, evaluate_adaptation, fingerprint, peak,
    pinned, raw_batch, read, require, sha256, state_fingerprint, update,
)

CFG = read(ROOT/"configs/cnn_lstm_stage06_6.json")
OUT = ROOT/"experiments/cnn_lstm_stage06_6"
SIZE = CFG["batch_size"]
PARENT = pinned(ROOT/CFG["parent"], CFG["parent_sha256"])
CANDIDATE = pinned(ROOT/CFG["candidate"], CFG["candidate_sha256"])
require(PARENT == prev.CFG and all(CFG[k] == PARENT[k] for k in CFG.keys() & PARENT.keys())
        and CFG["contexts"] == [5,10] and CANDIDATE["arm"] == "single"
        and CANDIDATE["channels"] == [CFG["channel"]] == PARENT["arms"]["single"]
        and set(CANDIDATE["seeds"]) == set(map(str,CFG["seeds"])), "protocol drift")


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False),encoding="utf-8")
    tmp.replace(path)


def view(data, length):
    require(length in CFG["contexts"], "unexpected context")
    result = data.for_arm("single")
    result.sequence_length = length
    return result


def order(data, seed, extra_index):
    return np.random.default_rng([seed,606,extra_index]).permutation(len(data.indices))


def audit_context(frame, role, data):
    """Independent backward eligibility scan, including padding and discontinuities."""
    valid = frame.final_role.eq(role) & frame.valid
    if role == "train":
        valid &= frame.wake30_eligible
    eligible = valid if role=="train" else frame.final_role.eq(role) & frame.signal_valid
    targets = frame.loc[valid]
    ids = targets.index.to_numpy()
    require(np.array_equal(data.indices, ids) and np.array_equal(data.labels, targets.label_id)
            and np.array_equal(data.recordings, targets.recording)
            and np.array_equal(data.subjects, targets.subject)
            and np.array_equal(data.epoch_indices, targets.epoch_index), "wrong target identities")
    targets_pos = np.flatnonzero(valid)
    people = pd.factorize(frame.subject)[0]
    nights = pd.factorize(frame.recording)[0]
    epochs = frame.epoch_index.to_numpy()
    original = frame.index.to_numpy()
    expected = np.ones((len(ids),10),dtype=bool)
    for back in range(10):
        pos = np.maximum(targets_pos-back,0)
        ok = ((targets_pos>=back) & eligible.to_numpy()[pos]
              & (original[pos] == ids-back) & (people[pos] == people[targets_pos])
              & (nights[pos] == nights[targets_pos]) & (epochs[pos] == data.epoch_indices-back))
        if back:
            ok &= expected[:,10-back]
        expected[:,9-back] = ok
    report = {}
    for length in CFG["contexts"]:
        sample = view(data,length)
        rows,mask = sample.context_rows(np.arange(len(ids)))
        expected_rows = ids[:,None] - np.arange(length-1,-1,-1)
        require(np.array_equal(mask,expected[:,-length:]) and mask[:,-1].all()
                and np.array_equal(rows[mask],expected_rows[mask])
                and np.array_equal(rows[:,-1],ids)
                and np.all(rows[~mask] == np.broadcast_to(ids[:,None],rows.shape)[~mask]),
                "mask, night, chronology or padding violation")
        report[str(length)] = dict(short=int((~mask[:,0]).sum()), valid_positions=int(mask.sum()),
                                   mask_sha256=hashlib.sha256(mask.tobytes()).hexdigest())
    return dict(count=len(ids), ids=fingerprint(ids), labels=fingerprint(data.labels),
                nights=len(set(data.recordings)), subjects=len(set(data.subjects)),
                subject_changes=int(np.count_nonzero(data.subjects[1:]!=data.subjects[:-1])),
                night_changes=int(np.count_nonzero(data.recordings[1:]!=data.recordings[:-1])),
                first_in_recording=int((data.epoch_indices==0).sum()),
                one_valid=int((data.available==1).sum()),contexts=report)


def datasets():
    roles = pinned(ROOT/"data/splits/final_subjects.json", PARENT["split_sha256"])["roles"]
    require([len(roles[k]) for k in ("train","validation","test")]==[54,12,12]
            and len(set().union(*roles.values()))==78, "participant overlap or missing IDs")
    csv = ROOT/"data/processed/epochs.csv"
    # The first pass is limited to ID/assignment. Skip held-out lines in the second.
    identity = pd.read_csv(csv,usecols=["subject","final_role"])
    mapping = {sub:k for k,people in roles.items() for sub in people}
    require(identity.subject.map(mapping).eq(identity.final_role).all(), "split mismatch")
    excluded = identity.final_role.eq("test")
    frame = pd.read_csv(csv,skiprows=identity.index[excluded]+1,
                        usecols=["row","recording","epoch_index","valid","signal_valid",
                                 "wake30_eligible","label_id"]).set_index("row",drop=False)
    require(np.array_equal(frame.index,identity.index[~excluded]), "misaligned filtered CSV")
    frame = frame.join(identity.loc[~excluded])
    require(frame.groupby("recording").subject.nunique().eq(1).all(),"mixed recording")
    stats = read(ROOT/"configs/stage03_training_statistics.json")
    params = stats["runs"]["final"][CFG["scenario"]]
    require(stats["channels"][0] == CFG["channel"] and stats["ddof"]==0
            and params["fit_role"]=="train" and params["subjects"]==roles["train"]
            and params["certified_after_quality_gate"],"normalization provenance")
    store = prev.mmap()
    result, report = [], {}
    for role, count in (("train",133309),("validation",65082)):
        data = prev.ChannelView(frame,role,params,store).for_arm("single")
        require(len(data.indices)==count and set(data.subjects)==set(roles[role]),"role mismatch")
        report[role] = audit_context(frame,role,data)
        result.append(data)
    require(params["epochs"] == 133309 and report["train"]["ids"]==params["row_sha256"],"fit rows")
    return *result, report


def check_scale(train):
    total = squares = 0.
    for k in range(0,len(train.indices),4096):
        signal = prev.mmap()
        part = train.indices[k:k+4096]
        for i in range(0,len(part),128):
            x = signal[part[i:i+128],0,:].astype(np.float64)
            total += x.sum()
            squares += np.square(x).sum()
        del signal
    n = len(train.indices)*3000
    mean = total/n
    std = np.sqrt(squares/n-mean**2)
    np.testing.assert_allclose([mean,std],[train.parameters[k][0] for k in ("mean","std")],
                               atol=1e-10,rtol=1e-10)
    return dict(mean_uv=mean,std_uv=std,n=n)


def source(seed, train, val):
    item = CANDIDATE["seeds"][str(seed)]
    origin,ck = prev.source(seed,train,val)
    require(all(item[k]==v for k,v in origin.items()),"source does not match 06.5 candidate")
    path = ROOT/item["verified_copy"]
    require(sha256(path)==item["copy_sha256"],"06.5 copy mismatch")
    clone = torch.load(path,weights_only=True,map_location="cpu")
    torch.testing.assert_close(ck["state"],clone["state"],atol=0,rtol=0)
    require(clone["extra_epoch"]==0 and clone["config"]["arm"]=="single"
            and clone["config"]["seed"]==seed,"wrong candidate copy")
    return item,ck


def initialize(seed,ck):
    model,opt = prev.initialize(seed,"single",ck)
    require(isinstance(opt,torch.optim.AdamW) and not opt.state
            and sum(p.numel() for p in model.parameters() if p.requires_grad)==15605
            and all(g["weight_decay"]==CFG["weight_decay"] for g in opt.param_groups),
            "architecture or optimizer mismatch")
    return model,opt


def evaluate(model,data):
    # evaluate_adaptation encodes distinct rows within each validation batch only.
    def finite(_module,_inputs,logits):
        require(bool(torch.isfinite(logits).all()),"nonfinite logits")
    handle = model.head.register_forward_hook(finite)
    try:
        scores,pred = evaluate_adaptation(model,data,CFG["validation_batch"],Memory())
    finally:
        handle.remove()
    require(math.isfinite(scores["loss"]) and len(pred)==len(data.indices),"invalid validation")
    return scores,pred


def baseline(model, val, item, ck):
    scores,pred = evaluate(model,val)
    reference = np.load((ROOT/item["path"]).parent/"validation_best.npy")
    if val.sequence_length==5:
        require(np.array_equal(pred,reference) and scores["confusion"]==ck["scores"]["confusion"]
                and scores["macro_f1"]==ck["scores"]["macro_f1"],"E06 reference mismatch")
    return scores,pred,int(np.count_nonzero(pred!=reference))


def smoke_reference(seed,length,train,item,model):
    summary=read(OUT/"smoke_summary.json")
    name=summary["contexts"][str(length)]["input"]
    smoke=read(OUT/"smoke"/name)
    require(smoke["length"]==length and smoke["protocol"]==CFG,"context or protocol mismatch")
    ref=next(r for r in smoke["results"] if r["seed"]==seed)
    require(ref["source"]==item and ref["state"]==state_fingerprint(model)
            and ref["rng"]==hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest()
            and ref["orders"]==[fingerprint(train.indices[order(train,seed,i)]) for i in range(CFG["extra_epochs"])],
            "source, RNG or order differs from smoke")
    return ref


def check_progress(p,model,opt,steps):
    require(p["step"]==p["epoch"]*steps+p["batch"] and 0<=p["batch"]<=steps
            and len(p["history"])==p["epoch"], "inconsistent cursor")
    if p["step"]:
        require(set(opt.state)==set(model.parameters())
                and all(int(v["step"])==p["step"] for v in opt.state.values()),"AdamW step mismatch")
    require(all(g["lr"]==CFG["learning_rate"] for g in opt.param_groups),"LR changed")


def fit(folder,seed,train,val,item,ck,*,mini=False,interrupt_at=None):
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
    cfg = dict(seed=seed,length=length,source=item,protocol=CFG,mini=mini,epoch_limit=cap,
               reference_macro_f1=ck["scores"]["macro_f1"],train=fingerprint(train.indices),
               validation=fingerprint(val.indices),normalization=train.parameters,
               data_version=SIGNAL.stat().st_mtime_ns,metadata_version=(SIGNAL.parent/"epochs.csv").stat().st_mtime_ns)
    if not mini:
        ref=smoke_reference(seed,length,train,item,model)
        cfg.update(initial_state=ref["state"], initial_rng=ref["rng"], initial_f1=ref["initial"]["macro_f1"],
                   initial_prediction_hash=ref["validation_prediction_hash"])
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
            require(initial["macro_f1"]==cfg["initial_f1"]
                    and initial["confusion"]==ref["initial"]["confusion"]
                    and fingerprint(pred)==cfg["initial_prediction_hash"],"epoch zero differs from smoke")
            initial["macro_f1"]=cfg["initial_f1"]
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
            loss=update(model,opt,train,ids)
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


def subset(data,ids):
    sample=copy(data)
    for attr in ("indices","labels","subjects","recordings","available","epoch_indices"):
        setattr(sample,attr,getattr(data,attr)[ids])
    return sample


def check_padding(model,data,batch):
    # Exercise short contexts and completely unmasked ones in the same batch.
    length=data.sequence_length
    ids=np.r_[np.flatnonzero(data.available<length)[:batch//2],
              np.flatnonzero(data.available>=length)[:batch-batch//2]]
    x,mask,y=raw_batch(data,ids)
    require(tuple(x.shape)==(batch,length,1,3000) and tuple(mask.shape)==(batch,length)
            and mask[:,-1].all() and (~mask).any() and not torch.count_nonzero(x[~mask])
            and np.array_equal(y.numpy(),data.labels[ids]),"shape, padding or labels")
    model.eval()
    seen=[]
    hook=model.encoder[0].register_forward_pre_hook(lambda module,args:seen.append(len(args[0])))
    try:
        with torch.inference_mode():
            out=model(x,mask)
            x[~mask]=1e5
            changed=model(x,mask)
            require(torch.isfinite(out).all() and torch.equal(out,changed)
                    and seen==[int(mask.sum())]*2,"padded input affected prediction")
            # Even nonzero filler in the feature sequence must not enter the packed LSTM.
            feats=out.new_zeros((*mask.shape,48))
            feats[mask]=model.encode(x[mask])
            feats[~mask]=-1e5
            torch.testing.assert_close(out,model.classify(feats,mask),rtol=0,atol=0)
    finally:
        hook.remove()
    return dict(input=list(x.shape),mask=list(mask.shape),encoded=seen[0],masked=int((~mask).sum()))


def smoke(length,train,val,audit):
    start=perf_counter()
    train,val = view(train,length),view(val,length)
    info=[]
    size=CFG["timed_batches"]
    for seed in CFG["seeds"]:
        item,ck=source(seed,train,val)
        model,opt=initialize(seed,ck)
        initial_hash=state_fingerprint(model)
        rng_hash=hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest()
        shapes=[check_padding(model,data,n) for data,n in ((train,SIZE),(val,CFG["validation_batch"]))]
        scores,pred,differences=baseline(model,val,item,ck)
        orders=[fingerprint(train.indices[order(train,seed,i)]) for i in range(CFG["extra_epochs"])]
        perm=order(train,seed,0)
        losses=[]
        def finite(_m,_inputs,outputs):
            require(torch.isfinite(outputs).all().item(),"nonfinite train outputs")
        handle=model.head.register_forward_hook(finite)
        try:
            losses.append(update(model,opt,train,perm[:SIZE]))
            t=perf_counter()
            for i in range(1,size+1):
                losses.append(update(model,opt,train,perm[i*SIZE:(i+1)*SIZE]))
            step=(perf_counter()-t)/size
        finally:
            handle.remove()
        require(np.isfinite(losses).all() and state_fingerprint(model)!=initial_hash,"no update")
        sample=subset(val,slice(0,CFG["validation_examples"]))
        small,_=evaluate(model,sample)
        record=dict(seed=seed,source=item,state=initial_hash,rng=rng_hash,shapes=shapes,orders=orders,
                    parameters=sum(x.numel() for x in model.parameters() if x.requires_grad),
                    reference=ck["scores"]["macro_f1"],initial=scores,changed_predictions=differences,
                    validation_prediction_hash=fingerprint(pred),step_seconds=step,train_losses=losses,
                    short_validation_seconds=small["seconds"],short_validation_loss=small["loss"])
        info.append(record)
        print(seed,length,"initial F1",scores["macro_f1"],"changed",differences,"step",step,flush=True)
    output=OUT/"smoke"/datetime.now().strftime(f"context{length}_%Y%m%d_%H%M%S_%f.json")
    output.parent.mkdir(parents=True,exist_ok=True)
    save(output,dict(length=length,protocol=CFG,results=info,data=audit,peak_bytes=peak(),
                     seconds=perf_counter()-start))
    print(output,peak(),flush=True)


def main():
    parser=argparse.ArgumentParser()
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke",action="store_true")
    mode.add_argument("--run",action="store_true")
    parser.add_argument("--length",type=int,choices=CFG["contexts"],required=True)
    parser.add_argument("--seed",type=int,choices=CFG["seeds"])
    args=parser.parse_args()
    if args.run != (args.seed is not None):
        parser.error("only --run requires --seed, --smoke checks all seeds")
    torch.set_num_threads(CFG["cpu_threads"])
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    train,val,audit=datasets()
    if args.run:
        pre=read(OUT/"preflight.json")
        require(pre["data"]==audit and pre["signal_version"]==SIGNAL.stat().st_mtime_ns
                and pre["normalization"]==train.parameters, "preflight data mismatch")
    if args.smoke:
        smoke(args.length,train,val,audit)
    else:
        seed,length=args.seed,args.length
        item,ck=source(seed,train,val)
        fit(OUT/f"E06_c{length}_s{seed}",seed,view(train,length),view(val,length),item,ck)


if __name__=="__main__":
    main()
