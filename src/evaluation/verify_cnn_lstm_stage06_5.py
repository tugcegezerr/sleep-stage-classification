"""Stage 06.5 preflight and independent reload checks. No optimizer updates."""
import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
import train_cnn_lstm_stage06_5 as s
from train_pilot_cnn import confusion, scores

OUT = s.OUT
PARENT = (s.ROOT/s.CFG["selection"]).parent
SMOKE = OUT/"smoke_20261212_202903_272480.json"


def dump(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2), encoding="utf-8")
    tmp.replace(path)


def inputs():
    return {p.relative_to(s.ROOT).as_posix():s.sha256(p) for p in [
        *sorted(x for x in PARENT.rglob("*") if x.is_file()),
        Path(s.__file__), s.ROOT/"configs/cnn_lstm_stage06_5.json",
        s.ROOT/"data/splits/final_subjects.json", s.ROOT/"configs/stage03_training_statistics.json", SMOKE]}


def preflight(train, val):
    smoke = s.read(SMOKE)
    assert smoke["protocol"] == s.CFG
    checked = []
    for seed, record in zip(s.CFG["seeds"], smoke["results"], strict=True):
        item, ck = s.source(seed, train, val)
        assert item == record["source"] and seed == record["seed"]
        pair = []
        for arm in ("single", "dual"):
            m, o = s.initialize(seed, arm, ck)
            assert isinstance(o, torch.optim.AdamW) and not o.state
            assert all(g["lr"] == 0.001 and g["weight_decay"] == 0.0001 for g in o.param_groups)
            assert m.encoder[0].weight.requires_grad
            assert sum(p.numel() for p in m.parameters()) == record[arm]["parameters"]
            data = train.for_arm(arm)
            assert [s.fingerprint(data.indices[s.order_for(data, seed, i)]) for i in range(5)] == record["order_sha256"]
            pair.append((m,torch.get_rng_state()))
        assert torch.equal(pair[0][1],pair[1][1]) and record["dual"]["pz_nonzero"] == 372
        match = s.compare_initial([m for m,_ in pair],train,val,seed)
        print(seed,item,match,flush=True)
        checked.append(dict(seed=seed,source=item,initial=match))
    norm = s.audit_moments(train)
    assert norm == smoke["normalization"]
    path = OUT/"preflight.json"
    report = dict(checks=checked,normalization=norm,inputs=inputs(),roles=[54,12,12],
                  overlaps=0,train=s.fingerprint(train.indices),validation=s.fingerprint(val.indices))
    if path.exists():
        assert s.read(path) == report
    else:
        dump(path, report)
    print("preflight PASS", norm)



def verify(seed, arm, train, val):
    started = perf_counter()
    pre = s.read(OUT/"preflight.json")
    assert pre["inputs"] == inputs()
    item, ck = s.source(seed, train, val)
    model, opt = s.initialize(seed, arm, ck)
    initial_rng = torch.get_rng_state()
    val = val.for_arm(arm)
    folder = OUT/f"E06_{arm}_s{seed}"
    e = s.read(folder/"evaluation.json")
    cfg = s.read(folder/"config.json")
    assert cfg["seed"] == seed and cfg["arm"] == arm
    assert cfg["source"] == item and cfg["protocol"] == s.CFG
    assert cfg["normalization"] == train.parameters == val.parameters
    assert cfg["train"] == pre["train"] and cfg["validation"] == pre["validation"]
    assert cfg["signal_version"] == s.SIGNAL.stat().st_mtime_ns
    assert cfg["metadata_version"] == (s.ROOT/"data/processed/epochs.csv").stat().st_mtime_ns
    assert e["parameters"] == sum(p.numel() for p in model.parameters())
    assert e["wall"] > e["seconds"] > 0 and e["peak"] > 0
    assert e["initial"]["macro_f1"] == ck["scores"]["macro_f1"]
    assert all(s.sha256(folder/k)==v for k,v in e["hashes"].items())
    assert set(e["hashes"]) == {"best.pt","last.pt","resume.pt"}
    steps = e["step"]
    assert e["batch"] == 0 and steps == e["epoch"]*4166 and 3 <= e["epoch"] <= 5
    assert e["epoch"] == len(e["history"])
    ref = np.load((s.ROOT/item["path"]).parent/"validation_best.npy")
    best, stale = 0, 0
    rows = [e["initial"], *e["history"]]
    for i, row in enumerate(rows):
        pred = np.load(folder/f"validation_{i}.npy")
        assert pred.shape == (65082,) and np.isin(pred, range(5)).all()
        assert all(row[k]==v for k,v in scores(confusion(val.labels, pred)).items())
        if i == 0:
            assert np.array_equal(pred, ref)
            continue
        assert row["extra_epoch"] == i and row["lr"] == 0.001 and stale < 3
        assert np.isfinite([row["loss"],row["train_loss"]]).all()
        assert row["order_hash"] == s.fingerprint(train.indices[s.order_for(train,seed,i-1)])
        if row["macro_f1"] > rows[best]["macro_f1"]:
            best, stale = i, 0
        else:
            stale += 1
    assert e["stale"] == stale and (stale == 3 or len(rows)==6)
    assert best == e["best_epoch"] and e["best"] == rows[best]["macro_f1"] == e["final"]["macro_f1"]
    new = max(range(1,len(rows)),key=lambda i:rows[i]["macro_f1"])
    assert new == e["best_new_epoch"]
    if arm=="dual":
        control = OUT/f"E06_single_s{seed}"
        other = s.read(control/"config.json")
        assert all(v==other[k] for k,v in cfg.items() if k!="arm")
        previous = s.read(control/"evaluation.json")
        assert all(a["order_hash"]==b["order_hash"] for a,b in zip(previous["history"],e["history"]))
        assert np.array_equal(np.load(control/"validation_0.npy"),np.load(folder/"validation_0.npy"))

    def load(label):
        state = torch.load(folder/(label+".pt"), map_location="cpu", weights_only=True)
        assert state["config"] == cfg
        return state

    start_state = s.state_fingerprint(model)
    replay = {}
    for label, index in (("best",best),("last",e["epoch"])):
        snap = load(label)
        assert snap["extra_epoch"] == index and snap["scores"]["confusion"] == rows[index]["confusion"]
        model.load_state_dict(snap["state"], strict=True)
        if index == 0:
            assert start_state == s.state_fingerprint(model)
        metrics, pred = s.evaluate_adaptation(model,val,s.CFG["validation_batch"],s.Memory())
        assert np.array_equal(pred, np.load(folder/f"validation_{index}.npy"))
        assert metrics["confusion"] == rows[index]["confusion"] and metrics["participants"] == rows[index]["participants"]
        if label=="best":
            assert np.array_equal(pred,np.load(folder/"validation_best.npy"))
            assert metrics["confusion"] == e["final"]["confusion"]
        replay[label] = dict(extra_epoch=index, matches=len(pred), seconds=metrics["seconds"],
                             macro_f1=metrics["macro_f1"], model_sha256=s.state_fingerprint(model))
    last_fp = s.state_fingerprint(model)
    resume = load("resume")
    model.load_state_dict(resume["state"],strict=True)
    assert s.state_fingerprint(model) == last_fp
    assert all(resume["progress"][k]==v for k,v in e.items() if k in resume["progress"] and k not in ("wall","peak"))
    for key in ("step","batch","epoch","stale","best_epoch","history","loss_sum","best"):
        assert resume["progress"][key] == e[key]
    assert resume["optimizer"]["param_groups"] == opt.state_dict()["param_groups"]
    opt.load_state_dict(resume["optimizer"])
    assert set(opt.state)==set(model.parameters())
    for param, moment in opt.state.items():
        assert int(moment["step"]) == steps
        for key in ("exp_avg","exp_avg_sq"):
            assert moment[key].shape==param.shape and torch.isfinite(moment[key]).all()
    for k, v in resume["state"].items():
        if k.endswith("num_batches_tracked"):
            assert int(v) - int(ck["state"][k]) == steps
    # Only the head dropout consumes Torch RNG; sampler uses keyed NumPy seeds.
    with torch.random.fork_rng(devices=[]):
        torch.set_rng_state(initial_rng)
        dummy = torch.ones(s.SIZE,s.CFG["hidden_size"])
        model.head[0].train()
        for _ in e["history"]:
            for first in range(0,len(train.indices),s.SIZE):
                model.head[0](dummy[:min(s.SIZE,len(train.indices)-first)])
        assert torch.equal(torch.get_rng_state(),resume["rng"])
    pz = int(torch.count_nonzero(model.encoder[0].weight[:,1])) if arm=="dual" else None
    if arm=="dual":
        assert pz > 0
    result = dict(seed=seed,arm=arm,replay=replay,step=steps,rng_match=True,optimizer_steps_match=True,
                  batchnorm_steps_match=True,resume_equals_last=True,pz_nonzero=pz,
                  hashes=e["hashes"],evaluation_sha256=s.sha256(folder/"evaluation.json"),
                  audit_seconds=perf_counter()-started,process_seconds=s.read(folder/"process.json")["process_seconds"],
                  peak_gib=e["peak"]/2**30,initial=e["initial"]["macro_f1"],new=rows[new]["macro_f1"],
                  selected=e["best"])
    dump(folder/"audit.json",result)
    print(seed,arm,"PASS",steps, best,e["epoch"],result["process_seconds"],result["peak_gib"],
          result["initial"],result["new"],result["selected"],flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Do not disable verification assertions")
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed",type=int,choices=s.CFG["seeds"])
    parser.add_argument("--arm",choices=s.CFG["arms"])
    args = parser.parse_args()
    torch.set_num_threads(s.CFG["cpu_threads"])
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.arm and args.seed:
        verify(args.seed,args.arm,*s.datasets())
    elif not args.arm and not args.seed:
        preflight(*s.datasets())
    else:
        parser.error("Expected both --seed and --arm")

