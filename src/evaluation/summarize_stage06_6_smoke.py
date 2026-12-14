"""Pair technical measurements and project time. No training or data access."""
import json
from pathlib import Path
import math
import pandas as pd
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"experiments/cnn_lstm_stage06_6"
CFG=json.loads((ROOT/"configs/cnn_lstm_stage06_6.json").read_bytes())


def summarize():
    files=[sorted((OUT/"smoke").glob(f"context{length}_*.json"))[-1] for length in CFG["contexts"]]
    left,right=[json.loads(p.read_bytes()) for p in files]
    assert left["data"]==right["data"] and left["protocol"]==right["protocol"]==CFG
    assert [left["length"],right["length"]]==[5,10]
    rows=[]
    for seed,a,b in zip(CFG["seeds"],left["results"],right["results"],strict=True):
        assert a["seed"]==b["seed"]==seed
        assert all(a[k]==b[k] for k in ("source","reference","state","rng","orders","parameters"))
        assert a["initial"]["macro_f1"]==a["reference"] and not a["changed_predictions"]
        for trial,x in ((left,a),(right,b)):
            assert len(x["train_losses"])==CFG["timed_batches"]+1 and np.isfinite(x["train_losses"]).all()
            assert np.isfinite(x["short_validation_loss"]) and x["parameters"]==15605
            assert sum(map(sum,x["initial"]["confusion"]))==65082
            t=trial["length"]
            for shape,n in zip(x["shapes"],[32,48],strict=True):
                assert shape["input"]==[n,t,1,3000] and shape["mask"]==[n,t]
                assert 0<shape["masked"]<n*t and shape["encoded"]+shape["masked"]==n*t
            rows.append(dict(seed=seed,context=t,source_epoch=x["source"]["epoch"],
                             reference=x["reference"],initial=x["initial"]["macro_f1"],
                             delta=x["initial"]["macro_f1"]-x["reference"],changed=x["changed_predictions"],
                             train_ms=x["step_seconds"]*1000,validation_1200_s=x["short_validation_seconds"],
                             initial_eval_s=x["initial"]["seconds"],parameters=x["parameters"]))
    summary={}
    df=pd.DataFrame(rows)
    df.to_csv(OUT/"smoke_runs.csv",index=False)
    for trial,path in zip([left,right],files):
        t=trial["length"]
        sub=df[df.context==t]
        step=sub.train_ms.mean()/1000
        ev=sub.initial_eval_s.mean()
        epoch=math.ceil(133309/CFG["batch_size"])*step + ev
        summary[t]=dict(input=path.name,mean=sub.initial.mean(),std=sub.initial.std(),
            delta_mean=sub.delta.mean(),delta_std=sub.delta.std(),step_ms=step*1000,
            validation_1200_s=sub.validation_1200_s.mean(),initial_s=ev,
            peak_gib=trial["peak_bytes"]/2**30,smoke_s=trial["seconds"],
            epoch_s_est=epoch,**{f"run_{n}_min_est":(n*epoch+3*ev)/60 for n in (3,5)})
    total={str(n):sum(3*x[f"run_{n}_min_est"] for x in summary.values()) for n in (3,5)}
    obj=dict(contexts=summary,six_runs_minutes_est=total,paired="PASS")
    (OUT/"smoke_summary.json").write_text(json.dumps(obj,indent=2,allow_nan=False))
    print(df.to_string(index=False))
    print(json.dumps(obj,indent=2))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Use standard Python with assertions enabled")
    summarize()
