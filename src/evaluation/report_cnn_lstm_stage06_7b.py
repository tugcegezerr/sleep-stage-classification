"""Build paired tables and validation figures from audited 06.7-B runs."""
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"experiments/cnn_lstm_stage06_7b"
OLD=OUT.parent/"cnn_lstm_stage06_7a"
arms=["ce","focal"]
colors=["#24507a","#bd5022"]
labels=["W","N1","N2","N3","REM"]
seeds=[20261210,20261211,20261212]
metrics=["accuracy","macro_f1","weighted_f1","balanced_accuracy","kappa","loss"]


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def save(name,obj):
    (OUT/name).write_text(json.dumps(obj,indent=2,allow_nan=False),encoding="utf8")


def collect():
    runs,rows,people,matrices,checks=[],[],[],[],[]
    for seed in seeds:
        for arm in arms:
            d=OUT/f"E06_{arm}_s{seed}"
            a=read(d/"audit.json")
            e=read(d/"evaluation.json")
            source=read(d/"config.json")["source"]
            hashes={**a["hashes"],"evaluation.json":a["evaluation_sha256"]}
            for k,h in hashes.items():
                if hashlib.sha256((d/k).read_bytes()).hexdigest()!=h:
                    raise ValueError(d/k)
            if not all(a["replay"][k]["matches"]==65082 for k in ("best","last")):
                raise ValueError(d)
            if not all(a[k] for k in ("rng_match","resume_equals_last","optimizer_steps_match","batchnorm_steps_match")):
                raise ValueError(d)
            if source!=read(OLD/"candidate.json")["seeds"][str(seed)]:
                raise ValueError("wrong reference")
            key=dict(seed=seed,arm=arm)
            checks.append(dict(**key,source=source,selected_epoch=e["best_epoch"],
                               selected_path=(d/"best.pt").relative_to(ROOT).as_posix(),
                               paths={k:(d/k).relative_to(ROOT).as_posix() for k in hashes},
                               hashes=hashes,replay=a["replay"]))
            runs.append(dict(**key,prior=source["epoch"],initial=e["initial"]["macro_f1"],
                             new_epoch=e["best_new_epoch"],new=e["best_new_macro_f1"],
                             selected_epoch=e["best_epoch"],selected=e["best"],epochs=e["epoch"],
                             steps=e["step"],train_s=e["seconds"],process_s=a["process_seconds"],
                             inference_s=a["replay"]["best"]["seconds"],peak_gib=a["peak_gib"],
                             audit_s=a["audit_seconds"],parameters=e["parameters"]))
            for i,r in enumerate([e["initial"],*e["history"]]):
                cm=np.asarray(r["confusion"])
                row={k:r[k] for k in metrics}
                for c in r["classes"]:
                    for k in ("precision","recall","f1","support"):
                        row[c["label"]+"_"+k]=c[k]
                row.update(N1_to_W=cm[1,0],N1_to_N2=cm[1,2],W_to_N1=cm[0,1],N2_to_N1=cm[2,1])
                for stage,n in [("epoch",i),("initial",0),("new",e["best_new_epoch"]),("selected",e["best_epoch"])]:
                    if i!=n:
                        continue
                    index=dict(**key,stage=stage,epoch=i)
                    rows.append(dict(**index,**row))
                    people.extend(dict(**index,**p) for p in r["participants"])
                    matrices.extend(dict(**index,actual=l,**dict(zip(labels,cm[j]))) for j,l in enumerate(labels))
    save("checkpoints.json",checks)
    return tuple(map(pd.DataFrame,(runs,rows,people,matrices)))


def tables(runs,df,people,cm):
    for name,frame in zip(("runs","metrics","participants","confusion"),(runs,df,people,cm)):
        frame.to_csv(OUT/(name+".csv"),index=False)
    selected=df[df.stage!="epoch"].drop(columns="epoch")
    def stats(frame,keys,name):
        result=frame.groupby(keys).agg(["mean","std"])
        result.columns=["_".join(c) for c in result.columns]
        result.to_csv(OUT/(name+".csv"))
    stats(selected.drop(columns="seed"),["stage","arm"],"summary")
    stats(runs.drop(columns="seed"),["arm"],"cost_summary")
    stats(people[people.stage!="epoch"].drop(columns=["seed","epoch"]),["stage","subject","arm"],"participant_summary")
    for frame,keys,name in [(selected,["stage","seed"],"paired_deltas"),
                            (df[df.stage=="epoch"].drop(columns="stage"),["epoch","seed"],"common_epochs")]:
        ce,w=[frame[frame.arm==a].drop(columns="arm").set_index(keys) for a in arms]
        diff=(w-ce).dropna().reset_index()
        diff.to_csv(OUT/(name+".csv"),index=False)
        stats(diff.drop(columns="seed"),keys[0],name+"_summary")
    parts=people[people.stage!="epoch"].drop(columns="epoch")
    keys=["stage","seed","subject"]
    ce,fo=[parts[parts.arm==arm].drop(columns="arm").set_index(keys) for arm in arms]
    delta=(fo-ce).reset_index()
    delta.to_csv(OUT/"participant_deltas.csv",index=False)
    stats(delta.drop(columns="seed"),["stage","subject"],"participant_delta_summary")
    stats(cm[cm.stage!="epoch"].drop(columns=["epoch","seed"]),["stage","arm","actual"],"confusion_summary")
    prior=read(OLD/"cost.json")["total_mixed_s"]
    prior_audit=read(OLD/"cost.json")["audit_s"]
    save("cost.json",dict(previous_7a_audit_s=prior_audit,
         total_with_7a_7b_audits_s=prior+prior_audit+runs.process_s.sum()+runs.audit_s.sum(),
         prior_mixed_s=prior,process_s=runs.process_s.sum(),
         total_mixed_s=prior+runs.process_s.sum(),train_s=runs.train_s.sum(),
         audit_s=runs.audit_s.sum(),steps=int(runs.steps.sum()),epochs=int(runs.epochs.sum())))


def finish(fig,name):
    fig.tight_layout()
    fig.savefig(OUT/(name+".png"),dpi=160,bbox_inches="tight")
    plt.close(fig)


def figures(runs,df,people,cm):
    fig,axes=plt.subplots(1,3,figsize=(12,3.6),sharey=True)
    for ax,seed in zip(axes,seeds):
        for arm,color in zip(arms,colors):
            sub=df.query("stage=='epoch' and seed==@seed and arm==@arm")
            ax.plot(sub.epoch,sub.macro_f1,"o-",color=color,label=arm)
        ax.set(title=str(seed),xlabel="Ek epoch",xticks=range(6))
    axes[0].set_ylabel("Doğrulama Macro-F1")
    axes[-1].legend()
    finish(fig,"epochs")
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for ax,stage in zip(axes,("new","selected")):
        data=df[df.stage==stage].set_index(["seed","arm"])
        cols=["macro_f1","N1_precision","N1_recall","N1_f1","N3_f1","REM_f1"]
        delta=data.xs("focal",level=1)[cols]-data.xs("ce",level=1)[cols]
        delta.T.plot.bar(ax=ax,rot=28,color=["#164e63","#d97706","#638741"],width=.75)
        ax.axhline(0,color="0.3",lw=.8)
        ax.set(title="En iyi yeni epoch" if stage=="new" else "Başlangıç dahil seçim",
               ylabel="Focal − CE",xlabel="")
        ax.legend(fontsize=8)
    finish(fig,"paired")
    for stage in ("initial","new","selected"):
        data=df[df.stage==stage]
        fig,axes=plt.subplots(2,2,figsize=(15,7))
        for ax,cols,title in zip(axes.flat,[metrics[:5]]+[[l+"_"+k for l in labels] for k in ("precision","recall","f1")],
                                 ["Doğrulama","Precision","Recall","F1"]):
            values=data.groupby("arm")[cols]
            mean=values.mean().T
            std=values.std().T
            if title!="Doğrulama":
                mean.index=std.index=labels
            mean.plot.bar(ax=ax,yerr=std,color=colors,rot=14,legend=False,fontsize=8,capsize=2)
            ax.set(title=title,ylim=(0,1.06))
        axes[0,0].legend(loc="lower right")
        finish(fig,"metrics_"+stage)
        fig,axes=plt.subplots(2,3,figsize=(11,7))
        for i,arm in enumerate(arms):
            for j,seed in enumerate(seeds):
                ax=axes[i,j]
                m=cm.query("stage==@stage and seed==@seed and arm==@arm")[labels].to_numpy()
                pct=m/m.sum(axis=1,keepdims=True)
                ax.imshow(pct,cmap="Blues",vmin=0,vmax=1)
                for x,y in np.ndindex(m.shape):
                    ax.text(y,x,str(m[x,y]),ha="center",va="center",fontsize=8,
                            color="white" if pct[x,y]>.55 else "black")
                ax.set(xticks=range(5),yticks=range(5),xticklabels=labels,yticklabels=labels,
                       title=f"{seed} · {arm}",xlabel="Tahmin",ylabel="Gerçek")
        finish(fig,"confusion_"+stage)
        fig,ax=plt.subplots(figsize=(10,4))
        p=people[people.stage==stage].groupby(["subject","arm"]).macro_f1
        p.mean().unstack().plot.bar(ax=ax,yerr=p.std().unstack(),color=colors,capsize=2,rot=25)
        ax.set(xlabel="Katılımcı",ylabel="Macro-F1",ylim=(0,1))
        finish(fig,"participants_"+stage)
    fig,axes=plt.subplots(1,3,figsize=(11,3.5))
    for ax,k in zip(axes,["train_s","inference_s","peak_gib"]):
        runs.pivot(index="seed",columns="arm",values=k).plot.bar(ax=ax,color=colors,rot=20,legend=False)
        ax.set(title=k,xlabel="")
    axes[-1].legend(loc="lower right")
    finish(fig,"cost")


if __name__=="__main__":
    frames=collect()
    tables(*frames)
    figures(*frames)
