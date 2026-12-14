"""Summarize audited validation outputs only. This entry point never trains a model."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from verify_cnn_lstm_stage06_6 import s, OUT, inputs, scores, confusion

ARMS = ["c5", "c10"]
NAMES = {"c5": "5 b\u00f6l\u00fcm", "c10": "10 b\u00f6l\u00fcm"}
COLORS = {"c5": "#005979", "c10": "#bb450c"}
SEEDS = s.CFG["seeds"]
LABELS = ["W","N1","N2","N3","REM"]
METRICS = ["accuracy","macro_f1","weighted_f1","balanced_accuracy","kappa"]
FIG = OUT/"figures"


def save(frame, filename):
    frame.to_csv(OUT/(filename+".csv"),index=False)


def aggregate(frame, groups, columns):
    tbl = frame.groupby(groups,sort=False)[columns].agg(["mean","std"])
    tbl.columns = ["_".join(c) for c in tbl.columns]
    return tbl.reset_index()


def collect(val):
    runs, classes, subjects, matrices, epochs, checkpoints = [], [], [], [], [], []
    for seed in SEEDS:
        for arm in ARMS:
            folder = OUT/f"E06_{arm}_s{seed}"
            audit = s.read(folder/"audit.json")
            cfg = s.read(folder/"config.json")
            e = s.read(folder/"evaluation.json")
            assert s.sha256(folder/"evaluation.json") == audit["evaluation_sha256"]
            assert all(s.sha256(folder/k)==v for k,v in audit["hashes"].items())
            assert audit["resume_equals_last"] and audit["rng_match"] and audit["optimizer_steps_match"]
            assert audit["seed"]==seed and audit["length"]==int(arm[1:])
            assert all(audit["replay"][k]["matches"]==65082 for k in ("best","last"))
            rows = [e["initial"], *e["history"]]
            b,n = e["best_epoch"],e["best_new_epoch"]
            key = dict(seed=seed,arm=arm)
            rel = folder.relative_to(s.ROOT).as_posix()
            checkpoints.append(dict(**key,source=cfg["source"],selected_extra_epoch=b,
                                    selected_origin="new" if b else "source",directory=rel,
                                    selected_path=f"{rel}/best.pt",hashes=audit["hashes"]))
            for i, row in enumerate(rows):
                epochs.append(dict(**key,extra_epoch=i,validation_loss=row["loss"],
                                   train_loss=row.get("train_loss"),lr=row.get("lr"),
                                   order_sha256=row.get("order_hash"),seconds=row["seconds"],
                                   **{k:row[k] for k in METRICS}))
            run = dict(**key,source_epoch=cfg["source"]["epoch"],extra_epochs=e["epoch"],
                       steps=e["step"],stop="patience+cap" if e["stale"]==3 and e["epoch"]==5 else ("patience" if e["stale"]==3 else "cap"),
                       reference=e["reference_macro_f1"],initial=rows[0]["macro_f1"],new_epoch=n,new_f1=rows[n]["macro_f1"],
                       selected_epoch=b,selected_path=f"{rel}/best.pt",
                       initial_to_new=rows[n]["macro_f1"]-rows[0]["macro_f1"],
                       initial_to_selected=e["best"]-rows[0]["macro_f1"],
                       **{k:rows[b][k] for k in METRICS},parameters=e["parameters"],
                       train_seconds=e["seconds"],process_seconds=audit["process_seconds"],
                       step_ms=1000*e["seconds"]/e["step"],peak_gib=audit["peak_gib"],
                       inference_seconds=e["final"]["seconds"],audit_seconds=audit["audit_seconds"])
            for stage, index in (("initial",0),("new",n),("selected",b)):
                group = dict(**key,stage=stage,extra_epoch=index)
                pred = np.load(folder/f"validation_{index}.npy")
                cm = confusion(val.labels,pred)
                m = scores(cm)
                assert m["confusion"] == rows[index]["confusion"] and m["macro_f1"] == rows[index]["macro_f1"]
                if stage=="selected":
                    assert np.array_equal(pred,np.load(folder/"validation_best.npy"))
                for c in m["classes"]:
                    classes.append(dict(**group,**c))
                    if c["label"]=="N1":
                        run[stage+"_n1"] = c["f1"]
                for actual, counts in zip(LABELS,cm):
                    matrices.append(dict(**group,actual=actual,**dict(zip(LABELS,counts))))
                for person in np.unique(val.subjects):
                    mask = val.subjects==person
                    pm = scores(confusion(val.labels[mask],pred[mask]))
                    subjects.append(dict(**group,subject=person,epochs=int(mask.sum()),
                                         **{k:pm[k] for k in METRICS},n1=pm["classes"][1]["f1"]))
            runs.append(run)
    df, cls, sub, cms, hist = map(pd.DataFrame,[runs,classes,subjects,matrices,epochs])
    assert len(sub)==216 and sub.subject.nunique()==12
    s.save(OUT/"checkpoints.json",checkpoints)
    for data,name in [(df,"runs"),(cls,"classes"),(sub,"participants"),(cms,"confusion"),(hist,"epochs")]:
        save(data,name)
    columns = ["reference","initial","new_f1","initial_to_selected",*METRICS,"initial_n1","new_n1","selected_n1","train_seconds",
               "process_seconds","step_ms","peak_gib","inference_seconds","extra_epochs"]
    save(aggregate(df,["arm"],columns),"summary")
    save(aggregate(cls,["stage","arm","label"],["precision","recall","f1"]),"class_summary")
    save(aggregate(sub,["stage","arm","subject"],METRICS+["n1"]),"participant_summary")
    pairs = pd.DataFrame(index=pd.Index(SEEDS,name="seed"))
    for field in ["reference","initial","new_f1","initial_to_selected",*METRICS,"new_n1","selected_n1","process_seconds","step_ms",
                  "train_seconds","peak_gib","inference_seconds"]:
        pivot=df.pivot(index="seed",columns="arm",values=field)
        pairs[field+"_delta"]=pivot.c10-pivot.c5
    assert (df.query("arm == 'c5'").initial==df.query("arm == 'c5'").reference).all()
    common=hist.pivot(index=["seed","extra_epoch"], columns="arm", values="macro_f1").dropna().reset_index()
    common["delta"]=common.c10-common.c5
    save(common,"common_epochs")
    save(aggregate(common,["extra_epoch"],["c5","c10","delta"]).merge(
        common.groupby("extra_epoch").size().reset_index(name="seeds")),"common_summary")
    save(pairs.reset_index(),"paired_deltas")
    compare = []
    for row in runs:
        group = hist[(hist.seed==row["seed"]) & (hist.arm==row["arm"])]
        for stage,number in [("initial",0),("new",row["new_epoch"]),("selected",row["selected_epoch"])]:
            rec = group[group.extra_epoch==number].iloc[0]
            compare.append(dict(seed=row["seed"],arm=row["arm"],stage=stage,extra_epoch=number,
                                **{k:rec[k] for k in METRICS}))
    save(pd.DataFrame(compare),"metrics")
    save(aggregate(pd.DataFrame(compare),["stage","arm"],METRICS),"metric_summary")
    save(pairs.agg(["mean","std"]).T.rename_axis("c10_minus_c5").reset_index(),"delta_summary")
    return df, cls, sub, cms, hist


def costs(df):
    previous=s.read(s.ROOT/"experiments/cnn_lstm_stage06_5/cost.json")
    prior=previous["cumulative_mixed_seconds"]
    new=df.process_seconds.sum()
    s.save(OUT/"cost.json",dict(prior_mixed_seconds=prior,stage06_6_process=new,
        cumulative_mixed_seconds=prior+new,stage06_6_train_seconds=df.train_seconds.sum(),
        extra_epochs=int(df.extra_epochs.sum()),audit_only_seconds=df.audit_seconds.sum(),
        steps=int(df.steps.sum())))
    fig,axes=plt.subplots(1,3,figsize=(11,3.4),layout="constrained")
    for ax,field,title in zip(axes,["step_ms","process_seconds","peak_gib"],
                              ["Batch (ms)","S\u00fcre\u00e7 (sn)","Tepe bellek (GiB)"]):
        for i,arm in enumerate(ARMS):
            data=df[df.arm==arm]
            ax.bar(np.arange(3)+(i-.5)*.4,data[field],width=.39,color=COLORS[arm],label=NAMES[arm])
        ax.set_xticks(range(3),list(map(str,SEEDS)),fontsize=8)
        ax.set_title(title)
    axes[0].legend(loc="upper left",bbox_to_anchor=(0,-.08),ncol=2)
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG/"cost.png",dpi=180,bbox_inches="tight")
    plt.close(fig)


def plot(df,cls,sub,cms,hist):
    FIG.mkdir(exist_ok=True)
    plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False,
                         "axes.titleweight":"bold","axes.labelcolor":"#243448",
                         "axes.edgecolor":"#c5ced5","font.size":10,"axes.axisbelow":True})
    def finish(fig,name):
        fig.savefig(FIG/(name+".png"),dpi=180,bbox_inches="tight")
        plt.close(fig)

    fig,axes=plt.subplots(3,3,figsize=(12,8.6),layout="constrained",sharex=True,sharey="row")
    for j, seed in enumerate(SEEDS):
        axes[0,j].set_title(str(seed))
        for arm in ARMS:
            part=hist[(hist.seed==seed)&(hist.arm==arm)]
            for k, (field, title) in enumerate([("macro_f1","Doğrulama Macro-F1"),
                                    ("train_loss","Eğitim kaybı"),("validation_loss","Doğrulama kaybı")]):
                ax=axes[k,j]
                ax.plot(part.extra_epoch,part[field],"o-" if arm=="c5" else "s--",
                        color=COLORS[arm],mfc="white",ms=5,lw=1.7,label=NAMES[arm])
                ax.set_xticks(range(6))
                ax.grid(axis="y",color="#e4ebf0")
                if not j:
                    ax.set_ylabel(title)
                if k==2:
                    ax.set_xlabel("Ek epoch")
        axes[0,j].axhline(df[df.seed==seed].reference.iloc[0],color="#6b777c",ls=":",lw=1.2)
    axes[0,0].legend(fontsize=8)
    fig.suptitle("06.6   |   Başlangıç (0) ve ek eğitim",size=15,weight="bold")
    finish(fig,"curves")

    fig,axes=plt.subplots(1,2,figsize=(10,3.7),layout="constrained",sharey=True)
    for ax,field,title in zip(axes,["new_f1","macro_f1"],["Yalnızca yeni epoch’lar","Başlangıç dahil seçim"]):
        pivot=df.pivot(index="seed",columns="arm",values=field)
        for i,seed in enumerate(SEEDS):
            x=pivot.loc[seed,ARMS].to_numpy()
            ax.plot(x,[i,i],color="#94a7ac",lw=2)
            for arm,xx in zip(ARMS,x):
                ax.scatter(xx,i,s=110 if arm=="c5" else 36,color=COLORS[arm],zorder=3,
                           label=NAMES[arm] if i==0 else None)
        ax.set_yticks(range(3),SEEDS)
        ax.set(title=title,xlabel="Doğrulama Macro-F1",ylim=(2.5,-.5))
        ax.grid(axis="x",color="#e4ebf0")
        ax.xaxis.set_major_locator(plt.MaxNLocator(5))
    axes[0].legend(loc="upper left",bbox_to_anchor=(0,-.20),ncol=2)
    finish(fig,"pairs")

    fig,axes=plt.subplots(1,2,figsize=(11,4),layout="constrained",sharey=True)
    for ax,stage,title in zip(axes,["new","selected"],["Yeni epoch’ların en iyisi","Başlangıç dahil seçim"]):
        for i,arm in enumerate(ARMS):
            data=cls[(cls.stage==stage)&(cls.arm==arm)].groupby("label").f1.agg(["mean","std"]).loc[LABELS]
            ax.bar(np.arange(5)+(i-.5)*.37,data["mean"],width=.35,color=COLORS[arm],
                   label=NAMES[arm],yerr=data["std"],capsize=3)
        ax.set_xticks(range(5),LABELS)
        ax.set(title=title,ylim=(0,1.04))
        ax.grid(axis="y",color="#e4ebf0")
    axes[0].set_ylabel("F1 ortalaması ± örneklem SS")
    axes[1].legend(loc="upper left",bbox_to_anchor=(0,-.07),ncol=2)
    finish(fig,"classes")

    fig,axes=plt.subplots(3,2,figsize=(9,11),layout="constrained")
    for row,seed in enumerate(SEEDS):
        for col,arm in enumerate(ARMS):
            ax=axes[row,col]
            mat=cms[(cms.stage=="selected")&(cms.seed==seed)&(cms.arm==arm)][LABELS].to_numpy()
            freq=mat/mat.sum(1,keepdims=True)
            ax.imshow(freq,cmap="Blues",vmin=0,vmax=1,aspect="auto")
            for (i,j),n in np.ndenumerate(mat):
                ax.text(j,i,str(n),ha="center",va="center",color="white" if freq[i,j]>.55 else "#11354d")
            ax.set_xticks(range(5),LABELS)
            ax.set_yticks(range(5),LABELS)
            ax.set_title(f"{seed}   ·   {NAMES[arm]}")
            if col==0:
                ax.set_ylabel("Gerçek")
            if row==2:
                ax.set_xlabel("Tahmin")
    fig.suptitle("Seçilen modeller   |   Hücrelerde adet, renkte satır oranı",weight="bold")
    finish(fig,"confusion")

    fig,axes=plt.subplots(2,1,figsize=(10,6),layout="constrained",sharey=True)
    for ax,stage,title in zip(axes,["new","selected"],["Yeni epoch'lar", "Ba\u015flang\u0131\u00e7 dahil se\u00e7im"]):
        part=sub[sub.stage==stage].groupby(["subject","arm"]).macro_f1.mean().unstack()
        for arm in ARMS:
            ax.scatter(part.index,part[arm],color=COLORS[arm],s=90 if arm=="c5" else 30,label=NAMES[arm])
        ax.set(ylabel="Ortalama Macro-F1",title=title)
        ax.grid(axis="y",color="#e4ebf0")
    axes[1].legend(loc="upper left",bbox_to_anchor=(0,-.08),ncol=2)
    finish(fig,"participants")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Checks must be enabled")
    assert s.read(OUT/"preflight.json")["inputs"] == inputs()
    train,val,audit = s.datasets()
    tables = collect(val)
    costs(tables[0])
    plot(*tables)
    print(tables[0].to_string(index=False,columns=["seed","arm","initial","new_f1","macro_f1","selected_n1"]))

