"""Yalnız geliştirme kişileri: EEG ani adım ve doğrulama yaş kırılımları."""
import numpy as np
import pandas as pd

AGE_LABELS=("25–34","35–49","50–64","65–79","80+")
AGE_EDGES=(24,34,49,64,79,110)
CHANNELS=("Fpz–Cz","Pz–Oz")


def matrix(y,p):
    return np.bincount(5*y+p,minlength=25).reshape(5,5)


def measures(cm):
    total=cm.sum()
    diag=np.diag(cm)
    denom=cm.sum(0)+cm.sum(1)
    f=np.divide(2*diag,denom,out=np.zeros(5),where=denom>0)
    return diag.sum()/total, f.mean(), f[1]


def analyze(root,out,fig_dir,plt):
    columns=["subject","recording","epoch_index","label_id","final_role","valid",
             "qc_abrupt_step_fpz","qc_abrupt_step_pz"]
    store=root/"data/processed"
    metadata=pd.read_csv(store/"epochs.csv",usecols=columns)
    eligible=metadata.final_role.isin(("train","validation")) & metadata.valid
    rowids=metadata.index[eligible].to_numpy()
    dev=metadata.loc[eligible].reset_index(drop=True)
    assert len(dev)==349584 and set(dev.final_role)=={"train","validation"}
    signal=np.load(store/"eeg.npy",mmap_mode="r",allow_pickle=False)
    peak=np.empty((len(dev),2),dtype=np.float32)
    peak_index=np.empty((len(dev),2),dtype=np.int16)
    above=np.empty((len(dev),2),dtype=np.int16)
    for start in range(0,len(rowids),512):
        stop=min(start+512,len(rowids))
        delta=np.abs(np.diff(signal[rowids[start:stop]],axis=2))
        peak[start:stop]=delta.max(axis=2)
        peak_index[start:stop]=delta.argmax(axis=2)
        above[start:stop]=(delta>75).sum(axis=2)
    old=dev[["qc_abrupt_step_fpz","qc_abrupt_step_pz"]].gt(0).to_numpy()
    assert np.array_equal(peak>75,old) and np.array_equal(above>0,old)
    stats=[]
    rate_rows=[]
    stage_names=np.array(["W","N1","N2","N3","REM"])
    dev["stage"]=stage_names[dev.label_id.to_numpy()]
    for j,channel in enumerate(CHANNELS):
        for group,idx in dev.groupby("final_role").indices.items():
            maxima=peak[idx,j]
            flagged=above[idx,j]>0
            exceed=above[idx,j][flagged]
            stats.append({"channel":channel,"role":group,"epochs":len(idx),
                "flagged_epochs":int(flagged.sum()),"flag_rate":float(flagged.mean()),
                "step_rate":float(above[idx,j].sum()/(len(idx)*2999)),
                "peak_p25_uv":float(np.quantile(maxima,.25)),"peak_median_uv":float(np.median(maxima)),
                "peak_p75_uv":float(np.quantile(maxima,.75)),"peak_p95_uv":float(np.quantile(maxima,.95)),
                "flagged_peak_median_uv":float(np.median(maxima[flagged])),
                "flagged_one_step_share":float((exceed==1).mean()),
                "flagged_peak_75_to_85_share":float((maxima[flagged]<=85).mean())})
        for dimension in ("stage","subject"):
            for (role,key),idx in dev.groupby(["final_role",dimension]).indices.items():
                rate_rows.append({"channel":channel,"role":role,"dimension":dimension,"item":key,
                    "epochs":len(idx),"flagged":int(old[idx,j].sum()),"rate":float(old[idx,j].mean())})
    stats=pd.DataFrame(stats)
    rates=pd.DataFrame(rate_rows)
    stats.to_csv(out/"abrupt_step_distribution.csv",index=False)
    rates.to_csv(out/"abrupt_step_rates.csv",index=False)
    def save(name,fig):
        fig.tight_layout()
        fig.savefig(fig_dir/f"{name}.png",dpi=145)
        plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4),sharey=True)
    maxi=max(160,float(np.quantile(peak,.995)))
    bins=np.r_[np.linspace(0,maxi,34),float(peak.max())+1] if peak.max()>maxi else np.linspace(0,maxi,35)
    for j,ax in enumerate(axes):
        for role,title in (("train","Eğitim"),("validation","Doğrulama")):
            subset=peak[dev.final_role.eq(role).to_numpy(),j]
            ax.hist(subset,bins=bins,weights=np.ones(len(subset))*100/len(subset),
                    histtype="step",label=title)
        ax.axvline(75,linestyle="--",color="tab:red",label="Mevcut 75 µV")
        ax.set(title=CHANNELS[j],xlabel="Epoch içindeki en büyük |ΔEEG| (µV)",ylabel="Epoch payı (%)")
        ax.legend()
    save("10_ani_adim_dagilimi",fig)
    fig,axes=plt.subplots(2,2,figsize=(11,6),sharey='row')
    for j,channel in enumerate(CHANNELS):
        training=dev.final_role.eq("train").to_numpy()
        candidates=np.flatnonzero(training & old[:,j] & dev.stage.eq("N2").to_numpy())
        typical=int(candidates[np.argmin(np.abs(peak[candidates,j]-np.median(peak[candidates,j])))])
        same=(dev.subject.eq(dev.subject.iloc[typical]) & dev.stage.eq("N2")).to_numpy()
        negatives=np.flatnonzero(training & same & ~old[:,j])
        if not len(negatives):
            negatives=np.flatnonzero(training & dev.stage.eq("N2").to_numpy() & ~old[:,j])
        negative=int(negatives[np.argmin(np.abs(peak[negatives,j]-np.median(peak[negatives,j])))])
        for k,index in enumerate((typical,negative)):
            ax=axes[j,k]
            center=int(peak_index[index,j]+1)
            lo=max(0,center-50)
            hi=min(3000,center+51)
            ax.plot((np.arange(lo,hi)-center)/100,signal[rowids[index],j,lo:hi],lw=.9)
            ax.axvline(0,color="tab:red",ls="--",lw=.8)
            marker="Bayraklı" if k==0 else "Bayraksız"
            row=dev.iloc[index]
            ax.set(title=f"{channel} · {marker} · {row.recording} e{row.epoch_index}\nN2, max |Δ| {peak[index,j]:.1f} µV",
                   xlabel="En büyük adıma göre zaman (sn)",ylabel="EEG (µV)")
    save("11_ani_adim_gercek_eeg",fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    for ax,channel in zip(axes,CHANNELS):
        classes=rates[rates.channel.eq(channel)&rates.dimension.eq("stage")]
        (100*classes.pivot(index="item",columns="role",values="rate").reindex(stage_names)).plot.bar(ax=ax,rot=0)
        ax.set(title=channel,xlabel="Uyku evresi",ylabel="Ani adım bayraklı epoch (%)")
    save("12_ani_adim_sinif",fig)
    fig,ax=plt.subplots(figsize=(13,5))
    individuals=rates[rates.dimension.eq("subject")]
    values=individuals.pivot(index=["role","item"],columns="channel",values="rate")
    ax.plot(np.arange(len(values)),100*values["Fpz–Cz"],".",label="Fpz–Cz")
    ax.plot(np.arange(len(values)),100*values["Pz–Oz"],".",label="Pz–Oz")
    boundary=int((values.index.get_level_values(0)=="train").sum())
    ax.axvline(boundary-.5,color="grey",linestyle="--")
    ax.set(title="Kişiye göre ani adım bayrağı · eğitim / doğrulama",xlabel="Katılımcı",ylabel="Bayraklı epoch (%)",
           xticks=np.arange(len(values)),xticklabels=values.index.get_level_values(1))
    ax.tick_params(axis="x",rotation=90,labelsize=7)
    ax.legend()
    save("13_ani_adim_katilimci",fig)
    age_rows=[]
    subjects=pd.read_csv(root/"reports/data_preparation/participants.csv")
    val_ages=subjects[subjects.pool.eq("final") & subjects.role.eq("validation")].set_index("subject").age
    for name in ("E01","E02","E03"):
        preds=pd.read_csv(out/name/"validation_predictions.csv")
        assert set(preds.subject)==set(val_ages.index)
        groups=pd.cut(preds.subject.map(val_ages),AGE_EDGES,labels=AGE_LABELS)
        for band in AGE_LABELS:
            rows=preds[groups.eq(band)]
            matrices=np.asarray([matrix(k.label_id.to_numpy(),k.prediction_id.to_numpy())
                                 for _,k in rows.groupby("subject")])
            n=len(matrices)
            entry={"id":name,"age_band":band,"participants":n,"epochs":len(rows),
                   "n1_support":int(rows.label_id.eq(1).sum()),"reported":n>=3}
            if n>=3:
                acc,mf1,n1f=measures(matrices.sum(axis=0))
                individual=[measures(cm)[1] for cm in matrices]
                entry.update(accuracy=acc,macro_f1=mf1,n1_f1=n1f,
                             subject_macro_min=min(individual),subject_macro_max=max(individual))
            age_rows.append(entry)
    ages=pd.DataFrame(age_rows)
    ages.to_csv(out/"age_group_metrics.csv",index=False)
    displayed=ages[ages.reported]
    if not displayed.empty:
        fig,axes=plt.subplots(1,2,figsize=(12,4),sharey=True)
        ax=axes[0]
        displayed.pivot(index="age_band",columns="id",values="macro_f1").plot.bar(ax=ax,rot=0,ylim=(0,1))
        groups_n=displayed.drop_duplicates("age_band").set_index("age_band").participants
        ax.set_xticklabels([f"{t.get_text()} (n={groups_n[t.get_text()]})" for t in ax.get_xticklabels()])
        ax.set(title="Yaş gruplarına göre doğrulama",xlabel="Yaş (yıl), kişi sayısı",ylabel="Macro-F1")
        flagged_metrics=pd.read_csv(out/"quality_metrics.csv")
        flags=flagged_metrics.pivot(index="group",columns="id",values="macro_f1").rename(
            index={"flagged":"Bayraklı","unflagged":"Bayraksız"})
        flags.plot.bar(ax=axes[1],rot=0,ylim=(0,1))
        axes[1].set(title="Fpz–Cz kalite bayrağına göre doğrulama",xlabel="Kalite grubu",ylabel="Macro-F1")
        save("14_yas_gruplari",fig)
    behavior=[]
    for r in stats.itertuples():
        behavior.append(f"- {r.channel}, {r.role}: {r.flagged_epochs:,}/{r.epochs:,} epoch (%{100*r.flag_rate:.2f}); "
                        f"tüm ardışık adımların %{100*r.step_rate:.3f}’ü >75 µV. "
                        f"Epoch maksimumu medyanı {r.peak_median_uv:.1f} µV, p95 {r.peak_p95_uv:.1f} µV. "
                        f"Bayraklıların %{100*r.flagged_one_step_share:.1f}’inde tek aşım ve "
                        f"%{100*r.flagged_peak_75_to_85_share:.1f}’inde maksimum 75–85 µV.")
    age_text=[]
    for band,group in ages.groupby("age_band",sort=False):
        n=int(group.participants.iloc[0])
        count=int(group.epochs.iloc[0])
        line=f"- {band} yaş: {n} kişi, {count:,} epoch."
        if n>=3:
            line+=" "+"; ".join(f"{r.id} Macro-F1 {r.macro_f1:.3f} (kişi min–maks "
                f"{r.subject_macro_min:.3f}–{r.subject_macro_max:.3f})" for r in group.itertuples())+"."
        else:
            line+=" En az 3 kişi olmadığı için grup skoru raporlanmadı."
        age_text.append(line)
    return f"""## Geliştirme verisinde ani adım incelemesi

Yalnız 54 eğitim ve 12 doğrulama kişisinin geçerli epoch'ları. Ani adım, aynı epoch içerisinde ardışık iki doğal kalibre örnek arasındaki mutlak farktır. Her kanalın 75 µV bayrağı ham eşik hesabıyla bire bir yeniden üretildi. Epoch sınırını geçen farklar dahil edilmedi.

{chr(10).join(behavior)}

Tek bir aşım tüm 30 saniyelik bölümü işaretleyebildiğinden, yüksek epoch oranı doğrudan artefakt oranı olarak okunamaz. Fpz–Cz ve Pz–Oz oranlarının farklı olması, eşik duyarlılığının montaja göre değiştiğini gösterir. Bu çalışma için uzman artefakt etiketleri bulunmadığından 75 µV’nin özgüllüğü veya klinik uygunluğu belirlenemez. Eşiği kesin eleme kuralı olarak kullanmak aşırı dışlama riski taşır. Eşik ve filtreleme değişmedi, veri çıkarılmadı.

[Adım dağılımı](../experiments/cnn_stage05/abrupt_step_distribution.csv) · [Evre ve kişi oranları](../experiments/cnn_stage05/abrupt_step_rates.csv) · [Gerçek EEG karşılaştırması](../experiments/cnn_stage05/figures/11_ani_adim_gercek_eeg.png)

## Yaşa göre doğrulama

Aşama 03 yaş dilimleri ve en az 3 kişi ölçütü kullanıldı. Kişi Macro-F1 aralığı betimseldir; üç veya dört kişilik gruplar yüksek örnekleme belirsizliği taşır. Epoch sayısının yüksek oluşu bağımsız kişi sayısını artırmaz. Yaş aralığı, evre desteği ve kayıt kalitesi birlikte değişebilir. Grup sonuçları model seçim ölçütü değildir.

{chr(10).join(age_text)}

[Yaş kırılımı ve evre desteği](../experiments/cnn_stage05/age_group_metrics.csv)
"""

