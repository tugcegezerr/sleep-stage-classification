"""Aşama 05 sonuçlarını ortak doğrulama kapsamına karşı denetle ve raporla."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from development_quality import analyze

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"experiments/cnn_stage05"
IDS=("E01","E02","E03")
CLASSES=("W","N1","N2","N3","REM")
NAMES={"E01":"Tam","E02":"Wake kırpma","E03":"Class Weight"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    experiments=[read(OUT/name/"evaluation.json") for name in IDS]
    histories={name:pd.read_csv(OUT/name/"history.csv") for name in IDS}
    reference=read(OUT/"reference.json")
    assert len({item["validation_row_sha256"] for item in experiments}
               | {reference["validation_row_sha256"]})==1
    assert len({item["initial_state_sha256"] for item in experiments})==1
    assert experiments[0]["fit_row_sha256"]==experiments[2]["fit_row_sha256"]
    assert experiments[1]["fit_row_sha256"]!=experiments[0]["fit_row_sha256"]
    assert [item["class_weights"] is not None for item in experiments]==[False,False,True]
    assert all(item["test_rows_loaded_for_model"]==0 and item["checkpoint_reload_verified"] for item in experiments)
    prediction_keys=None
    for exp in experiments:
        name=exp["id"]
        h=histories[name]
        assert np.isfinite(h.select_dtypes("number")).all().all()
        assert int(h.loc[h.val_macro_f1.idxmax(),"epoch"])==exp["best_epoch"]
        prediction=pd.read_csv(OUT/name/"validation_predictions.csv")
        key=prediction[["subject","recording","epoch_index","label_id","quality_flag"]]
        if prediction_keys is not None:
            pd.testing.assert_frame_equal(key,prediction_keys)
        prediction_keys=key
        confusion=np.bincount(5*prediction.label_id+prediction.prediction_id,minlength=25).reshape(5,5)
        assert confusion.tolist()==exp["validation"]["confusion"] and confusion.sum()==65082
    metrics=["accuracy","macro_f1","weighted_f1","balanced_accuracy","kappa"]
    summary=pd.DataFrame([{"id":exp["id"],"train_examples":exp["train_examples"],
        "best_epoch":exp["best_epoch"],"epochs":exp["epochs"],
        "steps_per_epoch":exp["optimizer_steps_per_epoch"],"steps_total":exp["total_optimizer_steps"],
        "checkpoint_steps":exp["best_checkpoint_steps"],"seconds":exp["elapsed_seconds"],
        "peak_rss_gib":exp["peak_rss_bytes"]/2**30,"cpu_host_percent":exp["cpu_host_percent"], "cpu_seconds":exp["cpu_seconds"],
        **{k:exp["validation"][k] for k in metrics},
        "n1_recall":exp["validation"]["classes"][1]["recall"],
        "n1_f1":exp["validation"]["classes"][1]["f1"]} for exp in experiments])
    stages=pd.DataFrame([{"id":exp["id"],**c} for exp in experiments for c in exp["validation"]["classes"]])
    subjects=pd.DataFrame([{"id":exp["id"],"subject":p["subject"],"epochs":p["epochs"],
                            **{k:p[k] for k in metrics}} for exp in experiments for p in exp["participants"]])
    quality=pd.DataFrame([{"id":exp["id"],"group":key,"epochs":group["epochs"],
         **{m:group[m] for m in metrics},"n1_support":group["classes"][1]["support"],
         "n1_recall":group["classes"][1]["recall"],"n1_f1":group["classes"][1]["f1"]}
         for exp in experiments for key,group in exp["quality_groups"].items()])
    for name,frame in (("comparison",summary),("class_metrics",stages),("participant_metrics",subjects),("quality_metrics",quality)):
        frame.to_csv(OUT/f"{name}.csv",index=False)
    ranked=summary.sort_values(["macro_f1","n1_recall","seconds"],ascending=[False,False,True])
    winner,alternative=ranked.id.iloc[:2]
    (OUT/"comparison.json").write_text(json.dumps({"reference":reference,"models":summary.to_dict("records"),
        "finalists":[winner,alternative],"validation_examples":65082,
        "validation_row_sha256":reference["validation_row_sha256"]},ensure_ascii=False,indent=2),encoding="utf-8")

    directory=OUT/"figures"
    directory.mkdir(exist_ok=True)
    def save(name,fig):
        fig.tight_layout()
        fig.savefig(directory/f"{name}.png",dpi=150)
        plt.close(fig)
    for number,key,ylabel in (("01","loss","Çapraz entropi"),("02","accuracy","Accuracy"),
                             ("03","macro_f1","Macro-F1")):
        fig,axes=plt.subplots(1,2,figsize=(11,4),sharex=True)
        for ax,role,title in zip(axes,("train","val"),("Eğitim","Doğrulama")):
            for name,history in histories.items():
                ax.plot(history.epoch,history[f"{role}_{key}"],marker="o",label=f"{name} · {NAMES[name]}")
            ax.set(title=f"{title} · {ylabel}",xlabel="Epoch",ylabel=ylabel,xticks=[1,2,3])
            ax.legend()
        save(f"{number}_{key}",fig)
    fig,axes=plt.subplots(1,3,figsize=(13,4),sharey=True)
    vmax=max(np.max(e["validation"]["confusion"]) for e in experiments)
    for ax,exp in zip(axes,experiments):
        cm=np.asarray(exp["validation"]["confusion"])
        ax.imshow(cm,vmin=0,vmax=vmax,cmap="Blues")
        for i,j in np.ndindex(cm.shape):
            ax.text(j,i,str(cm[i,j]),ha="center",va="center",fontsize=8,
                    color="white" if cm[i,j]>vmax/2 else "black")
        ax.set(title=exp["id"],xlabel="Tahmin",xticks=range(5),yticks=range(5),
               xticklabels=CLASSES,yticklabels=CLASSES)
    axes[0].set_ylabel("Gerçek")
    save("04_karisiklik_matrisleri",fig)
    fig,axes=plt.subplots(1,3,figsize=(13,4),sharey=True)
    for ax,key in zip(axes,("precision","recall","f1")):
        stages.pivot(index="label",columns="id",values=key).reindex(CLASSES).plot.bar(ax=ax,rot=0)
        ax.set(title=f"Evre bazında {key}",xlabel="Evre",ylabel="Skor",ylim=(0,1))
    save("05_sinif_metrikleri",fig)
    ax=summary.set_index("id")[["n1_recall","n1_f1"]].plot.bar(rot=0,ylim=(0,1),figsize=(7,4))
    ax.set(title="N1 · Recall ve F1",xlabel="Deney",ylabel="Skor")
    save("06_n1",ax.figure)
    ax=subjects.pivot(index="subject",columns="id",values="macro_f1").plot.bar(rot=45,ylim=(0,1),figsize=(10,4))
    ax.set(title="Doğrulama katılımcıları · Macro-F1",xlabel="Katılımcı",ylabel="Macro-F1")
    save("07_katilimcilar",ax.figure)
    overview=summary.set_index("id")[metrics].T.assign(
        Referans=[reference["metrics"][k] for k in metrics])
    ax=overview.plot.bar(rot=15,figsize=(10,4))
    ax.set(title="Ortak doğrulama · genel metrikler",ylabel="Skor")
    save("08_genel_metrikler",ax.figure)
    fig,axes=plt.subplots(1,3,figsize=(11,4))
    indexed=summary.set_index("id")
    for ax,key,label in zip(axes,("seconds","peak_rss_gib","cpu_host_percent"),("Süre (sn)","Tepe RSS (GiB)","CPU kapasitesi (%)")):
        indexed[key].plot.bar(ax=ax,rot=0)
        ax.set(title=label,xlabel="Deney",ylabel=label)
    save("09_kaynak",fig)

    ref=reference["metrics"]
    overview_lines=[]
    for r in summary.itertuples():
        overview_lines.append(f"- {r.id} — en iyi epoch {r.best_epoch}/{r.epochs}, accuracy {r.accuracy:.4f}, "
            f"Macro-F1 {r.macro_f1:.4f}, weighted-F1 {r.weighted_f1:.4f}, balanced accuracy {r.balanced_accuracy:.4f}, "
            f"kappa {r.kappa:.4f}, N1 recall {r.n1_recall:.4f}, N1 F1 {r.n1_f1:.4f}, "
            f"{r.steps_total:,} güncelleme ({r.steps_per_epoch:,}/epoch), {r.seconds/60:.2f} dk, tepe RSS {r.peak_rss_gib:.2f} GiB.")
    comparisons=[]
    baseline=stages[stages.id.eq("E01")].set_index("label")
    for name in ("E02","E03"):
        frame=stages[stages.id.eq(name)].set_index("label").reindex(CLASSES)
        deltas=frame[["f1","recall"]]-baseline[["f1","recall"]]
        comparisons.append(f"- {name} eksi E01 F1 farkı — "+
            ", ".join(f"{label} {deltas.loc[label,'f1']:+.4f}" for label in CLASSES)+
            f". N1 recall farkı {deltas.loc['N1','recall']:+.4f}.")
    people_lines=[f"- {name}: kişi Macro-F1 min/medyan/maks {group.macro_f1.min():.3f}/"
                  f"{group.macro_f1.median():.3f}/{group.macro_f1.max():.3f}."
                  for name,group in subjects.groupby("id")]
    quality_lines=[f"- {r.id} / {r.group}: {r.epochs:,} epoch, Macro-F1 {r.macro_f1:.4f}, "
                   f"accuracy {r.accuracy:.4f}, N1 destek {r.n1_support:,}, N1 recall {r.n1_recall:.4f}."
                   for r in quality.itertuples()]
    ages=pd.read_csv(ROOT/"reports/data_preparation/participants.csv")
    pilot=ages[ages.pool.eq("pilot") & ages.role.eq("validation")].age
    final=ages[ages.pool.eq("final") & ages.role.eq("validation")].age
    difference=ranked.macro_f1.iloc[0]-ranked.macro_f1.iloc[1]
    timing=[]
    for name,h in histories.items():
        ordinary=float(h.epoch_seconds.median())
        for row in h[h.epoch_seconds>3*ordinary].itertuples():
            timing.append(f"{name} epoch {row.epoch} duvar süresi {row.epoch_seconds:.0f} sn ölçüldü. "
                          f"Bu koşunun epoch medyanı {ordinary:.0f} sn. Uzayan süre ölçülen toplama dahil "
                          "ve yöntemler arasında saf hesaplama maliyeti karşılaştırması için uygun değil.")
    timing_text=" ".join(timing)
    report=f"""# Aşama 05 · Geniş veriyle 1D-CNN

## Protokol

Aşama 03 sabit nihai ayrımı, 54 eğitim ve 12 doğrulama kişisi, ortak 65.082 geçerli doğrulama epoch'u. Ayrı 12 test kişisinin sinyal örnekleri modele verilmedi. Aşama 04'ün 6.245 parametreli Fpz–Cz modeli, seed 20261210, batch 32, dört CPU iş parçacığı ve AdamW (lr 0,001, weight decay 0,0001) kullanıldı. Her koşu aynı sıfırdan ilklendirme parmak iziyle başladı.

E01 tam eğitim ve ağırlıksız çapraz entropi. E02 yalnız eğitimde mevcut Wake kırpma maskesi ve kırpılmış eğitim normalizasyonu. E03 tam kayıt ve eğitimden öğrenilen sınıf ağırlıklı çapraz entropi. Doğrulama kaybı tüm koşularda aynı ağırlıksız tanımla ölçüldü. E03 eğitim kaybının ağırlıklı tanımı ayrı yorumlanır. Kırpma ile standardizasyon ortak senaryo tanımının parçasıdır; bu deney ikisinin etkisini birbirinden ayırmaz.

Aşama 04 CPU ölçümünden 10 ortak epoch yaklaşık 80 dakika tahmin edildiği için başlangıç bütçesi 3 epoch seçildi. Patience 3 ve en iyi doğrulama Macro-F1 saklandı; 3 epoch sınırı içinde patience tetiklenmesi mümkün değildi. Kırpılmış koşu epoch başına daha az optimizer güncellemesi aldı. Dönem, adım ve duvar süresi ayrı ölçüldü.

## Ortak doğrulama

Eğitim çoğunluğu {reference['majority_class']}. Referans accuracy {ref['accuracy']:.4f}, Macro-F1 {ref['macro_f1']:.4f}, weighted-F1 {ref['weighted_f1']:.4f}, balanced accuracy {ref['balanced_accuracy']:.4f}, kappa {ref['kappa']:.4f}.

{chr(10).join(overview_lines)}

{timing_text}

{chr(10).join(comparisons)}

{chr(10).join(people_lines)}

Bütün sınıfların precision, recall, F1 ve destek sayıları [CSV](../experiments/cnn_stage05/class_metrics.csv); karışıklık matrisleri koşu JSON'ları ve grafiklerde. Aşama 04 pilot doğrulama yaşı {pilot.min()}–{pilot.max()}, Aşama 05 doğrulaması {final.min()}–{final.max()}. Kohort farkı nedeniyle skorlar yöntem etkisi olarak doğrudan karşılaştırılamaz.

## EEG kalite bayrakları

Fpz–Cz üzerindeki Aşama 03 dijital temas, yüksek genlik, ani adım ve düşük aralık bayraklarından herhangi biri pozitifse epoch bayraklı gruptadır. Her iki grup tüm modeller için sabittir. Bu gözlemsel kırılım evre ve kişi bileşimi farklılıklarından etkilenir ve bir artefakt politikası seçmek için kullanılmadı.

{chr(10).join(quality_lines)}

## Model seçimi ve doğrulama

Birincil ölçüte göre **{winner}** ve ikinci aday **{alternative}** CNN–LSTM karşılaştırması için en fazla iki finalist. Doğrulama Macro-F1 farkı {difference:.4f}. Tek koşu, ortak model seçimi kümesi ve eşit epoch bütçesinde farklı adım sayıları nedeniyle kesin üstünlük çıkarımı yapılmaz. Sonuçlar yakınsa ek tohumlar ve eşit adım duyarlılık ölçümü ayrı aşamada değerlendirilebilir. N1 kazanımı Wake ve N3 kaybıyla, süre kazanımı ise daha az optimizer adımıyla birlikte değerlendirilmeli.

Ortak doğrulama satır parmak izi, eğitim rolü, standardizasyon ve E03 ağırlık kaynakları doğrulandı. Ağırlıklar yeniden yüklenip en iyi epoch Macro-F1'ı aynı doğrulamada yeniden üretildi. [Karşılaştırma CSV](../experiments/cnn_stage05/comparison.csv) · [Grafikler](../experiments/cnn_stage05/figures/) · [Notebook](../notebooks/05_cnn_experiments.ipynb) · [Doğrulama](../logs/stage05_verification.txt)
"""
    report += "\n" + analyze(ROOT,OUT,directory,plt)
    (ROOT/"reports/ASAMA_05_RAPORU.md").write_text(report,encoding="utf-8")
    print(summary[["id","macro_f1","n1_recall","n1_f1","seconds"]].to_string(index=False))


if __name__=="__main__":
    main()

