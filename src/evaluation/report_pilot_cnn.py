"""Pilot doğrulama sonuçlarından grafik ve Aşama 04 raporu üret."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/"experiments/pilot_cnn"
FIG = OUT/"figures"


def main():
    FIG.mkdir(exist_ok=True)
    results = json.loads((OUT/"evaluation.json").read_text(encoding="utf-8"))
    architecture = json.loads((OUT/"architecture.json").read_text(encoding="utf-8"))
    hist = pd.read_csv(OUT/"history.csv")
    people = pd.read_csv(OUT/"participant_metrics.csv")
    cnn,ref = results["cnn"],results["reference"]
    resources = results["resources"]

    def save(name,fig):
        fig.tight_layout()
        fig.savefig(FIG/f"{name}.png",dpi=150)
        plt.close(fig)

    fig,ax=plt.subplots(figsize=(10,4))
    ax.axis("off")
    rows=[
        "Girdi   ·   Fpz–Cz, 3.000 × 1", "Conv1D 12 × 31, stride 4 → BN → ReLU → MaxPool 3",
        "Conv1D 16 × 9 → BN → ReLU → MaxPool 2",
        "Conv1D 24 × 7 → BN → ReLU",
        "Global ortalama + maksimum → 48 özellik",
        "Linear 24 → ReLU → Dropout %15 → 5 logit",
        f"Eğitilebilir parametre: {architecture['trainable_parameters']:,}"
    ]
    ax.text(.03,.95,"\n".join(rows),va="top",fontsize=12,linespacing=1.6)
    save("01_mimari",fig)

    for filename,key,label in (("02_loss","loss","Çapraz entropi"),
                               ("03_accuracy","accuracy","Accuracy"),
                               ("04_macro_f1","macro_f1","Macro-F1")):
        fig,ax=plt.subplots(figsize=(7,4))
        for prefix,name in (("train","Eğitim"),("val","Doğrulama")):
            ax.plot(hist.epoch,hist[f"{prefix}_{key}"],marker="o",label=name)
        ax.set(title=f"Pilot 1D-CNN · {label}",xlabel="Epoch",ylabel=label,xticks=hist.epoch)
        ax.legend()
        save(filename,fig)
    names=[entry["label"] for entry in cnn["classes"]]
    matrix=np.asarray(cnn["confusion"])
    fig,ax=plt.subplots(figsize=(6,5))
    image=ax.imshow(matrix,cmap="Blues")
    for i,j in np.ndindex(matrix.shape):
        ax.text(j,i,f"{matrix[i,j]:,}",ha="center",va="center",
                color="white" if matrix[i,j]>matrix.max()/2 else "black")
    ax.set(title="Pilot doğrulama · CNN karışıklık matrisi",xlabel="Tahmin",ylabel="Gerçek",
           xticks=range(5),yticks=range(5),xticklabels=names,yticklabels=names)
    fig.colorbar(image,ax=ax,label="Epoch")
    save("05_confusion_matrix",fig)
    ax=pd.DataFrame(cnn["classes"]).set_index("label")[["precision","recall","f1"]].plot.bar(
        figsize=(8,4),rot=0,ylim=(0,1))
    ax.set(title="Pilot doğrulama · evre bazlı sonuçlar",xlabel="Evre",ylabel="Skor")
    save("06_sinif_skorlari",ax.figure)
    ax=people.pivot(index="subject",columns="model",values="macro_f1").rename(
        columns={"cnn":"1D-CNN","reference":"Çoğunluk"}).plot.bar(figsize=(7,4),rot=0,ylim=(0,1))
    ax.set(title="Pilot doğrulama · katılımcı bazlı Macro-F1",xlabel="Katılımcı",ylabel="Macro-F1")
    save("07_katilimci",ax.figure)
    keys=["accuracy","macro_f1","weighted_f1","balanced_accuracy","kappa"]
    ax=pd.DataFrame({"Çoğunluk":[ref[k] for k in keys],"1D-CNN":[cnn[k] for k in keys]},
        index=["Accuracy","Macro-F1","Weighted-F1","Balanced Accuracy","Kappa"]).plot.bar(
        figsize=(9,4),rot=12,ylim=(min(0,ref["kappa"],cnn["kappa"]),1))
    ax.set(title="Pilot doğrulama · çoğunluk ve 1D-CNN",ylabel="Skor")
    save("08_referans_karsilastirma",ax.figure)

    comparison=[]
    for saved,baseline in zip(cnn["classes"],ref["classes"]):
        comparison.append(f"- {saved['label']} (destek {saved['support']:,}) — CNN precision/recall/F1 "
                          f"{saved['precision']:.3f}/{saved['recall']:.3f}/{saved['f1']:.3f}. "
                          f"Çoğunluk recall/F1 {baseline['recall']:.3f}/{baseline['f1']:.3f}.")
    scores="\n".join(f"- {key} — CNN {cnn[key]:.4f}, çoğunluk {ref[key]:.4f}." for key in keys)
    final_stats=json.loads((ROOT/"configs/stage03_training_statistics.json").read_text(encoding="utf-8"))
    final_n=final_stats["runs"]["final"]["full"]["epochs"]
    predicted_time=hist.training_seconds.median()*final_n/results["train_epochs"]
    quality = {e["label"]:e for e in cnn["classes"]}
    if quality["N1"]["recall"] < .25 or quality["N3"]["recall"] < .25:
        diagnosis="Azınlık evrelerinden en az birinin düşük recall değeri, ağırlıksız kaybın Wake baskınlığından ve tek epoch/tek kanalın sınırlı ayırt ediciliğinden etkilenmiş olabilir."
    else:
        diagnosis="Azınlık evreleri için eğitim ve doğrulama kişi farkları ile N1’in komşu evrelere benzerliği, sonraki kontrollü incelemenin adaylarıdır."
    text=f"""# Aşama 04 · Pilot 1D-CNN

## Kapsam ve model

Aşama 03 pilot ayrımı: 16 eğitim kişisi, 4 doğrulama kişisi. {results['train_epochs']:,} eğitim ve {results['validation_epochs']:,} doğrulama epoch'u. Fpz–Cz, 100 Hz, 3.000 örnek, kalibre µV ve Aşama 03'ün yalnız pilot eğitimden öğrenilmiş tam kayıt standardizasyonu. Wake/N1/N2/N3/REM. Ağırlıksız çapraz entropi ve AdamW (lr 0,001, ağırlık çürümesi 0,0001), batch 32, tohum {results['seed']}. Kırpma, ağırlıklandırma ve örnekleme uygulanmadı. Bağımsız test verisi eğitim ve değerlendirmeye girmedi.

3 Conv1D bloğu (12/16/24 filtre), BN/ReLU ve havuzlama. İlk 31 örneklik çekirdek yerel dalga biçimini yakalamaya, stride ve pooling CPU maliyetini düşürmeye adaydır. Ortalama ve maksimum havuzlama yaygın aktivasyonu ve belirgin yerel örüntüleri aynı başlığa taşır. Küçük dense ve %15 dropout ile 5 logit. Eğitilebilir parametre {architecture['trainable_parameters']:,}. İlk küçük batch ileri/geri yayılım kaybı {architecture['smoke_loss']:.4f}. Eğitim metrikleri ağırlıklar değişirken ve dropout etkin iken çevrimiçi hesaplandı. Aşama 02 tek EEG ve CNN dayanakları kullanıldı. [Mimari karşılaştırması](methodology/MODEL_MIMARISI_KARSILASTIRMASI.md)

## Pilot doğrulama

Çoğunluk sınıfı yalnız eğitim etiketlerinden seçildi: {results['reference_class']}. CNN en yüksek doğrulama Macro-F1 ile, eşitlikte ilk epoch ile seçildi. En iyi epoch {results['best_epoch']}/{len(hist)}. Sıfır tahminli sınıfta precision ve F1 sıfır. Katılımcı Macro-F1 sabit beş etiket üzerinden hesaplandı ve ayrı destek bildirildi.

{scores}

{chr(10).join(comparison)}

{diagnosis} Bunun neden-sonuç sınaması bu pilot kapsamında yapılmadı. Dört kişilik doğrulama ve aynı kümede en iyi epoch seçimi nedeniyle sonuçlar pilot geliştirme ölçümüdür. [Kişi sonuçları](../experiments/pilot_cnn/participant_metrics.csv)

## Kaynaklar

CPU PyTorch {resources['torch']}, Python {resources['python']}, {resources['torch_threads']} torch iş parçacığı; CUDA derlemesi {resources['torch_cuda_build']}. İlk epoch {resources['first_epoch_seconds']:.2f} sn, toplam eğitim + epoch doğrulama {resources['total_fit_seconds']:.2f} sn. Eğitim batch medyanı {hist.train_batch_median_ms.median():.2f} ms. İşlem ortalama {resources['cpu_mean_core_equivalents']:.2f} mantıksal CPU eşdeğeri ve toplam mantıksal kapasitenin %{resources['cpu_mean_host_percent']:.1f}’i. İşlem RSS zirvesi {resources['peak_rss_bytes']/2**30:.2f} GiB (bellek eşlemeli sayfalar dahil). Bu sayılar süreçten yarım saniyede bir örneklendi. {results['stop_reason']}

54 kişilik eğitim kapsamındaki {final_n:,} epoch için basit doğrusal tahmin: yaklaşık {predicted_time/60:.2f} dk/eğitim epoch’u. Doğrulama, disk önbelleği ve bağlam modelleri bu süreyi değiştirebilir. Aday sayısı veya toplam bütçe büyürse Colab/GPU kullanıcı kararıyla değerlendirilebilir.

[Ağırlıklar](../models/pilot_cnn_best.pt) · [Geçmiş](../experiments/pilot_cnn/history.csv) · [Değerlendirme](../experiments/pilot_cnn/evaluation.json) · [Grafikler](../experiments/pilot_cnn/figures/) · [Notebook](../notebooks/04_pilot_cnn.ipynb) · [Doğrulama](../logs/stage04_verification.txt)
"""
    (ROOT/"reports/ASAMA_04_RAPORU.md").write_text(text,encoding="utf-8")


if __name__=="__main__":
    main()

