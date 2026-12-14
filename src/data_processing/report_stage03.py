"""Aşama 03 raporunu doğrulanmış hazırlık ve yükleme ölçümlerinden üret."""
import json

import pandas as pd

from prepare_dataset import OUT, ROOT, SPLITS

def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    prep = read(OUT/"preparation.json")
    audit = read(OUT/"leakage_and_resources.json")
    classes = pd.read_csv(OUT/"class_distribution.csv")
    people = pd.read_csv(OUT/"participants.csv")
    quality = pd.read_csv(OUT/"signal_quality.csv")
    lines = []
    for (pool,role,scenario),group in classes.groupby(["pool","role","scenario"],sort=False):
        dist = ", ".join(f"{row.label} {row.epochs:,}" for row in group.itertuples())
        lines.append(f"- {pool} / {role} / {scenario} — {int(group.epochs.sum()):,} bölüm. {dist}.")
    qc = read(OUT/"quality_gate.json")
    flags = []
    for row in qc["channels"]:
        flags.append(f"- {row['channel']} — NaN {row['nan_samples']}, Inf {row['inf_samples']}, "
                     f"30 sn sabit {row['flat']}, düşük aralık {row['low_range']}, "
                     f"yüksek genlik {row['large_amplitude']}, ani adım {row['abrupt_step']}, "
                     f"EDF sınır teması {row['rail_epochs']} epoch.")
    profiles = []
    for (pool,role),group in people.groupby(["pool","role"],sort=False):
        profiles.append(f"- {pool} / {role} — {len(group)} kişi, {group.recordings.sum()} gece, "
                        f"yaş {group.age.min()}–{group.age.max()}, medyan {group.age.median():g}.")
    report=f"""# Aşama 03 · Veri hazırlama ve katılımcı ayrımı

## Hazırlanan veri

306 EDF SHA-256 kontrolü hazırlık sırasında ve sonrasında geçti. Tek bellek eşlemeli depo, doğal 100 Hz ve EDF doğrusal kalibrasyonuyla µV cinsinden Fpz–Cz ve Pz–Oz sinyalini içeriyor. Fiziksel eksen sırası epoch × kanal × örnek, {prep['shape']}, float32. Kaynak EDF blok süresi değişebildiğinden 30 saniyelik pencereler doğal örnek konumları üzerinden, blok sınırından bağımsız okunuyor. Sinyal boşluğu veya geçersiz metadata kaydı atlanarak zaman çizgisi sıkıştırılmadı.

Toplam 416.424 tam epoch. Kalite öncesi {qc["before_valid"]:,}, sonrası {qc["after_valid"]:,} geçerli epoch. ±30 dk maskesinde kalite öncesi {qc["before_wake30"]:,}, sonrası {qc["after_wake30"]:,} epoch. Kalite öncesi sınıf sayıları Aşama 02.1 ile eşleşti. SC4362 dahil PSG sınırı dışındaki anotasyonlar kullanılmadı. M ve ? hedefi -1, zaman konumu ve ham anotasyon adı metadata’da. Sayısal EDF sınır temasları kalite bayrağı, EEG’de toplam 167.912 temas. EOG kaynak EDF’de kalıyor. Mutlak zaman EDF’nin yerel saatidir, saat dilimi çıkarılmadı.

Kalıcı yazılım filtresi uygulanmadı. 100 Hz kayıtta 50 Hz Nyquist sınırı. Aşama 02’de değerlendirilen yaklaşık 0,3–35 Hz filtre ancak geliştirme verisinde gürültü gerekçesi görülürse ayrı deney adayı, nedensel sunumda geçiş ve gecikme doğrulaması gerekir. Şebeke bileşeni için önce spektrum incelenir. Depo tek kalibre kopya içeriyor, standardizasyon okuma sırasında uygulanıyor.

## EEG kalite kapısı

Kalite kontrolü, ayrım ve parametreler kesinleştirilmeden tamamlandı. İlk ayrım ve momentler geçici hesaplandı. Kesin kalite maskesi oluşturulunca mevcut kişi rolleri korundu. Aynı eğitim indekslerinde sinyal momentleri yeniden kullanıldı, değişen indekslerde yeniden hesaplandı ve tüm ağırlıklar kesin sayıma göre üretildi. Sonradan bağımsız moment doğrulaması yapıldı. Kalite kapısı Fpz–Cz ve Pz–Oz için uygulandı.

- Kesin ret gerekçeleri: eksik veya başlık sınırı dışı sinyal, NaN/Inf, bir EEG kanalında tam 30 saniye sabit sinyal ve aynı PSG ya da iki kanallı EEG'nin byte düzeyinde kopyası. Sabit ve eksik sinyal güvenilir zaman örüntüsü içermez. Kopya varsa ilk kayıt korunur. Sinyal depodan silinmez ve eksik değer doldurulmaz.
- Aykırı genlik (>150 µV mutlak), bir örnekten sonraki örneğe ani adım (>75 µV), düşük aralık (≤1 µV) ve dijital uç değere temas keşif bayraklarıdır. Bu eşikler otomatik dışlama veya doğrulanmış artefakt tanısı için kullanılmadı. Test performansı kullanılmadı.
- Eksik/başlık dışı {qc['missing_or_range_epochs']}, sonlu olmayan {qc['nonfinite_epochs']}, sabit {qc['flat_30s_epochs']}, tekrar kayıt epoch'u {qc['duplicate_recording_epochs']}. Toplam sinyal reddi {qc['rejected_signal_epochs']}, önceden geçerli iken elenen {qc['removed_valid_epochs']}.

{chr(10).join(flags)}

[Önce/sonra sınıf sayıları](data_preparation/quality_before_after.csv) · [EEG bayrakları](data_preparation/eeg_quality_flags.csv) · [Kesin ret gerekçeleri](data_preparation/eeg_quality_exclusions.csv) · [Önce/sonra grafiği](data_preparation/figures/07_kalite_oncesi_sonrasi.png)

## Ayrım ve sınıf dağılımı

Tohum 20261210. Önceki EDA’dan yaş grubu, sınıf adedi, sınıfın kişide bulunması ve gece adedi ile 6.000 aday grup permütasyonu arasından normalize sapması en düşük kapsayıcı ayrım seçildi. Model ya da performans metriği kullanılmadı. Kişi listeleri [pilot](../data/splits/pilot_subjects.json) ve [nihai](../data/splits/final_subjects.json) JSON dosyalarında.

{chr(10).join(profiles)}

{chr(10).join(lines)}

## Veri sızıntısı ve yükleyici

- Nihai roller arasında ve pilot eğitim/doğrulama arasında kişi kesişimi sıfır. İlk 20 kişinin tamamı nihai eğitimde. Nihai test ve doğrulama eklenen 58 kişiden.
- Dört istatistik seti bağımsız yeniden hesaplandı. Her kombinasyonda yalnız ilgili eğitim satırları kullanıldı. Satır dizisi SHA-256 parmak izi, eğitim kişi listesi, popülasyon ortalama/sapma ve N/(5·n_c) ağırlıkları [konfigürasyonda](../configs/stage03_training_statistics.json). Doğrulama ve testte iki senaryonun hedef satırları aynı tam kapsamdadır. Model test metriği üretilmedi.
- Yükleyici tek veya iki kanal için (N,3000,C), etiket için (N,), dizide (N,L,3000,C) döndürür. Eğitim dizileri kişi/gece ve seçilebilir ardışık epoch sınırlarını korur, kesilmelerde sol bağlam maskesi kullanır. Çıkarım bağlamı EEG zaman çizgisi ve sinyal kalitesiyle belirlenir. M/? referans maskesi yalnız hedef seçimine uygulanır, aradaki fiziksel EEG sırası sıkıştırılmaz. Canlı PSG ön ucu hipnogram açmadan EDF kalibrasyonu ve epoch bloklarını verir.
- [Sızıntı ve kaynak denetimi](data_preparation/leakage_and_resources.json), [sınıf dağılımı](data_preparation/class_distribution.csv), [kalite](data_preparation/signal_quality.csv), [hazırlık](data_preparation/preparation.json), [grafikler](data_preparation/figures/).

## Ölçülen kaynak kullanımı

- Sinyal {audit['signal_bytes']:,} bayt, metadata {audit['metadata_bytes']:,} bayt. Denetim sonrası disk boşluğu {audit['free_disk_after_bytes']/1e9:.2f} GB.
- Hazırlık {prep['preparation_seconds']:.1f} sn. Gece sonlarında örneklenen en yüksek RSS {prep['record_end_rss_peak_bytes']/2**30:.2f} GiB, bellek eşleme sayfaları dahil. Denetim sonu süreç RSS {audit['audit_rss_sample_bytes']/2**30:.2f} GiB.
- Sıcak önbellekte ardışık 64×32 iki kanallı batch, ortalama {1000*audit['batch32_sequential_seconds']:.2f} ms/batch ve {audit['epoch_per_second']:.0f} epoch/sn. Bu bir veri yükleme ölçümüdür, eğitim veya soğuk disk ölçümü değildir.

[Notebook](../notebooks/03_data_preparation.ipynb) · [Doğrulama günlüğü](../logs/stage03_verification.txt)
"""
    (ROOT/"reports/ASAMA_03_RAPORU.md").write_text(report,encoding="utf-8")
    plan_path=ROOT/"configs/experiment_plan.json"
    plan=read(plan_path)
    plan["status"]="aşama_03_veri_hazır_eğitim_bekliyor"
    plan["execute"]=False
    plan["split"].update(assignments="data/splits/final_subjects.json",
                         test_assignments="data/splits/final_subjects.json#roles.test",
                         seed=20261210, train=54, validation=12, test=12)
    plan["pilot"]["assignments"]="data/splits/pilot_subjects.json"
    plan["preprocessing"].update(storage="data/processed/eeg.npy",
        epoch_metadata="data/processed/epochs.csv", training_statistics="configs/stage03_training_statistics.json")
    plan_path.write_text(json.dumps(plan,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    readme=ROOT/"README.md"
    current=readme.read_text(encoding="utf-8")
    if "## Aşama 03" not in current:
        with readme.open("a",encoding="utf-8") as stream:
            stream.write("""
## Aşama 03

Kalibre EEG deposu, epoch metadata, pilot / nihai kişi ayrımı ve dört eğitim istatistiği hazır.
[Ana rapor](reports/ASAMA_03_RAPORU.md) ve [hazırlık notebook’u](notebooks/03_data_preparation.ipynb).
Yükleyici src/data_processing/epoch_dataset.py modülünde EpochDataset ile erişilir.
Test yalnız nihai model sabitlendikten sonra değerlendirilir.
""")

if __name__=="__main__":
    main()

