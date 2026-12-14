"""Aşama 01 ölçüm raporlarını kaydedilmiş envanterden üret."""
import json

import pandas as pd

from dataset_inventory import REPORT, ROOT


def main():
    summary = json.loads((REPORT / "dataset_summary.json").read_text(encoding="utf-8"))
    rec = pd.read_csv(REPORT / "recording_statistics.csv")
    subj = pd.read_csv(REPORT / "subject_statistics.csv")
    chan = pd.read_csv(REPORT / "channel_statistics.csv")
    ann = pd.read_csv(REPORT / "annotation_inventory.csv")
    classes = pd.read_csv(REPORT / "class_distribution.csv")
    class_lines = []
    for scenario in ("Orijinal", "Beş sınıf", "Beş sınıf + 30 dk"):
        class_lines.extend(("", f"### {scenario}", ""))
        rows = classes[classes.scenario == scenario].sort_values("epochs", ascending=False)
        for row in rows.itertuples():
            details = (f", EDF+ içinde {row.annotation_runs:.0f} anotasyon ve "
                       f"{row.annotation_seconds / 3600:.2f} saat" if pd.notna(row.annotation_runs) else "")
            class_lines.append(f"- {row.label} ({row.meaning}) — {row.epochs:,} bölüm, "
                               f"%{row.percent:.2f}, {row.hours:.2f} PSG saati{details}.")
        ratio = summary["imbalance"][scenario]
        class_lines.append(f"\nEn büyük sınıf {ratio['largest']}, en küçük pozitif sayımlı sınıf "
                           f"{ratio['smallest']}, oran {ratio['max_min_ratio']:.2f}:1.")
    class_text = "\n".join(class_lines)

    channel_lines = []
    for (name, hz), rows in chan.groupby(["channel", "hz"]):
        unit = rows.unit.dropna().iloc[0] if rows.unit.notna().any() else "birim belirtilmemiş"
        channel_lines.append(f"- {name} — {rows.iloc[0].type}, {hz:g} Hz, {30 * hz:g} örnek/epoch, "
                             f"{unit}, {len(rows)} gece, gözlenen uçlar {rows['min'].min():.4g} ve "
                             f"{rows['max'].max():.4g}.")
    channel_text = "\n".join(channel_lines)
    minimum, maximum = int(subj.age.min()), int(subj.age.max())
    demographics = (f"Yaş {minimum}–{maximum}, medyan {subj.age.median():.1f}. "
                    f"SC Excel tablosundaki F=1 kodu {int((subj.sex_code_f1 == 1).sum())} kişide "
                    f"görülüyor. Kod ve yaş kaynak metadatasından alındı.")
    counts = subj.recordings.value_counts().sort_index()
    nights = ", ".join(f"{key} gece kaydı olan {value} kişi" for key, value in counts.items())
    measured = (f"{summary['subjects']} katılımcı, {summary['recordings']} gece, "
                f"{summary['files']} EDF dosyası, {summary['total_bytes']:,} bayt "
                f"({summary['total_bytes'] / 10**9:.3f} GB), {summary['hours']:.2f} PSG saati. "
                f"PSG zamanında {summary['epochs']:,} tam epoch, bunların "
                f"{summary['usable_epochs']:,} tanesi ölçüm ölçütlerine göre kullanılabilir.")
    tail = rec[rec.outside_seconds > 0]
    timed = ann.merge(rec[["recording", "seconds"]], on="recording")
    unscored = timed[timed.label == "Sleep stage ?"]
    unscored_end = unscored.onset_seconds + unscored.duration_seconds
    beyond = (unscored_end - unscored[["onset_seconds", "seconds"]].max(axis=1)).clip(lower=0)
    outside_total = rec.outside_seconds.sum()
    outside_scored = outside_total - beyond.sum()
    spanning = int(((unscored.onset_seconds < unscored.seconds) & (beyond > 0)).sum())
    rail = chan[chan.rail_samples > 0]
    constant = chan[chan.constant]
    temp = chan[chan.channel == "Temp rectal"]
    temp_flags = temp[(temp["min"] < 30) | (temp["max"] > 45)]
    flags = "\n".join(f"- {item.recording}, {item.channel}, %{item.rail_percent:.3f} uç değere temas."
                      for item in rail.sort_values("rail_percent", ascending=False).head(8).itertuples())
    flat = ", ".join(f"{item.recording} {item.channel}" for item in constant.itertuples()) or "yok"
    quality = f"""# Veri kalitesi

## Ham dosya ve zaman bütünlüğü

- Beklenen {summary['expected_recordings']} çiftin {summary['recordings']} tanesi okunup analiz edildi. SC413 ikinci gece kaynakta kayıp olarak belgelenmiştir.
- {summary['sha256_ok']}/{summary['files']} EDF resmî SHA-256 özetini sağladı. Envanter her dosyanın yolu, rolü, boyutu, özeti ve kaynak adresini içerir.
- Başlangıç farkı saptanan PSG/hipnogram sayısı {(rec.offset_seconds != 0).sum()}. PSG içindeki toplam etiketsiz süre {rec.gap_seconds.sum():.0f} sn, örtüşme {rec.overlap_seconds.sum():.0f} sn, birden çok anotasyona dokunan epoch {summary['mixed_epochs']}.
- {len(tail)} hipnogramda toplam {outside_total / 3600:.2f} saat PSG dışında anotasyon var. Puanlanmamış kayıt dışı süre {beyond.sum()/3600:.2f} saat. PSG sonunu kesen puanlanmamış anotasyon sayısı {spanning}, puanlanmış kayıt dışı süre {outside_scored:.0f} sn.
- Bilinmeyen etiket satırı {int((~ann.known).sum())}. 30 sn sınırına uymayan veya sıfır süreli anotasyon satırı {rec.stage_grid_anomalies.sum()}. Tam epoch'a sığmayan PSG süresi {rec.partial_seconds.sum():.0f} sn.
- Eksik, farklı özetli veya özdeş dosya ve okuma hatası kayıtları için [envanter](dataset_inventory.csv) ve [ayrıntılı JSON](dataset_summary.json). Aynı fiziksel geceyi farklı kodlama ile çoğaltan dosyalar için içerik benzerliği ölçülmedi.

## Kanal bulguları

- Sonlu olmayan veya başlık aralığı dışındaki örnek sayısı {summary['invalid_samples']}, bunun dokunduğu epoch sayısı {summary['invalid_signal_epochs']}.
- Sabit kayıt-kanal sayısı {summary['constant_channels']}. Kayıt-kanal listesi: {flat}.
- {len(rail)}/{len(chan)} kayıt-kanal dijital sınıra en az bir kez temas ediyor. En yüksek oranlı adaylar aşağıda. Geçerli dijital sınırdaki değerler bu aşamada örnek dışlama nedeni sayılmadı.

{flags}

Rektal sıcaklık kanalında {len(temp_flags)}/{len(temp)} gece 30–45 °C keşif aralığının dışına çıkıyor. Gözlenen uçlar {temp["min"].min():.3f} ve {temp["max"].max():.3f} °C. Bu eşik tanısal değildir. Aday gecelerde EDF kalibrasyonu ve sensör temasının gözden geçirilmesi gerekir.

Düşük hızlı sinyaller ve işaretçi için sabitlik ve uç değerlerin edinim kaynaklı olup olmadığı kanal tipine göre araştırılmalı. EEG/EOG örneklerinde düzleşme aralıklarının süreleri ve doyumun uyku evresine göre değişimi sonraki kalite incelemesine aday. Etiketler ve ham EDF dosyaları yerinde korunuyor.
"""
    (REPORT / "DATA_QUALITY_REPORT.md").write_text(quality, encoding="utf-8")
    analysis = f"""# Veri seti ön analizi

## Gerçek ölçümler

{measured}

{nights}. Gece süreleri {rec.hours.min():.2f}–{rec.hours.max():.2f} saat, medyan {rec.hours.median():.2f} saat. {demographics}

{channel_text}

Kanal ortalaması, standart sapma, min–maks, tepe-tepe genliği, uç ölçümler, dominant frekans ve edinim başlığı [kanal istatistiklerinde](channel_statistics.csv). Gerçek EEG parçaları ve pilot PSD [figürler](../figures/) dizininde. Kişi başına sınıf sayısı [katılımcı istatistiklerinde](subject_statistics.csv), gece ölçeğinde [kayıt etiket dağılımında](recording_class_distribution.csv), her EDF+ zaman aralığı [anotasyon envanterinde](annotation_inventory.csv).

## Sınıf dağılımı ve senaryolar

Orijinal sayım PSG içindeki 30 saniyelik bölümlere, anotasyon süreleri EDF+ dosyasındaki ham satırlara dayanır. Beş sınıflı senaryo W/N1/N2/N3/REM etiketlerini oluşturur, S3 ve S4'ü birleştirir, M ve ? için kullanılabilir evre atamaz. Sıfır PSG epoch'u olan etiketler anotasyon düzeyinde görülebilir.
{class_text}

Uyku öncesi W: {summary['wake_before']:,} ve sonrasındaki W: {summary['wake_after']:,} bölüm. ±30 dakika senaryosu {summary['wake_removed']:,} W bölümünü ({summary['wake_removed'] * 30 / 3600:.2f} saat) kapsam dışı bırakır. Sınıf başına yüzde paydası ilgili senaryodaki toplam epoch sayısıdır.

## Kaynak bilgisi, varsayım ve kararlar

- Resmî veri edinimi ve etiketleme bilgisi [kaynak incelemesinde](VERI_SETI_KAYNAK_INCELEMESI.md).
- 30 saniye grid bu alt grup için [kalite ölçümleriyle](DATA_QUALITY_REPORT.md) sınandı. Sınıf senaryoları eğitim başarısını ölçmez.
- Katılımcı çeşitliliği ve eğitim ölçeğinin yeterliliği ancak kişi bazlı sonraki deneylerde doğrulanabilir.
- Ön işleme, dengeleme, mimari ve canlı gösterim seçenekleri [analiz yönteminde](ANALIZ_YONTEMI.md).
"""
    (REPORT / "VERI_SETI_ON_ANALIZ_RAPORU.md").write_text(analysis, encoding="utf-8")
    top = f"""# Aşama 01 · Sleep Stage Classification

## Sonuç

{measured}

Veri seti ders projesinde otomatik uyku evreleme için uygun bir başlangıç sağlıyor. EEG, EOG, EMG ve zamanlı uzman etiketleri mevcut. İlk 20 kişilik grubun yaş aralığı {minimum}–{maximum}. Bu kapsam yöntem geliştirmeye elverişli; daha geniş genelleme henüz doğrulanmadı. Uyanıklık süresi ve seyrek evreler, başarıyı doğrulukla tek başına değerlendirmeyi sakıncalı kılıyor. Kişi bazlı performans ve makro metrikler öncelikli deney adaylarıdır.

## Doğrulama ve teslim

- [Sistem ölçümü](../logs/environment.txt), [paket sürümleri](../logs/package_versions.txt), [pip check](../logs/pip_check.txt), [indirme günlüğü](../logs/download.log).
- [Kaynak incelemesi](eda/VERI_SETI_KAYNAK_INCELEMESI.md), [ön analiz](eda/VERI_SETI_ON_ANALIZ_RAPORU.md), [kalite](eda/DATA_QUALITY_REPORT.md), [yöntem ve riskler](eda/ANALIZ_YONTEMI.md).
- [EDF envanteri](eda/dataset_inventory.csv), [sınıf dağılımı](eda/class_distribution.csv), [katılımcı istatistikleri](eda/subject_statistics.csv), [gece istatistikleri](eda/recording_statistics.csv), [JSON özeti](eda/dataset_summary.json).
- [Çalıştırılan notebook](../notebooks/01_sleep_edf_eda.ipynb), [grafikler](figures/), [README](../README.md), [son doğrulama](../logs/verification.txt).

## Aşama 02'ye bırakılan kararlar

Kanal seti, sınıf eşlemesi, kırpma, kalite dışlama eşiği, filtreleme, normalizasyon, özellik çıkarımı, veri ayrımı, dengeleme, mimari ve model parametreleri açık. Streamlit gösterimi için görülmemiş kişinin gecesi ve eğitimle tutarlı çıkarım protokolü sonraki aşamada belirlenecek.
"""
    (ROOT / "reports/ASAMA_01_RAPORU.md").write_text(top, encoding="utf-8")


if __name__ == "__main__":
    main()
