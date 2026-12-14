# Veri seti ön analizi

## Gerçek ölçümler

20 katılımcı, 39 gece, 78 EDF dosyası, 1,958,854,882 bayt (1.959 GB), 894.83 PSG saati. PSG zamanında 107,380 tam epoch, bunların 106,414 tanesi ölçüm ölçütlerine göre kullanılabilir.

1 gece kaydı olan 1 kişi, 2 gece kaydı olan 19 kişi. Gece süreleri 21.42–23.87 saat, medyan 23.08 saat. Yaş 25–34, medyan 28.0. SC Excel tablosundaki F=1 kodu 10 kişide görülüyor. Kod ve yaş kaynak metadatasından alındı.

- EEG Fpz-Cz — EEG, 100 Hz, 3000 örnek/epoch, uV, 39 gece, gözlenen uçlar -208 ve 209.
- EEG Pz-Oz — EEG, 100 Hz, 3000 örnek/epoch, uV, 39 gece, gözlenen uçlar -211 ve 209.
- EMG submental — EMG, 1 Hz, 30 örnek/epoch, uV, 39 gece, gözlenen uçlar -48.74 ve 49.38.
- EOG horizontal — EOG, 100 Hz, 3000 örnek/epoch, uV, 39 gece, gözlenen uçlar -810.1 ve 738.4.
- Event marker — İşaretçi, 1 Hz, 30 örnek/epoch, birim belirtilmemiş, 39 gece, gözlenen uçlar -350 ve 2.424e+04.
- Resp oro-nasal — Solunum, 1 Hz, 30 örnek/epoch, birim belirtilmemiş, 39 gece, gözlenen uçlar -2.413e+04 ve 2.419e+04.
- Temp rectal — Sıcaklık, 1 Hz, 30 örnek/epoch, DegC, 39 gece, gözlenen uçlar 0.164 ve 72.85.

Kanal ortalaması, standart sapma, min–maks, tepe-tepe genliği, uç ölçümler, dominant frekans ve edinim başlığı [kanal istatistiklerinde](channel_statistics.csv). Gerçek EEG parçaları ve pilot PSD [figürler](../figures/) dizininde. Kişi başına sınıf sayısı [katılımcı istatistiklerinde](subject_statistics.csv), gece ölçeğinde [kayıt etiket dağılımında](recording_class_distribution.csv), her EDF+ zaman aralığı [anotasyon envanterinde](annotation_inventory.csv).

## Sınıf dağılımı ve senaryolar

Orijinal sayım PSG içindeki 30 saniyelik bölümlere, anotasyon süreleri EDF+ dosyasındaki ham satırlara dayanır. Beş sınıflı senaryo W/N1/N2/N3/REM etiketlerini oluşturur, S3 ve S4'ü birleştirir, M ve ? için kullanılabilir evre atamaz. Sıfır PSG epoch'u olan etiketler anotasyon düzeyinde görülebilir.

### Orijinal

- Sleep stage W (Uyanıklık) — 72,391 bölüm, %67.42, 603.26 PSG saati, EDF+ içinde 566 anotasyon ve 603.26 saat.
- Sleep stage 2 (Evre 2) — 17,799 bölüm, %16.58, 148.32 PSG saati, EDF+ içinde 1636 anotasyon ve 148.32 saat.
- Sleep stage R (REM) — 7,717 bölüm, %7.19, 64.31 PSG saati, EDF+ içinde 413 anotasyon ve 64.31 saat.
- Sleep stage 3 (Evre 3) — 3,370 bölüm, %3.14, 28.08 PSG saati, EDF+ içinde 1226 anotasyon ve 28.08 saat.
- Sleep stage 1 (Evre 1) — 2,804 bölüm, %2.61, 23.37 PSG saati, EDF+ içinde 983 anotasyon ve 23.37 saat.
- Sleep stage 4 (Evre 4) — 2,333 bölüm, %2.17, 19.44 PSG saati, EDF+ içinde 453 anotasyon ve 19.44 saat.
- Sleep stage ? (Puanlanmamış) — 905 bölüm, %0.84, 7.54 PSG saati, EDF+ içinde 43 anotasyon ve 48.71 saat.
- Movement time (Hareket zamanı) — 61 bölüm, %0.06, 0.51 PSG saati, EDF+ içinde 57 anotasyon ve 0.51 saat.

En büyük sınıf Sleep stage W, en küçük pozitif sayımlı sınıf Movement time, oran 1186.74:1.

### Beş sınıf

- W (W) — 72,391 bölüm, %68.03, 603.26 PSG saati.
- N2 (N2) — 17,799 bölüm, %16.73, 148.32 PSG saati.
- REM (REM) — 7,717 bölüm, %7.25, 64.31 PSG saati.
- N3 (N3) — 5,703 bölüm, %5.36, 47.52 PSG saati.
- N1 (N1) — 2,804 bölüm, %2.63, 23.37 PSG saati.

En büyük sınıf W, en küçük pozitif sayımlı sınıf N1, oran 25.82:1.

### Beş sınıf + 30 dk

- N2 (N2) — 17,799 bölüm, %42.07, 148.32 PSG saati.
- W (W) — 8,284 bölüm, %19.58, 69.03 PSG saati.
- REM (REM) — 7,717 bölüm, %18.24, 64.31 PSG saati.
- N3 (N3) — 5,703 bölüm, %13.48, 47.52 PSG saati.
- N1 (N1) — 2,804 bölüm, %6.63, 23.37 PSG saati.

En büyük sınıf N2, en küçük pozitif sayımlı sınıf N1, oran 6.35:1.

Uyku öncesi W: 34,825 ve sonrasındaki W: 33,961 bölüm. ±30 dakika senaryosu 64,107 W bölümünü (534.23 saat) kapsam dışı bırakır. Sınıf başına yüzde paydası ilgili senaryodaki toplam epoch sayısıdır.

## Kaynak bilgisi, varsayım ve kararlar

- Resmî veri edinimi ve etiketleme bilgisi [kaynak incelemesinde](VERI_SETI_KAYNAK_INCELEMESI.md).
- 30 saniye grid bu alt grup için [kalite ölçümleriyle](DATA_QUALITY_REPORT.md) sınandı. Sınıf senaryoları eğitim başarısını ölçmez.
- Katılımcı çeşitliliği ve eğitim ölçeğinin yeterliliği ancak kişi bazlı sonraki deneylerde doğrulanabilir.
- Ön işleme, dengeleme, mimari ve canlı gösterim seçenekleri [analiz yönteminde](ANALIZ_YONTEMI.md).
