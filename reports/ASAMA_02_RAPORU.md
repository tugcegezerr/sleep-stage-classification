# Aşama 02 · Deney tasarımı

Durum **onaylanmamış tasarım**. Aşama 01’deki 20 kişi, 39 gece, 78 EDF, 1,959 GB, 894,83 saat, 107.380 tam ve 106.414 geçerli 30 saniye ölçümleri yeniden tutarlılık kontrolünden geçti. Tüm kişilerde beş hedef mevcut. N1 kişi başına 31–303. 20 kişi prototip için yeterli başlangıç, genelleme belirsizliği kişi düzeyinde raporlanmalı. Ek veri şu aşamada gerekmiyor ve indirilmedi.

## Teknik kararlar

- **Hedef** Ölçülen SC etiketleri üzerinden W/N1/N2/N3/REM. R&K S3/S4 derin uyku altında toplanır, 61 M ve 905 ? eğitim ve ölçüm dışında. Hiyerarşik alternatif, ilk basamak hata yayılımı ve ikinci eğitim maliyeti nedeniyle ilk aşamada düşük öncelik. [MNE](https://mne.tools/stable/auto_tutorials/clinical/60_sleep.html)
- **Kanal** C01 Fpz–Cz 100 Hz başlangıcı ve C03 ek EEG ablasyonu. 44 sınır temaslı kayıt-kanalın tümü EEG, EOG’da temas sıfır. C04 EOG ekleme isteğe bağlı, 1 Hz EMG zarfı ayrı aday. [Kanal raporu](methodology/SINYAL_KANALI_DEGERLENDIRMESI.md)
- **Ön işleme** Doğal 100 Hz, fiziksel kalibrasyon, 30 sn, eğitim katı kanal z-skoru ve sinyal kaynaklı kalite maskesi. Bant filtresi koşullu duyarlılık adayı. Klinik ve cihaz genellemesi açık risk. [Ön işleme](methodology/VERI_ON_ISLEME_TASARIMI.md)
- **Uyanıklık ve dengeleme** Tam kayıt ana karşılaştırma. Yalnız eğitimde ±30 dakika kırpma ve yalnız eğitimde ağırlıklandırma iki ayrı hipotez. Kırpma 64.107 W çıkarır ve 25,82:1’i 6,35:1’e indirir. Etiket tabanlı kırpılmış kıyas ikincil. [Dengesizlik](methodology/SINIF_DENGESIZLIGI_STRATEJISI.md)
- **Ayrım** Dört dış kişi katı ve iç kişi doğrulaması önerilir. 14/3/3 hızlı alternatif, LOSO daha maliyetli. Testin geliştirme kararlarına girmemesi ve dizilerin geceyi/boşluğu aşmaması gerekir. [Ayrım](methodology/VERI_AYRIM_PROTOKOLU.md)
- **Mimari ve ölçüm** Eğitim çoğunluğu, kompakt 1D-CNN ve bütçeye bağlı tek yönlü CNN–LSTM. Makro F1 ana ölçüt, Wake/N1 ve kişi düzeyi varyasyon ayrıca. CPU uygulanabilirliği ilk benchmark ile teyit edilecek. [Mimari](methodology/MODEL_MIMARISI_KARSILASTIRMASI.md) · [Deney protokolü](methodology/DENEY_PROTOKOLU.md)
- **Sunum** Görülmemiş kişiden PSG ile beş durum tahmini, gerçek hipnogram yalnız çıktı sonrası karşılaştırmada. Olay işaretçisi potansiyel hedef vekili. [Canlı tasarım](methodology/CANLI_SUNUM_TASARIMI.md)

## Teslim ve onay

[Literatür](literature/LITERATUR_INCELEMESI.md) · [Veri yeterliliği](methodology/VERI_YETERLILIGI.md) · [Matris](methodology/experiment_matrix.csv) · [Taslak konfigürasyon](../configs/experiment_plan.json) · [Notebook](../notebooks/02_methodology_analysis.ipynb) · [Doğrulama](../logs/stage02_verification.txt)

Kullanıcı onayı bekleyen konular hedef eşlemesi, kanal ablasyonları, ölçekleme/filtre ve kalite adayları, kırpma ve ağırlık karşılaştırmaları, kat tasarımı, zaman bütçesi ve isteğe bağlı CNN–LSTM. Bunların etkisi deney hipotezidir. Aşama 02 kapsamında tasarım ve ölçüm raporları üretildi.

