# Aşama 01 · Sleep Stage Classification

## Sonuç

20 katılımcı, 39 gece, 78 EDF dosyası, 1,958,854,882 bayt (1.959 GB), 894.83 PSG saati. PSG zamanında 107,380 tam epoch, bunların 106,414 tanesi ölçüm ölçütlerine göre kullanılabilir.

Veri seti ders projesinde otomatik uyku evreleme için uygun bir başlangıç sağlıyor. EEG, EOG, EMG ve zamanlı uzman etiketleri mevcut. İlk 20 kişilik grubun yaş aralığı 25–34. Bu kapsam yöntem geliştirmeye elverişli; daha geniş genelleme henüz doğrulanmadı. Uyanıklık süresi ve seyrek evreler, başarıyı doğrulukla tek başına değerlendirmeyi sakıncalı kılıyor. Kişi bazlı performans ve makro metrikler öncelikli deney adaylarıdır.

## Doğrulama ve teslim

- [Sistem ölçümü](../logs/environment.txt), [paket sürümleri](../logs/package_versions.txt), [pip check](../logs/pip_check.txt), [indirme günlüğü](../logs/download.log).
- [Kaynak incelemesi](eda/VERI_SETI_KAYNAK_INCELEMESI.md), [ön analiz](eda/VERI_SETI_ON_ANALIZ_RAPORU.md), [kalite](eda/DATA_QUALITY_REPORT.md), [yöntem ve riskler](eda/ANALIZ_YONTEMI.md).
- [EDF envanteri](eda/dataset_inventory.csv), [sınıf dağılımı](eda/class_distribution.csv), [katılımcı istatistikleri](eda/subject_statistics.csv), [gece istatistikleri](eda/recording_statistics.csv), [JSON özeti](eda/dataset_summary.json).
- [Çalıştırılan notebook](../notebooks/01_sleep_edf_eda.ipynb), [grafikler](figures/), [README](../README.md), [son doğrulama](../logs/verification.txt).

## Aşama 02'ye bırakılan kararlar

Kanal seti, sınıf eşlemesi, kırpma, kalite dışlama eşiği, filtreleme, normalizasyon, özellik çıkarımı, veri ayrımı, dengeleme, mimari ve model parametreleri açık. Streamlit gösterimi için görülmemiş kişinin gecesi ve eğitimle tutarlı çıkarım protokolü sonraki aşamada belirlenecek.
