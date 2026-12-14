# Aşama 05.1 · Eşit adım bütçesiyle 1D-CNN

Altı koşu 40.000 optimizer adımını tamamladı. Son koşu E02_s20261212, 11 Aralık 2026 saat 17.22.58'de tamamlandı. Her koşu aynı 12 katılımcının 65.082 doğrulama epoch'u ile değerlendirildi. Ayrılmış bağımsız test kümesi kullanılmadı.

## Protokol

E01 tüm eğitim epoch'larını, E02 Wake kırpma maskesini ve o senaryoya ait eğitim standardizasyonunu kullandı. İki koşulda da sınıf ağırlığı uygulanmadı. Aynı seed içindeki koşullar aynı başlangıç ağırlıklarını kullandı. Ölçüm 4.000 adımda bir yapıldı. En iyi ağırlık doğrulama Macro-F1 ile seçildi. Son ağırlık 40.000. adıma aittir.

## Seed bazında Macro-F1

| Koşu | En iyi adım | En iyi Macro-F1 | Son Macro-F1 |
| --- | ---: | ---: | ---: |
| E01_s20261210 | 20.000 | 0,6956 | 0,6839 |
| E02_s20261210 | 12.000 | 0,7051 | 0,6851 |
| E01_s20261211 | 28.000 | 0,6965 | 0,6882 |
| E02_s20261211 | 32.000 | 0,7029 | 0,6986 |
| E01_s20261212 | 24.000 | 0,6874 | 0,6835 |
| E02_s20261212 | 36.000 | 0,7087 | 0,7020 |

## Koşul ortalamaları

Değerler üç seed üzerinden ortalama ± örneklem standart sapmasıdır (ddof=1).

| Koşul | Ağırlık | Accuracy | Macro-F1 | Weighted-F1 | Balanced accuracy | Kappa | N1 F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| E01 | En iyi | 0,8908 ± 0,0012 | 0,6932 ± 0,0050 | 0,8857 ± 0,0010 | 0,6761 ± 0,0082 | 0,7744 ± 0,0016 | 0,3214 ± 0,0096 |
| E02 | En iyi | 0,8933 ± 0,0025 | 0,7055 ± 0,0029 | 0,8893 ± 0,0020 | 0,6995 ± 0,0024 | 0,7815 ± 0,0055 | 0,3372 ± 0,0194 |
| E01 | Son | 0,8906 ± 0,0014 | 0,6852 ± 0,0026 | 0,8840 ± 0,0008 | 0,6764 ± 0,0118 | 0,7746 ± 0,0042 | 0,2757 ± 0,0292 |
| E02 | Son | 0,8920 ± 0,0023 | 0,6953 ± 0,0090 | 0,8851 ± 0,0039 | 0,6963 ± 0,0014 | 0,7789 ± 0,0045 | 0,2822 ± 0,0576 |

## Sınıf metrikleri

En iyi ağırlıklar için precision, recall ve F1 değerleri üç seed üzerinden ortalama ± örneklem standart sapmasıdır.

| Koşul | Sınıf | Destek | Precision | Recall | F1 |
| --- | --- | ---: | ---: | ---: | ---: |
| E01 | W | 44749 | 0,9698 ± 0,0067 | 0,9811 ± 0,0043 | 0,9754 ± 0,0017 |
| E01 | N1 | 3600 | 0,3876 ± 0,0118 | 0,2749 ± 0,0157 | 0,3214 ± 0,0096 |
| E01 | N2 | 11054 | 0,7903 ± 0,0118 | 0,8627 ± 0,0061 | 0,8248 ± 0,0036 |
| E01 | N3 | 1927 | 0,8207 ± 0,0303 | 0,6518 ± 0,0328 | 0,7257 ± 0,0120 |
| E01 | REM | 3752 | 0,6276 ± 0,0172 | 0,6103 ± 0,0211 | 0,6186 ± 0,0144 |
| E02 | W | 44749 | 0,9751 ± 0,0060 | 0,9768 ± 0,0039 | 0,9760 ± 0,0019 |
| E02 | N1 | 3600 | 0,4062 ± 0,0163 | 0,2894 ± 0,0308 | 0,3372 ± 0,0194 |
| E02 | N2 | 11054 | 0,7944 ± 0,0272 | 0,8674 ± 0,0316 | 0,8286 ± 0,0013 |
| E02 | N3 | 1927 | 0,7814 ± 0,0186 | 0,7248 ± 0,0116 | 0,7519 ± 0,0050 |
| E02 | REM | 3752 | 0,6333 ± 0,0344 | 0,6391 ± 0,0538 | 0,6342 ± 0,0095 |

En iyi ve son ağırlıkların [sınıf özetleri](../experiments/cnn_stage05_1/class_metrics_summary.csv) ve [seed bazlı sınıf metrikleri](../experiments/cnn_stage05_1/class_metrics.csv) CSV olarak bulunur.

## Eşleştirilmiş katılımcı karşılaştırması

Her doğrulama katılımcısı için E02 − E01 farkı aynı seed içinde hesaplandı ve ardından üç seed üzerinden ortalandı. Aşağıdaki özet 12 katılımcıya eşit ağırlık verir.

- En iyi ağırlıklar için ortalama fark 0,0134, medyan 0,0148, aralık -0,0183 ile 0,0460. E02, 8/12 katılımcıda daha yüksek Macro-F1 verdi.
- Son ağırlıklar için ortalama fark 0,0132, medyan 0,0077, aralık -0,0110 ile 0,0468. E02, 7/12 katılımcıda daha yüksek Macro-F1 verdi.

Katılımcı ve seed düzeyindeki farklar, accuracy ve N1 F1 dahil olmak üzere [eşleştirilmiş sonuçlarda](../experiments/cnn_stage05_1/participant_paired_diffs.csv) bulunur. Üç seed aynı katılımcılarda değerlendirildiği için sonuçlar betimseldir.

## Süre ve kaynaklar

E01_s20261212 için kaydedilen 1.557,35 dakikalık duvar süresine eğitim kesintisi dahil. Ham süre koşu tablosunda saklandı. Bu koşu duvar süresi, adım aralığı süresi ve duvar süresine bağlı CPU yüzdesi karşılaştırmalarından çıkarıldı.
Kesintisiz koşuların ortalama süreleri E01 için 21,04 dakika (2 koşu), E02 için 22,03 dakika (3 koşu). Tepe RSS ortalaması altı koşunun tamamıyla E01 için 5,60 GiB, E02 için 3,37 GiB. Süreler tek donanımda koşudan koşuya değişebilir.

## Çıktılar

- [Notebook](../notebooks/05_1_cnn_seed_karsilastirmasi.ipynb) · [Koşu sonuçları](../experiments/cnn_stage05_1/comparison_runs.csv) · [Koşul özeti](../experiments/cnn_stage05_1/comparison_conditions.csv)
- [Öğrenme eğrisi](../experiments/cnn_stage05_1/figures/03_macro_f1_steps.png) · [Sınıf metrikleri](../experiments/cnn_stage05_1/figures/06_sinif_metrikleri.png) · [Katılımcı farkları](../experiments/cnn_stage05_1/figures/08_katilimci_eslestirilmis_farklar.png) · [Kaynak kullanımı](../experiments/cnn_stage05_1/figures/10_kaynak_ve_sure.png)

E02, en iyi ağırlıkların ortalama doğrulama Macro-F1'ında E01'in 0,0124 üzerinde. Wake kırpma ve senaryoya özgü standardizasyon birlikte değiştiğinden fark tek bir işleme bağlanamaz.
