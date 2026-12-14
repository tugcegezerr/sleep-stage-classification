# Aşama 06.7-B — E06 ile Focal Loss karşılaştırması

**06.7-A’dan gelen üç c5 ağırlığı korundu.** Altı koşunun tamamında en yüksek doğrulama Macro-F1, ek epoch 0’da elde edildi. İki kolun seçilen tahminleri aynı. Ortalama **0,772628 ± 0,003668**. Bu karar yalnız doğrulama sonuçlarına dayanıyor. Nihai model seçilmedi ve bağımsız test yapılmadı.

Yalnızca yeni epoch’lara bakıldığında Focal üç seed’de de CE’yi geçti. Ortalama fark +0,004063 ± 0,002273 oldu. Ancak en iyi yeni Focal skoru başlangıcın ortalama 0,005598 altında kaldı. Bu nedenle Focal ile ek eğitimin mevcut adayı iyileştirdiğine dair kanıt yok.

[decision.json](../experiments/cnn_lstm_stage06_7b/decision.json) · [candidate.json](../experiments/cnn_lstm_stage06_7b/candidate.json) · [checkpoints.json](../experiments/cnn_lstm_stage06_7b/checkpoints.json) · [runs.csv](../experiments/cnn_lstm_stage06_7b/runs.csv)

## Kayıtlı sonuçları inceleme

[Notebook](../notebooks/06_7b_focal_loss.ipynb) yalnız depodaki sonuçları okur. [Metrik tablosu](../experiments/cnn_lstm_stage06_7b/metrics.csv) epoch, başlangıç, en iyi yeni ve seçilen sonuçlarda Weighted F1, balanced accuracy, kappa, doğrulama kaybı ve sınıf bazlı precision, recall, F1 ve destek sayılarını içerir. [Katılımcı tablosu](../experiments/cnn_lstm_stage06_7b/participants.csv) kişi başına hedef sayısını ve Macro-F1 değerini verir. [Koşu tablosunda](../experiments/cnn_lstm_stage06_7b/runs.csv) çıkarım süresi `inference_s` sütunundadır. Checkpoint dizinindeki `resume.pt` yolları ve özetleri yerel denetim kaydıdır. Klonda best ve last ağırlıkları bulunur.

## Deney düzeni

[Plan ve teknik deneme](ASAMA_06_7B_PLAN_VE_TEKNIK_DENEME.md) ile [config](../configs/cnn_lstm_stage06_7b.json) uygulandı. E06 CNN–LSTM, Fpz–Cz, 5 nedensel bölüm (150 sn), LSTM 32, dropout 0,15 ve 15.605 eğitilebilir parametre kullanıldı. Her koşuda yeni AdamW, sabit 0,001 öğrenme oranı, ağırlık çürümesi 0,0001, gradyan norm sınırı 1, eğitim ve doğrulama batch boyutları 32 ve 48, CPU 4 iş parçacığı.

Tek değişken eğitim kaybıydı. CE ağırlıksız çapraz entropi kullandı. Focal için her örnekte −(1−pₜ)² log(pₜ) hesaplandı ve batch ortalaması alındı. Gerçek sınıfın log olasılığı doğrudan log_softmax çıktısından okundu. Tüm sınıflarda α = 1. Sınıf ağırlıkları, ağırlıklı örnekleme ve scheduler kapalıydı. Her iki kolun doğrulama kaybı ağırlıksız CE.

Her koşu öncesinde 54 eğitim, 12 doğrulama ve 12 test katılımcısının kesişimsiz olduğu kontrol edildi. Testte yalnız kimlik ve ayrım bilgisi kullanıldı. Etiketler ve sinyaller okunmadı. Salt okunur mmap ile E02 Wake kırpmalı 133.309 eğitim, kırpmasız 65.082 doğrulama hedefi kullanıldı. Eğitimden hesaplanan kayıtlı normalizasyon, kişi ve gece sınırları, zaman kesintileri, nedensel maskeler ve hedef kimlikleri doğrulandı. Seed içindeki iki kolda aynı kaynak, Torch RNG ve batch permütasyonları kullanıldı.

## Koşular ve checkpoint seçimi

Tablo yürütme sırasındadır. Geçmiş, kaynak ağırlığa kadar tamamlanan epoch sayısıdır. Yeni bütçe her koşu için en çok 5 epoch’tu. Tam doğrulama başlangıçta ve her ek epoch sonunda yapıldı. Yalnız kesin Macro-F1 artışı best kaydını değiştirir. Her koşu üç artışsız epoch sonunda 12.498 adımda durdu.

| Seed | Kol | Geçmiş | Başlangıç | En iyi yeni (epoch) | Seçilen (epoch) | Çalışan ek epoch | Dosya |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 20261210 | CE | 5 | 0,770859 | 0,756758 (2) | 0,770859 (0) | 3 | [best.pt](../experiments/cnn_lstm_stage06_7b/E06_ce_s20261210/best.pt) |
| 20261210 | Focal | 5 | 0,770859 | 0,760559 (2) | 0,770859 (0) | 3 | [best.pt](../experiments/cnn_lstm_stage06_7b/E06_focal_s20261210/best.pt) |
| 20261211 | CE | 8 | 0,770181 | 0,763369 (1) | 0,770181 (0) | 3 | [best.pt](../experiments/cnn_lstm_stage06_7b/E06_ce_s20261211/best.pt) |
| 20261211 | Focal | 8 | 0,770181 | 0,765303 (1) | 0,770181 (0) | 3 | [best.pt](../experiments/cnn_lstm_stage06_7b/E06_focal_s20261211/best.pt) |
| 20261212 | CE | 6 | 0,776845 | 0,768773 (2) | 0,776845 (0) | 3 | [best.pt](../experiments/cnn_lstm_stage06_7b/E06_ce_s20261212/best.pt) |
| 20261212 | Focal | 6 | 0,776845 | 0,775229 (2) | 0,776845 (0) | 3 | [best.pt](../experiments/cnn_lstm_stage06_7b/E06_focal_s20261212/best.pt) |

Korunan kaynaklar 06.6’daki c5 kayıtlarıdır. 20261212 için önceki 5. epoch yerine 06.6’da eklenen 6. epoch kullanıldı. Her bir best.pt kaynak modelin aynı tensörlerini ve tahminlerini taşıyor. Dosya üst verileri koşuya özgüdür.

- 20261210 · [experiments/cnn_lstm_stage06_6/E06_c5_s20261210/best.pt](../experiments/cnn_lstm_stage06_6/E06_c5_s20261210/best.pt) · SHA-256 `418ca942a51dcf48064e6b2bf07ff67e3c6140df54689c031f062319fcff82cb`
- 20261211 · [experiments/cnn_lstm_stage06_6/E06_c5_s20261211/best.pt](../experiments/cnn_lstm_stage06_6/E06_c5_s20261211/best.pt) · SHA-256 `84e3d13a453bf690b07ad920badde267eec0070d6b525016c26ea607dcb42842`
- 20261212 · [experiments/cnn_lstm_stage06_6/E06_c5_s20261212/best.pt](../experiments/cnn_lstm_stage06_6/E06_c5_s20261212/best.pt) · SHA-256 `858ec738f879da77a0d5caf7a1cf895e60a8e3ee5b163bd642eb9dbbf5c59be4`

![Ek epoch eğrileri](../experiments/cnn_lstm_stage06_7b/epochs.png)

## Üç seed üzerinden karşılaştırma

Hücreler aritmetik ortalama ± örneklem standart sapmasıdır (n−1). Başlangıç ve seçilen değerler her iki kolda aynıdır. Bu nedenle aşağıdaki ilk sayısal sütun üçünü de temsil eder. Son sütun her seed’de yeni epoch’ların en iyileri arasındaki Focal − CE farkını gösterir. Başlangıç dahil seçimde tüm metriklerin farkı sıfırdır.

| Ölçüt | Başlangıç ve seçim | Yeni CE | Yeni Focal | Eşleştirilmiş fark |
| --- | ---: | ---: | ---: | ---: |
| Accuracy | 0,912705 ± 0,000942 | 0,908782 ± 0,003617 | 0,911578 ± 0,004334 | 0,002796 ± 0,000721 |
| Macro-F1 | 0,772628 ± 0,003668 | 0,762967 ± 0,006017 | 0,767030 ± 0,007486 | 0,004063 ± 0,002273 |
| Weighted F1 | 0,912038 ± 0,001438 | 0,908525 ± 0,003637 | 0,910857 ± 0,003803 | 0,002332 ± 0,000343 |
| Balanced accuracy | 0,769219 ± 0,007268 | 0,766308 ± 0,013103 | 0,771496 ± 0,011953 | 0,005188 ± 0,005033 |
| Cohen κ | 0,822296 ± 0,003197 | 0,815424 ± 0,006432 | 0,820589 ± 0,007952 | 0,005165 ± 0,001594 |
| Doğrulama CE | 0,240396 ± 0,008093 | 0,249164 ± 0,010645 | 0,294828 ± 0,006547 | 0,045664 ± 0,006163 |

| Seed | Focal − CE | CE − başlangıç | Focal − başlangıç | Seçim farkı |
| --- | ---: | ---: | ---: | ---: |
| 20261210 | 0,003800 | -0,014101 | -0,010300 | 0,000000 |
| 20261211 | 0,001934 | -0,006811 | -0,004878 | 0,000000 |
| 20261212 | 0,006456 | -0,008073 | -0,001617 | 0,000000 |

Ortak ek epoch 1, 2 ve 3’te ortalama Macro-F1 farkları sırasıyla −0,000859, +0,002744 ve −0,000598. Yeni epoch maksimumlarındaki avantaj her epoch’ta tekrarlanmıyor. Üç seed aynı doğrulama grubunu kullanıyor. Farklar bağımsız genelleme kanıtı olarak yorumlanamaz.

![Seed bazında eşleştirilmiş farklar](../experiments/cnn_lstm_stage06_7b/paired.png)

[metrics.csv](../experiments/cnn_lstm_stage06_7b/metrics.csv) · [summary.csv](../experiments/cnn_lstm_stage06_7b/summary.csv) · [paired_deltas.csv](../experiments/cnn_lstm_stage06_7b/paired_deltas.csv) · [paired_deltas_summary.csv](../experiments/cnn_lstm_stage06_7b/paired_deltas_summary.csv) · [common_epochs.csv](../experiments/cnn_lstm_stage06_7b/common_epochs.csv) · [common_epochs_summary.csv](../experiments/cnn_lstm_stage06_7b/common_epochs_summary.csv)

## Evreler ve hata yönleri

| Ölçüt | Başlangıç ve seçim | Yeni CE | Yeni Focal | Eşleştirilmiş fark |
| --- | ---: | ---: | ---: | ---: |
| W precision | 0,9795 ± 0,0060 | 0,9822 ± 0,0057 | 0,9814 ± 0,0048 | -0,0008 ± 0,0010 |
| W recall | 0,9776 ± 0,0040 | 0,9741 ± 0,0097 | 0,9771 ± 0,0078 | 0,0029 ± 0,0020 |
| W f1 | 0,9785 ± 0,0010 | 0,9781 ± 0,0026 | 0,9792 ± 0,0023 | 0,0011 ± 0,0006 |
| N1 precision | 0,4951 ± 0,0226 | 0,4878 ± 0,0249 | 0,5067 ± 0,0262 | 0,0188 ± 0,0100 |
| N1 recall | 0,4606 ± 0,0244 | 0,4578 ± 0,0552 | 0,4569 ± 0,0549 | -0,0008 ± 0,0226 |
| N1 f1 | 0,4765 ± 0,0075 | 0,4701 ± 0,0219 | 0,4783 ± 0,0203 | 0,0082 ± 0,0089 |
| N2 precision | 0,8377 ± 0,0217 | 0,8332 ± 0,0263 | 0,8406 ± 0,0197 | 0,0075 ± 0,0069 |
| N2 recall | 0,8650 ± 0,0223 | 0,8498 ± 0,0489 | 0,8495 ± 0,0367 | -0,0004 ± 0,0151 |
| N2 f1 | 0,8507 ± 0,0043 | 0,8403 ± 0,0112 | 0,8444 ± 0,0092 | 0,0041 ± 0,0034 |
| N3 precision | 0,7894 ± 0,0263 | 0,7898 ± 0,1013 | 0,7690 ± 0,1056 | -0,0207 ± 0,0251 |
| N3 recall | 0,7414 ± 0,0436 | 0,7142 ± 0,1237 | 0,7322 ± 0,1268 | 0,0180 ± 0,0458 |
| N3 f1 | 0,7636 ± 0,0116 | 0,7389 ± 0,0141 | 0,7382 ± 0,0227 | -0,0007 ± 0,0187 |
| REM precision | 0,7870 ± 0,0211 | 0,7469 ± 0,0399 | 0,7537 ± 0,0198 | 0,0067 ± 0,0247 |
| REM recall | 0,8016 ± 0,0265 | 0,8356 ± 0,0401 | 0,8418 ± 0,0159 | 0,0062 ± 0,0246 |
| REM f1 | 0,7938 ± 0,0022 | 0,7874 ± 0,0090 | 0,7950 ± 0,0071 | 0,0076 ± 0,0033 |

| Ölçüt | Başlangıç ve seçim | Yeni CE | Yeni Focal | Eşleştirilmiş fark |
| --- | ---: | ---: | ---: | ---: |
| N1 → W | 718,00 ± 174,64 | 641,33 ± 206,33 | 670,33 ± 174,60 | 29,00 ± 31,95 |
| N1 → N2 | 925,00 ± 155,79 | 947,00 ± 111,14 | 897,00 ± 36,59 | -50,00 ± 99,45 |
| W → N1 | 727,67 ± 141,15 | 847,67 ± 358,13 | 738,00 ± 298,96 | -109,67 ± 66,01 |
| N2 → N1 | 624,67 ± 170,57 | 626,00 ± 107,01 | 621,33 ± 9,45 | -4,67 ± 116,09 |

Yeni Focal, CE’ye göre N1 precision değerini üç seed’de de artırdı. Ortalama recall 0,000833 geriledi. N1 F1 ilk iki seed’de arttı, 20261212’de 0,001846 düştü. Ortalama N1 → W sayısı 29 arttı, N1 → N2 sayısı 50 azaldı. Bunlar seed başına ortalama sayılardır. Seçilen ağırlıklarda karşılıkları 718 ve 925’tir.

REM F1 her seed’de arttı. N3 F1 ilk iki seed’de düştü, sonuncuda yükseldi. Yeni Focal’ın N3 F1 ortalaması 0,738167 ile başlangıçtaki 0,763587’nin altında kaldı. Doğrulama CE de başlangıca göre yükseldi. N1 precision ve REM’deki kazanımlar mevcut adayın Macro-F1 kaybını telafi etmedi.

![En iyi yeni epoch ölçütleri](../experiments/cnn_lstm_stage06_7b/metrics_new.png)

![Seçilen ağırlıkların ölçütleri](../experiments/cnn_lstm_stage06_7b/metrics_selected.png)

![Yeni epoch karışıklık matrisleri](../experiments/cnn_lstm_stage06_7b/confusion_new.png)

![Seçilen modellerin karışıklık matrisleri](../experiments/cnn_lstm_stage06_7b/confusion_selected.png)

[confusion.csv](../experiments/cnn_lstm_stage06_7b/confusion.csv) · [confusion_summary.csv](../experiments/cnn_lstm_stage06_7b/confusion_summary.csv) · [metrics_initial.png](../experiments/cnn_lstm_stage06_7b/metrics_initial.png) · [confusion_initial.png](../experiments/cnn_lstm_stage06_7b/confusion_initial.png)

## Katılımcı bazında sonuçlar

Her katılımcının üç seed ortalamasında yeni Focal, yeni CE’ye göre 12 kişinin 9’unda daha yüksek Macro-F1 verdi. Başlangıç dahil seçimde 12 kişinin tümünde fark sıfırdı. Katılımcı ortalamalarıyla tüm hedeflerin birleştirilerek hesaplandığı birincil Macro-F1 farklı ölçümlerdir.

| Katılımcı | Başlangıç ve seçim | Yeni CE | Yeni Focal | Fark |
| --- | ---: | ---: | ---: | ---: |
| SC425 | 0,7808 ± 0,0110 | 0,7525 ± 0,0220 | 0,7606 ± 0,0135 | 0,0080 ± 0,0185 |
| SC427 | 0,7720 ± 0,0098 | 0,7751 ± 0,0036 | 0,7764 ± 0,0042 | 0,0013 ± 0,0066 |
| SC430 | 0,6732 ± 0,0285 | 0,6703 ± 0,0494 | 0,6641 ± 0,0394 | -0,0062 ± 0,0163 |
| SC441 | 0,7538 ± 0,0152 | 0,7513 ± 0,0245 | 0,7606 ± 0,0171 | 0,0093 ± 0,0176 |
| SC448 | 0,7935 ± 0,0278 | 0,7946 ± 0,0301 | 0,7894 ± 0,0320 | -0,0051 ± 0,0080 |
| SC450 | 0,6605 ± 0,0131 | 0,6701 ± 0,0419 | 0,6868 ± 0,0264 | 0,0167 ± 0,0278 |
| SC454 | 0,7707 ± 0,0179 | 0,7557 ± 0,0330 | 0,7614 ± 0,0112 | 0,0057 ± 0,0319 |
| SC460 | 0,7012 ± 0,0041 | 0,6757 ± 0,0188 | 0,6829 ± 0,0160 | 0,0073 ± 0,0038 |
| SC464 | 0,6763 ± 0,0114 | 0,6643 ± 0,0011 | 0,6663 ± 0,0036 | 0,0020 ± 0,0046 |
| SC470 | 0,5896 ± 0,0296 | 0,5649 ± 0,0279 | 0,5850 ± 0,0332 | 0,0201 ± 0,0248 |
| SC480 | 0,7117 ± 0,0091 | 0,7084 ± 0,0356 | 0,7030 ± 0,0184 | -0,0054 ± 0,0174 |
| SC481 | 0,8085 ± 0,0084 | 0,7984 ± 0,0140 | 0,8038 ± 0,0157 | 0,0054 ± 0,0026 |

![Yeni ağırlıkların katılımcı bazında sonuçları](../experiments/cnn_lstm_stage06_7b/participants_new.png)

[participants.csv](../experiments/cnn_lstm_stage06_7b/participants.csv) · [participant_summary.csv](../experiments/cnn_lstm_stage06_7b/participant_summary.csv) · [participant_deltas.csv](../experiments/cnn_lstm_stage06_7b/participant_deltas.csv) · [participant_delta_summary.csv](../experiments/cnn_lstm_stage06_7b/participant_delta_summary.csv) · [participants_initial.png](../experiments/cnn_lstm_stage06_7b/participants_initial.png) · [participants_selected.png](../experiments/cnn_lstm_stage06_7b/participants_selected.png)

## Hesaplama maliyeti

Süreler saniye. Eğitim sütunu optimizer güncellemeleri dahil batch sürelerini gösteriyor. Süreç sütununa açılış, eğitim, doğrulama ve dahili tekrarlar dahil. Çıkarım, ayrı denetimde best ile 65.082 hedefin tek geçiş süresidir. Bellek, Windows işlem çalışma kümesi tepesidir.

| Seed | Kol | Eğitim | Süreç | Çıkarım | Denetim | Tepe GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 20261210 | CE | 490,01 | 539,92 | 6,40 | 14,13 | 3,441 |
| 20261210 | Focal | 471,63 | 517,45 | 6,83 | 14,69 | 3,442 |
| 20261211 | CE | 466,26 | 515,27 | 6,56 | 14,41 | 3,430 |
| 20261211 | Focal | 470,21 | 516,80 | 6,58 | 14,65 | 3,444 |
| 20261212 | CE | 452,08 | 497,22 | 6,51 | 14,31 | 3,445 |
| 20261212 | Focal | 455,81 | 500,90 | 6,19 | 13,74 | 3,445 |

18 ek epoch ve 74.988 adım toplam 2.805,99 sn eğitim sürdü. CE 1.408,35 sn, Focal 1.397,64 sn. Ortalama çıkarım CE için 6,49 sn ve Focal için 6,53 sn. Küçük süre farkları sıralı işlem yükünden etkilenebilir. Mimari ve parametre sayısı değişmedi.

Altı süreç toplam 3.087,56 sn, ayrı denetimler 85,93 sn sürdü. Birlikte 3.173,49 sn (52 dk 53 sn). [06.7-A maliyet kaydındaki](../experiments/cnn_lstm_stage06_7a/cost.json) ön eğitim dahil karma geçmiş 24.893,17 sn bir kez eklenince toplam süreç maliyeti 27.980,73 sn (7,77 saat). Ayrıca 06.7-A ve 06.7-B ayrı denetimleri dahil edildiğinde 28.184,40 sn (7,83 saat). Önceki ölçümler farklı sistem ve kapsamları içeriyor. Pilotlar, regresyon testleri, ayrı denetim süreçlerinin açılışı ve raporlama bu toplamlara dahil değil.

![Süre ve bellek](../experiments/cnn_lstm_stage06_7b/cost.png)

[cost.json](../experiments/cnn_lstm_stage06_7b/cost.json) · [cost_summary.csv](../experiments/cnn_lstm_stage06_7b/cost_summary.csv)

## Teknik doğrulama ve dosyalar

- Teknik denemede γ = 0 kontrolünde CE’ye göre maksimum kayıp farkı 5,96 × 10⁻⁸, logit gradyan farkı sıfırdı. γ = 2 bağımsız NumPy hesabıyla 10⁻⁶ mutlak ve göreli tolerans içinde eşleşti. Tam deney sonunda beş regresyon testi yeniden geçti. Kesinti testinde üçüncü adımdan devam eden mini koşu kesintisiz koşuyla eşleşti.
- İlk çift dahil her koşunun denetimi sonraki koşudan önce tamamlandı. Altı best ve altı last ayrı ayrı yeniden yüklendi. Her birinde 65.082/65.082 tahmin, karışıklık matrisi ve katılımcı sonuçları eşleşti. Ek epoch 0–3 için CE tahminleri 06.7-A kontrolüyle de birebir aynıydı.
- Altı resume dosyasının modeli last ile aynıydı (ek epoch 3, 12.498 adım, batch 0). Optimizer sayaçları, momentlerin sonluluğu, BatchNorm sayaçları, ilerleme ve dropout çekimleriyle yeniden oluşturulan RNG doğrulandı. Best ek epoch 0’da kaldı. Kaynak ve çıktı dosyalarının SHA-256 kontrolleri geçti. Veri sızıntısı veya checkpoint tutarsızlığı saptanmadı.

| Seed | Kol | Best / last / resume | Kanıt |
| --- | ---: | ---: | ---: |
| 20261210 | CE | 0 / 3 / 3 | [Denetim](../experiments/cnn_lstm_stage06_7b/E06_ce_s20261210/audit.json) · [Sonuç](../experiments/cnn_lstm_stage06_7b/E06_ce_s20261210/evaluation.json) |
| 20261210 | Focal | 0 / 3 / 3 | [Denetim](../experiments/cnn_lstm_stage06_7b/E06_focal_s20261210/audit.json) · [Sonuç](../experiments/cnn_lstm_stage06_7b/E06_focal_s20261210/evaluation.json) |
| 20261211 | CE | 0 / 3 / 3 | [Denetim](../experiments/cnn_lstm_stage06_7b/E06_ce_s20261211/audit.json) · [Sonuç](../experiments/cnn_lstm_stage06_7b/E06_ce_s20261211/evaluation.json) |
| 20261211 | Focal | 0 / 3 / 3 | [Denetim](../experiments/cnn_lstm_stage06_7b/E06_focal_s20261211/audit.json) · [Sonuç](../experiments/cnn_lstm_stage06_7b/E06_focal_s20261211/evaluation.json) |
| 20261212 | CE | 0 / 3 / 3 | [Denetim](../experiments/cnn_lstm_stage06_7b/E06_ce_s20261212/audit.json) · [Sonuç](../experiments/cnn_lstm_stage06_7b/E06_ce_s20261212/evaluation.json) |
| 20261212 | Focal | 0 / 3 / 3 | [Denetim](../experiments/cnn_lstm_stage06_7b/E06_focal_s20261212/audit.json) · [Sonuç](../experiments/cnn_lstm_stage06_7b/E06_focal_s20261212/evaluation.json) |

Bu turda [sıralı çalıştırıcı](../scripts/run_stage06_7b.py), [denetim betiği](../src/evaluation/verify_cnn_lstm_stage06_7b.py), [tablo ve grafik üreticisi](../src/evaluation/report_cnn_lstm_stage06_7b.py), bu rapor ve [06.7-B sonuçları](../experiments/cnn_lstm_stage06_7b/) oluşturuldu. Her koşunun config, history, evaluation, process ve audit dosyaları ile best, last ve yerel resume kayıtları kendi klasöründedir. Örnek bazlı tahminler yerelde tutulur. [Eğitim kodu](../src/training/train_cnn_lstm_stage06_7b.py), [testler](../tests/test_stage_06_7b.py), teknik deneme kayıtları ve önceki aşamalar değiştirilmedi.

**06.7-B tamamlandı.** Aşama 07’ye geçilmedi.
