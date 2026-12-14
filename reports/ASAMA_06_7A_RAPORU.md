# Aşama 06.7-A — E06 sınıf ağırlıklandırması

**Karar — 06.6’nın üç c5 checkpoint’i korundu.** Altı koşuda da doğrulama Macro-F1 başlangıçta en yüksekti. Seçilen iki kol aynı tahminleri verdi. Ortalama 0,772628 ± 0,003668, N1 F1 0,4765. Bunlar doğrulama sonuçlarıdır. Nihai model seçilmedi.

## Deney ve seçim

[Plan](ASAMA_06_7A_PLAN_VE_TEKNIK_DENEME.md) ve [ayarlar](../configs/cnn_lstm_stage06_7a.json) uygulandı. Seed başına aynı 06.6 ağırlıkları, Torch RNG ve batch sırası kullanıldı. Fpz–Cz, 5 nedensel bölüm, 15.605 eğitilebilir parametre, LSTM 32, dropout 0,15, batch 32/48. Her koşuda yeni AdamW, sabit 0,001 LR, weight decay 0,0001 ve norm sınırı 1. Scheduler, Focal Loss ve ağırlıklı örnekleme kapalı.

Her koşu öncesi sabit 54/12/12 kişi ayrımı ve boş kesişimler, hedefler, kişi ve gece sınırları, maskeler ve eğitim normalizasyonu doğrulandı. Salt okunur EEG üzerinden 133.309 E02 eğitim ve 65.082 kırpmasız doğrulama hedefi kullanıldı. Bağımsız testte yalnız ayrım kimlikleri kontrol edildi. Test etiketleri ve sinyalleri kullanılmadı.

W, N1, N2, N3, REM sırasıyla destekler 44.887, 14.390, 47.212, 9.132, 17.688. Eğitim hedeflerinden 133309 / (5 × destek) hesaplanıp modelin float32 türüne çevrildi. Destekle ağırlıklı ortalama 1. Weighted CE eğitiminde ağırlıklı kayıp toplamı batch hedef ağırlıkları toplamına bölündü. CE kontrolünde ve iki kolun doğrulamasında ağırlık yok.

Başlangıç tam doğrulaması ek epoch 0. Her yeni epoch sonrası tam doğrulama, yalnız kesin artışta güncelleme, 3 artışsız epoch’ta duruş, üst sınır 5. Altı koşu sırasıyla yürütüldü. Her biri 3 yeni epoch ve 12.498 adım sürdü. Geçmiş sütunu seçilen kaynak ağırlığa kadar olan epoch sayısıdır.

| Seed | Kol | Geçmiş | Başlangıç | En iyi yeni (ek epoch) | Seçilen (ek epoch) |
| --- | --- | --- | --- | --- | --- |
| 20261210 | ce | 5 | 0,770859 | 0,756758 (2) | 0,770859 (0) |
| 20261210 | weighted | 5 | 0,770859 | 0,759419 (3) | 0,770859 (0) |
| 20261211 | ce | 8 | 0,770181 | 0,763369 (1) | 0,770181 (0) |
| 20261211 | weighted | 8 | 0,770181 | 0,765542 (1) | 0,770181 (0) |
| 20261212 | ce | 6 | 0,776845 | 0,768773 (2) | 0,776845 (0) |
| 20261212 | weighted | 6 | 0,776845 | 0,771031 (3) | 0,776845 (0) |

![Eğitim seyri](../experiments/cnn_lstm_stage06_7a/epochs.png)

## Eşleştirilmiş sonuçlar

Her kolun yeni epoch’ları arasında en yüksek Macro-F1 veren epoch alındı. Bu ikincil karşılaştırmada CE 0,762967 ± 0,006017, Weighted CE 0,765331 ± 0,005809. Üç eşleşmede de fark pozitif, ortalama +0,002364 ± 0,000261. Weighted CE yine de başlangıcın ortalama 0,007298 gerisinde. Ortak ek epoch 1, 2 ve 3 için ortalama farklar sırasıyla +0,008678, −0,004443 ve +0,007902. Etki epoch’a göre değişiyor. Aynı doğrulama kişileri üzerinde üç seed, bağımsız genelleme veya istatistiksel üstünlük kanıtı sağlamaz.

| Seed | Δ Macro-F1 | Δ N1 P | Δ N1 R | Δ N1 F1 | Δ N3 F1 | Δ REM F1 | Δ seçilen Macro-F1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 20261210 | 0,002661 | -0,114344 | 0,194167 | 0,026533 | 0,014251 | -0,009524 | 0 |
| 20261211 | 0,002173 | -0,095427 | 0,180278 | -0,005486 | 0,041145 | 0,001758 | 0 |
| 20261212 | 0,002258 | -0,078858 | 0,131667 | 0,009871 | 0,026187 | -0,007514 | 0 |

Aşağıda üç seed ortalaması ± örneklem SS yer alıyor. Δ, yeni Weighted CE eksi yeni CE. Son sütun başlangıç ve her iki kolun seçilen sonuçları için ortaktır. Son dört satır yanlış sınıflandırma sayısıdır. Doğrulama kaybı standart CE’dir.

| Ölçüt | Yeni CE | Yeni Weighted CE | Δ yeni | Seçilen |
| --- | --- | --- | --- | --- |
| accuracy | 0,90878 ± 0,00362 | 0,89307 ± 0,00664 | -0,01571 ± 0,00361 | 0,91270 ± 0,00094 |
| macro_f1 | 0,76297 ± 0,00602 | 0,76533 ± 0,00581 | 0,00236 ± 0,00026 | 0,77263 ± 0,00367 |
| weighted_f1 | 0,90853 ± 0,00364 | 0,90149 ± 0,00432 | -0,00704 ± 0,00239 | 0,91204 ± 0,00144 |
| balanced_accuracy | 0,76631 ± 0,01310 | 0,80592 ± 0,00660 | 0,03962 ± 0,01936 | 0,76922 ± 0,00727 |
| kappa | 0,81542 ± 0,00643 | 0,79148 ± 0,01121 | -0,02394 ± 0,00643 | 0,82230 ± 0,00320 |
| loss | 0,24916 ± 0,01064 | 0,28301 ± 0,01519 | 0,03385 ± 0,00486 | 0,24040 ± 0,00809 |
| W_precision | 0,98218 ± 0,00570 | 0,99179 ± 0,00298 | 0,00961 ± 0,00350 | 0,97952 ± 0,00600 |
| W_recall | 0,97414 ± 0,00972 | 0,94763 ± 0,01137 | -0,02652 ± 0,00168 | 0,97756 ± 0,00404 |
| W_f1 | 0,97810 ± 0,00259 | 0,96917 ± 0,00523 | -0,00893 ± 0,00280 | 0,97853 ± 0,00103 |
| N1_precision | 0,48781 ± 0,02495 | 0,39160 ± 0,02723 | -0,09621 ± 0,01776 | 0,49508 ± 0,02257 |
| N1_recall | 0,45778 ± 0,05524 | 0,62648 ± 0,05064 | 0,16870 ± 0,03282 | 0,46056 ± 0,02440 |
| N1_f1 | 0,47011 ± 0,02189 | 0,48042 ± 0,01233 | 0,01031 ± 0,01601 | 0,47651 ± 0,00751 |
| N2_precision | 0,83317 ± 0,02626 | 0,87949 ± 0,00813 | 0,04632 ± 0,02663 | 0,83768 ± 0,02172 |
| N2_recall | 0,84983 ± 0,04891 | 0,78370 ± 0,02260 | -0,06613 ± 0,03410 | 0,86497 ± 0,02227 |
| N2_f1 | 0,84030 ± 0,01122 | 0,82865 ± 0,01020 | -0,01165 ± 0,00240 | 0,85074 ± 0,00433 |
| N3_precision | 0,78977 ± 0,10128 | 0,72921 ± 0,01224 | -0,06056 ± 0,10375 | 0,78945 ± 0,02630 |
| N3_recall | 0,71424 ± 0,12370 | 0,80730 ± 0,01935 | 0,09306 ± 0,12488 | 0,74139 ± 0,04360 |
| N3_f1 | 0,73886 ± 0,01405 | 0,76606 ± 0,00257 | 0,02719 ± 0,01348 | 0,76359 ± 0,01161 |
| REM_precision | 0,74694 ± 0,03990 | 0,71597 ± 0,03474 | -0,03097 ± 0,01702 | 0,78703 ± 0,02113 |
| REM_recall | 0,83555 ± 0,04014 | 0,86452 ± 0,03249 | 0,02896 ± 0,02257 | 0,80162 ± 0,02647 |
| REM_f1 | 0,78745 ± 0,00896 | 0,78235 ± 0,01094 | -0,00509 ± 0,00602 | 0,79378 ± 0,00218 |
| N1 → W | 641,3 ± 206,3 | 299,0 ± 126,1 | -342,3 ± 120,5 | 718,0 ± 174,6 |
| N1 → N2 | 947,0 ± 111,1 | 585,3 ± 46,9 | -361,7 ± 133,3 | 925,0 ± 155,8 |
| W → N1 | 847,7 ± 358,1 | 2003,0 ± 560,1 | 1155,3 ± 203,3 | 727,7 ± 141,2 |
| N2 → N1 | 626,0 ± 107,0 | 1199,3 ± 148,5 | 573,3 ± 219,7 | 624,7 ± 170,6 |

**N1.** 3.600 gerçek N1 hedefinde Wake ve N2’ye giden hatalar azaldı. Buna karşılık Wake → N1 ortalama 848’den 2.003’e, N2 → N1 ise 626’dan 1.199’a çıktı. Recall 16,87 yüzde puan artarken precision 9,62 puan geriledi. N1 F1 üç seed’in ikisinde arttı. Ortalama +0,01031’lik değişim, başlangıca göre yaklaşık +0,00391 ile sınırlı kaldı.

**Diğer sınıflar.** N3 recall artışı precision kaybını karşıladı ve F1 her seed’de arttı. REM recall artsa da precision düştü ve iki seed’de REM F1 geriledi. W ve N2 ortalama F1 kaybetti. Balanced Accuracy artarken Accuracy, Weighted-F1 ve Kappa düştü. Birincil seçimde her seed’in mevcut modeli üstün kaldığından aday değişmedi.

![Yeni metrikler](../experiments/cnn_lstm_stage06_7a/metrics_new.png)
![Seçilen metrikler](../experiments/cnn_lstm_stage06_7a/metrics_selected.png)

## Karışıklık ve katılımcılar

Matrislerde satır gerçek evre, sütun tahmin. Hücreler adet, renkler satır oranıdır. Katılımcı tablosu kişi başına Macro-F1 ortalaması ve örneklem SS’sini gösterir. Birincil skor tüm doğrulama hedeflerinden hesaplanır.

![En iyi yeni matrisler](../experiments/cnn_lstm_stage06_7a/confusion_new.png)
![Seçilen matrisler](../experiments/cnn_lstm_stage06_7a/confusion_selected.png)

| Kişi | Hedef | Yeni CE | Yeni Weighted CE | Seçilen |
| --- | --- | --- | --- | --- |
| SC425 | 5425 | 0,7525 ± 0,0220 | 0,7802 ± 0,0159 | 0,7808 ± 0,0110 |
| SC427 | 5310 | 0,7751 ± 0,0036 | 0,7848 ± 0,0050 | 0,7720 ± 0,0098 |
| SC430 | 5452 | 0,6703 ± 0,0494 | 0,6999 ± 0,0194 | 0,6732 ± 0,0285 |
| SC441 | 5493 | 0,7513 ± 0,0245 | 0,7884 ± 0,0103 | 0,7538 ± 0,0152 |
| SC448 | 5760 | 0,7946 ± 0,0301 | 0,8008 ± 0,0197 | 0,7935 ± 0,0278 |
| SC450 | 5520 | 0,6701 ± 0,0419 | 0,7090 ± 0,0104 | 0,6605 ± 0,0131 |
| SC454 | 5419 | 0,7557 ± 0,0330 | 0,7729 ± 0,0048 | 0,7707 ± 0,0179 |
| SC460 | 5530 | 0,6757 ± 0,0188 | 0,6761 ± 0,0156 | 0,7012 ± 0,0041 |
| SC464 | 5470 | 0,6643 ± 0,0011 | 0,6411 ± 0,0192 | 0,6763 ± 0,0114 |
| SC470 | 5303 | 0,5649 ± 0,0279 | 0,5827 ± 0,0072 | 0,5896 ± 0,0296 |
| SC480 | 5584 | 0,7084 ± 0,0356 | 0,6881 ± 0,0049 | 0,7117 ± 0,0091 |
| SC481 | 4816 | 0,7984 ± 0,0140 | 0,8105 ± 0,0143 | 0,8085 ± 0,0084 |

![Yeni kişi sonuçları](../experiments/cnn_lstm_stage06_7a/participants_new.png)
![Seçilen kişi sonuçları](../experiments/cnn_lstm_stage06_7a/participants_selected.png)

## Hesaplama maliyeti

Süreler saniye. Eğitim güncelleme süresi, süreç ise başlatma, eğitim, doğrulama ve dahili tekrarların tamamı. Çıkarım, seçilen checkpoint’in ayrı denetimdeki 65.082 hedeflik değerlendirme süresidir. Tepe değer Windows işlem çalışma kümesidir.

| Seed | Kol | Eğitim | Süreç | Çıkarım | Tepe GiB | Ayrı denetim |
| --- | --- | --- | --- | --- | --- | --- |
| 20261210 | ce | 640,11 | 710,36 | 8,58 | 3,08 | 18,61 |
| 20261210 | weighted | 634,20 | 702,44 | 8,39 | 3,09 | 18,45 |
| 20261211 | ce | 618,80 | 689,29 | 8,48 | 3,23 | 18,67 |
| 20261211 | weighted | 644,59 | 716,28 | 8,50 | 3,09 | 19,12 |
| 20261212 | ce | 739,09 | 819,50 | 9,87 | 2,94 | 21,65 |
| 20261212 | weighted | 756,75 | 839,69 | 9,78 | 3,06 | 21,24 |
| Ort. ± SS | ce | 666,00 ± 64,19 | 739,72 ± 69,89 | 8,97 ± 0,78 | 3,09 ± 0,15 | 19,64 ± 1,74 |
| Ort. ± SS | weighted | 678,52 ± 67,95 | 752,80 ± 75,57 | 8,89 ± 0,78 | 3,08 ± 0,01 | 19,60 ± 1,46 |

18 ek epoch ve 74.988 güncelleme 4.033,54 s sürdü. Altı sürecin toplamı 4.477,56 s (1 sa 14 dk 38 sn). 06.6 cost.json içindeki ön eğitim dahil karma geçmiş 20.415,61 s bir kez eklenince 24.893,17 s (6,91 saat) elde edildi. Ayrı denetimler 117,74 s daha sürdü. Bunlarla toplam 25.010,91 s. Pilot, raporlama ve denetim işlemlerinin açılış süreleri bu toplama dahil değil.

![Maliyet](../experiments/cnn_lstm_stage06_7a/cost.png)

## Denetim ve dosyalar

12 best/last yüklemesinin her biri kayıtlı 65.082 tahmini, matrisleri ve kişi skorlarını yeniden üretti. Tüm epoch tahminlerinden metrikler tekrar hesaplandı. Her 250 adım ve epoch sınırında resume kaydı alındı. Altı koşuda da best 0, last 3. Resume tensörleri last ile aynı, tamamlanan epoch 3, batch 0, adım 12.498. AdamW momentleri, adım ve BatchNorm sayaçları doğrulandı. Başlangıç RNG’sinden dropout çekilişleri tekrarlanarak son RNG doğrulandı. Tam koşularda kesinti olmadı. Mini kesinti testi dahil dört otomatik test geçti.

| Seed | Kol | Best | Last | Resume | Denetim |
| --- | --- | --- | --- | --- | --- |
| 20261210 | ce | [best.pt](../experiments/cnn_lstm_stage06_7a/E06_ce_s20261210/best.pt) | [last.pt](../experiments/cnn_lstm_stage06_7a/E06_ce_s20261210/last.pt) | [resume.pt](../experiments/cnn_lstm_stage06_7a/E06_ce_s20261210/resume.pt) | [audit.json](../experiments/cnn_lstm_stage06_7a/E06_ce_s20261210/audit.json) |
| 20261210 | weighted | [best.pt](../experiments/cnn_lstm_stage06_7a/E06_weighted_s20261210/best.pt) | [last.pt](../experiments/cnn_lstm_stage06_7a/E06_weighted_s20261210/last.pt) | [resume.pt](../experiments/cnn_lstm_stage06_7a/E06_weighted_s20261210/resume.pt) | [audit.json](../experiments/cnn_lstm_stage06_7a/E06_weighted_s20261210/audit.json) |
| 20261211 | ce | [best.pt](../experiments/cnn_lstm_stage06_7a/E06_ce_s20261211/best.pt) | [last.pt](../experiments/cnn_lstm_stage06_7a/E06_ce_s20261211/last.pt) | [resume.pt](../experiments/cnn_lstm_stage06_7a/E06_ce_s20261211/resume.pt) | [audit.json](../experiments/cnn_lstm_stage06_7a/E06_ce_s20261211/audit.json) |
| 20261211 | weighted | [best.pt](../experiments/cnn_lstm_stage06_7a/E06_weighted_s20261211/best.pt) | [last.pt](../experiments/cnn_lstm_stage06_7a/E06_weighted_s20261211/last.pt) | [resume.pt](../experiments/cnn_lstm_stage06_7a/E06_weighted_s20261211/resume.pt) | [audit.json](../experiments/cnn_lstm_stage06_7a/E06_weighted_s20261211/audit.json) |
| 20261212 | ce | [best.pt](../experiments/cnn_lstm_stage06_7a/E06_ce_s20261212/best.pt) | [last.pt](../experiments/cnn_lstm_stage06_7a/E06_ce_s20261212/last.pt) | [resume.pt](../experiments/cnn_lstm_stage06_7a/E06_ce_s20261212/resume.pt) | [audit.json](../experiments/cnn_lstm_stage06_7a/E06_ce_s20261212/audit.json) |
| 20261212 | weighted | [best.pt](../experiments/cnn_lstm_stage06_7a/E06_weighted_s20261212/best.pt) | [last.pt](../experiments/cnn_lstm_stage06_7a/E06_weighted_s20261212/last.pt) | [resume.pt](../experiments/cnn_lstm_stage06_7a/E06_weighted_s20261212/resume.pt) | [audit.json](../experiments/cnn_lstm_stage06_7a/E06_weighted_s20261212/audit.json) |

Sonraki doğrulama için [candidate.json](../experiments/cnn_lstm_stage06_7a/candidate.json) 06.6’nın E06_c5_s20261210, E06_c5_s20261211 ve E06_c5_s20261212 dizinlerindeki best.pt dosyalarını gösterir. Son seed’de 06.6 ek epoch 1 kullanıldı. [checkpoints.json](../experiments/cnn_lstm_stage06_7a/checkpoints.json) kaynak ve çıktı yolları ile SHA-256 değerlerini içerir. En iyi yeni epoch 1 veya 2 olduğunda tahmin ve skor saklandı, ayrı ara model kaydedilmedi.

- [Sıralı çalıştırıcı](../scripts/run_stage06_7a.py), [denetim](../src/evaluation/verify_cnn_lstm_stage06_7a.py), [tablo ve grafik kodu](../src/evaluation/report_cnn_lstm_stage06_7a.py), [notebook](../notebooks/06_7a_class_weight.ipynb) ve bu rapor.
- [runs.csv](../experiments/cnn_lstm_stage06_7a/runs.csv), [metrics.csv](../experiments/cnn_lstm_stage06_7a/metrics.csv), [summary.csv](../experiments/cnn_lstm_stage06_7a/summary.csv), [paired_deltas.csv](../experiments/cnn_lstm_stage06_7a/paired_deltas.csv), [paired_deltas_summary.csv](../experiments/cnn_lstm_stage06_7a/paired_deltas_summary.csv), [common_epochs.csv](../experiments/cnn_lstm_stage06_7a/common_epochs.csv), [common_epochs_summary.csv](../experiments/cnn_lstm_stage06_7a/common_epochs_summary.csv), [participants.csv](../experiments/cnn_lstm_stage06_7a/participants.csv), [participant_summary.csv](../experiments/cnn_lstm_stage06_7a/participant_summary.csv), [confusion.csv](../experiments/cnn_lstm_stage06_7a/confusion.csv), [cost.json](../experiments/cnn_lstm_stage06_7a/cost.json), [cost_summary.csv](../experiments/cnn_lstm_stage06_7a/cost_summary.csv).
- Altı koşu dizininde config.json, run.log, history.csv, evaluation.json, process.json, audit.json, tahminler ve checkpoint’ler saklandı. Önceki aşamalara yazılmadı.
