# Aşama 06.6 — 150 ve 300 saniyelik nedensel EEG bağlamı

**Sonraki doğrulama deneyi için 5 bölümlük E06 korunuyor.** Seçilen modellerin ortalama doğrulama Macro-F1 değeri 5 bölümde 0,772628, 10 bölümde 0,773405. On bölümün +0,000777 avantajı, eşleştirilmiş farkların 0,004825 örneklem standart sapmasına göre küçük. Üç seed’in ikisinde 5 bölüm önde. N1 F1 üçünde de 5 bölümde daha yüksek. 10 bölüm REM F1 ve Balanced Accuracy açısından avantaj sağladı, ancak adım başına eğitim süresi 2,42 katına çıktı.

[Aday kaydı](../experiments/cnn_lstm_stage06_6/candidate.json) 5 bölümlük kolun üç best.pt dosyasını içerir. İlk iki seed’de önceki ağırlıklar korundu. 20261212’de ilk ek epoch, ortak referansı 0,774325’ten 0,776845’e yükseltti. Bu karar yalnızca bir sonraki doğrulama deneyi içindir. Nihai seçim ve bağımsız test Aşama 07’ye aittir.

## 1. Deney tasarımı ve veri güvenliği

[Plan](ASAMA_06_6_PLAN_VE_TEKNIK_DENEME.md) ve [konfigürasyon](../configs/cnn_lstm_stage06_6.json) esas alındı. Üç seed’in her birinde [06.5 aday kaydındaki](../experiments/cnn_lstm_stage06_5/candidate.json) 06.4 kaynak ağırlıkları ve 06.5 kopyalarının SHA-256 değerleri kontrol edildi. İki kolun başlangıç model durumları, RNG özetleri ve beş planlı veri sırası eşleşti. Yeni AdamW kullanıldı. Kaynak ağırlıkların geçmişi 5, 8 ve 5 epoch. Önceki aşamalarda seçilmeyen güncellemeler yeni bütçeye eklenmedi.

| Özellik | Her iki kolda uygulanan ayar |
|---|---|
| Kanal ve görev | Fpz–Cz, 100 Hz, 30 saniye, beş evre, hedef dahil son 5 veya 10 bölüm |
| Model | E06 CNN-LSTM, LSTM 32, dropout 0,15, tüm 15.605 parametre eğitilebilir |
| Optimizasyon | AdamW, sabit LR 0,001, weight decay 0,0001, gradyan norm üst sınırı 1,0 |
| Kayıp | Ağırlıksız Cross Entropy, scheduler ve sınıf ağırlıkları kapalı |
| Batch | Eğitim 32, son batch 29, doğrulama 48, CPU dört iş parçacığı |
| Eğitim bütçesi | Koşu başına en çok 5 ek epoch, her epoch 4.166 adım, sonrasında tam doğrulama |
| Kayıt | Her 250 adımda, son batch’te ve epoch sonu doğrulaması sonrasında devam checkpoint’i |

Her koşudan önce kayıtlı ayrımın SHA-256 değeri ve 54 eğitim, 12 doğrulama ve 12 bağımsız test katılımcısının oluşturduğu grupların kesişmediği doğrulandı. Bağımsız test için yalnızca kimlik ve rol denetimi yapıldı. Test satırları etiket okuması öncesinde atlandı ve test sinyalleri modele verilmedi. EEG dosyası salt okunur NumPy bellek eşlemesiyle batch bazında kullanıldı.

E02 Wake kırpması uygulanmış 133.309 eğitim ve kırpmasız 65.082 doğrulama hedefi iki kolda aynı. Eğitimde 105, doğrulamada 24 gece var. Kayıtlı Fpz–Cz ortalaması 0,036686 µV ve popülasyon standart sapması 21,343536 µV yalnızca eğitim hedeflerindeki 399.927.000 örnekle yeniden doğrulandı. Her hedefin katılımcısı, gecesi, kronolojik sırası, izinli geçmişi ve maskesi denetlendi. On bölümlük geçmişin tamamlanamadığı 2.018 eğitim ve 216 doğrulama hedefi sol dolguyla korundu. Gelecekten bölüm alınmadı. [Başlangıç denetimi](../experiments/cnn_lstm_stage06_6/preflight.json)

## 2. Dört ayrı Macro-F1 ölçümü

Ortak referans her seed’in 5 bölümlük E06 skorudur. İki kol da kendi bağlamıyla tam doğrulamayı tekrar yaptı. Skor, karışıklık matrisi ve tahmin özeti teknik denemeyle eşleşmeden eğitime başlanmadı. Her kol kendi başlangıcını ek epoch 0 olarak seçime aldı ve sayacını sıfırdan başlattı. Sadece kesin artış en iyi kaydı değiştirdi ve sayacı sıfırladı. Eşitlikte önceki kayıt korunur. Üç ardışık iyileşmesiz doğrulamada eğitim durdu.

| Seed | Bölüm | Ortak referans | Kendi başlangıcı | Yalnızca yeni en iyi (ek epoch) | Seçilen (ek epoch) |
|---|---:|---:|---:|---:|---:|
| 20261210 | 5 | 0,770859 | 0,770859 | 0,765226 (1) | 0,770859 (0, başlangıç) |
| 20261210 | 10 | 0,770859 | 0,776687 | 0,776971 (1) | 0,776971 (1) |
| 20261211 | 5 | 0,770181 | 0,770181 | 0,764260 (1) | 0,770181 (0, başlangıç) |
| 20261211 | 10 | 0,770181 | 0,766410 | 0,769681 (2) | 0,769681 (2) |
| 20261212 | 5 | 0,774325 | 0,774325 | 0,776845 (1) | 0,776845 (1) |
| 20261212 | 10 | 0,774325 | 0,771609 | 0,773564 (1) | 0,773564 (1) |

| Ölçüm | 5 bölüm ort. ± SS | 10 bölüm ort. ± SS | Eşleştirilmiş 10 − 5 ort. ± SS |
|---|---:|---:|---:|
| Ortak referans | 0,771788 ± 0,002223 | 0,771788 ± 0,002223 | 0 |
| Eğitim öncesi | 0,771788 ± 0,002223 | 0,771569 ± 0,005139 | −0,000219 ± 0,005264 |
| Yalnızca yeni epoch’lar | 0,768777 ± 0,007004 | 0,773405 ± 0,003647 | +0,004628 ± 0,007544 |
| Başlangıç dahil seçilen | 0,772628 ± 0,003668 | 0,773405 ± 0,003647 | +0,000777 ± 0,004825 |

| Seed | Başlangıç farkı | Yeni en iyi farkı | Seçilen farkı | 10 bölüm seçimi − ortak referans |
|---|---:|---:|---:|---:|
| 20261210 | +0,005828 | +0,011745 | +0,006112 | +0,006112 |
| 20261211 | −0,003771 | +0,005422 | −0,000500 | −0,000500 |
| 20261212 | −0,002716 | −0,003281 | −0,003281 | −0,000760 |

Her fark yuvarlanmamış değerlerden hesaplandı. SS üç seed’in örneklem standart sapmasıdır (n−1). İlk seed’deki +0,006112 seçili farkın +0,005828’i daha ilk güncellemeden önce vardı. On bölüm her seed’de kendi başlangıcını geçti, fakat yalnızca ilk seed’de ortak referansı geçti. Seçilenlerin seed değişkenliği birbirine yakın. Aynı doğrulama katılımcıları kullanıldığı için bu sonuçlardan istatistiksel üstünlük veya bağımsız test başarısı çıkarılamaz.

![Başlangıç dahil ve hariç karşılaştırma](../experiments/cnn_lstm_stage06_6/figures/pairs.png)

## 3. Ortak ek epoch’lar

Her hücre **5 bölüm / 10 bölüm** sırasıyla doğrulama Macro-F1 değerlerini gösterir. Aynı seed ve ek epoch içindeki veri sıraları eşleşti. Boşluklar bir kolun durduğu ve eşleştirme yapılamayan noktaları gösterir.

| Ek epoch | 20261210 | 20261211 | 20261212 | Ort. 10 − 5 |
|---:|---|---|---|---:|
| 0 | 0,770859 / 0,776687 | 0,770181 / 0,766410 | 0,774325 / 0,771609 | −0,000219 |
| 1 | 0,765226 / 0,776971 | 0,764260 / 0,766298 | 0,776845 / 0,773564 | +0,003501 |
| 2 | 0,756299 / 0,760894 | 0,755740 / 0,769681 | 0,755987 / 0,771753 | +0,011434 |
| 3 | 0,750273 / 0,757983 | 0,750188 / 0,743965 | 0,768377 / 0,747325 | −0,006522 |
| 4 | — | — | 0,739117 / 0,756874 | +0,017757 (n=1) |

İkinci ek epoch’ta üç eşleşmede de 10 bölüm daha yüksek. Üçüncüde ortalama fark tersine döndü. Dördüncüde tek eşleşme olduğundan örneklem SS hesaplanmadı. Beşinci ek epoch’a yalnızca 20261211’in 10 bölümlük kolu ulaştı. 10 bölümde tek taraflı kalan skorlar 20261210 için 4. epoch’ta 0,773218, 20261211 için 4. ve 5. epoch’larda 0,767987 ve 0,750373’tür.

![Eğitim ve doğrulama, noktalı yatay çizgi ortak E06 referansıdır](../experiments/cnn_lstm_stage06_6/figures/curves.png)

## 4. Seçilen checkpoint’lerin doğrulama performansı

| Metrik | 5 bölüm ort. ± SS | 10 bölüm ort. ± SS |
|---|---:|---:|
| Accuracy | 0,912705 ± 0,000942 | 0,912982 ± 0,002900 |
| Macro-F1 | 0,772628 ± 0,003668 | 0,773405 ± 0,003647 |
| Weighted-F1 | 0,912038 ± 0,001438 | 0,912458 ± 0,002018 |
| Balanced Accuracy | 0,769219 ± 0,007268 | 0,776502 ± 0,008520 |
| Cohen’s Kappa | 0,822296 ± 0,003197 | 0,823941 ± 0,005341 |

Sınıfların ortalama Precision, Recall ve F1 değerleri aşağıda. Her sınıfın üç seed’deki dağılımı ve SS değerleri [sınıf özetinde](../experiments/cnn_lstm_stage06_6/class_summary.csv) bulunur.

| Sınıf | 5 Precision | 5 Recall | 5 F1 | 10 Precision | 10 Recall | 10 F1 |
|---|---:|---:|---:|---:|---:|---:|
| W | 0,9795 | 0,9776 | 0,9785 | 0,9833 | 0,9738 | 0,9785 |
| N1 | 0,4951 | 0,4606 | 0,4765 | 0,4925 | 0,4442 | 0,4661 |
| N2 | 0,8377 | 0,8650 | 0,8507 | 0,8286 | 0,8756 | 0,8513 |
| N3 | 0,7894 | 0,7414 | 0,7636 | 0,7575 | 0,7661 | 0,7598 |
| REM | 0,7870 | 0,8016 | 0,7938 | 0,8027 | 0,8228 | 0,8113 |

**N1** için 5 bölümde 0,476506 ± 0,007506, 10 bölümde 0,466118 ± 0,002047 F1 ölçüldü. Seed sırasıyla farklar −0,002371, −0,008429, −0,020363. Uzun bağlamda 3.600 gerçek N1 hedefinden ortalama 620’si W, 1.065’i N2 olarak sınıflandı. Kısa bağlamda bu sayılar 718 ve 925’ti. W hataları azalırken N2 hataları daha fazla arttı. Doğru N1 sayısı ortalama 1.658’den 1.599’a indi.

**REM** F1 +0,01748 ile en büyük artışı gösterdi. N3 recall yükseldi, precision ve F1 düştü. N2 F1 farkı yaklaşık +0,00054. N1 ve N3 kaybı, REM artışıyla birlikte değerlendirildi.

![Sınıf bazlı başarı](../experiments/cnn_lstm_stage06_6/figures/classes.png)

Matrislerde satır gerçek evre, sütun model tahminidir. Her biri 65.082 hedef içerir. Başlangıç, en iyi yeni ve seçilen matrislerin sayısal karşılıkları [confusion.csv](../experiments/cnn_lstm_stage06_6/confusion.csv) dosyasındadır.

![Seçilen altı modelin karışıklık matrisleri](../experiments/cnn_lstm_stage06_6/figures/confusion.png)

## 5. Katılımcı bazlı doğrulama

Seçilen modellerin her katılımcıdaki üç seed ortalama Macro-F1 değerleri aşağıda. Genel skor katılımcıların basit ortalaması üzerinden hesaplanmadı. Her seed’de tüm hedeflerin karışıklık matrisi kullanıldı.

| Katılımcı | 5 bölüm | 10 bölüm |
|---|---:|---:|
| SC425 | 0,78080 | 0,77381 |
| SC427 | 0,77196 | 0,77657 |
| SC430 | 0,67325 | 0,67491 |
| SC441 | 0,75381 | 0,75732 |
| SC448 | 0,79353 | 0,80171 |
| SC450 | 0,66047 | 0,68779 |
| SC454 | 0,77069 | 0,77437 |
| SC460 | 0,70117 | 0,70427 |
| SC464 | 0,67632 | 0,67494 |
| SC470 | 0,58957 | 0,58155 |
| SC480 | 0,71169 | 0,69486 |
| SC481 | 0,80852 | 0,80154 |

10 bölüm 12 katılımcının yedisinde daha yüksek ortalama verdi. En büyük artış SC450’de (+0,0273), en büyük düşüş SC480’de (−0,0168) görüldü. [Ayrıntılı skorlar](../experiments/cnn_lstm_stage06_6/participants.csv) ve [kişi bazlı ortalama ve SS](../experiments/cnn_lstm_stage06_6/participant_summary.csv) tüm kayıt noktalarını içerir.

![Katılımcı sonuçları](../experiments/cnn_lstm_stage06_6/figures/participants.png)

## 6. Gerçek süre ve hesaplama maliyeti

Eğitim süresi, batch okuma ve optimizer güncellemesini kapsar. Süreç, her Python komutunun açılıştan tamamlanmaya kadar kronometreyle ölçülen süresidir. Veri denetimi, eğitim, doğrulama, kayıt ve program içindeki son ve en iyi ağırlıkların tekrarları bu süreye dahildir. Çıkarım sütununda seçilen modelin 65.082 hedeflik doğrulama geçişi ölçüldü. Veri okuma ve kayıp hesabı dahil, son metrik derleme hariç. Bellek değeri Windows tepe işlem çalışma kümesidir.

| Seed | Bölüm | Kaynak epoch | Yeni epoch | Yeni adım | Durma | Eğitim sn | Süreç sn | Çıkarım sn | Tepe GiB |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| 20261210 | 5 | 5 | 3 | 12.498 | Sabır | 503,61 | 559,41 | 6,46 | 3,18 |
| 20261210 | 10 | 5 | 4 | 16.664 | Sabır | 1.645,34 | 1.716,08 | 7,11 | 3,15 |
| 20261211 | 5 | 8 | 3 | 12.498 | Sabır | 512,61 | 564,92 | 7,10 | 3,29 |
| 20261211 | 10 | 8 | 5 | 20.830 | Sabır ve üst sınır | 2.028,02 | 2.099,56 | 7,11 | 3,18 |
| 20261212 | 5 | 5 | 4 | 16.664 | Sabır | 683,07 | 740,77 | 6,66 | 3,24 |
| 20261212 | 10 | 5 | 4 | 16.664 | Sabır | 1.654,82 | 1.721,69 | 9,07 | 3,48 |

| Kaynak | 5 bölüm | 10 bölüm |
|---|---:|---:|
| Eğitilebilir parametre | 15.605 | 15.605 |
| Geçerli bölüm konumu / eğitim epoch’u | 664.260 | 1.322.906 |
| Adım başına ms, ort. ± SS | 40,77 ± 0,41 | 98,47 ± 1,00 |
| Toplam yeni epoch / adım | 10 / 41.660 | 13 / 54.158 |
| Eğitim süresi sn, ort. ± SS | 566,43 ± 101,12 | 1.776,06 ± 218,26 |
| Süreç süresi sn, ort. ± SS | 621,70 ± 103,16 | 1.845,77 ± 219,80 |
| Üç süreç toplamı sn | 1.865,10 | 5.537,32 |
| Tam doğrulama geçişi sn, ort. ± SS | 6,74 ± 0,33 | 7,76 ± 1,13 |
| Tepe bellek GiB, ort. ± SS | 3,24 ± 0,06 | 3,27 ± 0,18 |

**Bağlam yükü ve gerçekleşen bütçe.** 10 bölümde bir güncelleme ortalama 2,42 kat sürdü. Geçerli bağlam konumları yaklaşık iki katına çıktı. Üç ek epoch daha çalışılması da toplam süreyi artırdı. Uzun kolun üç süreç toplamı 2,97 kat, farkı 3.672,22 sn (1 sa 1 dk 12 sn). İki kolun aynı 4 epoch’u çalıştırdığı 20261212’de süreler 740,77 ve 1.721,69 sn. Ardışık doğrulamada aynı batch içindeki tekrar eden EEG satırları yalnızca bir kez kodlandığı için çıkarımda fark %15,2 ile sınırlı kaldı. Bunlar ölçülen CPU süreleridir. Enerji ve FLOP ölçülmedi.

![Adım, gerçekleşen süre ve bellek](../experiments/cnn_lstm_stage06_6/figures/cost.png)

**Toplam bütçe.** 23 ek epoch ve 95.818 optimizer adımında salt eğitim 7.027,48 sn. Altı süreç toplamı **7.402,42 sn (2 sa 3 dk 22 sn)**. Bu değerler iç içedir, toplanmaz. Bağımsız yeniden yükleme kontrollerinin ölçülen iç süresi ayrıca 91,45 sn. Koşular arasında geçen bekleme ve rapor hazırlığı süreç toplamında yer almaz.

[06.5’e kadarki ortak E06 maliyeti](../experiments/cnn_lstm_stage06_5/cost.json) 13.013,18 sn idi. Ortak geçmiş bir kez sayıldığında [yeni karma toplam](../experiments/cnn_lstm_stage06_6/cost.json) **20.415,61 sn (5 sa 40 dk 16 sn)**. Bu E06 deney zincirinin maliyetidir. Önceki seçilmeyen koşuları da içerir. İlk pilotun sadece 30,78 sn optimizer süresi bilinmektedir. Makine ve süre ölçümü farklılıkları nedeniyle bu rakam tek bir modeli üretmenin kesin duvar süresi olarak kullanılamaz.

## 7. Bütünlük, yeniden üretim ve dosyalar

Her koşu tamamlandığında ayrı bir süreçte aşağıdaki kontroller geçti. İlk seed’in iki kolu doğrulanmadan sonraki seed’e geçilmedi.

- Altı best.pt ve altı last.pt ayrı ayrı yeniden yüklendi. Her birinde 65.082/65.082 tahmin eşleşti. Tüm epoch’ların kayıtlı tahminlerinden genel ve sınıf metrikleri yeniden hesaplandı.
- Altı koşuda da en iyi ve son ek epoch farklıydı. Her resume.pt modelinin parmak izi ve tensörleri son ağırlıklarla eşleşti. AdamW sayaçları, momentlerin boyutu ve sonluluğu, BatchNorm sayaçları, ilerleme, tamamlanan epoch ve batch konumu (0) denetlendi. Dropout çekilişleri başlangıç RNG durumundan eğitim yapmadan tekrarlandı. Son durum altı koşuda da aynıydı.
- Gerçek eğitimde kesinti olmadı. Otomatik testte iki bağlam için de 3. adımda kesilen mini koşu 4. adımda kesintisiz karşılığıyla birebir eşleşti. Dört test geçti. Diğer üç test hedefler ve sıra, sınırlar ve maskeleme, yalnız eğitimden normalizasyonu kapsadı.
- Önceki aşama dosyalarının özetleri tekrar kontrol edildi. Bağımsız test değerlendirilmedi. Tüm altı koşu saklandı. En iyi yeni epoch seçilmediyse o ara epoch’un tahminleri ve skorları kayıtlıdır. Ara epoch başına ayrı model ağırlığı tutulmadı.

Koşu yollarının kökü `experiments/cnn_lstm_stage06_6/`. Her klasörde best.pt, last.pt, resume.pt, config.json, evaluation.json, audit.json, history.csv, process.json, run.log ve doğrulama tahminleri bulunur.

| Seed | 5 bölüm | 10 bölüm |
|---|---|---|
| 20261210 | [E06_c5_s20261210/best.pt](../experiments/cnn_lstm_stage06_6/E06_c5_s20261210/best.pt) | [E06_c10_s20261210/best.pt](../experiments/cnn_lstm_stage06_6/E06_c10_s20261210/best.pt) |
| 20261211 | [E06_c5_s20261211/best.pt](../experiments/cnn_lstm_stage06_6/E06_c5_s20261211/best.pt) | [E06_c10_s20261211/best.pt](../experiments/cnn_lstm_stage06_6/E06_c10_s20261211/best.pt) |
| 20261212 | [E06_c5_s20261212/best.pt](../experiments/cnn_lstm_stage06_6/E06_c5_s20261212/best.pt) | [E06_c10_s20261212/best.pt](../experiments/cnn_lstm_stage06_6/E06_c10_s20261212/best.pt) |

### Bu turda değişen dosyalar

- [Eğitim kodu](../src/training/train_cnn_lstm_stage06_6.py) teknik denemenin skor, hedef, RNG ve tahmin özetleriyle eşleşme kontrolü için güncellendi. Eğitim ayarları korunmuştur.
- Yeni [doğrulama kodu](../src/evaluation/verify_cnn_lstm_stage06_6.py), [raporlama kodu](../src/evaluation/report_cnn_lstm_stage06_6.py), [sonuç notebook’u](../notebooks/06_6_context.ipynb) ve bu rapor.
- [Koşular](../experiments/cnn_lstm_stage06_6/runs.csv), [özet](../experiments/cnn_lstm_stage06_6/summary.csv), [checkpoint yolları ve SHA-256](../experiments/cnn_lstm_stage06_6/checkpoints.json), [metrikler](../experiments/cnn_lstm_stage06_6/metrics.csv), [metrik özeti](../experiments/cnn_lstm_stage06_6/metric_summary.csv), [sınıflar](../experiments/cnn_lstm_stage06_6/classes.csv), [eşleştirilmiş farklar](../experiments/cnn_lstm_stage06_6/paired_deltas.csv), [farkların özeti](../experiments/cnn_lstm_stage06_6/delta_summary.csv), [epoch kayıtları](../experiments/cnn_lstm_stage06_6/epochs.csv), [ortak epoch’lar](../experiments/cnn_lstm_stage06_6/common_epochs.csv), [ortak epoch özeti](../experiments/cnn_lstm_stage06_6/common_summary.csv), aday ve maliyet kayıtları, katılımcı tabloları, matrisler ve altı grafik.

Sonuçlar yalnızca doğrulama setine aittir. 06.6 tamamlandı.

