# Aşama 06.5 — İkinci EEG kanalının doğrulama performansına etkisi

**Sonraki doğrulama deneyi için 06.4’teki tek kanallı E06 korunuyor.** Üç seed’de de hem tek hem çift kanal için seçilen checkpoint, koşunun başlangıcı oldu. Doğrulama Macro-F1 ortalaması 0,77179 ± 0,00222. Çift kanallı başlangıçta Pz–Oz ağırlıkları sıfır olduğundan bu seçimde ikinci kanalın tahmine katkısı yok. Bu karar yalnızca bir sonraki doğrulama deneyi için geçerli. Nihai model seçimi ve bağımsız test Aşama 07’ye ait.

Ek eğitim sonuçları kendi içinde karşılaştırıldığında çift kanal, üç seed’in ikisinde tek kanaldan daha yüksek Macro-F1 verdi. Ortalama fark +0,00734. Bununla birlikte iki kolun da yeni ağırlıkları her seed’de kendi başlangıcının altında kaldı. Çift kanalda süreç süresi %21,3, çıkarım süresi %34,2 arttı. [Aday kaydı](../experiments/cnn_lstm_stage06_5/candidate.json) · [Altı koşunun tam özeti](../experiments/cnn_lstm_stage06_5/runs.csv)

## 1. Deney ve seçim kuralları

Amaç, Fpz–Cz kullanan E06’ya Pz–Oz sinyalini eklemenin etkisini ölçmekti. Her seed’in iki kolu [aynı 06.4 kaynağından](../experiments/cnn_lstm_stage06_4/selection.json) başladı. Tek kanalda tüm durum doğrudan aktarıldı. Çift kanalda ilk evrişimin Fpz–Cz filtreleri ve bias korundu, 372 Pz–Oz ağırlığı sıfırla başlatıldı. Diğer katmanlar ve BatchNorm tamponları birebir yüklendi. İlk katman dahil tüm ağ eğitilebilir. Eşleştirilmiş kollar aynı dropout başlangıç durumunu, aynı hedefleri ve aynı seed’e özgü veri sırasını kullandı.

- **Veri.** Sleep-EDF Expanded Sleep Cassette, 100 Hz, bölüm başına 3.000 örnek. Ayrım her koşu öncesi kontrol edildi. Eğitimde 54, doğrulamada 12, bağımsız testte 12 katılımcı, kesişim sıfır. 153 gecenin rol eşlemesi sabit. Test katılımcılarının kimlikleri yalnızca ayrım denetiminde kullanıldı. Test satırları etiket okumasından çıkarıldı ve test sinyalleri alınmadı.
- **Hedefler.** E02 Wake kırpmasıyla 133.309 eğitim ve kırpmasız 65.082 doğrulama hedefi. Her hedefte mevcut ve önceki en fazla dört bölüm (150 sn). Maskeler kişi, gece ve geçerli ardışık satır sınırlarında kesildi. Doğrulama bağlamı sinyal geçerliliğinden üretildi. Gelecekteki bölümler kullanılamaz.
- **Ölçekleme.** Salt okunur bellek eşlemesiyle yalnızca eğitim hedeflerinden kanal başına 399.927.000 örneğin popülasyon momentleri tekrar hesaplandı. Fpz–Cz ortalaması 0,036686 µV ve SS 21,343536 µV. Pz–Oz ortalaması 0,089347 µV ve SS 11,399316 µV. Kayıtlı değerler ve eğitim satırı özeti doğrulandı.
- **Eğitim.** Her koşuda yeni AdamW, sabit LR 0,001, weight decay 0,0001, gradyan norm sınırı 1,0, ağırlıksız çapraz entropi. Scheduler yok. LSTM boyutu 32, dropout 0,15. Eğitim batch boyutu 32 (son batch 29), doğrulama 48. CPU üzerinde dört iş parçacığı. Seed sırası 20261210, 20261211, 20261212. Her seed’de önce tek sonra çift kanal, süreçler ardışık.
- **Seçim.** Güncellemeden önce tam doğrulama yapıldı. 06.4 tahminleriyle eşleşen başlangıç, ek epoch 0 olarak ilk aday oldu. Erken durdurma sayacı 0’dan başladı. Her yeni epoch sonunda tam doğrulama yapıldı. Yalnızca daha yüksek Macro-F1 yeni en iyi kaydı oluşturdu ve sayacı sıfırladı. Eşitlik veya düşüş sayacı bir artırdı. En fazla 5 yeni epoch ve sabır 3. Altı koşu da 3 yeni epoch ve 12.498 adım sonunda durdu. Başlangıç dahil seçim birincil sonuçtur. Yalnızca yeni epoch’ların en iyisi, ek eğitimin etkisini anlamak için ayrıca verildi.

## 2. Eşleştirilmiş doğrulama sonuçları

Kaynak epoch’u önceki eğitim geçmişini, parantez içi yalnızca bu aşamadaki ek epoch numarasını gösterir. Yeni skorlar her koşunun kendi en yüksek yeni Macro-F1 değeridir. “Seçilen” sütunu her koşunun kendi best.pt dosyasına karşılık gelir.

| Seed | Kol | Kaynak epoch | Başlangıç | En iyi yeni (ek epoch) | Seçilen | Seçim kaynağı | Yeni N1 F1 | Seçilen N1 F1 |
|---|---|---:|---:|---:|---:|---|---:|---:|
| 20261210 | Tek | 5 | 0,77086 | 0,75672 (2) | 0,77086 | Başlangıç | 0,41994 | 0,46918 |
| 20261210 | Çift | 5 | 0,77086 | 0,76988 (1) | 0,77086 | Başlangıç | 0,48355 | 0,46918 |
| 20261211 | Tek | 8 | 0,77018 | 0,75428 (1) | 0,77018 | Başlangıç | 0,48859 | 0,47616 |
| 20261211 | Çift | 8 | 0,77018 | 0,76399 (2) | 0,77018 | Başlangıç | 0,48240 | 0,47616 |
| 20261212 | Tek | 5 | 0,77432 | 0,76943 (2) | 0,77432 | Başlangıç | 0,46161 | 0,46806 |
| 20261212 | Çift | 5 | 0,77432 | 0,76859 (1) | 0,77432 | Başlangıç | 0,45875 | 0,46806 |

| Seed | Yeni tek − başlangıç | Yeni çift − başlangıç | Yeni çift − yeni tek | Seçilen çift − seçilen tek |
|---|---:|---:|---:|---:|
| 20261210 | −0,01414 | −0,00098 | +0,01316 | 0 |
| 20261211 | −0,01590 | −0,00619 | +0,00971 | 0 |
| 20261212 | −0,00489 | −0,00573 | −0,00084 | 0 |
| Ortalama | −0,01164 | −0,00430 | +0,00734 | 0 |

Yeni skorların eşleştirilmiş farkının örneklem SS’si 0,00729. Seçilenlerde ortalama fark ve SS sıfır. Ortalama ve SS aynı üç seed üzerinden hesaplandı (n−1 böleni). Eşleştirilmiş farklar yuvarlanmamış sayılardan üretildi. Bu üç tekrar aynı 12 kişilik doğrulama grubunu kullanıyor. Farkları bağımsız test başarısı veya istatistiksel üstünlük olarak yorumlamıyoruz.

![Seed bazında kanal karşılaştırmaları](../experiments/cnn_lstm_stage06_5/figures/pairs.png)

![Eğitim ve doğrulama geçmişleri](../experiments/cnn_lstm_stage06_5/figures/curves.png)

## 3. Genel metrikler ve sınıf sonuçları

Tüm tablolar doğrulama sonuçlarıdır. Yeni sütunları her koşuda Macro-F1’a göre seçilen yeni epoch’u kullanır. Her başka metrik için ayrıca en iyi epoch aranmadı. Başlangıç ve seçilen ağırlıkların tahminleri iki kolda aynı olduğu için ortak sütun kullanıldı.

| Metrik | Yeni tek kanal | Yeni çift kanal | Başlangıç ve seçilen (iki kol) |
|---|---:|---:|---:|
| Accuracy | 0,91115 ± 0,00287 | 0,91314 ± 0,00110 | 0,91393 ± 0,00267 |
| Macro-F1 | 0,76014 ± 0,00813 | 0,76749 ± 0,00310 | 0,77179 ± 0,00222 |
| Weighted-F1 | 0,90859 ± 0,00327 | 0,91246 ± 0,00050 | 0,91256 ± 0,00226 |
| Balanced Accuracy | 0,75531 ± 0,01570 | 0,76289 ± 0,00407 | 0,76544 ± 0,00077 |
| Cohen’s Kappa | 0,81815 ± 0,00601 | 0,82445 ± 0,00138 | 0,82461 ± 0,00611 |

Aşağıda her hücre sırasıyla **Precision / Recall / F1** ortalamalarını içerir. [Sınıf bazında örneklem SS’leri](../experiments/cnn_lstm_stage06_5/class_summary.csv) ve [tüm koşu değerleri](../experiments/cnn_lstm_stage06_5/classes.csv) ayrıca saklandı.

| Sınıf | Yeni tek | Yeni çift | Seçilen (iki kol) |
|---|---|---|---|
| W | 0,9764 / 0,9801 / 0,9782 | 0,9859 / 0,9739 / 0,9798 | 0,9805 / 0,9787 / 0,9796 |
| N1 | 0,5182 / 0,4106 / 0,4567 | 0,5002 / 0,4531 / 0,4749 | 0,5074 / 0,4405 / 0,4711 |
| N2 | 0,8310 / 0,8625 / 0,8462 | 0,8235 / 0,8831 / 0,8523 | 0,8301 / 0,8724 / 0,8503 |
| N3 | 0,7873 / 0,7054 / 0,7350 | 0,8379 / 0,6514 / 0,7313 | 0,8078 / 0,7154 / 0,7581 |
| REM | 0,7546 / 0,8179 / 0,7845 | 0,7522 / 0,8530 / 0,7991 | 0,7810 / 0,8202 / 0,7999 |

**N1.** Yeni tek kanalda F1 0,45671 ± 0,03458, yeni çift kanalda 0,47490 ± 0,01400 ve seçilenlerde 0,47113 ± 0,00439. Yeni çift kanalda recall arttı, precision düştü. Çift kanalın yeni N1 F1 farkı yalnızca 20261210’da pozitifti (+0,06361). Diğer ikisinde −0,00619 ve −0,00286 oldu. Yeni çift kanalda seed başına ortalama N1→W hatası 802’den 515’e düşerken N1→N2 yaklaşık 967’den 1.003’e, N1→REM 338’den 446’ya çıktı. Bu sayılar her seed’de aynı 3.600 N1 hedefinin değerlendirmesidir.

**Diğer evreler.** Ek eğitimde çift kanalın REM ve N2 F1 değerleri tek kanaldan yüksekti. N3 recall 0,7054’ten 0,6514’e düştü. Yeni çift kanalın N3 F1 değeri seçili başlangıcın 0,0268 altında kaldı. Küçük ortalama N1 artışı ve daha düşük seed değişkenliği ikinci kanal için izlenebilir bir bulgu olsa da bu protokolde genel skoru yükseltmedi.

![Sınıfların F1 ortalaması ve örneklem SS](../experiments/cnn_lstm_stage06_5/figures/classes.png)

## 4. Karışıklık matrisleri ve kişi düzeyinde sonuçlar

Matrislerde satır gerçek evreyi, sütun tahmini gösterir. Her matris 65.082 hedef içerir. Seçilenlerde N1 için en sık iki karışıklık N2 (ortalama 983) ve W (ortalama 698) oldu. [Ham matrisler](../experiments/cnn_lstm_stage06_5/confusion.csv) her seed ve kol için başlangıç, en iyi yeni ve seçilen sonuçlarını ayrı verir.

![Her koşunun seçilen doğrulama matrisi](../experiments/cnn_lstm_stage06_5/figures/confusion.png)

| Doğrulama katılımcısı | Yeni tek Macro-F1 | Yeni çift Macro-F1 | Seçilen ortak Macro-F1 ± SS |
|---|---:|---:|---:|
| SC425 | 0,7591 | 0,7054 | 0,7736 ± 0,0050 |
| SC427 | 0,7660 | 0,7788 | 0,7768 ± 0,0110 |
| SC430 | 0,6613 | 0,6242 | 0,6600 ± 0,0344 |
| SC441 | 0,7459 | 0,7636 | 0,7471 ± 0,0063 |
| SC448 | 0,7619 | 0,8102 | 0,7959 ± 0,0297 |
| SC450 | 0,6811 | 0,6502 | 0,6673 ± 0,0032 |
| SC454 | 0,7561 | 0,7268 | 0,7553 ± 0,0090 |
| SC460 | 0,6864 | 0,7387 | 0,7056 ± 0,0037 |
| SC464 | 0,6655 | 0,6638 | 0,6700 ± 0,0068 |
| SC470 | 0,5810 | 0,5514 | 0,5862 ± 0,0304 |
| SC480 | 0,7120 | 0,7029 | 0,7204 ± 0,0064 |
| SC481 | 0,7900 | 0,8160 | 0,8105 ± 0,0084 |

Yeni çift kanal 12 katılımcının beşinde daha yüksek ortalama Macro-F1 verdi. Genel skor her seed’de toplu karışıklık matrisinden hesaplanır. Kişi düzeyindeki skorlar her katılımcının kendi beş sınıflı matrisinden gelir. Bu yüzden kişi ortalaması genel skordan farklı olabilir. [Kişi bazında ayrıntılar](../experiments/cnn_lstm_stage06_5/participants.csv) · [Üç seed özeti](../experiments/cnn_lstm_stage06_5/participant_summary.csv)

![Katılımcıların doğrulama performansı](../experiments/cnn_lstm_stage06_5/figures/participants.png)

## 5. Süre ve kaynak kullanımı

“Eğitim” veri batch’ini okumadan AdamW adımının sonuna kadar geçen toplam süredir. “Süreç” Python açılışı, veri denetimi, eğitim, doğrulama, dosya yazımı ve program içi en iyi model tekrarını kapsayan harici kronometre ölçümüdür. “Çıkarım” seçilen ağırlıkla 65.082 doğrulama hedefinin tek geçişini kapsar (veri okuma ve loss dahil, son metrik özetleme hariç). Süreç süresine dahildir. Bellek Windows’un bildirdiği süreç tepe çalışma kümesidir.

| Seed | Kol | Eğitim (sn) | Süreç (sn) | Çıkarım (sn) | Tepe GiB | Parametre |
|---|---|---:|---:|---:|---:|---:|
| 20261210 | Tek | 504,67 | 553,67 | 6,59 | 3,10 | 15.605 |
| 20261210 | Çift | 592,82 | 670,49 | 8,80 | 3,94 | 15.977 |
| 20261211 | Tek | 493,73 | 535,15 | 6,42 | 3,43 | 15.605 |
| 20261211 | Çift | 596,62 | 667,26 | 8,99 | 4,24 | 15.977 |
| 20261212 | Tek | 512,27 | 555,34 | 6,57 | 3,44 | 15.605 |
| 20261212 | Çift | 586,62 | 656,23 | 8,49 | 4,32 | 15.977 |

| Kaynak | Tek ortalama ± SS | Çift ortalama ± SS | Çift kanal ek maliyeti |
|---|---:|---:|---:|
| Eğitim (sn) | 503,56 ± 9,32 | 592,02 ± 5,04 | +%17,6 |
| Süreç (sn) | 548,05 ± 11,20 | 664,66 ± 7,48 | +%21,3 |
| AdamW adımı dahil batch (ms) | 40,29 ± 0,75 | 47,37 ± 0,40 | +%17,6 |
| Çıkarım (sn) | 6,53 ± 0,09 | 8,76 ± 0,25 | +%34,2 |
| Tepe işlem belleği (GiB) | 3,32 ± 0,19 | 4,17 ± 0,20 | +%25,4 |
| Eğitilebilir parametre | 15.605 | 15.977 | +372 (%2,38) |

**Maliyet kapsamı.** 06.5’te 18 yeni epoch, 74.988 adım ve 3.286,73 sn eğitim ölçüldü. Altı sürecin toplamı 3.638,14 sn (1 sa 38 sn). Dışarıdan yeniden yükleme denetimlerinin ölçülen iç süresi ayrıca 96,39 sn. Eğitim sürelerine iki kez eklenmedi.

| E06 deney zinciri | Süre (sn) | Kapsam |
|---|---:|---|
| 06.1 | 30,78 | İlk seed’in 400 adımlık pilot optimizer süresi |
| 06.2–06.3 | 5.518,10 | Üç E06 koşusunun kayıtlı yeni duvar süresi |
| 06.4 | 3.826,17 | İki kol ve üç seed, süreç süresi |
| 06.5 | 3.638,14 | İki kol ve üç seed, süreç süresi |
| Toplam | **13.013,18** | **Yaklaşık 3 sa 36 dk 53 sn** |

Ortak geçmiş bir kez sayıldı. Bu karma toplam E06 deneylerinin maliyetidir. Tek bir checkpoint’i elde etmenin asgari süresi olarak yorumlanmamalı. Önceki koşuların seçilmeyen epoch’ları ve 06.4’ün iki kolu da dahildir. E06 sıfırdan başladığı için ayrı bir dondurulmuş CNN ön eğitim bedeli yoktur. Önceki pilotun tam duvar süresi, tek seçili ağırlığa düşen kesin pay, enerji ve FLOP ölçülmedi. Makineler ve zamanlama kapsamları farklı. Veri hazırlama, teknik deneme, dış denetim ve raporlama bu toplama dahil edilmedi. [Maliyet kaydı](../experiments/cnn_lstm_stage06_5/cost.json) · [06.3 süre kaynağı](../experiments/cnn_lstm_stage06_3/runs.csv) · [06.4 süre kaynağı](../experiments/cnn_lstm_stage06_4/timing.csv)

## 6. Checkpoint bütünlüğü ve teknik testler

[Başlangıç denetimi](../experiments/cnn_lstm_stage06_5/preflight.json) kaynak dosyaların SHA-256 özetlerini, normalizasyonu ve başlangıç çıktılarını içerir. [Teknik denemede](ASAMA_06_5_PLAN_VE_TEKNIK_DENEME.md) sıfırdan başlatılan 372 ağırlığın tamamının ilk güncellemede değiştiği görüldü. Tam deney öncesi 576 örnekte yeniden karşılaştırılan logitlerin maksimum mutlak farkı sıfırdı (atol ve rtol 1e−5). Her seed için başlangıç RNG durumu ve beş planlı sıra özeti eşleşti. Tam koşularda gerçekleşen sıra özetleri ve başlangıç tahminleri de eşleşti.

Aşağıdaki yolların kökü `experiments/cnn_lstm_stage06_5/`. Her satırdaki dosya ek epoch 0’ı içerir. İki kanallı best.pt dosyalarında Pz–Oz filtresi sıfır, last.pt dosyalarında üç seed için de 372/372 ağırlık sıfırdan farklıdır.

| Seed | Tek kanal | Çift kanal |
|---|---|---|
| 20261210 | [E06_single_s20261210/best.pt](../experiments/cnn_lstm_stage06_5/E06_single_s20261210/best.pt) | [E06_dual_s20261210/best.pt](../experiments/cnn_lstm_stage06_5/E06_dual_s20261210/best.pt) |
| 20261211 | [E06_single_s20261211/best.pt](../experiments/cnn_lstm_stage06_5/E06_single_s20261211/best.pt) | [E06_dual_s20261211/best.pt](../experiments/cnn_lstm_stage06_5/E06_dual_s20261211/best.pt) |
| 20261212 | [E06_single_s20261212/best.pt](../experiments/cnn_lstm_stage06_5/E06_single_s20261212/best.pt) | [E06_dual_s20261212/best.pt](../experiments/cnn_lstm_stage06_5/E06_dual_s20261212/best.pt) |

- Her koşu sonrasında best.pt ve last.pt ayrı ayrı strict modda yüklendi. On iki yüklemenin her birinde 65.082/65.082 tahmin birebir eşleşti. Kayıtlı epoch tahminlerinden metrikler ve matrisler yeniden hesaplandı.
- Devam kaydı her 250 adımda, son batch’te ve epoch sonu doğrulamasından sonra yazıldı. Altı koşuda best ek epoch 0, last ve resume ek epoch 3’tür. Resume model parmak izi last ile aynı. AdamW adım sayaçları, moment boyutları ve sonlu değerler, BatchNorm sayaçları, batch konumu, veri sırası, ilerleme ve dropout RNG durumu 12.498. güncellemeyle uyumlu. Doğrulama için kullanılan model kopyası bu kaydın üzerine yazmadı.
- Kesinti yaşanmadı. Denetim mevcut dosyaları yeniden yükledi, zorla kesinti oluşturulmadı. Üç ek otomatik test geçti. Kaynak dosyalar değişmedi, kontrol ve deney kolları eşleşti, en iyi ile son checkpoint farklıyken devam dosyası son durumla eşleşti.

## 7. Dosyalar ve kapsam

- Yeni [denetim kodu](../src/evaluation/verify_cnn_lstm_stage06_5.py), [sonuç derleme kodu](../src/evaluation/report_cnn_lstm_stage06_5.py), [testler](../tests/test_stage_06_5.py), [notebook](../notebooks/06_5_channels.ipynb) ve bu rapor. Teknik denemedeki [eğitim kodu](../src/training/train_cnn_lstm_stage06_5.py) ve [konfigürasyon](../configs/cnn_lstm_stage06_5.json) aynı kaldı.
- [Deney klasörü](../experiments/cnn_lstm_stage06_5/) altında altı ayrı koşu klasörü mevcut. Her birinde config.json, run.log, history.csv, evaluation.json, process.json, audit.json, best.pt, last.pt, resume.pt ile başlangıç, her yeni epoch ve seçim için doğrulama tahminleri var. Yalnızca en iyi yeni epoch’un skor ve tahminleri ayrıca bulunur. Bu epoch 1 veya 2 iken ayrı bir ara ağırlık kaydı tutulmadı.
- [Checkpoint dizini ve özetleri](../experiments/cnn_lstm_stage06_5/checkpoints.json), [epoch geçmişleri](../experiments/cnn_lstm_stage06_5/epochs.csv), [metrikler](../experiments/cnn_lstm_stage06_5/metrics.csv), [metrik özetleri](../experiments/cnn_lstm_stage06_5/metric_summary.csv), [eşleştirilmiş farklar](../experiments/cnn_lstm_stage06_5/paired_deltas.csv), [farkların özeti](../experiments/cnn_lstm_stage06_5/delta_summary.csv), [süre ve başarı özeti](../experiments/cnn_lstm_stage06_5/summary.csv) ve beş grafik saklandı.

Tek kanal adayının kaynakları 06.4’teki üç E06 checkpoint’idir. Bu raporla 06.5 tamamlandı. Bağımsız teste dayalı karar alınmadı.
