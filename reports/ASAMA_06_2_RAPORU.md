# Aşama 06.2 · Genişletilmiş CNN–LSTM eğitimi ve model seçimi

## Ortak protokol

Seed 20261210, tek Fpz–Cz kanalı ve beş nedensel epoch'luk aynı CNN–LSTM kullanıldı. E02 eğitim hedefleri, eğitimden türetilmiş normalizasyon ve 54/12/12 kişi ayrımı korundu. Her doğrulama aynı 65.082 hedef üzerinde yapıldı. Bağımsız test rolünden sinyal okunmadı. Gece, kişi ve zaman kesintileri bağlamı böler. Padding, LSTM ve BatchNorm hesaplarına girmez.

Her epoch'ta 133.309 hedef bir kez kullanılır. Batch 32 ile 4.165 tam batch ve 29 hedefli son batch, toplam **4.166 optimizer adımı** oluşturur. İlk sıra Aşama 06.1 ile aynıdır. Sonraki sıralar seed ve epoch numarasından deterministik olarak türetilir. AdamW ve gradyan norm kırpması 1,0 korundu. Beş tam epoch üst sınırı ve üç tam doğrulama boyunca iyileşme olmaması durma kuralı olarak önceden seçildi. Başlangıç ağırlığı seçime dahildir. Ana ölçüt doğrulama Macro-F1'dır ve eşitlikte eski ağırlık korunur.

| Kol | Başlangıç ve devam | Öğrenme oranı | CNN ve BatchNorm |
| --- | --- | --- | --- |
| E04-B | Doğrulanmış E04-B pilot ağırlığı, yeni AdamW ve yeni genişletme sırası | Başlık 0,001 | Tamamen donmuş, RAM önbelleği |
| E05 | E04-B pilot ağırlığı, yeni AdamW ve E04-B ile aynı sıra | Başlık 0,0001, son Conv1D 0,00001 | Sadece son Conv1D açık, tüm BatchNorm sabit |
| E06 | Rastgele başlatılmış E06'nın 400. adım ağırlığı, AdamW ve PyTorch RNG'si | Tüm ağ 0,001 | Tüm CNN açık, BatchNorm yalnız geçerli epoch'lardan öğrenir |

20261210 E04-B kaynağı optimizer içermez. Bu nedenle E04-B ve E05, pilotta görülen 64.000 hedeften sonra aynı ilk sıra ile yeni bir genişletme turuna başlar. İleride bu stratejilerin seed karşılaştırması yapılırken optimizer yeniden başlatma politikası diğer seed'lere de uygulanmalıdır. E06 eski sıranın ilk 12.800 hedefini tekrar işlemeden 401. adımdan devam eder. Kaynak sıra parmak izi ve başlangıç karışıklık matrisi doğrulanır. Aşama 06.1 scheduler içermediği için sabit scheduler devam noktasında başlatıldı. Öğrenme oranı değişmedi. Her kolun devam checkpoint'i model, optimizer, scheduler, PyTorch/Python RNG, global adım, epoch, batch konumu, veri sırası parmak izi ve deney geçmişini içerir.

Tam doğrulama her epoch sonunda yapıldı. E05 ilk epoch'un ayrıca 250. ve 750. adımlarında ölçüldü. Bu ara ölçümler en iyi ağırlık seçimine katılır. Patience yalnız tam epoch doğrulamalarında ilerler. Başlangıç checkpoint'i ayrıca saklanır. E05 ve E06 güncellenen encoder ile ham memmap verisini işler. Doğrulamada yalnız aynı batch içindeki tekrarlar bir kez kodlanır. Bir güncellemeden geri kalan özellik yeniden kullanılmaz.

## Bütçe gerekçesi

Aşama 06.1'de E05 400 adımda 17,50 sn, E06 30,78 sn optimizer süresi kullandı. Bu hızlar tam tur başına yaklaşık 3,0 dk ve 5,3 dk optimizer süresine karşılık gelir. E04-B'nin önbellekli 2.000 adımı 8,19–10,82 sn sürdü. Önceden seçilen beş tam epoch üst sınırı korundu. Doğrulamalar, checkpoint yazımı ve özellik hazırlığı optimizer tahminine dahil değildir.

E04-B ve E05 için kaynak CNN'nin 12.000. adımına kadarki maliyet 376,55 sn, checkpoint seçimini içeren 40.000 adımlık koşunun maliyeti 1.388,40 sn idi. Her iki kol yaklaşık 49,55 sn duvar süresi ölçülen 2.000 adımlık E04-B pilotundan da yararlanır. E06 eski 400 adımın 30,78 sn optimizer maliyetini devralır. Aşağıdaki ek süreler bu tarihsel maliyetlerden ayrıdır. Eşit optimizer adımı eşit CPU maliyeti anlamına gelmez. Burada farklı başlatma ve çözme politikalarına sahip eğitim stratejileri karşılaştırılır.

## Doğrulamalar

Önceki 16 test ve dört yeni test geçti. Yeni kontroller deterministik çoklu epoch sırası ve kısa son batch, kaynak optimizer politikası ve hedef öneki, patience ve en iyi checkpoint seçimi, kesintiden sonra dropout, optimizer, scheduler ve örnek sırasının birebir devamını kapsar. Önceki testler CNN dondurma, son katmanı çözme, BatchNorm, padding ve özellik önbelleği geçerliliğini denetler.

## E04-B ve E05 öğrenme davranışı

E04-B beş tam epoch sonunda 0,7664 ile en iyi doğrulama Macro-F1'ına ulaştı. İlk iki turun ardından üçüncü turda 0,7527'ye geriledi, son iki turda yeniden yükseldi. Doğrulama loss en düşük 0,2447 ile dördüncü turdaydı. Beşinci turda loss 0,2484 olsa da birincil seçim ölçütü Macro-F1 olduğu için son ağırlık seçildi. Başlangıca göre seçili ağırlıkta N1 F1 0,4396 → 0,4795, N3 0,7352 → 0,7505 ve REM 0,7522 → 0,7841. Üçüncü turdaki N3 düşüşü kalıcı olmadı.

E05'in en iyi ölçümü 250. adımda 0,7610 oldu. Ardından 750. adımda 0,7552, üç tam tur sonunda sırasıyla 0,7584, 0,7587 ve 0,7600 ölçüldü. Üç tam tur önceki tepeyi geçmeyince patience durdurdu. Seçili kısa adaptasyon N1 F1'ı 0,4772, N3'ü 0,7391 ve REM'i 0,7660'a çıkardı. Son ağırlıkta N3 0,7229'a indi ve REM 0,7847'ye yükseldi. Önceki 0,0001 encoder öğrenme oranlı kısa pilotta son N3 0,6197 idi. Yeni stratejide daha ılımlı N3 düşüşü gözlendi. Başlık öğrenme oranı, adım bütçesi ve doğrulama programı da değiştiği için bu farkı yalnız encoder öğrenme oranına bağlamak mümkün değildir.

## E06 öğrenme davranışı

E06, 400. adımda 0,5024 Macro-F1'dan ilk tam turda 0,7462'ye çıktı. İkinci turda 0,6975'e gerilerken doğrulama loss 0,2755'ten 0,3069'a yükseldi. Üçüncü turda 0,7493 Macro-F1 ve 0,2518 loss ile yeniden iyileşti. Tek bir turda ölçülen gerileme kalıcı olmadı.

Dördüncü ve beşinci turda Macro-F1 sırasıyla 0,7650 ve 0,7709 oldu. Beşinci turda doğrulama loss 0,2445'e indi. En iyi değer bütçenin sonuna denk geldi. Bu ölçüm daha uzun eğitimin incelenmesini gerekçelendirir, sonrasındaki değişimin yönünü belirlemez.

## Model seçimi

| Kol | En iyi adım | Macro-F1 | Accuracy | Weighted-F1 | Balanced accuracy | Cohen κ | N1 F1 | N3 F1 | REM F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| E04-B | 20.830 | 0,7664 | 0,9076 | 0,9085 | 0,7654 | 0,8121 | 0,4795 | 0,7505 | 0,7841 |
| E05 | 250 | 0,7610 | 0,9088 | 0,9083 | 0,7591 | 0,8146 | 0,4772 | 0,7391 | 0,7660 |
| E06 | 20.830 | 0,7709 | 0,9116 | 0,9106 | 0,7653 | 0,8186 | 0,4692 | 0,7650 | 0,7943 |

E06, E04-B'nin Macro-F1 değerini +0,0045 geçti. N3 ve REM lehine fark varken E04-B'nin N1 F1 değeri daha yüksekti. E06 − E04-B eşleştirilmiş kişi Macro-F1 farkının ortalaması +0,0131 ve medyanı +0,0038. Fark −0,0189 ile +0,0672 arasında ve 12 kişinin yedisinde pozitif. E05 − E04-B farkının ortalaması −0,0098 ve medyanı −0,0049, 12 kişinin dördünde pozitif. Bunlar aynı örneklerde tek seed betimlemeleridir. E05'in son ağırlığındaki accuracy 0,9109'a çıksa da ana ölçüt Macro-F1 için seçilen ağırlık 250. adımdır.

| Kol | Tam tur | Ek optimizer adımı | Tur kapsamındaki benzersiz hedef | Ek eğitim süresi | Toplam ek duvar süresi | Örneklenen tepe RSS | Eğitilebilir / toplam parametre |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| E04-B | 5 | 20.830 | 133.309 | 127,93 sn | 192,25 sn | 3,43 GiB | 10.661 / 15.605 |
| E05 | 3 | 12.498 | 133.309 | 595,33 sn | 729,19 sn | 3,41 GiB | 13.373 / 15.605 |
| E06 | 5 | 20.430 | 133.309 | 1.648,16 sn | 1.789,70 sn | 3,45 GiB | 15.605 / 15.605 |

E06'nın ilk 400 adımında görülen 12.800 hedef, ilk turun tam kapsamına dahildir ve genişletmede tekrar edilmedi. E04-B ve E06 beş tur üst sınırına ulaştı. E05 üç iyileşmesiz tam doğrulamayla durdu. E06'nın ek optimizer süresi E04-B'nin yaklaşık 12,9 katı. Bu oran önceden eğitilmiş E02 CNN ve E04-B pilotunun tarihsel maliyetlerini dışarıda bırakır. Bellek değerleri memmap sayfalarını da kapsayan süreç RSS örnekleridir. En iyi ve son ağırlıkların tamamı yeniden yüklendi ve her biri 65.082 tahmini birebir üretti.

## Sonraki karar

**E06, tek seed doğrulama Macro-F1'ına göre nihai model için önde gelen aday. E04-B, zorunlu karşılaştırma ve daha düşük ek eğitim maliyetli aday.** İkisini de üç seed ile önceden sabitlenmiş seçim kuralı altında doğrulamak uygun. E06 için ilk ve sonraki seed'lerde 400. adımın aynı protokol içinde doğal olarak tamamlanması veya eşdeğer optimizer/RNG ile aktarılması gerekir. E04-B'de tüm seed'ler aynı optimizer yeniden başlatma politikasını kullanmalı. Ek optimizer bütçesi ve ön eğitim dahil toplam duvar bütçesi ayrı raporlanmalı.

E05'in kısa tepe sonucu başlangıcı iyileştirdi, ancak E04-B ve E06'nın seçili Macro-F1 değerlerine ulaşmadı. Mevcut sonuçla E05'i üç seed önceliğine almıyorum. E06 beşinci turda hâlâ ilerlerken E04-B de son turda en iyi değerini aldı. Daha fazla tek seed adımı yerine önce üç seed ile sıralamanın kararlılığı sınanmalı. Daha uzun E06 eğitimi bundan sonra ayrı bir bütçe kararı olarak değerlendirilebilir.

## Çıktılar

- [Konfigürasyon](../configs/cnn_lstm_stage06_2.json), [Notebook](../notebooks/06_2_cnn_lstm_model_secimi.ipynb), [model karşılaştırması](../experiments/cnn_lstm_stage06_2/comparison.csv), [doğrulama geçmişi](../experiments/cnn_lstm_stage06_2/validation_history.csv).
- [Sınıf precision, recall ve F1](../experiments/cnn_lstm_stage06_2/class_metrics.csv), [katılımcı metrikleri](../experiments/cnn_lstm_stage06_2/participants.csv) ve [eşleştirilmiş katılımcı farkları](../experiments/cnn_lstm_stage06_2/paired_participants.csv).
- [Öğrenme eğrileri](../experiments/cnn_lstm_stage06_2/figures/01_ogrenme_egrileri.png), [N1/N3/REM eğrileri](../experiments/cnn_lstm_stage06_2/figures/02_n1_n3_rem.png) ve [karışıklık matrisleri](../experiments/cnn_lstm_stage06_2/figures/03_karisiklik_matrisleri.png). Kesin matris sayıları her koşunun değerlendirme JSON'undadır.
- En iyi ve son ağırlıklar `models/stage06_2_*_best.pt` ve `models/stage06_2_*_last.pt` olarak kaydedildi. Başlangıç ağırlıkları, tahminler, devam checkpoint'leri ve `logs/stage06_2_*.log` günlükleri yerelde tutulur.
