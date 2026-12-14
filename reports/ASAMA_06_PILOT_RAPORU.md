# Aşama 06 · CNN–LSTM kontrollü pilot

E02, seed 20261210 ve 2.000 optimizer adımı. Aşama 05.1 referansı Git commit’i `5ee3b8d` ile eşleşti. Veri kapsamı 78 kişi, 153 gece ve kalite kapısı sonrası 414.961 geçerli epoch. Nihai ayrım 54 eğitim, 12 doğrulama ve 12 bağımsız test katılımcısı. Pilot 133.309 E02 eğitim hedefi arasından 64.000 hedef işledi. Ortak doğrulama kümesinin 65.082 hedefinin tamamı korundu. Test rolünden sinyal okunmadı veya tahmin üretilmedi.

## Mimari ve zaman bütünlüğü

- Girdi `[B, 5, 1, 3000]`. 100 Hz Fpz–Cz kanalında dört geçmiş epoch ve hedef epoch en fazla 150 saniye kapsar. Paylaşılan 1D-CNN'in 24 özellik haritasına ortalama ve maksimum pooling uygulanır. `[B, 5, 48]` temsilini tek katmanlı, tek yönlü 32 birimli LSTM işler. Son geçerli gizli durum, %15 dropout ve doğrusal katmanla `[B, 5]` logits üretir. Toplam 15.605, eğitilebilir 10.661 parametre vardır. Kaynak CNN 6.245 eğitilebilir parametreye sahiptir.
- Sequence-to-one, her hedef için tek kayıp ve mevcut CNN ile birebir eşleştirme sağlar. Sequence-to-sequence hesap paylaşabilir, ancak örtüşen hedeflerin ağırlığı ile gece sınırlarındaki state yönetimi ayrıca tanımlanmalıdır. Çift yönlü LSTM çevrimdışı geleceği kullanabilir. Tek yönlü pilotta pencere başına state sıfırdan başlar.
- Kişi, gece, epoch konumu ve memmap satır ardışıklığı denetlenir. Sinyal kusuru ve aradaki boşluk bağlamı keser. Kısa pencereler sola sıfırla doldurulur ve LSTM yalnız geçerli soneki işler. Doğrulamada kalite kapısından geçen M/? sinyali bağlam olabilir. Gerçek evre etiketi girdi olarak kullanılmaz ve M/? hedef olamaz.
- Wake kırpma eğitimde hem hedef hem bağlamı sınırlar. Doğrulamada kırpma uygulanmaz. Her iki rol eğitimden hesaplanan E02 ortalama ve sapmasını kullanır. Bağlam uzunluğu 1–5 için eğitim dağılımı 230/229/226/226/132.398, doğrulama dağılımı 24/24/24/24/64.986. Doğrulama kişi/gece/epoch/etiket sırası kayıtlı E02 tahminleriyle birebir eşleşti.
- CNN, eğitim verisiyle öğrenilip doğrulamada seçilen E02 seed 20261210 ağırlığından alındı. Evrişim ve BatchNorm sabit tutuldu. LSTM ve sınıflandırıcı seed sabitlenerek PyTorch varsayılanıyla başlatıldı. Dondurmak, küçük CPU bütçesinde zamansal başlığı sınamayı ve önbellek kullanımını mümkün kıldı. Fine-tuning veya uçtan uca eğitimde encoder temsili değişebilir. Bu seçenek ayrı benchmark, düşük encoder öğrenme oranı ve güncel CNN hesaplaması gerektirir.
- Süreç içi RAM önbelleği 133.309 eğitim ve 65.089 doğrulama bağlam satırından oluşturuldu. Ağırlık, metadata, fit/doğrulama satır özetleri, E02 normalizasyonu ve sinyal deposu boyutu ile değiştirilme zamanı kaydedildi. Önbellek yalnız oluşturulduğu oturumda kullanılır. Encoder veya normalizasyon değişirse geçersiz sayılır. Diskte yeni sinyal deposu oluşmadı.

DeepSleepNet, CNN özelliklerini çift yönlü LSTM ile işler. TinySleepNet kompakt CNN–LSTM tasarımı açısından ilgili bir örnektir. Yayımlanan skorlar farklı veri kapsamı ve ayrım protokollerine aittir. [DeepSleepNet](https://arxiv.org/abs/1703.04046) · [TinySleepNet](https://doi.org/10.1109/EMBC44109.2020.9176741) · [Proje literatür notları](literature/LITERATUR_INCELEMESI.md)

## Benchmark ve süre

| Ölçüm | Sonuç |
| --- | ---: |
| Smoke test | Sonlu loss ve LSTM gradyanı, CNN sabit, checkpoint geri yüklenebilir |
| İlk 150 optimizer adımı | 0,639 sn |
| 2.000 optimizer adımı toplamı | 8,19 sn |
| Eğitim özelliklerini hazırlama | 25,25 sn |
| Doğrulama özelliklerini hazırlama | 12,39 sn |
| Son doğrulama, önbellekli LSTM ve sınıflandırıcı | 0,72 sn |
| Pilot duvar süresi | 49,55 sn |
| Tüm süreç boyunca örneklenen tepe RSS | 3,44 GiB |

0,639 sn ölçümü 2.000 adım sınırına rahatça uydu. 3,44 GiB, memmap sayfaları dahil örneklenen tüm süreç tepesidir ve benchmark belleği için üst sınırdır. Benchmark anındaki tepe ayrıca kaydedilmedi. Son doğrulama için özellik çıkarma ve başlık süreleri toplamı yaklaşık 13,12 sn. Bu toplu, önbellekli protokol tek pencerenin çevrimiçi gecikmesini ölçmez.

Batch 32 ve dört PyTorch CPU iş parçacığı önceki CNN ayarlarından korundu. AdamW için öğrenme oranı 0,001, weight decay 0,0001, gradyan norm üst sınırı 1,0 seçildi. Eğitilen 10.661 parametreli başlık için ek tarama yapılmadı. Overfitting denetimi kısa bütçe, dropout ve başta/sonda tam doğrulamaya dayanır. Bağımsız kümede genelleme ölçülmedi.

## Ortak doğrulama

| Model | Accuracy | Macro-F1 | Weighted-F1 | Balanced accuracy | Cohen κ |
| --- | ---: | ---: | ---: | ---: | ---: |
| CNN E02, seed 20261210, seçili | 0,8912 | 0,7051 | 0,8884 | 0,6973 | 0,7781 |
| CNN–LSTM başlangıç | 0,1703 | 0,0596 | 0,0506 | 0,2005 | 0,0003 |
| CNN–LSTM son | 0,9023 | 0,7493 | 0,9032 | 0,7598 | 0,8046 |

Başlangıç başlığı rastgele ilklendirildi. Çapraz entropi başlangıçta 1,5967, sonda 0,2603. Doğrulama yalnız bu iki noktada ölçüldü.

| Evre | Destek | Pilot precision | Pilot recall | Pilot F1 | CNN F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| W | 44.749 | 0,9862 | 0,9638 | 0,9748 | 0,9749 |
| N1 | 3.600 | 0,4526 | 0,4272 | 0,4396 | 0,3534 |
| N2 | 11.054 | 0,8299 | 0,8601 | 0,8447 | 0,8271 |
| N3 | 1.927 | 0,7865 | 0,6902 | 0,7352 | 0,7464 |
| REM | 3.752 | 0,6699 | 0,8577 | 0,7522 | 0,6236 |

N1→N2 sayısı 1.260’tan 945’e, N1→W 711’den 453’e indi. Buna karşılık W→N1 656’dan 1.159’a, N2→N1 456’dan 485’e, N1→REM 455’ten 644’e çıktı. N3 F1 düştü. Katılımcı başına eşleştirilmiş Macro-F1 farkı ortalama +0,0423, medyan +0,0406, aralık −0,0074 ile +0,0932. 12 kişinin 10’unda pozitif fark görüldü. [Katılımcı tablosu](../experiments/cnn_lstm_stage06/participant_comparison.csv)

## Hesap bütçesi ve Aşama 06.1

CNN E02 üç seed ortalaması 0,7055, seed 20261210 en iyi 0,7051, koşular arasında en iyi değer 0,7087. CNN’in ilk doğrulaması 4.000 adımda 0,6558 ve 147,31 sn duvar süresinde kaydedildi. 2.000 adımlık karşılığı yok. Kaynak CNN’nin seçilen 12.000. adımına kadar ölçülen üç aralık toplam 376,55 sn sürdü. Ağırlık seçimi tamamı 1.388,40 sn süren 40.000 adımlık koşuda yapıldı. Bu maliyet pilotun ek süresinden ayrı. Pilot sonucu aynı doğrulama örneklerinde daha yüksek olsa da ortak başlatma, eş eğitim bütçesi ve tekrarlar olmadan mimariler için genelleme iddiası taşımaz.

06.1’de aynı dondurulmuş CNN ile 1 ve 5 epoch’luk LSTM kollarını aynı seed, E02 hedef sırası, AdamW ayarları ve değerlendirme adımlarında eşleştirin. Bağlamın etkisini bu iki kol üzerinden ölçün. Hesap maliyeti için her iki kola ortak ön eğitim ve özellik çıkarma maliyetini yazın, ayrıca eş duvar bütçesinde karşılaştırın. Aday üst sınır olarak 40.000 adım, ölçülen başlık hızında seed başına yaklaşık 2,73 dk optimizer süresi getirir. Önbellek, doğrulamalar ve ön eğitim buna eklenir. Fine-tuning için bu tahmin geçerli değildir. Aynı doğrulama kişileri ile N1, REM ve eşleştirilmiş Macro-F1 üzerinden değerlendirme yapılabilir. Çoklu seed, uzun koşu ve test kümesi kullanımı sonraki onaya bağlıdır.

## Teknik doğrulama ve dosyalar

14 test geçti. Sentetik testler kişi/gece sınırları, zaman kesintisi, Wake maskesi, normalizasyon, padding, hedef eşleşmesi, sonlu loss/gradyan, dondurma, checkpoint ve önbellek denetimini kapsadı. Pilot ağırlığı yeniden yüklendiğinde 65.082 doğrulama tahmini birebir üretildi. İlk 32 hedefte ham tensör ve önbellek yollarının logits değerleri de eşleşti.

- `epoch_dataset.py` nedensel satır indekslerini, `pilot_cnn.py` ortak pooling’i sağlar. Yeni `cnn_lstm.py`, eğitim ve değerlendirme scriptleri, `configs/cnn_lstm_stage06.json` ve `tests/test_stage_06.py` pilotu tanımlar.
- [Metrikler](../experiments/cnn_lstm_stage06/evaluation.json), [eğitim geçmişi](../experiments/cnn_lstm_stage06/history.csv), [loss ve Macro-F1](../experiments/cnn_lstm_stage06/figures/01_loss_ve_macro_f1.png), [karışıklık matrisi](../experiments/cnn_lstm_stage06/figures/02_karisiklik_matrisi.png), [sınıf F1](../experiments/cnn_lstm_stage06/figures/03_sinif_f1.png), [ağırlık](../models/stage06_cnn_lstm_pilot.pt), [notebook](../notebooks/06_cnn_lstm_pilot.ipynb).
- README ve kurulum rehberi pilotu ve yeniden çalıştırma girişlerini gösterir. Epoch tahminleri ve konsol logu yerelde tutulur.
