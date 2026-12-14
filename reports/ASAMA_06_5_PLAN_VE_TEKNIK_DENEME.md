# Aşama 06.5 — İkinci EEG kanalının katkısı

**Kapsam** — Deney tasarımı, kod ve kısa teknik deneme tamamlandı. Tam eğitim yapılmadı. Bu deneme Pz–Oz kanalının doğrulama başarısına etkisini ölçmez.

## Başlangıç

[06.4 seçim kaydından](../experiments/cnn_lstm_stage06_4/selection.json) her iki kol için aşağıdaki kaynaklar okundu. Dosya içeriği SHA-256 ile, epoch ve Macro-F1 değerleri önceki değerlendirmeyle karşılaştırıldı.

| Seed | Kaynak (experiments/cnn_lstm_stage06_4 altında) | Epoch | Doğrulama Macro-F1 | SHA-256 |
|---|---|---:|---:|---|
| 20261210 | E06_fixed_s20261210/best.pt | 5 | 0,770859 | 4ae2c7fb9491bd0bd5bdc37ef0d4562a1ddb6da8461e9c3dec0c49ecd56dbb2a |
| 20261211 | E06_fixed_s20261211/best.pt | 8 | 0,770181 | 0315df835d4b0f3c82af94a8bd0dc74c7343009608fba7d12e9cafb8b557f392 |
| 20261212 | E06_fixed_s20261212/best.pt | 5 | 0,774325 | e9d11d906443edbee37b5e903d91edbbfe9035dfccbe560555a6c1b71ad2316f |

## Veri ve normalizasyon

Sabit 54/12/12 ayrımının dosya özeti, 78 farklı kimlik ve üç boş kesişim doğrulandı. 153 gecenin rol ve kişi eşleşmeleri kontrol edildi. Etiketleri okuyan geçişte bağımsız test satırları atlandı. Yalnızca eğitim ve doğrulama satırlarından sinyal alındı. Her iki kol aynı 133.309 eğitim ve 65.082 doğrulama hedefini, hedef sırasını, kişi ve gece sınırlarını ve beş bölümlük nedensel maskeleri kullanır. Eğitimde E02 Wake kırpması, doğrulamada sinyal geçerliliğine bağlı bağlam korunur.

İki kanalın ortalama ve popülasyon standart sapmaları yalnızca eğitim hedeflerinden 128 bölümlük bloklarla yeniden hesaplandı. Her kanalda 399.927.000 örnek var. Kayıtlı istatistikler ve 06.4 kaynak konfigürasyonları eşleşti. Eğitim satırlarının SHA-256 değeri d4123a1678b6da7536b6d8454089cb73f78d4e49c4613e87d99025d52f2080ec.

| Kanal | Ortalama (µV) | Standart sapma (µV) |
|---|---:|---:|
| Fpz–Cz | 0,036686 | 21,343536 |
| Pz–Oz | 0,089347 | 11,399316 |

## Teknik deneme

İlk denemede eski modelin sabit tek kanal kontrolü çift kanallı girdiyi reddetti. 06.5 sınıfı artık ilk evrişimin giriş kanal sayısını kontrol ediyor. Önceki model kodu değişmedi. Doğru çalıştığı doğrulanan sürümün [ölçüm kaydı](../experiments/cnn_lstm_stage06_5/smoke_20261212_202903_272480.json) her seed için beş sıra özetini içerir.

Her iki model aynı kaynak ağırlıklarıyla başlatıldı. Çift kanallı girişte Fpz–Cz filtreleri ve bias aynen kopyalandı, Pz–Oz filtreleri sıfırlandı. Diğer tüm ağırlık ve tamponlar birebir kontrol edildi. İlk evrişimi genişletme işleminin dropout rastgele sayı dizisini değiştirmemesi için RNG durumu korundu. Başlangıçta aynı RNG ve her seed için beş ek turda aynı örnek sırası doğrulandı.

Değerlendirme modunda her seed için eğitim ve doğrulamadan 96'şar örnek konumu kullanıldı. Bunlara sol dolgulu kısa diziler de dahil. Logit karşılaştırması için mutlak ve göreli tolerans 1e-5. İlk eğitim adımında iki kolun kayıpları da eşleşti.

| Seed | En büyük mutlak logit farkı | Aynı tahmin | İlk kayıp | Güncellenen Pz–Oz ağırlığı | Kırpma sonrası Pz gradyan normu |
|---|---:|---:|---:|---:|---:|
| 20261210 | 0 | 192/192 | 0,618195 | 372/372 | 0,434268 |
| 20261211 | 0 | 192/192 | 0,448334 | 372/372 | 0,498845 |
| 20261212 | 0 | 192/192 | 0,302162 | 372/372 | 0,199532 |

Tek kanalda 15.605, çift kanalda 15.977 eğitilebilir parametre var (+372, %2,38). EEG dosyası salt okunur NumPy bellek eşlemesiyle açıldı. Deneme süresi 25,89 saniye (11,61 saniyesi eğitim istatistiklerinin kontrolü), işlem tepe çalışma kümesi 867,64 MiB. Süre betik içi ölçümdür. Tam eğitimde daha fazla belleğe ihtiyaç duyulabilir.

## Tam deney protokolü

- Üç seed, her biri için önce tek sonra çift kanal, toplam altı ayrı süreç. CPU dört iş parçacığı. Her koşu aynı seed'in seçili 06.4 ağırlığından yeni AdamW ile başlar. Deneme güncellemeleri kaydedilmez ve kaynak olarak kullanılmaz.
- Her kolda **en fazla 5 yeni epoch**, 4.166 adım/epoch, koşu başına en fazla 20.830 güncelleme. Geçmişteki 5/8/5 epoch bu bütçenin dışında. İlk katman dahil tüm ağ eğitilebilir. Sabit LR 0,001, weight decay 0,0001, gradyan norm sınırı 1, batch 32, son batch 29. Ağırlıksız çapraz entropi, scheduler kapalı. LSTM 32, dropout 0,15. Bağlam 150 saniye.
- Başlangıçta tam doğrulama ve 06.4 tahminleriyle uyum kontrolü. Her yeni epoch sonunda 65.082 hedef, batch 48. En iyi doğrulama Macro-F1, yalnızca kesin artışta yenilenir. Üç ardışık iyileşmesiz epoch durdurur. Yeni epoch'ların en iyisi ve başlangıç dahil korunan model ayrı raporlanır.
- Her 250 adımda ve epoch sonunda yerel devam kaydı. NumPy sırası seed, aşama ve yeni epoch indeksinden üretilir. AdamW, model, PyTorch RNG ve batch konumu saklanır. Son kontrol ayrı model kopyasında yapılır.
- Birincil karşılaştırma aynı seed'deki çift eksi tek kanal Macro-F1 farkları, üç seed ortalaması ve örneklem standart sapmasıdır. N1, N3, REM, sınıf ve katılımcı sonuçları, diğer genel metrikler, karışıklık matrisleri, süre ve tepe RAM ayrıca değerlendirilir. Kararlı ve anlamlı bir pratik kazanım yoksa daha ucuz tek kanal korunur. Önceki eğitim maliyeti ayrı tutulur.
- Her seed ve kolda 1 gerçek ilk adım ve 32 zamanlanan batch, ardından 1.200 doğrulama hedefi ölçüldü. Ortalama tahmin tek kanal için 206 sn/epoch, çift kanal için 216 sn/epoch. Altı koşu da 3 epoch sürerse yaklaşık 65 dk, 5 epoch sürerse 107 dk. Başlangıç doğrulaması ve son tekrar dahildir. Süreler kısa ölçüme dayalıdır. Açılış, kayıt ve sistem yükü süreleri değişebilir.

## Denemeyi tekrarlama

```powershell
.\.venv-repro\Scripts\python.exe src/training/train_cnn_lstm_stage06_5.py --smoke
```

[Deney kodu](../src/training/train_cnn_lstm_stage06_5.py) · [Yapılandırma](../configs/cnn_lstm_stage06_5.json)

