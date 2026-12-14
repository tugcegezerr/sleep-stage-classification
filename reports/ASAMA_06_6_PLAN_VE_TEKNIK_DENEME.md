# Aşama 06.6 — Beş ve on bölümlük nedensel bağlam

**Durum** — Kod ve kısa teknik deneme tamamlandı. Altı tam koşu başlatılmadı. Aşağıdaki Macro-F1 değerleri her kolun kendi giriş uzunluğuyla, bu aşamanın ilk optimizer güncellemesinden önce 65.082 doğrulama hedefi üzerinde ölçüldü. Deneme güncellemeleri tam koşulara aktarılmayacak.

## Başlangıç ve tasarım

[06.5 aday kaydındaki](../experiments/cnn_lstm_stage06_5/candidate.json) tek kanallı E06 esas alındı. Kaynak dosyaların ve kayıtlı 06.5 kopyalarının SHA-256 değerleri doğrulandı. Kopyalardaki ağırlık ve tamponlar kaynaklarla birebir eşleşti. Kaynak dizini `experiments/cnn_lstm_stage06_4/`.

| Seed | Göreli yol | Önceki epoch | Kaynağın SHA-256 değeri |
|---|---|---:|---|
| 20261210 | E06_fixed_s20261210/best.pt | 5 | 4ae2c7fb9491bd0bd5bdc37ef0d4562a1ddb6da8461e9c3dec0c49ecd56dbb2a |
| 20261211 | E06_fixed_s20261211/best.pt | 8 | 0315df835d4b0f3c82af94a8bd0dc74c7343009608fba7d12e9cafb8b557f392 |
| 20261212 | E06_fixed_s20261212/best.pt | 5 | e9d11d906443edbee37b5e903d91edbbfe9035dfccbe560555a6c1b71ad2316f |

Her bölüm 30 saniye ve 100 Hz’de 3.000 örnek. Aynı hedefe kadar en çok 4 veya 9 önceki bölüm kullanılır. Girişin azami süresi 150 veya 300 saniyedir. Eğitim epoch’u, 133.309 eğitim hedefi üzerinden bir tam geçiştir. Bağlam uzunluğu dışında ortak ayar değiştirilmedi. [06.5 konfigürasyonu](../configs/cnn_lstm_stage06_5.json) dosya özetiyle sabitlendi ve ortak alanlar programatik olarak karşılaştırıldı.

| Ayar | İki kol için ortak değer |
|---|---|
| Kanal, mimari | EEG Fpz–Cz, tüm CNN-LSTM eğitilebilir, LSTM 32, dropout 0,15 |
| Parametre | 15.605 |
| Optimizasyon | Her koşuda yeni AdamW, sabit LR 0,001, weight decay 0,0001, gradyan norm üst sınırı 1,0 |
| Kayıp | Ağırlıksız Cross Entropy. Scheduler, sınıf ağırlıkları ve Focal Loss kapalı |
| Batch ve CPU | Eğitim 32 (son batch 29), doğrulama 48, dört CPU iş parçacığı |
| Doğrulama | Güncelleme öncesi ve her ek epoch sonunda tüm doğrulama kümesi |
| Üst sınır | Koşu başına 5 yeni epoch, epoch başına 4.166 adım, en fazla 20.830 yeni güncelleme |
| Devam kaydı | 250 adımda bir, son batch’te ve epoch sonu doğrulamasından sonra |

## Veri güvenliği ve bağlam denetimi

Sabit ayrım özeti ve 54/12/12 rol dağılımı doğrulandı. 78 benzersiz kimlik var, kesişimler boş. Test için yalnızca kimlik ve ayrım kontrolü yapıldı. Test satırları etiketler ve zaman bilgileri okunmadan önce atlandı. Bağımsız test sinyallerine erişilmedi.

Fpz–Cz için eğitim hedeflerinden yeniden hesaplanan ortalama 0,0366859763 µV ve popülasyon standart sapması 21,3435356289 µV. Toplam 399.927.000 eğitim örneği kullanıldı. Kayıtlı değerlerle karşılaştırma mutlak ve göreli 1e−10 toleransta geçti. EEG, salt okunur NumPy bellek eşlemesi üzerinden batch bazında işlendi.

| Denetim | Eğitim | Doğrulama |
|---|---:|---:|
| İki kolda da aynı hedefler | 133.309 | 65.082 |
| Gece / katılımcı | 105 / 54 | 24 / 12 |
| Gece / katılımcı geçişleri | 104 / 53 | 23 / 11 |
| Geçerli geçmişi olmayan hedef | 230 | 24 |
| 5 bölümün dolmadığı hedef | 911 | 96 |
| 10 bölümün dolmadığı hedef | 2.018 | 216 |
| 5 bölümlü girdilerde geçerli konum | 664.260 | 325.170 |
| 10 bölümlü girdilerde geçerli konum | 1.322.906 | 649.740 |

Eğitimde E02 Wake kırpması korundu. Doğrulamada hedef uygunluğu ile bağlamın sinyal geçerliliği ayrı ele alındı. Her hedef ve her geriye uzaklık için izinli satırlar ayrıca hesaplandı. Ham satır kimliği, katılımcı, gece ve bölüm indeksinin sürekliliği denetlendi. Boşluk veya sınırdan önceki satırlar maskelendi. On bölümlük dizinin son beş konumu, beş bölümlük dizi ve maskesiyle birebir aynı. Hiçbir hedef düşmedi. Maskeli değerler sıfırdı. Bunları büyük yapay değerlerle değiştirme testi CNN giriş sayısını ve model çıktısını değiştirmedi. LSTM öncesinde maskeli özelliklere aynı sınama uygulandı. Tüm geçerli konumlar hedefle aynı gece ve kişiye ait, kronolojik, hedeften sonraki satırlara erişim yok.

## Ölçülen eğitim öncesi sonuçlar

| Seed | Ortak E06 referansı | 5 bölüm | 10 bölüm | 10 − 5 | Farklı sınıf tahmini |
|---|---:|---:|---:|---:|---:|
| 20261210 | 0,770859 | 0,770859 | 0,776687 | +0,005828 | 1.517 |
| 20261211 | 0,770181 | 0,770181 | 0,766410 | −0,003771 | 2.316 |
| 20261212 | 0,774325 | 0,774325 | 0,771609 | −0,002716 | 1.734 |
| Ortalama | 0,771788 | 0,771788 | 0,771569 | −0,000219 | |
| Örneklem SS | 0,002223 | 0,002223 | 0,005139 | 0,005264 | |

Kontrol üç seed’in her birinde kayıtlı E06 tahminlerinin 65.082/65.082’sini yeniden üretti. On bölümlü bağlam aynı ağırlıklarla bir seed’de iyileşme ve iki seed’de düşüş getirdi. Bu değerler yalnızca giriş bağlamını değiştirmenin anlık etkisini ölçüyor. Ek eğitimin yararı veya nihai model hakkında karar vermek için kullanılamaz.

## Teknik deneme ve kesinti testi

- Eğitim girişleri (32, 5, 1, 3000) ve (32, 10, 1, 3000), maskeler (32, 5) ve (32, 10). Doğrulamada ilk boyut 48. İki kolda da hedef kimlikleri ve etiketler eşleşti. Her seed için beş ek epoch’un tamamında eşleştirilmiş sıra denetlendi. NumPy permütasyonu seed, 606 ve ek epoch indeksinden tekrar üretilebilir.
- Her seed ve kolda aynı başlangıç ağırlığı ve PyTorch RNG durumu doğrulandı. Gerçek veriden bir ısınma ve 32 zamanlanan güncelleme, ardından 1.200 doğrulama hedefi. Kayıplar ve çıktılar sonlu, ağırlıklar güncellendi.
- Dört otomatik test geçti. Kesinti testi her uzunlukta 61 eğitim ve 48 doğrulama hedefli geçici çalışma kullandı. İki mini epoch, her birinde 32 ve 29 hedeflik iki batch. Üçüncü adımda kesilen kayıt (tamamlanmış epoch 1, ikinci epoch’un batch’i 1) bağımsız üç adımlık tekrarın ağırlıkları, AdamW durumu ve RNG’siyle birebir aynıydı. Kalan bir adım tamamlanınca kesintisiz dört adımlık sonuçla birebir eşleşti.
- İki uzunlukta da en iyi mini epoch 0, son mini epoch 2 idi. En iyi ağırlıklar doğrulama için ayrı bir kopyaya yüklendi. Resume model durumu last ile eşleşti, tüm AdamW sayaçları 4 oldu. Bu geçici kayıtlar tam koşu klasörlerine yazılmadı.

## Süre ve bellek

Her uzunluk ayrı Python işleminde ölçüldü. Adım ve doğrulama süreleri üç seed ortalamasıdır. Kısa doğrulama güncellemelerden sonra, tam doğrulama güncellemelerden önce ölçüldü.

| Ölçülen değer | 5 bölüm | 10 bölüm |
|---|---:|---:|
| Eğitim adımı, batch 32 | 67,02 ms | 128,15 ms |
| Kısa doğrulama, 1.200 hedef | 0,118 sn | 0,130 sn |
| Başlangıç doğrulaması, 65.082 hedef | 7,378 sn | 7,043 sn |
| Tepe işlem belleği | 1,651 GiB | 1,888 GiB |
| Deneme iç süresi, üç seed | 29,98 sn | 35,07 sn |
| İşlem açılışı ve veri denetimi dahil geçen süre | 36,89 sn | 42,43 sn |

Eğitim adımı yaklaşık %91,2 uzadı. Doğrulama sırasında aynı batch’te tekrarlanan EEG satırlarının CNN özellikleri bir kez hesaplanır. İlk tam doğrulama sürelerinde önbellek ve işlem sırası etkili olabilir. Kısa deneme tam eğitimdeki tepe belleği veya çıkarım hızını garanti etmez.

| Tahmin | 5 bölüm | 10 bölüm |
|---|---:|---:|
| Bir yeni epoch ve doğrulaması | 4 dk 47 sn | 9 dk 1 sn |
| Bir koşu, 3 yeni epoch | 14,7 dk | 27,4 dk |
| Bir koşu, 5 yeni epoch | 24,2 dk | 45,4 dk |

İki kol ve üç seed için toplam **altı koşu** planlandı. Üçer yeni epoch’ta toplam yaklaşık **2 sa 6 dk**, beşer yeni epoch’ta **3 sa 29 dk** öngörülüyor. Formül, koşu başına yeni epoch sayısı × (4.166 × adım süresi + tam doğrulama) + üç tam doğrulama geçişidir. Bu üç geçiş ilk değerlendirme ile last ve best tekrarlarıdır. Süreç açılışı, dosya yazımı, bellek baskısı ve harici denetimler tahmine dahil değil.

## Tam deney için önceden belirlenen plan

1. Sırasıyla 20261210 (5, 10), 20261211 (5, 10), 20261212 (5, 10). Bellek sınırı nedeniyle tek seferde bir koşu. Her koşu öncesi ayrım, aday dosyası, hedefler ve maske denetimi tekrarlanacak.
2. 06.4’ten gelen 5/8/5 epoch’luk ağırlık geçmişi ortak başlangıçtır. 06.5’teki ek eğitim başlangıcı geçemediği için aday ağırlıklarına eklenmedi. Önceki aşamaların gerçekleşmiş maliyetleri ayrıca sayılacak. Yeni AdamW ile koşu başına en fazla 5 ek epoch uygulanacak.
3. Ortak referans, her seed’in mevcut 5 bölümlü E06 skorudur. Ayrı olarak her kol kendi bağlamıyla ölçülen ek epoch 0 skorunu ilk en iyi değer kabul edecek. Sayaç sıfırdan başlar. Sadece daha yüksek doğrulama Macro-F1 ağırlıkları değiştirir ve sayacı sıfırlar. Eşitlik veya düşüşte sayaç bir artar. Üç ardışık iyileşmesiz doğrulama durdurur. On bölümlü kolun seçimi kendi başlangıcına göre yapılacak.
4. Her koşuda ortak referans, kendi başlangıcı, yalnızca yeni epoch’ların en iyisi ve başlangıç dahil seçilen skor ayrı verilecek. Başlangıçtan kazanım, aynı ek epoch’lardaki farklar, en iyi yeni ve seçilen için seed bazında 10−5 farkları, üç seed ortalama ve örneklem SS (n−1) raporlanacak. Birincil metrik doğrulama Macro-F1. Seçilen modelin ortak E06 referansına göre farkı da ayrıca verilecek.
5. Accuracy, Weighted-F1, Balanced Accuracy, Cohen’s Kappa, sınıf bazında Precision/Recall/F1, karışıklık matrisleri, kişi bazlı sonuçlar, eğitim ve doğrulama eğrileri, checkpoint yolları, tahmin ve yeniden yükleme kontrolleri saklanacak.
6. Parametre sayısı, geçerli EEG konumu sayısı, adım süresi ve eşit güncellemedeki hesaplama yükü, durma noktasına kadar eğitim süresi, çıkarım süresi, tepe işlem belleği ve gerçek duvar süresi ayrı verilecek. Paylaşılan geçmiş bir kez sayılacak. [06.5 maliyet kaydındaki](../experiments/cnn_lstm_stage06_5/cost.json) 13.013,18 saniye önceki pilotun yalnızca optimizer süresini içerdiği için karma ölçümdür. 06.6 süreç süreleri ayrıca eklenecek. Bu turda tam deney maliyeti ölçülmedi.

## Dosyalar ve yeniden üretim

[Konfigürasyon](../configs/cnn_lstm_stage06_6.json) · [Eğitim ve deneme kodu](../src/training/train_cnn_lstm_stage06_6.py) · [Testler](../tests/test_stage_06_6.py) · [Özetleme kodu](../src/evaluation/summarize_stage06_6_smoke.py) · [5 bölüm](../experiments/cnn_lstm_stage06_6/smoke/context5_20261212_220638_415658.json) · [10 bölüm](../experiments/cnn_lstm_stage06_6/smoke/context10_20261212_220720_635757.json) · [CSV](../experiments/cnn_lstm_stage06_6/smoke_runs.csv) · [Özet](../experiments/cnn_lstm_stage06_6/smoke_summary.json)

Yalnızca teknik denemeyi ve testleri yinelemek için proje kökünde aşağıdaki komutlar kullanılır.

```powershell
$p = '.\.venv-repro\Scripts\python.exe'
& $p src/training/train_cnn_lstm_stage06_6.py --smoke --length 5
& $p src/training/train_cnn_lstm_stage06_6.py --smoke --length 10
& $p -m unittest discover -s tests -p test_stage_06_6.py -v
& $p src/evaluation/summarize_stage06_6_smoke.py
```


