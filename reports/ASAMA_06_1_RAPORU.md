# Aşama 06.1 · CNN–LSTM kontrollü karşılaştırma

## Protokol

E04-A, hedef epoch'u tek başına işler. E04-B en fazla dört geçmiş epoch ile aynı hedefi işler. Altı E04 koşusunda aynı E02 seed 20261210 CNN ağırlığı sabit tutuldu. Her seed içinde LSTM ve sınıflandırıcı başlangıcı, eğitim hedef sırası, AdamW ayarları, batch 32, 2.000 adım ve doğrulama sırası eşleşti. Konfigürasyon ve koşu dosyaları başlangıç, satır sırası ve kaynak ağırlık parmak izlerini içerir.

54/12/12 katılımcı ayrımı ve eğitimden hesaplanan E02 normalizasyonu korundu. Her koşulda aynı 65.082 doğrulama hedefi değerlendirildi. Aynı kişiye ve geceye ait gerçekten ardışık epoch'lar kullanıldı. Sinyal kusurları ve zaman boşlukları bağlamı böler. Sol padding LSTM ve BatchNorm hesaplarına girmez. Wake kırpma eğitim hedefini ve bağlamını sınırlar. Doğrulamada sinyali geçerli fakat etiketi puanlanmamış epoch'lar yalnız bağlam olabilir. Bağımsız testten sinyal okunmadı.

E05, E04-B seed 20261210'un tam CNN–LSTM ağırlığıyla başladı. Son Conv1D katmanı 0,0001, LSTM ve sınıflandırıcı 0,001 öğrenme oranıyla güncellendi. Önceki evrişimler ile BatchNorm affine parametreleri ve hareketli istatistikleri sabit kaldı. Tam çözme daha geniş uyarlama sağlar, ancak kısa bütçede erken özelliklerin ve normalizasyon istatistiklerinin hızlı sapmasına yol açabilir. Bu nedenle E05'te kısmi çözme seçildi. E06'nın tüm ağı rastgele başlatıldı. Tüm CNN parametreleri ve BatchNorm eğitim sırasında güncellendi. Her iki koşuda da eğitim ham memmap pencerelerinden ve norm 1,0 gradyan kırpmasıyla yapıldı. Doğrulama içinde bir batch'in tekrarlanan epoch'ları yalnız o batch için güncel ağırlıklarla bir kez kodlandı. Bir optimizer güncellemesinden kalan özellik sonraki adıma taşınmadı.

E05 ve E06 aynı seed, permütasyon ve adım bütçesini kullandı. Karşılaştırma, farklı başlangıçlar ve çözülmüş katmanlar içeren iki eğitim stratejisi arasındadır. E05'in ısınmış başlığı ve CNN ön eğitimi bu kısa pilotun öncesine aittir. E06'nın yakınsaması daha uzun sürebilir.

## Hesaplama ve yeniden üretim

Sabit E02 kaynağının seçilen 12.000. adımına kadarki kayıtlı duvar süresi 376,55 sn. Başarılı checkpoint, 1.388,40 sn süren 40.000 adımlık koşunun doğrulama kayıtlarından seçildi. E05 bu CNN maliyetine ek olarak E04-B'nin 2.000 adımlık başlık eğitimini devralır. Bu geçmiş maliyetler aşağıdaki ek optimizer sürelerinden ayrıdır. Eşit optimizer adımı, eşit CPU maliyeti anlamına gelmez. E04'te dondurulmuş CNN özellikleri bir kez hesaplanır. E05 ve E06 ham giriş üzerinden her güncellemede CNN'i hesaplar.

Kaynak pilot E04-B seed 20261210 için yalnızca yapılandırma, veri ve ağırlık parmak izleri, başlangıç karışıklık matrisi ve kayıtlı tahminler eşleştiği için tekrar eğitilmedi. Bu kaynak checkpoint çıkarım durumunu taşır. Yeni checkpoint'lerde optimizer ve PyTorch RNG durumları da saklanır. Devam için aynı veri ve hedef sırası doğrulanıp bir sonraki adımdan başlanmalı, mevcut kısa döngünün ilk permütasyonu aşan adımları için epoch bazlı deterministik karıştırma eklenmelidir.

Mevcut 14 test ve iki ek smoke test geçti. Yeni testler kısmi çözmede son evrişimin güncellendiğini ve BatchNorm'un sabit kaldığını, tam çözmede gradyanların aktığını ve padding'in BatchNorm'a girmediğini doğruladı. Tam doğrulama tahminleri ağırlıklar yeniden yüklenerek birebir doğrulandı.

İlk doğrulama girişiminde eski pilotun ağırlığını ortak encoder nesnesine yüklemek önbellek sürüm denetimini tetikledi. Pilot ayrı bir model nesnesine yüklendi ve encoder tensörleri önbellek kaynağıyla birebir karşılaştırıldı. Bu düzeltmede tamamlanmış E04-A koşusu yeniden çalıştırılmadı.

## E04 · Bağlam ablasyonu

Her koşu, 133.309 uygun eğitim hedefinden 64.000 benzersiz hedef gördü (%48,01). E04 kollarının her biri 15.605 parametre ve 10.661 eğitilebilir parametre içerir.

| Seed | E04-A Macro-F1 | E04-B Macro-F1 | B − A |
| --- | ---: | ---: | ---: |
| 20261210 | 0,7064 | 0,7493 | +0,0429 |
| 20261211 | 0,7037 | 0,7478 | +0,0441 |
| 20261212 | 0,6953 | 0,7520 | +0,0567 |

| Kol | Macro-F1 | Accuracy | Balanced accuracy | Weighted-F1 | Cohen κ |
| --- | ---: | ---: | ---: | ---: | ---: |
| E04-A | 0,7018 ± 0,0058 | 0,8866 ± 0,0031 | 0,7010 ± 0,0077 | 0,8858 ± 0,0012 | 0,7690 ± 0,0022 |
| E04-B | 0,7497 ± 0,0021 | 0,9037 ± 0,0040 | 0,7485 ± 0,0113 | 0,9032 ± 0,0024 | 0,8042 ± 0,0066 |

Ortalama ± örneklem standart sapması üç seed üzerinden hesaplandı. Eşleştirilmiş Macro-F1 farkı +0,0479 ± 0,0076. Katılımcı başına aynı seed farkları ortalandığında 12/12 kişide pozitif fark görüldü. Katılımcı farklarının ortalaması +0,0435, medyanı +0,0446, aralığı +0,0045 ile +0,0631. Aynı doğrulama katılımcıları tekrar kullanıldığı ve seed sayısı üç olduğu için bu dağılımlar betimseldir.

Evre F1 ortalamalarında N1 0,3525 → 0,4470, REM 0,6233 → 0,7517. N3 0,7381 → 0,7335 ile küçük bir düşüş gösterdi. W 0,9727 → 0,9753, N2 0,8223 → 0,8410. Seed bazında precision, recall, F1 ve sınıf desteği [sınıf tablosunda](../experiments/cnn_lstm_stage06_1/classes.csv), ortalama ve sapmalar [sınıf özetinde](../experiments/cnn_lstm_stage06_1/class_summary.csv).

2.000 adımın ek optimizer süresi E04-A'da 7,93–8,84 sn, E04-B'de 8,19–10,82 sn. Ölçülen süreç tepe RSS yaklaşık 3,43–3,44 GiB; bu değer RAM önbelleğini ve belleğe eşlenen sayfaları içerir. Güncel E04 kolları aynı özellik hazırlığını paylaştı. Yeniden kullanılan pilotun kendi süre ve bellek kaydı ayrıdır.

## E05 ve E06 · Kısa pilotlar

150 adımlık benchmark her iki kolda da 400 adımlık ortak üst bütçeye izin verdi. Benchmark adımları bu 400 adıma dahildir. Her kol, 133.309 uygun hedeften 12.800 benzersiz hedef gördü (%9,60). Ölçülen bellek, süreç RSS örneklerinin tepesidir. Benchmark sütunundaki RSS başlangıç doğrulamasını da kapsar.

| Kol | 150 adım | Benchmark evresi tepe RSS | 400 adım | Pilot tepe RSS | Son doğrulama | Eğitilebilir / toplam |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| E05 | 7,22 sn | 1,73 GiB | 17,50 sn | 2,21 GiB | 13,41 sn | 13.373 / 15.605 |
| E06 | 10,42 sn | 1,76 GiB | 30,78 sn | 2,22 GiB | 19,37 sn | 15.605 / 15.605 |

| Kol | Başlangıç Macro-F1 | Son Macro-F1 | Accuracy | Balanced accuracy | Weighted-F1 | Cohen κ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| E05 | 0,7493 | 0,7357 | 0,9051 | 0,7214 | 0,9037 | 0,8077 |
| E06 | 0,0848 | 0,5024 | 0,8314 | 0,5506 | 0,8265 | 0,6720 |

E05'in başlangıç karışıklık matrisi kaynak E04-B ile birebir eşleşti. E05'te N1 F1 0,4396’dan 0,4639’a ve REM F1 0,7522’den 0,7758’e yükseldi. Buna karşılık N3 F1 0,7352’den 0,6197’ye düştü. N3→N2 hatası 549’dan 964’e çıktı. N1→W 453’ten 570’e yükseldi, N1→N2 945’ten 946’ya değişti. Doğrulama loss 0,2603’ten 0,2682’ye yükseldi ve 12 kişinin yalnız üçünde Macro-F1 arttı. Katılımcı başına ortalama fark −0,0170. Başlangıç ve son kontrol, bu bütçede E05 ağırlığını öne çıkarmıyor. Ara ölçüm yapılmadığı için en iyi adaptasyon adımı veya düşüşün başladığı nokta bilinmiyor.

E06'da doğrulama loss 1,6109’dan 0,4858’e düştü. Son N1, N3 ve REM F1 değerleri sırasıyla 0,1401, 0,1743 ve 0,5012. 400 adımda öğrenme gözlendi. CNN ön eğitimi olmayan mimarinin eş toplam hesapta nerede yakınsayacağı bu tek kısa pilotla ölçülmedi.

## Öneri ve sonraki deney

Kapsamlı eğitime **E04-B** ile devam etmeyi öneriyorum. Beş epoch, sabit CNN ve aynı eğitim bütçesi altında üç seed'in tamamında Macro-F1'ı artırdı. N1 ve REM kazanımları belirgin, ek optimizer maliyeti düşük. N3 düşüşü daha uzun doğrulama eğrisinde izlenmeli. E05'i mevcut ayarla ileri taşımak N3 ve toplu Macro-F1 kaybı nedeniyle öncelikli değil. E06'yı değerlendirmek için ön eğitim maliyetini de hesaba katan daha uzun bir eş hesap protokolü gerekir.

Başlangıç adayı dondurulmuş E02 CNN, beş epoch, batch 32, AdamW 0,001 ve norm kırpma 1,0. Sonraki onayla önce sabit 4.000 adım aralıklarında tam doğrulama, önceden tanımlı Macro-F1 seçimi ve N3 izlemesi uygulanabilir. E04-B seed 20261211 ve 20261212 checkpoint’lerinde optimizer ve RNG mevcut. Devam uygulaması, kayıtlı sıralamayı doğrulayıp 2.001. adımdan başlamalı ve ilk permütasyon bitince deterministik epoch karıştırmasına geçmeli. Seed 20261210'un yeniden kullanılan checkpoint’i optimizer içermediğinden birebir devam mümkün değildir. Çoklu seed karşılaştırmasında bu fark ya her kolda ortak optimizer yeniden başlatma politikasıyla giderilmeli ya da ayrı protokol olarak raporlanmalıdır. Bağımsız test kümesi birincil model ve karar kriterleri belirlenene kadar saklanır.

## Çıktılar

- [Konfigürasyon](../configs/cnn_lstm_stage06_1.json), [Notebook](../notebooks/06_1_cnn_lstm_kontrollu_karsilastirma.ipynb) ve [koşu metrikleri](../experiments/cnn_lstm_stage06_1/runs.csv).
- [Seed farkları](../experiments/cnn_lstm_stage06_1/paired_seeds.csv), [eşleştirilmiş katılımcı farkları](../experiments/cnn_lstm_stage06_1/paired_participants.csv) ve [adaptasyon katılımcı farkları](../experiments/cnn_lstm_stage06_1/adaptation_participants.csv).
- [Bağlam karşılaştırması](../experiments/cnn_lstm_stage06_1/figures/01_eslestirilmis_baglam.png), [karışıklık matrisleri](../experiments/cnn_lstm_stage06_1/figures/02_karisiklik_matrisleri.png) ve [sınıf F1 ve loss](../experiments/cnn_lstm_stage06_1/figures/03_sinif_ve_kayip.png). Ham matris sayıları koşu JSON dosyalarındadır.
- Yedi yeni checkpoint `models/stage06_1_*.pt` olarak saklandı. Sekizinci koşu doğrulanmış Aşama 06 pilot ağırlığına referans verir. Epoch başına tahminler ve çalışma günlükleri yereldedir.
