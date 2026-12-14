# Aşama 06.7-B — Focal Loss deney planı ve kısa teknik deneme

**Teknik kontroller geçti. Tam eğitim beklemede.** Bu deneme kayıp hesabını ve eğitim hattını sınadı. Focal Loss’un sınıflandırma başarısı hakkında karar verilmedi. Bağımsız test yapılmadı.

## Başlangıç ve eşleştirme

Yerel HEAD `987646e8bec02528aec94abea081294ceeeeb8a3`. [06.7-A raporu](ASAMA_06_7A_RAPORU.md), [aday kaydı](../experiments/cnn_lstm_stage06_7a/candidate.json), [06.6 checkpoint dizini](../experiments/cnn_lstm_stage06_6/checkpoints.json) ve gerçek dosyalar karşılaştırıldı. JSON özetlerinde proje yordamı CRLF’yi LF’ye çevirir. İlk kontrolde ham JSON özetiyle oluşan fark yeni config’te düzeltildi. Ağırlıkların SHA-256 değerleri ham baytlar üzerinden doğrulandı.

| Seed | Geçmiş epoch | Doğrulama Macro-F1 | Kaynak ve SHA-256 |
| --- | ---: | ---: | --- |
| 20261210 | 5 | 0,770859 | [experiments/cnn_lstm_stage06_6/E06_c5_s20261210/best.pt](../experiments/cnn_lstm_stage06_6/E06_c5_s20261210/best.pt) · `418ca942a51dcf48064e6b2bf07ff67e3c6140df54689c031f062319fcff82cb` |
| 20261211 | 8 | 0,770181 | [experiments/cnn_lstm_stage06_6/E06_c5_s20261211/best.pt](../experiments/cnn_lstm_stage06_6/E06_c5_s20261211/best.pt) · `84e3d13a453bf690b07ad920badde267eec0070d6b525016c26ea607dcb42842` |
| 20261212 | 6 | 0,776845 | [experiments/cnn_lstm_stage06_6/E06_c5_s20261212/best.pt](../experiments/cnn_lstm_stage06_6/E06_c5_s20261212/best.pt) · `858ec738f879da77a0d5caf7a1cf895e60a8e3ee5b163bd642eb9dbbf5c59be4` |

Başlangıç ortalaması **0,772628 ± 0,003668** (örneklem SS). 20261212 için 06.6 c5 ilk ek epoch’ta 0,774325’ten 0,776845’e yükseldi. İki kol da bu güncel ağırlığı kullandı. 06.7-A Weighted CE ağırlıkları yüklenmedi.

## Sabit protokol ve tek değişken

[06.7-A ayarları](../configs/cnn_lstm_stage06_7a.json), devralınan [06.6 ayarları](../configs/cnn_lstm_stage06_6.json) ve altı kayıtlı koşunun config dosyalarıyla kontrol edildi. [06.7-B config](../configs/cnn_lstm_stage06_7b.json) ve [eğitim kodu](../src/training/train_cnn_lstm_stage06_7b.py) bu ayarları kullanır.

- E06 CNN–LSTM, Fpz–Cz, 5 × 30 sn nedensel bağlam, LSTM 32, dropout 0,15 ve 15.605 eğitilebilir parametre. CPU 4 iş parçacığı. Batch eğitimde 32, doğrulamada en fazla 48.
- Her koşuda boş durumlu AdamW, sabit LR 0,001, weight decay 0,0001, beta (0,9 ve 0,999), epsilon 1e−8 ve gradyan norm sınırı 1. Scheduler, sınıf ağırlıkları ve ağırlıklı örnekleme kapalı. Her yeni epoch için NumPy permütasyon anahtarı [seed, 607, sıfır tabanlı ek epoch]. Torch RNG seed başına iki kolda aynı.
- CE kontrolünde ağırlıksız çapraz entropi. Focal kolunda gerçek sınıfın softmax olasılığı p_t için örnek kaybı `−α × (1 − p_t)^γ × log(p_t)`. γ = 2, beş sınıfın her biri için α = 1. Batch kaybı örneklerin aritmetik ortalaması. Kod log-softmax ve sayısal kararlılık için `−expm1(log p_t)` kullanır. Doğrulama kaybı her iki kolda ağırlıksız CE toplamının hedef sayısına bölümüdür.

## Veri denetimi

Sabit 54 eğitim, 12 doğrulama, 12 test katılımcısı toplam 78 farklı kimlik verdi. Üç ikili kesişim de boş. Test için yalnız kimlik ve ayrım bilgisi okundu. Test satırları etiket okumasından önce atlandı. EEG salt okunur NumPy mmap ile yalnız ihtiyaç duyulan satırlarda batch bazında kullanıldı.

E02 Wake kırpmasıyla 133.309 eğitim hedefi (105 gece), kırpmasız 65.082 doğrulama hedefi (24 gece). Yalnız eğitimden 399.927.000 örnekle yeniden hesaplanan Fpz–Cz ortalaması 0,0366859763 µV, standart sapması 21,3435356289 µV. Kayıtlı ölçekle mutlak ve göreli tolerans 1e−10 içinde eşleşti. Tüm hedeflerde kişi, gece, ardışıklık, geçmişe erişim ve dolgu maskeleri kontrol edildi. Beş bölümden kısa bağlam sayısı eğitimde 911, doğrulamada 96.

## Teknik deneme sonuçları

Her seed ve kol için başlangıçta 65.082 tahmin 06.6 kaydıyla birebir eşleşti. Aynı seed’in model, RNG, beş permütasyon, başlangıç tahminleri ve ilk güncelleme öncesi eğitim logits özetleri aynı. Bir kontrol adımı ve 32 zamanlanan adım sonrası 1.200 doğrulama hedefi kullanıldı. Aşağıdaki son sütun yalnız teknik kontroldür.

| Seed | Kol | İlk eğitim kaybı | Kırpma öncesi norm | En büyük mutlak parametre değişimi | ms/adım | Başlangıç doğrulaması (sn) | Kısa doğrulama CE |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 20261210 | CE | 0,301261 | 2,056926 | 0,001000166 | 82,71 | 12,47 | 0,047160 |
| 20261211 | CE | 0,273331 | 0,794216 | 0,001000166 | 126,42 | 8,37 | 0,041362 |
| 20261212 | CE | 0,455372 | 1,366389 | 0,001000166 | 83,57 | 10,13 | 0,055820 |
| 20261210 | Focal | 0,154927 | 2,034711 | 0,001000166 | 56,97 | 8,27 | 0,053164 |
| 20261211 | Focal | 0,153086 | 0,744677 | 0,001000166 | 48,63 | 8,59 | 0,049972 |
| 20261212 | Focal | 0,313103 | 1,325318 | 0,001000166 | 61,34 | 8,24 | 0,059140 |

Tüm kayıplar ve gradyan normları sonlu. Her koşuda optimizer sayaçları 33’e ulaştı. γ = 0 ve α = 1 için CE’ye göre en büyük mutlak kayıp farkı 5,96 × 10⁻⁸, logit gradyan farkı 0. 20261210 ilk batch’inde tüm parametre gradyanlarının en büyük farkı da 0. Mutlak ve göreli tolerans 10⁻⁶. γ = 2 için aynı batch’te PyTorch 0,1549271792 ve bağımsız NumPy float64 softmax hesabı 0,1549271892 verdi. Üç seed’de en büyük mutlak fark 1,54 × 10⁻⁸’den küçük.

[Beş regresyon testi](../tests/test_stage_06_7b.py) 13,258 sn’de geçti. 20261210 için her iki kolda 61 eğitim ve 48 doğrulama hedefli geçici deneme üçüncü adımda kesildi. Bir epoch ve sonraki epoch’un ilk batch’i tamamlanmıştı. Aynı üç adımın bağımsız tekrarında model, optimizer ve RNG birebir eşleşti. Devam sonrası dördüncü adımda kesintisiz koşuyla durum, ilerleme ve seçilen tahminler aynıydı. Best ek epoch 0, last ek epoch 2 idi. Resume son ağırlıkla birebir eşleşti. Veri sızıntısı, kayıp veya checkpoint tutarsızlığı saptanmadı.

## Maliyet ve tam deney planı

| Ayrı CPU süreci | Ölçülen süre (sn) | Tepe çalışma kümesi (GiB) |
| --- | ---: | ---: |
| [ce](../experiments/cnn_lstm_stage06_7b/smoke/ce_20261213_114517_004185.json) | 44,79 | 1,664 |
| [focal](../experiments/cnn_lstm_stage06_7b/smoke/focal_20261213_114556_506227.json) | 34,08 | 1,645 |

İki deneme süreci toplam 78,87 sn sürdü. Süreler modül yüklemeleri ve ayrı regresyon testleri hariçtir. Altı koşu için tahmin, her seed ve kolda n × 4.166 × ölçülen adım süresi ile (n + 3) × tam doğrulama süresinin toplamıdır. Başlangıç, her epoch ve son iki checkpoint’in yeniden değerlendirmesi dahildir. Tümü 3 epoch sürerse yaklaşık 1 saat 41 dakika, 5 epoch sürerse 2 saat 47 dakika. Süreç açılışı, veri kontrolleri, kayıt ve ayrı denetimler ek süre getirir. Kısa ölçümde adım süreleri 48,63–126,42 ms arasında değiştiği için bu bir bütçe tahminidir.

| Sıra | Seed | Kollar (ardışık) | Geçmiş epoch | Her kola yeni epoch üst sınırı |
| --- | --- | --- | ---: | ---: |
| 1–2 | 20261210 | CE → Focal | 5 | 5 |
| 3–4 | 20261211 | CE → Focal | 8 | 5 |
| 5–6 | 20261212 | CE → Focal | 6 | 5 |

Başlangıç ek epoch 0 olarak seçime girer. Her yeni epoch sonunda tam doğrulama yapılır. Yalnız doğrulama Macro-F1 kesin artarsa best değişir. Eşitlikte erken ağırlık korunur. Üç ardışık artışsız epoch’ta durulur. Her 250 adımda ve epoch sınırlarında devam durumu kaydedilir. Her koşu için ayrı 06.7-B klasörü kullanılır.

Tam raporda başlangıç, en iyi yeni epoch ve başlangıç dahil seçilen checkpoint ayrı gösterilecek. Her biri için accuracy, balanced accuracy, Macro-F1, weighted F1, Cohen κ, CE, sınıf desteği, precision, recall ve F1, karışıklık matrisi ve katılımcı bazlı sonuçlar verilecek. N1→W, N1→N2 ve ters yönler ile N3 ve REM değişimleri incelenecek. Üç seed ortalaması, örneklem SS (n−1), aynı seed ve katılımcıda Focal − CE farkları ve ortak epoch karşılaştırmaları sunulacak. Eğitim ve doğrulama süresi, toplam duvar süresi, adım sayısı ve süresi, tepe bellek ve parametre sayısı kaydedilecek.

**Durma noktası** — Altı tam koşu başlatılmadı. Aşama 07 ve bağımsız test beklemede.
