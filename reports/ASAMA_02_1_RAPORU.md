# Aşama 02.1 · Sleep Cassette genişlemesi

## Kapsam ve doğrulama

Resmî RECORDS listesinden yalnız Sleep Cassette alındı. 228 yeni EDF, toplam 78 kişi, 153 gece ve 306 EDF. Tüm eşler SHA-256 ile doğrulandı. Ham veri 7,596,565,380 bayt (7.597 GB), 3470.20 saat. İndirme öncesi C: boş alanı yaklaşık 197,26 GB. Önceki 78 dosya önbellekten doğrulandı. Resmî kayıp geceler SC413 gece 2, SC436 gece 1 ve SC452 gece 1. [PhysioNet](https://www.physionet.org/content/sleep-edfx/1.0.0/) · [RECORDS](https://physionet.org/content/sleep-edfx/1.0.0/RECORDS) · [SHA-256](https://physionet.org/files/sleep-edfx/1.0.0/SHA256SUMS.txt)

SHA-256 eşleşen 39 SC39 gecesi için Aşama 01’in kayıt, anotasyon, kanal ve sınıf sonuçları kullanıldı. Yeni 114 gece mevcut epoch, kalibrasyon, geçerlilik ve kırpma kurallarıyla tarandı. Aşama 02 dijital temas serileri ilk 39 gece için kullanıldı. Yeni geceler aynı algoritmayla tarandı. Geniş kapsamın CSV, JSON ve grafikleri [EDA dizininde](eda/full_sleep_cassette/).

## Ölçülen farklar

- Yaş 25–34 (medyan 28) → 25–101 (medyan 57). Yaş kaydı 78/78. Cinsiyet kaynak kodu 1/2, sırasıyla 41/37 kişi. Kayıp kod 0.
- 416,424 tam bölüm, 414,961 geçerli ve 1,463 eğitim/ölçüm dışı bölüm. N1 kapsamı 20/20 → 78/78, kişi başına N1 31–886 (medyan 242). Beş evrenin kişi desteği W 78/78, N1 78/78, N2 78/78, N3 72/78, REM 78/78.
- ±30 dk senaryosu 219,492 Wake bölümü çıkarıyor. Toplam 195,469 geçerli bölüm kalıyor. Tam ve kırpılmış oran 21.89:1 → 5.30:1. İlk 20 kişinin oranları 25.82:1 → 6.35:1.
- Daha geniş yaş ve N1 kapsamı, kişi dışı genelleme değerlendirmesini güçlendirir. Evde tarihsel ölçüm, tek kaynak, etiket standardı ve cihaz özellikleri dış geçerliği sınırlar. Geçerli epoch hacmi 3.90 kat.

### Orijinal

- Movement time — SC39 61 → tam SC 128 (%0.03)
- Sleep stage 1 — SC39 2,804 → tam SC 21,522 (%5.17)
- Sleep stage 2 — SC39 17,799 → tam SC 69,132 (%16.60)
- Sleep stage 3 — SC39 3,370 → tam SC 8,793 (%2.11)
- Sleep stage 4 — SC39 2,333 → tam SC 4,246 (%1.02)
- Sleep stage ? — SC39 905 → tam SC 1,335 (%0.32)
- Sleep stage R — SC39 7,717 → tam SC 25,835 (%6.20)
- Sleep stage W — SC39 72,391 → tam SC 285,433 (%68.54)

### Beş sınıf

- N1 — SC39 2,804 → tam SC 21,522 (%5.19)
- N2 — SC39 17,799 → tam SC 69,132 (%16.66)
- N3 — SC39 5,703 → tam SC 13,039 (%3.14)
- REM — SC39 7,717 → tam SC 25,835 (%6.23)
- W — SC39 72,391 → tam SC 285,433 (%68.79)

### Beş sınıf + 30 dk

- N1 — SC39 2,804 → tam SC 21,522 (%11.01)
- N2 — SC39 17,799 → tam SC 69,132 (%35.37)
- N3 — SC39 5,703 → tam SC 13,039 (%6.67)
- REM — SC39 7,717 → tam SC 25,835 (%13.22)
- W — SC39 8,284 → tam SC 65,941 (%33.73)

## Kanal ve kalite

- EEG Fpz-Cz — 100 Hz, 153 gece.
- EEG Pz-Oz — 100 Hz, 153 gece.
- EMG submental — 1 Hz, 153 gece.
- EOG horizontal — 100 Hz, 153 gece.
- Event marker — 1 Hz, 153 gece.
- Resp oro-nasal — 1 Hz, 153 gece.
- Temp rectal — 1 Hz, 153 gece.

- EEG Fpz-Cz: 104 gece, 133,917 örnek (%0.01072), en uzun 0.67 sn. Eklenen gecelerin temas sayısı 110,585.
- EEG Pz-Oz: 64 gece, 33,995 örnek (%0.00272), en uzun 0.80 sn. Eklenen gecelerin temas sayısı 26,927.
- EMG submental: 0 gece, 0 örnek (%0.00000), en uzun 0.00 sn. Eklenen gecelerin temas sayısı 0.
- EOG horizontal: 1 gece, 1 örnek (%0.00000), en uzun 0.01 sn. Eklenen gecelerin temas sayısı 1.
- Event marker: 0 gece, 0 örnek (%0.00000), en uzun 0.00 sn. Eklenen gecelerin temas sayısı 0.
- Resp oro-nasal: 1 gece, 47 örnek (%0.00038), en uzun 21.00 sn. Eklenen gecelerin temas sayısı 47.
- Temp rectal: 1 gece, 11 örnek (%0.00009), en uzun 5.00 sn. Eklenen gecelerin temas sayısı 11.

Dijital sınır teması artefakt kanıtı olarak tek başına kullanılmaz. Rektal sıcaklık keşif eşiği 30–45 °C dışında 11/39 → 102/153 gece. Başlık sınırı dışı/sonlu olmayan örnek 0, etkilenen epoch 0, sabit kayıt-kanal 0. Etiket başlangıç farkı 0 gece, iç boşluk 0 sn, örtüşme 0 sn. Birden fazla anotasyona dokunan epoch 0; kısmi son süre 0 sn; grid anomalisi 0; bilinmeyen anotasyon 0. PSG dışında 150 gece ve 201.80 saat anotasyon, bunun 15120 saniyesi beş hedef evreden biri. Kayıt dışı zaman epoch paydasına girmez. Beş hedef evreden kayıt dışı kalan zamanın tamamı SC4362’nin PSG sonrasına uzanan 15.120 saniyelik Wake anotasyonudur.

## Onaya sunulan deney düzeni

SC39’daki kişiler yalnız pilot geliştirme ve geniş veri eğitim/doğrulama rollerine aday. Bağımsız nihai test, yalnız eklenen 58 kişi arasından önceden mühürlenecek ve eğitim, özellik öğrenme, model seçimi ile eşik ayarına girmeyecek. İki gecesi olan kişi tek grupta tutulur. Yaş, sınıf desteği ve gece yükü grup bazında denetlenir. Bu aşamada kişi kimliği ataması yapılmadı.

1. Pilot tek EEG 1D-CNN ile throughput, RAM, sınıf metriği ve zaman bütçesini ölç. Küçük, kişi ayrımlı pilot yalnız geliştirme amaçlıdır.
2. Geniş geliştirme kapsamında aynı kişi validasyonunda tam 1D-CNN, yalnız eğitimde ±30 dk kırpma ve yalnız eğitimde Class Weight karşılaştırılır. Wake korunur. Kırpma ve ağırlığı çapraz çoğaltma düşük öncelikli.
3. En fazla iki finalist için, aynı kanal/bütçe ile 1D-CNN ve kısa nedensel CNN–LSTM kıyasla. Birincil metrik makro F1, Wake/N1 F1 ve kişi varyasyonu ayrıca. Ortak test tam geçerli kapsam. Uzman etiketli kırpılmış kıyas ikincil ve isteğe bağlı.
4. Dört dış kat gerekirse yalnız geliştirme havuzunda iki sabit aday ile uygula. Mühürlü bağımsız test bir kez kullanılır. CPU bütçesi sınırlıysa sabit grup validasyonunda adayları daralt ve bağımsız testi tek sefer uygula. Onaydan önce hiçbir kat veya test kişisi seçilmedi.

## Kaynak bütçesi

Tek EEG tüm geçerli float32 tensör 4.98 GB, iki EEG 9.96 GB, üç 100 Hz kanal 14.94 GB. Ham arşiv 7.60 GB. Öneri gece bazlı akış ve batch 32–64 ile ara kopyaları sınırlamak. CPU i5-1235U ve 23,7 GiB RAM. Tensör sayısı üst düzey giriş hesabıdır, aktivasyonlar ve bellekteki kopyalar dahil değildir. Ölçülmemiş örnek bütçe: tüm kohortun yaklaşık %65’i (269,725 bölüm), 100–500 bölüm/sn, 5–10 tur ve 16 koşuda 12.0–119.9 saat. Dört kat × iki finalistle bu koşu sayısı 8’e iner, gerçek geliştirme havuzu daha küçük olur. CNN–LSTM bağlam maliyeti ayrıca ölçülür.

[Karşılaştırma CSV](eda/full_sleep_cassette/subset_comparison.csv) · [Onaysız taslak](../configs/experiment_plan.json) · [Doğrulama](../logs/stage02_1_verification.txt)
