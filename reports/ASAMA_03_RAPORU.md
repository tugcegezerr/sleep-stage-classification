# Aşama 03 · Veri hazırlama ve katılımcı ayrımı

## Hazırlanan veri

306 EDF SHA-256 kontrolü hazırlık sırasında ve sonrasında geçti. Tek bellek eşlemeli depo, doğal 100 Hz ve EDF doğrusal kalibrasyonuyla µV cinsinden Fpz–Cz ve Pz–Oz sinyalini içeriyor. Fiziksel eksen sırası epoch × kanal × örnek, [416424, 2, 3000], float32. Kaynak EDF blok süresi değişebildiğinden 30 saniyelik pencereler doğal örnek konumları üzerinden, blok sınırından bağımsız okunuyor. Sinyal boşluğu veya geçersiz metadata kaydı atlanarak zaman çizgisi sıkıştırılmadı.

Toplam 416.424 tam epoch. Kalite öncesi 414,961, sonrası 414,961 geçerli epoch. ±30 dk maskesinde kalite öncesi 195,469, sonrası 195,469 epoch. Kalite öncesi sınıf sayıları Aşama 02.1 ile eşleşti. SC4362 dahil PSG sınırı dışındaki anotasyonlar kullanılmadı. M ve ? hedefi -1, zaman konumu ve ham anotasyon adı metadata’da. Sayısal EDF sınır temasları kalite bayrağı, EEG’de toplam 167.912 temas. EOG kaynak EDF’de kalıyor. Mutlak zaman EDF’nin yerel saatidir, saat dilimi çıkarılmadı.

Kalıcı yazılım filtresi uygulanmadı. 100 Hz kayıtta 50 Hz Nyquist sınırı. Aşama 02’de değerlendirilen yaklaşık 0,3–35 Hz filtre ancak geliştirme verisinde gürültü gerekçesi görülürse ayrı deney adayı, nedensel sunumda geçiş ve gecikme doğrulaması gerekir. Şebeke bileşeni için önce spektrum incelenir. Depo tek kalibre kopya içeriyor, standardizasyon okuma sırasında uygulanıyor.

## EEG kalite kapısı

Kalite kontrolü, ayrım ve parametreler kesinleştirilmeden tamamlandı. İlk ayrım ve momentler geçici hesaplandı. Kesin kalite maskesi oluşturulunca mevcut kişi rolleri korundu. Aynı eğitim indekslerinde sinyal momentleri yeniden kullanıldı, değişen indekslerde yeniden hesaplandı ve tüm ağırlıklar kesin sayıma göre üretildi. Sonradan bağımsız moment doğrulaması yapıldı. Kalite kapısı Fpz–Cz ve Pz–Oz için uygulandı.

- Kesin ret gerekçeleri: eksik veya başlık sınırı dışı sinyal, NaN/Inf, bir EEG kanalında tam 30 saniye sabit sinyal ve aynı PSG ya da iki kanallı EEG'nin byte düzeyinde kopyası. Sabit ve eksik sinyal güvenilir zaman örüntüsü içermez. Kopya varsa ilk kayıt korunur. Sinyal depodan silinmez ve eksik değer doldurulmaz.
- Aykırı genlik (>150 µV mutlak), bir örnekten sonraki örneğe ani adım (>75 µV), düşük aralık (≤1 µV) ve dijital uç değere temas keşif bayraklarıdır. Bu eşikler otomatik dışlama veya doğrulanmış artefakt tanısı için kullanılmadı. Test performansı kullanılmadı.
- Eksik/başlık dışı 0, sonlu olmayan 0, sabit 0, tekrar kayıt epoch'u 0. Toplam sinyal reddi 0, önceden geçerli iken elenen 0.

- EEG Fpz-Cz — NaN 0, Inf 0, 30 sn sabit 0, düşük aralık 0, yüksek genlik 45094, ani adım 163065, EDF sınır teması 12100 epoch.
- EEG Pz-Oz — NaN 0, Inf 0, 30 sn sabit 0, düşük aralık 0, yüksek genlik 5332, ani adım 96631, EDF sınır teması 1201 epoch.

[Önce/sonra sınıf sayıları](data_preparation/quality_before_after.csv) · [EEG bayrakları](data_preparation/eeg_quality_flags.csv) · [Kesin ret gerekçeleri](data_preparation/eeg_quality_exclusions.csv) · [Önce/sonra grafiği](data_preparation/figures/07_kalite_oncesi_sonrasi.png)

## Ayrım ve sınıf dağılımı

Tohum 20261210. Önceki EDA’dan yaş grubu, sınıf adedi, sınıfın kişide bulunması ve gece adedi ile 6.000 aday grup permütasyonu arasından normalize sapması en düşük kapsayıcı ayrım seçildi. Model ya da performans metriği kullanılmadı. Kişi listeleri [pilot](../data/splits/pilot_subjects.json) ve [nihai](../data/splits/final_subjects.json) JSON dosyalarında.

- pilot / train — 16 kişi, 31 gece, yaş 25–34, medyan 28.
- pilot / validation — 4 kişi, 8 gece, yaş 25–30, medyan 27.
- final / train — 54 kişi, 105 gece, yaş 25–97, medyan 53.
- final / validation — 12 kişi, 24 gece, yaş 50–89, medyan 66.5.
- final / test — 12 kişi, 24 gece, yaş 51–101, medyan 66.5.

- pilot / train / full — 84,991 bölüm. W 57,708, N1 2,267, N2 14,213, N3 4,605, REM 6,198.
- pilot / train / wake30 — 34,041 bölüm. W 6,758, N1 2,267, N2 14,213, N3 4,605, REM 6,198.
- pilot / validation / full — 21,423 bölüm. W 14,683, N1 537, N2 3,586, N3 1,098, REM 1,519.
- final / train / full — 284,502 bölüm. W 196,080, N1 14,390, N2 47,212, N3 9,132, REM 17,688.
- final / train / wake30 — 133,309 bölüm. W 44,887, N1 14,390, N2 47,212, N3 9,132, REM 17,688.
- final / validation / full — 65,082 bölüm. W 44,749, N1 3,600, N2 11,054, N3 1,927, REM 3,752.
- final / test / full — 65,377 bölüm. W 44,604, N1 3,532, N2 10,866, N3 1,980, REM 4,395.

## Veri sızıntısı ve yükleyici

- Nihai roller arasında ve pilot eğitim/doğrulama arasında kişi kesişimi sıfır. İlk 20 kişinin tamamı nihai eğitimde. Nihai test ve doğrulama eklenen 58 kişiden.
- Dört istatistik seti bağımsız yeniden hesaplandı. Her kombinasyonda yalnız ilgili eğitim satırları kullanıldı. Satır dizisi SHA-256 parmak izi, eğitim kişi listesi, popülasyon ortalama/sapma ve N/(5·n_c) ağırlıkları [konfigürasyonda](../configs/stage03_training_statistics.json). Doğrulama ve testte iki senaryonun hedef satırları aynı tam kapsamdadır. Model test metriği üretilmedi.
- Yükleyici tek veya iki kanal için (N,3000,C), etiket için (N,), dizide (N,L,3000,C) döndürür. Eğitim dizileri kişi/gece ve seçilebilir ardışık epoch sınırlarını korur, kesilmelerde sol bağlam maskesi kullanır. Çıkarım bağlamı EEG zaman çizgisi ve sinyal kalitesiyle belirlenir. M/? referans maskesi yalnız hedef seçimine uygulanır, aradaki fiziksel EEG sırası sıkıştırılmaz. Canlı PSG ön ucu hipnogram açmadan EDF kalibrasyonu ve epoch bloklarını verir.
- [Sızıntı ve kaynak denetimi](data_preparation/leakage_and_resources.json), [sınıf dağılımı](data_preparation/class_distribution.csv), [kalite](data_preparation/signal_quality.csv), [hazırlık](data_preparation/preparation.json), [grafikler](data_preparation/figures/).

## Ölçülen kaynak kullanımı

- Sinyal 9,994,176,128 bayt, metadata 62,316,934 bayt. Denetim sonrası disk boşluğu 185.05 GB.
- Hazırlık 135.0 sn. Gece sonlarında örneklenen en yüksek RSS 9.56 GiB, bellek eşleme sayfaları dahil. Denetim sonu süreç RSS 6.77 GiB.
- Sıcak önbellekte ardışık 64×32 iki kanallı batch, ortalama 0.78 ms/batch ve 41148 epoch/sn. Bu bir veri yükleme ölçümüdür, eğitim veya soğuk disk ölçümü değildir.

[Notebook](../notebooks/03_data_preparation.ipynb) · [Doğrulama günlüğü](../logs/stage03_verification.txt)
