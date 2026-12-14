# Aşama 05 · Geniş veriyle 1D-CNN

## Protokol

Aşama 03 sabit nihai ayrımı, 54 eğitim ve 12 doğrulama kişisi, ortak 65.082 geçerli doğrulama epoch'u. Ayrı 12 test kişisinin sinyal örnekleri modele verilmedi. Aşama 04'ün 6.245 parametreli Fpz–Cz modeli, seed 20261210, batch 32, dört CPU iş parçacığı ve AdamW (lr 0,001, weight decay 0,0001) kullanıldı. Her koşu aynı sıfırdan ilklendirme parmak iziyle başladı.

E01 tam eğitim ve ağırlıksız çapraz entropi. E02 yalnız eğitimde mevcut Wake kırpma maskesi ve kırpılmış eğitim normalizasyonu. E03 tam kayıt ve eğitimden öğrenilen sınıf ağırlıklı çapraz entropi. Doğrulama kaybı tüm koşularda aynı ağırlıksız tanımla ölçüldü. E03 eğitim kaybının ağırlıklı tanımı ayrı yorumlanır. Kırpma ile standardizasyon ortak senaryo tanımının parçasıdır; bu deney ikisinin etkisini birbirinden ayırmaz.

Aşama 04 CPU ölçümünden 10 ortak epoch yaklaşık 80 dakika tahmin edildiği için başlangıç bütçesi 3 epoch seçildi. Patience 3 ve en iyi doğrulama Macro-F1 saklandı; 3 epoch sınırı içinde patience tetiklenmesi mümkün değildi. Kırpılmış koşu epoch başına daha az optimizer güncellemesi aldı. Dönem, adım ve duvar süresi ayrı ölçüldü.

## Ortak doğrulama

Eğitim çoğunluğu W. Referans accuracy 0.6876, Macro-F1 0.1630, weighted-F1 0.5603, balanced accuracy 0.2000, kappa 0.0000.

- E01 — en iyi epoch 2/3, accuracy 0.8934, Macro-F1 0.6960, weighted-F1 0.8871, balanced accuracy 0.6931, kappa 0.7807, N1 recall 0.2394, N1 F1 0.2994, 26,673 güncelleme (8,891/epoch), 9.48 dk, tepe RSS 5.68 GiB.
- E02 — en iyi epoch 3/3, accuracy 0.8924, Macro-F1 0.7053, weighted-F1 0.8894, balanced accuracy 0.6914, kappa 0.7786, N1 recall 0.3236, N1 F1 0.3582, 12,498 güncelleme (4,166/epoch), 4.77 dk, tepe RSS 3.42 GiB.
- E03 — en iyi epoch 3/3, accuracy 0.8235, Macro-F1 0.6839, weighted-F1 0.8524, balanced accuracy 0.7493, kappa 0.6764, N1 recall 0.6642, N1 F1 0.3434, 26,673 güncelleme (8,891/epoch), 33.80 dk, tepe RSS 5.69 GiB.

E03 epoch 2 duvar süresi 1592 sn ölçüldü. Bu koşunun epoch medyanı 229 sn. Uzayan süre ölçülen toplama dahil ve yöntemler arasında saf hesaplama maliyeti karşılaştırması için uygun değil.

- E02 eksi E01 F1 farkı — W -0.0025, N1 +0.0588, N2 +0.0076, N3 -0.0167, REM -0.0007. N1 recall farkı +0.0842.
- E03 eksi E01 F1 farkı — W -0.0408, N1 +0.0440, N2 -0.0492, N3 -0.0046, REM -0.0099. N1 recall farkı +0.4247.

- E01: kişi Macro-F1 min/medyan/maks 0.510/0.662/0.746.
- E02: kişi Macro-F1 min/medyan/maks 0.507/0.649/0.754.
- E03: kişi Macro-F1 min/medyan/maks 0.482/0.678/0.742.

Bütün sınıfların precision, recall, F1 ve destek sayıları [CSV](../experiments/cnn_stage05/class_metrics.csv); karışıklık matrisleri koşu JSON'ları ve grafiklerde. Aşama 04 pilot doğrulama yaşı 25–30, Aşama 05 doğrulaması 50–89. Kohort farkı nedeniyle skorlar yöntem etkisi olarak doğrudan karşılaştırılamaz.

## EEG kalite bayrakları

Fpz–Cz üzerindeki Aşama 03 dijital temas, yüksek genlik, ani adım ve düşük aralık bayraklarından herhangi biri pozitifse epoch bayraklı gruptadır. Her iki grup tüm modeller için sabittir. Bu gözlemsel kırılım evre ve kişi bileşimi farklılıklarından etkilenir ve bir artefakt politikası seçmek için kullanılmadı.

- E01 / flagged: 25,017 epoch, Macro-F1 0.6092, accuracy 0.9802, N1 destek 268, N1 recall 0.1679.
- E01 / unflagged: 40,065 epoch, Macro-F1 0.6958, accuracy 0.8392, N1 destek 3,332, N1 recall 0.2452.
- E02 / flagged: 25,017 epoch, Macro-F1 0.6171, accuracy 0.9781, N1 destek 268, N1 recall 0.2351.
- E02 / unflagged: 40,065 epoch, Macro-F1 0.7053, accuracy 0.8389, N1 destek 3,332, N1 recall 0.3307.
- E03 / flagged: 25,017 epoch, Macro-F1 0.6008, accuracy 0.9553, N1 destek 268, N1 recall 0.7687.
- E03 / unflagged: 40,065 epoch, Macro-F1 0.6759, accuracy 0.7411, N1 destek 3,332, N1 recall 0.6558.

## Model seçimi ve doğrulama

Birincil ölçüte göre **E02** ve ikinci aday **E01** CNN–LSTM karşılaştırması için en fazla iki finalist. Doğrulama Macro-F1 farkı 0.0093. Tek koşu, ortak model seçimi kümesi ve eşit epoch bütçesinde farklı adım sayıları nedeniyle kesin üstünlük çıkarımı yapılmaz. Sonuçlar yakınsa ek tohumlar ve eşit adım duyarlılık ölçümü ayrı aşamada değerlendirilebilir. N1 kazanımı Wake ve N3 kaybıyla, süre kazanımı ise daha az optimizer adımıyla birlikte değerlendirilmeli.

Ortak doğrulama satır parmak izi, eğitim rolü, standardizasyon ve E03 ağırlık kaynakları doğrulandı. Ağırlıklar yeniden yüklenip en iyi epoch Macro-F1'ı aynı doğrulamada yeniden üretildi. [Karşılaştırma CSV](../experiments/cnn_stage05/comparison.csv) · [Grafikler](../experiments/cnn_stage05/figures/) · [Notebook](../notebooks/05_cnn_experiments.ipynb) · [Doğrulama](../logs/stage05_verification.txt)

## Geliştirme verisinde ani adım incelemesi

Yalnız 54 eğitim ve 12 doğrulama kişisinin geçerli epoch'ları. Ani adım, aynı epoch içerisinde ardışık iki doğal kalibre örnek arasındaki mutlak farktır. Her kanalın 75 µV bayrağı ham eşik hesabıyla bire bir yeniden üretildi. Epoch sınırını geçen farklar dahil edilmedi.

- Fpz–Cz, train: 111,390/284,502 epoch (%39.15); tüm ardışık adımların %1.394’ü >75 µV. Epoch maksimumu medyanı 56.5 µV, p95 200.5 µV. Bayraklıların %13.7’inde tek aşım ve %13.9’inde maksimum 75–85 µV.
- Fpz–Cz, validation: 24,766/65,082 epoch (%38.05); tüm ardışık adımların %0.922’ü >75 µV. Epoch maksimumu medyanı 56.2 µV, p95 203.8 µV. Bayraklıların %13.5’inde tek aşım ve %14.4’inde maksimum 75–85 µV.
- Pz–Oz, train: 67,481/284,502 epoch (%23.72); tüm ardışık adımların %0.213’ü >75 µV. Epoch maksimumu medyanı 31.7 µV, p95 126.8 µV. Bayraklıların %20.5’inde tek aşım ve %20.0’inde maksimum 75–85 µV.
- Pz–Oz, validation: 14,388/65,082 epoch (%22.11); tüm ardışık adımların %0.563’ü >75 µV. Epoch maksimumu medyanı 32.5 µV, p95 126.7 µV. Bayraklıların %18.6’inde tek aşım ve %18.0’inde maksimum 75–85 µV.

Tek bir aşım tüm 30 saniyelik bölümü işaretleyebildiğinden, yüksek epoch oranı doğrudan artefakt oranı olarak okunamaz. Fpz–Cz ve Pz–Oz oranlarının farklı olması, eşik duyarlılığının montaja göre değiştiğini gösterir. Bu çalışma için uzman artefakt etiketleri bulunmadığından 75 µV’nin özgüllüğü veya klinik uygunluğu belirlenemez. Eşiği kesin eleme kuralı olarak kullanmak aşırı dışlama riski taşır. Eşik ve filtreleme değişmedi, veri çıkarılmadı.

[Adım dağılımı](../experiments/cnn_stage05/abrupt_step_distribution.csv) · [Evre ve kişi oranları](../experiments/cnn_stage05/abrupt_step_rates.csv) · [Gerçek EEG karşılaştırması](../experiments/cnn_stage05/figures/11_ani_adim_gercek_eeg.png)

## Yaşa göre doğrulama

Aşama 03 yaş dilimleri ve en az 3 kişi ölçütü kullanıldı. Kişi Macro-F1 aralığı betimseldir; üç veya dört kişilik gruplar yüksek örnekleme belirsizliği taşır. Epoch sayısının yüksek oluşu bağımsız kişi sayısını artırmaz. Yaş aralığı, evre desteği ve kayıt kalitesi birlikte değişebilir. Grup sonuçları model seçim ölçütü değildir.

- 25–34 yaş: 0 kişi, 0 epoch. En az 3 kişi olmadığı için grup skoru raporlanmadı.
- 35–49 yaş: 0 kişi, 0 epoch. En az 3 kişi olmadığı için grup skoru raporlanmadı.
- 50–64 yaş: 5 kişi, 26,587 epoch. E01 Macro-F1 0.713 (kişi min–maks 0.615–0.746); E02 Macro-F1 0.723 (kişi min–maks 0.584–0.754); E03 Macro-F1 0.711 (kişi min–maks 0.614–0.742).
- 65–79 yaş: 4 kişi, 22,192 epoch. E01 Macro-F1 0.692 (kişi min–maks 0.562–0.725); E02 Macro-F1 0.698 (kişi min–maks 0.560–0.722); E03 Macro-F1 0.705 (kişi min–maks 0.605–0.740).
- 80+ yaş: 3 kişi, 16,303 epoch. E01 Macro-F1 0.660 (kişi min–maks 0.510–0.648); E02 Macro-F1 0.675 (kişi min–maks 0.507–0.640); E03 Macro-F1 0.609 (kişi min–maks 0.482–0.572).

[Yaş kırılımı ve evre desteği](../experiments/cnn_stage05/age_group_metrics.csv)
