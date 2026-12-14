# Aşama 04 · Pilot 1D-CNN

## Kapsam ve model

Aşama 03 pilot ayrımı: 16 eğitim kişisi, 4 doğrulama kişisi. 84,991 eğitim ve 21,423 doğrulama epoch'u. Fpz–Cz, 100 Hz, 3.000 örnek, kalibre µV ve Aşama 03'ün yalnız pilot eğitimden öğrenilmiş tam kayıt standardizasyonu. Wake/N1/N2/N3/REM. Ağırlıksız çapraz entropi ve AdamW (lr 0,001, ağırlık çürümesi 0,0001), batch 32, tohum 20261210. Kırpma, ağırlıklandırma ve örnekleme uygulanmadı. Bağımsız test verisi eğitim ve değerlendirmeye girmedi.

3 Conv1D bloğu (12/16/24 filtre), BN/ReLU ve havuzlama. İlk 31 örneklik çekirdek yerel dalga biçimini yakalamaya, stride ve pooling CPU maliyetini düşürmeye adaydır. Ortalama ve maksimum havuzlama yaygın aktivasyonu ve belirgin yerel örüntüleri aynı başlığa taşır. Küçük dense ve %15 dropout ile 5 logit. Eğitilebilir parametre 6,245. İlk küçük batch ileri/geri yayılım kaybı 1.7079. Eğitim metrikleri ağırlıklar değişirken ve dropout etkin iken çevrimiçi hesaplandı. Aşama 02 tek EEG ve CNN dayanakları kullanıldı. [Mimari karşılaştırması](methodology/MODEL_MIMARISI_KARSILASTIRMASI.md)

## Pilot doğrulama

Çoğunluk sınıfı yalnız eğitim etiketlerinden seçildi: W. CNN en yüksek doğrulama Macro-F1 ile, eşitlikte ilk epoch ile seçildi. En iyi epoch 2/3. Sıfır tahminli sınıfta precision ve F1 sıfır. Katılımcı Macro-F1 sabit beş etiket üzerinden hesaplandı ve ayrı destek bildirildi.

- accuracy — CNN 0.9402, çoğunluk 0.6854.
- macro_f1 — CNN 0.7760, çoğunluk 0.1627.
- weighted_f1 — CNN 0.9376, çoğunluk 0.5574.
- balanced_accuracy — CNN 0.7707, çoğunluk 0.2000.
- kappa — CNN 0.8777, çoğunluk 0.0000.

- W (destek 14,683) — CNN precision/recall/F1 0.984/0.995/0.989. Çoğunluk recall/F1 1.000/0.813.
- N1 (destek 537) — CNN precision/recall/F1 0.399/0.270/0.322. Çoğunluk recall/F1 0.000/0.000.
- N2 (destek 3,586) — CNN precision/recall/F1 0.910/0.891/0.900. Çoğunluk recall/F1 0.000/0.000.
- N3 (destek 1,098) — CNN precision/recall/F1 0.873/0.906/0.889. Çoğunluk recall/F1 0.000/0.000.
- REM (destek 1,519) — CNN precision/recall/F1 0.766/0.792/0.779. Çoğunluk recall/F1 0.000/0.000.

Azınlık evreleri için eğitim ve doğrulama kişi farkları ile N1’in komşu evrelere benzerliği, sonraki kontrollü incelemenin adaylarıdır. Bunun neden-sonuç sınaması bu pilot kapsamında yapılmadı. Dört kişilik doğrulama ve aynı kümede en iyi epoch seçimi nedeniyle sonuçlar pilot geliştirme ölçümüdür. [Kişi sonuçları](../experiments/pilot_cnn/participant_metrics.csv)

## Kaynaklar

CPU PyTorch 2.15.0+cpu, Python 3.12.14, 4 torch iş parçacığı; CUDA derlemesi None. İlk epoch 58.28 sn, toplam eğitim + epoch doğrulama 183.86 sn. Eğitim batch medyanı 19.87 ms. İşlem ortalama 3.90 mantıksal CPU eşdeğeri ve toplam mantıksal kapasitenin %32.5’i. İşlem RSS zirvesi 2.01 GiB (bellek eşlemeli sayfalar dahil). Bu sayılar süreçten yarım saniyede bir örneklendi. Planlanan kısa pilot tamamlandı.

54 kişilik eğitim kapsamındaki 284,502 epoch için basit doğrusal tahmin: yaklaşık 3.12 dk/eğitim epoch’u. Doğrulama, disk önbelleği ve bağlam modelleri bu süreyi değiştirebilir. Aday sayısı veya toplam bütçe büyürse Colab/GPU kullanıcı kararıyla değerlendirilebilir.

[Ağırlıklar](../models/pilot_cnn_best.pt) · [Geçmiş](../experiments/pilot_cnn/history.csv) · [Değerlendirme](../experiments/pilot_cnn/evaluation.json) · [Grafikler](../experiments/pilot_cnn/figures/) · [Notebook](../notebooks/04_pilot_cnn.ipynb) · [Doğrulama](../logs/stage04_verification.txt)
