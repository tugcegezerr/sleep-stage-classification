# 06.7-A — Sınıf ağırlıkları | 13 Aralık 2026

**Teknik deneme geçti.** Tam koşular başlamadı. Doğrulama adayı E06 c5, Macro-F1 0,772628 ± 0,003668 ve N1 F1 0,4765. Henüz ağırlıklandırmanın başarıya etkisi ölçülmedi.

## Kaynaklar ve veri güvenliği

Windows 10 Pro, i5-11400H, 7,73 GiB kullanılabilir fiziksel RAM kapasitesi, Intel UHD ve GTX 1650, D sürücüsünde 60,75 GiB boş. Python 3.12.10, .venv-repro, deterministik CPU, 4 iş parçacığı. Yerel stage06-4-scheduler ve uzak main 416a84f. 06.3 seçimindeki altı best/last çifti ve 100 dosya özeti doğrulandı. 306 EDF mevcut, ham dosyaların SHA-256 taraması tekrarlanmadı.

06.6 raporu, candidate.json, checkpoints.json ve yüklenen tensör kayıtları tutarlı. Aşağıdaki yollar experiments/cnn_lstm_stage06_6/ altındadır. Geçmiş sütunu seçilen ağırlığa kadar olan epoch sayısıdır. Elenen eğitimler maliyete dahildir.

| Dosya | Geçmiş | 06.6 ek | Macro-F1 | SHA-256 |
|---|---:|---:|---:|---|
| E06_c5_s20261210/best.pt | 5 | 0 | 0,770859 | 418ca942a51dcf48064e6b2bf07ff67e3c6140df54689c031f062319fcff82cb |
| E06_c5_s20261211/best.pt | 8 | 0 | 0,770181 | 84e3d13a453bf690b07ad920badde267eec0070d6b525016c26ea607dcb42842 |
| E06_c5_s20261212/best.pt | 6 | 1 | 0,776845 | 858ec738f879da77a0d5caf7a1cf895e60a8e3ee5b163bd642eb9dbbf5c59be4 |

Ayrım dosyasının özeti, 54/12/12 benzersiz kişi ve boş kesişimler doğrulandı. epochs.csv ilk geçişte yalnız kişi ve rol için okundu. İkinci geçişte bağımsız test satırları atlandı. Test sinyali ve etiketi kullanılmadı. Salt okunur eeg.npy üzerinden batch erişimi kullanıldı. Eğitim 105 gece ve 133.309 E02 hedefi, doğrulama 24 gece ve 65.082 kırpmasız hedef. Hedef kimlikleri, etiket ve maske özetleri 06.6 ile aynı. Kişi, gece, kesinti ve geçmiş sınırları geriye doğru tarandı. Kayıtlı eğitim normalizasyonu 399.927.000 Fpz–Cz örneğiyle tekrar doğrulandı. Ortalama 0,036686 µV, popülasyon standart sapması 21,343536 µV.

## Loss ve pilot

Yalnızca geçerli wake30 eğitim hedefleri birer kez sayıldı. Geçmiş bağlam ek destek oluşturmaz. Modelin sınıf sırası, checkpoint metrikleri ve eğitim istatistikleri eşleşti.

| Çıkış | Sınıf | Destek | w |
|---:|---|---:|---:|
| 0 | W | 44.887 | 0,593976 |
| 1 | N1 | 14.390 | 1,852801 |
| 2 | N2 | 47.212 | 0,564725 |
| 3 | N3 | 9.132 | 2,919601 |
| 4 | REM | 17.688 | 1,507338 |

w_c = 133309 / (5 × n_c). Destekle ağırlıklı ortalama 1. Eğitimde PyTorch mean, batch içindeki ağırlıklı negatif log olasılıklar toplamını hedef ağırlıkları toplamına böler. Kontrolde ve her iki kolun doğrulamasında standart CE. Epoch eğitim kaybı batch ortalamalarının batch boyutuyla ağırlıklı ortalamasıdır. İki amaç fonksiyonunun sayısal büyüklükleriyle model seçilmez.

| Kol | Pilot süresi | Tepe çalışma kümesi | Ortalama adım | İlk batch kayıpları, seed sırasıyla |
|---|---:|---:|---:|---|
| CE | 41,71 s | 1,648 GiB | 89,25 ms | 0,301261 / 0,273331 / 0,455372 |
| Weighted CE | 33,03 s | 1,647 GiB | 50,47 ms | 0,406196 / 0,293862 / 0,607961 |

Ayrı işlemler, her biri üç seed. Süre main girişinden itibaren veri kontrolünü, tam başlangıç doğrulamasını, seed başına 1 + 32 güncellemeyi ve 1.200 hedeflik kısa doğrulamayı içerir. İçe aktarma ve ayrı birim testleri hariç. Tepe bellek tam koşuda artabilir. Kontrol önce çalıştı. Adımlar 44,68–97,82 ms arasında değiştiği için hız farkını loss yöntemine bağlamıyoruz.

- Altı başlangıç doğrulamasının her biri 65.082 kayıtlı tahmin ve karışıklık matrisiyle eşleşti. Her seed çiftinde model, Torch RNG, ilk eğitim logits özeti ve tahminleri, beş epoch için hedef sırası eşit.
- Birim ağırlıklar CE ile eşleşti. İlk batch sonuçları float64 logsumexp hesabıyla mutlak ve göreli 1e-6 toleransta doğrulandı. Kayıp ve gradyan normları sonlu, AdamW sayaçları ilerledi.
- Dört otomatik test geçti. Her iki kolda seed 20261210 ile 61 eğitim ve 48 doğrulama hedefinde 3. adımın model, AdamW ve RNG durumu bağımsız tekrarla aynı. İmleç 1 tamamlanmış epoch ve 1 batch. Devam sonrası 4. adım kesintisiz çalışmayla aynı. Best 0, last 2, resume son tensörlere eşit. Mini checkpoint’ler geçici dizinde sınandı.

![Adım süreleri](../experiments/cnn_lstm_stage06_7a/smoke/steps.png)

## Tam deney önerisi

Tam eğitilebilir E06, 15.605 parametre, Fpz–Cz, 5 × 30 s nedensel bağlam, LSTM 32, dropout 0,15. Her seed çiftine aynı ağırlık ve RNG, yeni AdamW, sabit LR 0,001, weight decay 0,0001, norm sınırı 1. Scheduler, Focal Loss ve ağırlıklı örnekleme kapalı. Batch 32/48. NumPy permütasyonu seed, 607 ve sıfır tabanlı ek epoch ile üretilir.

Her koşu en fazla 5 yeni epoch, epoch başına 4.166 adım. Başlangıç tam doğrulaması ek epoch 0 ve ilk best, sabır sayacı 0. Her epoch sonunda tam doğrulama. Yalnız daha yüksek Macro-F1 best’i değiştirir ve sayacı sıfırlar. Eşitlik dahil artışsız 3 epoch sonunda durulur. Her 250 adım ve epoch sınırında resume. Aynı komut tamamlananı atlar, kesileni kayıtlı konumdan sürdürür.

Altı koşu ardışık 18–30 epoch. Her koşuda adım ortalaması × 4.166 × epoch sayısı ve tam doğrulama süresi × (epoch sayısı + başlangıç + iki tekrar) toplamı 1,54–2,54 saat. Süreler tahmindir. Başlatma, kayıt ve sistem yükü için ek pay bırakılmalı. 06.6 cost.json içindeki ön eğitim dahil karma geçmiş 20.415,61 s (5,67 saat) ayrıca gösterilecek, ortak geçmiş bir kez sayılacak. Pilot ve denetimler ayrı tutulacak.

Her seed ve kol için başlangıç, en iyi yeni epoch ve başlangıç dahil seçimi ayrı göster. Accuracy, Macro-F1, Weighted-F1, Balanced Accuracy, Cohen’s Kappa, sınıf precision/recall/F1, karışıklık matrisi, kişi sonuçları, eğitim ve çıkarım süreleri, duvar süresi, parametre, tepe bellek ve toplam maliyeti raporla. Üç seed ortalaması, örneklem SS ve her seed için Weighted CE eksi CE farkları ile bunların ortalama ve SS’sini ver. Ortak epoch’ları ayrıca karşılaştır. N1 precision/recall dengesini, W ve N2 hatalarını, N3 ve REM dahil diğer sınıfların kayıplarını incele. Macro-F1 ortalaması ve tutarlılık temel karar ölçütleri. Küçük farklarda sınıf etkileri ve maliyeti dikkate al. Güvenilir kazanım yoksa 06.6 adayını koru.

## Yeniden doğrulama

```powershell
$py = '.\.venv-repro\Scripts\python.exe'
$script = 'src/training/train_cnn_lstm_stage06_7a.py'
& $py $script --smoke --arm ce
& $py $script --smoke --arm weighted
& $py $script --compare
& $py -m unittest discover -s tests -p test_stage_06_7a.py -v
& $py src/evaluation/summarize_stage06_7a_smoke.py
```

Tam koşu için ileride kullanılabilecek tek koşu örneği `& $py $script --run --arm ce --seed 20261210`. Bu turda çalıştırılmadı.
