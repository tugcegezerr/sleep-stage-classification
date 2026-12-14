# Aşama 06.4 — E06 ek eğitimi

Her seed için E06 epoch 5 ağırlıklarından yeni AdamW ile başlandı. İlk beş epoch daha önce tamamlandı. Ek bütçe en fazla beş epoch, erken durdurma üç başarısız doğrulama. Batch 32, LR 0,001, weight decay 0,0001, norm sınırı 1. Plateau doğrulama Macro-F1 değerini izledi (max, factor 0,5, patience 1). Her iki kolda aynı veri sırası, Fpz–Cz, beş nedensel bölüm, E02 Wake kırpma ve eğitim normalizasyonu kullanıldı. 54 eğitim ve 12 doğrulama katılımcısı, 133.309 ve 65.082 hedef. Bağımsız test değerlendirilmedi.

## Ek epoch'larda en yüksek doğrulama Macro-F1 ve aynı checkpoint'teki N1 F1

| Seed | Sabit LR (epoch) | N1 | Plateau (epoch) | N1 | LR düşüşü |
|---|---:|---:|---:|---:|---|
| 20261210 | 0,76411 (8) | 0,45189 | 0,76279 (8) | 0,44818 | 7 sonrası |
| 20261211 | 0,77018 (8) | 0,47616 | 0,77018 (8) | 0,47616 | 10 sonrası, uygulanmadı |
| 20261212 | 0,76409 (6) | 0,43902 | 0,77291 (8) | 0,47281 | 7 sonrası |
| Ortalama ± örneklem SS | 0,76613 ± 0,00351 | 0,45569 ± 0,01886 | 0,76862 ± 0,00524 | 0,46572 ± 0,01528 | |

![Doğrulama eğrileri](../experiments/cnn_lstm_stage06_4/validation.png)

## Başlangıç dahil seçim

İki kolda seçilen ağırlık tensörleri ve tahminler seed bazında birebir aynı. 20261210 ve 20261212 için 8. epoch'ta erken durdurma gerçekleşti ve epoch 5 korundu. 20261211 için 10 epoch tamamlandı, epoch 8 seçildi. Seçili Macro-F1 sırasıyla 0,77086, 0,77018, 0,77432. Ortalama 0,77179 ± 0,00222, N1 F1 0,47113 ± 0,00439. Başlangıç ortalamasına göre +0,00368 fark tek seed'den geldi. İyileşme LR düşüşü öncesinde gerçekleşti. Scheduler üstünlüğü gösterilemedi. Eşdeğer ağırlıkları temsil etmek için sabit LR yolları [seçim kaydında](../experiments/cnn_lstm_stage06_4/selection.json) tutuldu.

Accuracy 0,91393, balanced accuracy 0,76544, weighted F1 0,91256 ve kappa 0,82461. Üç seed ile belirsizlik yüksek. Aynı doğrulama seti seçim ve ölçüm için kullanıldı.

## Maliyet ve denetim

15.605 eğitilebilir parametre. Ek 22 epoch ve 91.652 optimizer adımı. Altı süreç toplam 3.826 saniye, en yüksek işlem belleği 3,454 GiB. Tam doğrulama çıkarımı ortalama 6,42 saniye. Önceki üç E06 koşusunun kayıtlı yeni duvar süreleri toplam 5.518 saniye ve ilk seed'in 400 adımlık önceki optimizer süresi 30,78 saniye. Farklı makinelerdeki bu maliyetler ek süreye dahil edilmedi. Ortak başlangıç bir kez sayıldığında kayıtlı maliyet yaklaşık 9.375 saniye, önceki pilotun diğer giderleri hariç.

İlk çiftin hatalı resume dosyaları archive_invalid altında saklandı. Son modelin BatchNorm ve AdamW sayaçları, RNG, scheduler ve ilerleme 12.498. adımla eşleşince yalnızca state değiştirildi. Eski best, last ve doğrulama dosyaları SHA-256 ile kontrol edildi. Sonraki koşularda doğrulama ayrı model kopyasında yapıldı. Kesinti testi geçildi. Altı koşunun kayıtlı tahminleri ve checkpoint'leri doğrulandı.

[Koşular](../experiments/cnn_lstm_stage06_4/runs.csv) · [Özet](../experiments/cnn_lstm_stage06_4/summary.csv) · [Sınıflar](../experiments/cnn_lstm_stage06_4/classes.csv) · [Katılımcılar](../experiments/cnn_lstm_stage06_4/participants.csv) · [Karışıklık matrisleri](../experiments/cnn_lstm_stage06_4/confusion.csv) · [Süreler](../experiments/cnn_lstm_stage06_4/timing.csv)
