# Veri kalitesi

## Ham dosya ve zaman bütünlüğü

- Beklenen 39 çiftin 39 tanesi okunup analiz edildi. SC413 ikinci gece kaynakta kayıp olarak belgelenmiştir.
- 78/78 EDF resmî SHA-256 özetini sağladı. Envanter her dosyanın yolu, rolü, boyutu, özeti ve kaynak adresini içerir.
- Başlangıç farkı saptanan PSG/hipnogram sayısı 0. PSG içindeki toplam etiketsiz süre 0 sn, örtüşme 0 sn, birden çok anotasyona dokunan epoch 0.
- 39 hipnogramda toplam 41.17 saat PSG dışında anotasyon var. Puanlanmamış kayıt dışı süre 41.17 saat. PSG sonunu kesen puanlanmamış anotasyon sayısı 2, puanlanmış kayıt dışı süre 0 sn.
- Bilinmeyen etiket satırı 0. 30 sn sınırına uymayan veya sıfır süreli anotasyon satırı 0. Tam epoch'a sığmayan PSG süresi 0 sn.
- Eksik, farklı özetli veya özdeş dosya ve okuma hatası kayıtları için [envanter](dataset_inventory.csv) ve [ayrıntılı JSON](dataset_summary.json). Aynı fiziksel geceyi farklı kodlama ile çoğaltan dosyalar için içerik benzerliği ölçülmedi.

## Kanal bulguları

- Sonlu olmayan veya başlık aralığı dışındaki örnek sayısı 0, bunun dokunduğu epoch sayısı 0.
- Sabit kayıt-kanal sayısı 0. Kayıt-kanal listesi: yok.
- 44/273 kayıt-kanal dijital sınıra en az bir kez temas ediyor. En yüksek oranlı adaylar aşağıda. Geçerli dijital sınırdaki değerler bu aşamada örnek dışlama nedeni sayılmadı.

- SC4061, EEG Fpz-Cz, %0.139 uç değere temas.
- SC4082, EEG Fpz-Cz, %0.056 uç değere temas.
- SC4161, EEG Pz-Oz, %0.040 uç değere temas.
- SC4052, EEG Fpz-Cz, %0.023 uç değere temas.
- SC4162, EEG Pz-Oz, %0.019 uç değere temas.
- SC4022, EEG Pz-Oz, %0.013 uç değere temas.
- SC4161, EEG Fpz-Cz, %0.012 uç değere temas.
- SC4051, EEG Fpz-Cz, %0.010 uç değere temas.

Rektal sıcaklık kanalında 11/39 gece 30–45 °C keşif aralığının dışına çıkıyor. Gözlenen uçlar 0.164 ve 72.846 °C. Bu eşik tanısal değildir. Aday gecelerde EDF kalibrasyonu ve sensör temasının gözden geçirilmesi gerekir.

Düşük hızlı sinyaller ve işaretçi için sabitlik ve uç değerlerin edinim kaynaklı olup olmadığı kanal tipine göre araştırılmalı. EEG/EOG örneklerinde düzleşme aralıklarının süreleri ve doyumun uyku evresine göre değişimi sonraki kalite incelemesine aday. Etiketler ve ham EDF dosyaları yerinde korunuyor.
