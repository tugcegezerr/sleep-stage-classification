# Sinyal kanalı değerlendirmesi

Tam geçerli 106.414 epoch, float32 ve giriş tensörü üzerinden yaklaşık bellek. Aktivasyon, önbellek ve eğitim kopyaları ayrıca maliyet getirir. 100 Hz kanal başına maliyet 1,28 GB, batch 64 için 0,768 MB. Geceyi akışla okuma, tüm veri kümesinin bellekte tutulmasını önler.

- **C01 Fpz–Cz** 100 Hz, 1,28 GB, düşük zorluk. Frontal–merkez yavaş dalga ve EEG ritimleri. Tek kanal doğrulamasıyla gösterim sade. 26/39 gecede sınır teması.
- **C02 Pz–Oz** 100 Hz, 1,28 GB, düşük zorluk. Posterior alfa örüntüsü için alternatif. Gösterimde aynı kanal adı ve montaj aranır. 18/39 gecede temas.
- **C03 iki EEG** eş zamanlı 100 Hz, 2,55 GB, düşük–orta zorluk. Topografik tamamlayıcılık ve uyanıklık örüntüleri, iki derivasyon gereksinimi.
- **C04 iki EEG + yatay EOG** 100 Hz, 3,83 GB, orta zorluk. Göz hareketleri REM ve geçişlerde bilgi katabilir, EEG/EOG ölçekleri ayrı tutulmalı. EOG’da dijital sınır teması sıfır. Gösterim üç kanalı doğrular.
- **C05 C04 + EMG zarfı** 100 Hz + 1 Hz yerel hızlarla 3,84 GB, orta-yüksek zorluk. Çene kas tonusu ek bilgi sağlar. Zarf, ham yüksek frekanslı EMG yerine saniyelik genlik bilgisidir. Ayrı 30 örnekli kol veya epoch özeti makul. 100 Hz'e yükseltme yeni bant bilgisi sağlamaz, yoğun dört kanal temsil yaklaşık 5,11 GB olur. Gösterim daha sıkı cihaz/hız uyumu ister.

## Ham sınır ölçümü

Alt ve üst EDF dijital sınıra eşit örnekler ayrı değerlendirildi. Ardışıklık aynı tarafta ve aynı kayıtta hesaplandı, EDF veri bloklarının sınırında kesilmedi. Kanal başına payda bütün 39 PSG’deki gerçek örnek sayısıdır.

- Fpz–Cz 23.332/322.140.000 (%0,007243), 8.018 seri, 644 seri en az 100 ms, en uzun 0,59 sn.
- Pz–Oz 7.068/322.140.000 (%0,002194), 771 seri, 251 seri en az 100 ms, en uzun 0,80 sn.
- EOG 0/322.140.000. Diğer dört kanalda da sıfır. [Kanal toplamları](digital_rail_summary.csv) · [Gece, sınır tarafı ve seri histogramları](digital_rail_runs.csv)

Dijital uç değer tek başına dışlama ölçütü olarak kullanılmaz. Doyum, periyot ve çevre sinyal gözlemi gerektirir. Sıcaklıkta Aşama 01’in 11 gece aday bulgusu ve olay işaretçisinin ışık/operatör zamanlamasıyla etikete vekil olabilmesi, bu girdileri başlangıç kapsamının dışında tutmayı destekler. Solunum yardımcı olabilir ancak 1 Hz ve çalışma kapsamı için ek model karmaşıklığı getirir. İşaretçi sızıntısı bir risk hipotezidir.

C01 başlangıcı, C03 ile bir ek EEG ablasyonu ve zaman kalırsa C03→C04 ile salt EOG etkisi için onay önerilir. C02 ve C05 incelenmiş alternatiflerdir. [DeepSleepNet](https://arxiv.org/abs/1703.04046) · [RefineSleepNet](https://doi.org/10.3390/bioengineering13101146) · [PhysioNet](https://www.physionet.org/content/sleep-edfx/1.0.0/)

