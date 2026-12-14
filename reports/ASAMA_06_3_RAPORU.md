# Aşama 06.3 · E04-B ve E06 çoklu seed doğrulaması

## Protokol ve doğrulama

Her iki kol 20261210, 20261211 ve 20261212 seed'lerinde aynı 54/12/12 katılımcı ayrımını, E02 normalizasyonunu, 133.309 eğitim ve 65.082 doğrulama hedefini kullandı. Bağlam beş nedensel epoch ve kanal Fpz–Cz. Batch 32 ile 29 hedefli son batch dahil her tam tur 4.166 optimizer adımı. Üst sınır beş epoch, patience üç tam doğrulama. En iyi checkpoint doğrulama Macro-F1 ile seçildi. Bağımsız test rolünden sinyal okunmadı.

E04-B'nin her seed'i aynı donmuş CNN'den ve ilgili seed'in 2.000 adımlık LSTM pilot ağırlığından başladı. AdamW, seed'lerin hepsinde yeniden başlatıldı. E06'nın tüm ağı seed bazında rastgele ilklendirildi. 20261210 E06'nın ilk 400 adımı önceki pilotta aynı ilk permütasyonla çalıştırılmıştı. Aşama 06.2 bu noktadan optimizer, RNG ve veri konumuyla devam ettiği için o 400 adım beş epoch bütçesinin içindedir. 20261210 E04-B ve E06 tekrar eğitilmedi. Kaynak ve metadata özetleri, model seçimi, veri kapsamı ve E06'nın rastgele başlangıç özeti doğrulandı.

Sıra her epoch için deterministik. Model, optimizer, scheduler, RNG ve batch konumu 250 adımda bir kaydedilir. Normalizasyon ve sıra parmak izleri devam öncesi kontrol edilir. E04-B önbelleği yalnız donmuş encoder için kullanılır. E06, geçerli epoch'ları her güncellemede güncel CNN'den geçirir. Gece ve kişi sınırları, zaman kesintileri ve padding davranışı Aşama 06.2 ile aynıdır.

E06'nın yeniden kullanılan başlangıç ölçümü 400. adıma, iki yeni seed'in başlangıç ölçümü 0. adıma aittir. Bu noktalar doğrudan eşit adım karşılaştırması için kullanılmadı. Tam epoch doğrulamaları aynı global adımlardadır.

21 test geçti. Loglarda ara adımlar son bilinen doğrulama Macro-F1'ını gösterir. Yeni Macro-F1 yalnız tam doğrulama satırında hesaplanır.

```powershell
Get-Content logs/stage06_3_progress.log -Wait -Tail 12
```

Bir kesintiden sonra yalnız yarım kalan koşu aynı argümanlarla çağrılır. Örneğin:

```powershell
python src/training/train_cnn_lstm_stage06_3.py E06 --seed 20261212
```

## Hesaplama muhasebesi

E04-B'nin sabit CNN kaynağı, checkpoint'i seçilen 40.000 adımlık E02 koşuda 1.388,40 sn duvar süresi kullandı. Bu çalışma üç seed'e ortak maliyettir. Her E04-B koşulu ayrıca kendi 2.000 adımlık LSTM pilotunun optimizer süresini devraldı. Kaynak 20261210 pilotunda özellik hazırlığı ve doğrulama dahil duvar süresi 49,55 sn idi. Diğer iki pilotta ortak özellik önbelleği kullanıldığından bu hazırlığı pilot başına üç kez saymak doğru olmaz.

E06 CNN veya LSTM ön eğitimi kullanmaz. Yeniden kullanılan E06 seed 20261210 için genişletme öncesi 400 adımın 30,78 sn optimizer süresi ayrıca gösterilir. Yeni E06 seed'lerinde ilk adım genişletme süresine dahildir. [Koşu tablosu](../experiments/cnn_lstm_stage06_3/runs.csv) ek optimizer ve duvar sürelerini, devralınan optimizer maliyetini ve paylaşılan CNN kaynak maliyetini ayrı sütunlarda tutar. Süreleri toplarken paylaşılan CNN maliyeti bir kez eklenir. Aynı adım sayısı eşit hesaplama maliyeti sağlamaz.

Üç seed'in genişletme duvar süreleri toplamı E04-B için 591,08 sn, E06 için 5.518,10 sn. Paylaşılan CNN duvar süresi bir kez ve her seed'in devralınan optimizer süresi ayrıca eklenince kaydı olan alt sınırlar sırasıyla **2.007,25 sn (33,45 dk)** ve **5.548,88 sn (92,48 dk)**. Bunlar karma ölçümlerdir. Önceki pilotların özellik hazırlığı ve doğrulama sürelerini içermez. Genişletme evresinde ölçülen optimizer süreleri seed başına E04-B için 111–146 sn, E06 için 1.648–1.715 sn. Örneklenen süreç tepe RSS değerleri E04-B'de yaklaşık 3,43 GiB, E06'da 3,45–3,46 GiB. Toplam parametre 15.605, eğitilebilir parametre E04-B'de 10.661 ve E06'da 15.605.

## Sonuçlar ve seçim

| Seed | E04-B en iyi Macro-F1 | E06 en iyi Macro-F1 | E06 − E04-B |
| --- | ---: | ---: | ---: |
| 20261210 | 0,7664 | 0,7709 | +0,0045 |
| 20261211 | 0,7601 | 0,7592 | −0,0010 |
| 20261212 | 0,7586 | 0,7743 | +0,0158 |

| Kol | Macro-F1 | Accuracy | Balanced accuracy | Weighted-F1 | Cohen κ |
| --- | ---: | ---: | ---: | ---: | ---: |
| E04-B | 0,7617 ± 0,0041 | 0,9087 ± 0,0013 | 0,7584 ± 0,0091 | 0,9088 ± 0,0006 | 0,8147 ± 0,0024 |
| E06 | 0,7681 ± 0,0080 | 0,9122 ± 0,0044 | 0,7602 ± 0,0097 | 0,9110 ± 0,0038 | 0,8213 ± 0,0086 |

Standart sapmalar örneklem standart sapmasıdır. E06 iki seed'de önde. Eşleştirilmiş Macro-F1 farkı **+0,0064 ± 0,0085**. 12 doğrulama kişisi için seed içi farklar kişi başına ortalandığında E06 altı kişide önde. Kişi farklarının ortalaması +0,0092, medyanı −0,0006, aralığı −0,0175 ile +0,0848. Üç seed ve ortak doğrulama katılımcılarıyla bu değerler betimseldir.

| Evre | E04-B F1 | E06 F1 |
| --- | ---: | ---: |
| W | 0,9782 ± 0,0015 | 0,9786 ± 0,0026 |
| N1 | 0,4725 ± 0,0062 | 0,4646 ± 0,0069 |
| N2 | 0,8439 ± 0,0026 | 0,8501 ± 0,0036 |
| N3 | 0,7335 ± 0,0153 | 0,7548 ± 0,0122 |
| REM | 0,7804 ± 0,0037 | 0,7924 ± 0,0182 |

E06'da N1 precision ortalaması 0,4943, E04-B'de 0,4735. Buna karşılık N1 recall 0,4723'ten 0,4391'e geriledi. N3 ve REM'de E06 önde, REM F1'ın seed'ler arası değişkenliği de daha yüksek. [Sınıf özeti](../experiments/cnn_lstm_stage06_3/class_summary.csv) precision, recall ve F1 için ortalama ve örneklem standart sapmasını bir arada verir.

Altı koşu da beş tam epoch bütçesini tamamladı. E06 üç seed'de de ikinci epoch'ta ilk tur skorunun altına indi ve üçünde de en iyi sonucu beşinci turda verdi. E04-B bir seed'de beşinci, iki seed'de dördüncü turda tepe yaptı. E06'yı doğrulama Macro-F1 açısından önde gelen aday, E04-B'yi daha düşük maliyetli ve N1 odaklı karşılaştırma olarak korumak uygun. Dar ve seed'e göre değişen fark, bağımsız genelleme iddiası için yeterli değildir. E06'nın son turda hâlâ iyileşmesi, sonraki bütçe ve scheduler deneyine gerekçe sağlar.

## Çıktılar

- [Notebook](../notebooks/06_3_cnn_lstm_coklu_seed.ipynb), [koşu ve checkpoint listesi](../experiments/cnn_lstm_stage06_3/runs.csv), [seed farkları](../experiments/cnn_lstm_stage06_3/paired_seeds.csv) ve [katılımcı farkları](../experiments/cnn_lstm_stage06_3/paired_participants.csv).
- [Seed ve katılımcı grafiği](../experiments/cnn_lstm_stage06_3/figures/01_seed_ve_katilimci.png), [öğrenme eğrisi ve sınıf F1](../experiments/cnn_lstm_stage06_3/figures/02_egri_ve_siniflar.png) ve [karışıklık matrisi](../experiments/cnn_lstm_stage06_3/figures/03_karisiklik.png).
- Dört yeni koşunun en iyi ve son ağırlıkları `models/stage06_3_*.pt` içinde. Yeniden kullanılan iki koşunun ağırlıkları Aşama 06.2 yollarında kaldı. Her seçili ağırlık yeniden yüklendiğinde aynı 65.082 tahmin üretildi.

## Sonraki kontrollü deneyler

Bu aşamada aşağıdaki deneyler yalnızca tasarlandı. Her deney aynı üç seed, eğitim hedef sırası, doğrulama katılımcıları, birincil Macro-F1 ve önceden belirlenmiş checkpoint kuralıyla yürütülebilir.

1. **10 epoch ve öğrenme oranı düşürme.** Önce 10 epoch sınırında sabit LR ile yeniden planlanan bütçeyi ölçün. Aynı sınırda ikinci kol için doğrulama Macro-F1 üzerinde `ReduceLROnPlateau(mode="max", factor=0.5, patience=1)` adayını değerlendirin. Her iki kolda eşit epoch sonu doğrulaması ve patience=3 kullanın. Yeniden başlatma uygulanacaksa scheduler ve optimizer durumlarını her seed için aynı kuralla oluşturun. Adım ve duvar bütçelerini birlikte raporlayın.
2. **İkinci kanal.** Fpz–Cz kontrolüne karşı Fpz–Cz + Pz–Oz deneyin. Kanal ölçeklerini yalnız E02 eğitimden alın ve iki kolda ortak geçerli hedefleri koruyun. Ön eğitimli kol seçilirse ilk evrişimin Fpz ağırlığını kopyalayıp Pz ağırlığını sıfırla başlatın. Böylece ikinci kanal açılırken başlangıç cevabı korunur. Aynı ilk katman çözme ve öğrenme oranı kurallarını iki kola uygulayın. Sıfırdan başlangıçta parametre ve hesap artışını ayrıca verin.
3. **Daha uzun bağlam.** Beş epoch kontrolüne karşı tek aday olarak 10 nedensel epoch deneyin. Aynı hedefleri, LSTM boyutunu ve kronolojik maskeyi koruyun. Gece başında ve kesintiler sonrasında kullanılabilir geçmiş dağılımını raporlayın. Adım eşitliğinin yanında bağlam maliyetini eş duvar bütçesinde karşılaştırın.
4. **Focal Loss.** Çapraz entropi kontrolüne karşı önce sabit `gamma=2` ve tüm sınıflarda aynı alpha ile bir kol deneyin. Ağırlıklı alpha ayrı deney olmalı ve varsa yalnız eğitim desteğinden türetilmeli. N1 precision/recall/F1, N1→W/N2 hataları ve REM/N3 yan etkileri aynı doğrulama hedeflerinde izlenmeli. `gamma=0` ve üniform alpha kontrolünde kaybın çapraz entropiye eşdeğerliği test edilmeli.
