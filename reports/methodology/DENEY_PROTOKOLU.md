# Deney protokolü · onay bekliyor

Araştırma problemi, 30 saniyelik PSG bölümlerinden W/N1/N2/N3/REM tahmini ve eğitimde görülmemiş katılımcının tam kayıt performansı. R&K 3 ve 4 yavaş dalga derin uykusunun iki derecesi olarak N3’e birleştirilir. M/? eğitim ve ölçüm dışında, Wake hedef sınıflar içinde. Bu dönüşüm AASM ile yeniden uzman puanlaması anlamına gelmez. [MNE uyku örneği](https://mne.tools/stable/auto_tutorials/clinical/60_sleep.html)

## Sıra ve hipotezler

- **R00 → D01** Görülmemiş kişilerin tam gece verisinde tek EEG CNN’in makro F1 değerinin eğitim çoğunluk referansından yüksek olması hipotezi. Bu kontrast modelin sinyalden bilgi öğrenme testidir.
- **D01 → D02** Eğitimde uyanıklık kenarlarını kırpmanın N1 F1’i artırması ve Wake duyarlılığını düşürebilmesi hipotezi. Aynı tam test koşulları, yalnız eğitim kapsamı değişir.
- **D01 → D03** Sınıf ağırlığının N1 F1 ve makro F1’i artırması hipotezi. N1 duyarlılığı ve kesinliği birlikte izlenir.
- **D01 → C03A** Ek EEG’nin makro F1 katkısı hipotezi. İkinci EEG haricindeki veri ve CNN gövdesi aynı.
- **İsteğe bağlı D04** Kırpma ve ağırlığın birlikte etkisi. **C04A** iki EEG’ye EOG ekleyerek REM F1 etkisi. **T01** tek EEG, sabit CNN ve kısa tek yönlü LSTM ile zamansal katkı. T01 ile D01 aynı hedef epoch'ları ölçer. Gerekirse T01 için başlangıç maskesi ile tam kapsama korunur.
- Son karşılaştırma önceden tanımlanmış adaylar için eşleştirilmiş kişi sonuçlarına dayanır. Dağıtım adayı, her dış fold’un iç doğrulaması ile belirlenir. Bu aşamada hiçbir hipotez doğrulanmış değildir.

## Ölçüm

Birincil ölçüt dış katlar birleştirilerek sabit beş etiket üzerinde hesaplanan **makro F1**. Geçerli gerçek destek olan bir sınıfta hiç tahmin yoksa F1=0. Accuracy çoğunluk Wake tarafından baskılanabilir. Weighted F1 evre F1’lerinin destek ağırlıklı ortalaması, balanced accuracy evre recall ortalaması, Cohen kappa marjinal sıklıklara göre beklenen uyumu çıkarır. Her evrede precision, recall ve F1, ham ve satır-normalize karışıklık matrisi, Wake ve N1 destekleri ayrıca verilir. W dışındaki dört tahmini uykuya birleştirip ikili Wake/uyku precision, recall ve F1 hesaplanır.

Katılımcı başına makro F1, medyan/IQR, min–maks, destek ve adaylar arası eşleştirilmiş fark gösterilir. İmkân varsa kişi kümeli bootstrap aralığı, aynı kişinin tüm gecelerini birlikte yeniden örnekler. Yalnız 20 kişiyle aralık belirsizdir ve bağımsız popülasyon garantisi değildir. Tam PSG birincil, referans etiketiyle kırpılan literatür kapsamı ikincil. Test tahmini sırasında anotasyon okunmaz, sonradan ölçüm maskesi eklenir.

## Sabitler ve kararlar

Aynı split, erken durdurma kuralı, optimizer bütçesi, kanal dışı giriş adımları, tohum ve test hedefleri. Eğitim verisinden öğrenilen ölçekler ve ağırlıklar her kat/aşağıdaki veri senaryosu için ayrı hesaplanır. Kaynak sınırlıysa önce zorunlu çalışmalar ve kullanıcı onayı ile isteğe bağlılardan en çok bir tanesi. Önce tek kat CPU zaman ölçümüyle bütçeyi doğrula. Uygulanacak adaylar, sınıf eşlemesi, C01, P01, kat düzeni ve isteğe bağlı sıra modeli kullanıcı onayı bekler.

[Deney matrisi](experiment_matrix.csv) · [Taslak JSON](../../configs/experiment_plan.json)

