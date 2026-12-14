# Literatür incelemesi

Beş özgün konferans ve dergi yayını incelendi. Çalışma ve yöntem alanlarının tamamı [literatür CSV’sinde](literature_comparison.csv). Sayılar yazarların bildirdiği protokollere aittir. Kırpılmış SC39, geniş SC153, MASS ve ISRUC sonuçları ortak bir başarı sıralamasına çevrilmez. Yerel birincil ölçüm, daha uzun ve tam geçerli PSG kapsamına sahip olacak.

## DeepSleepNet: A Model for Automatic Sleep Stage Scoring Based on Raw Single-Channel EEG

Akara Supratak, Hao Dong, Chao Wu, Yike Guo (2017). DOI 10.1109/TNSRE.2017.2721116.

Sleep-EDF SC39; ayrıca MASS grubunda Fpz–Cz ve Pz–Oz ayrı kullanıldı. Değerlendirme 20 kişi bazlı kat (SC). Model İki ölçekli CNN + çift yönlü artık LSTM. Yazarların bulgusu Fpz–Cz %82,0 / %76,9 / 0,76; N1 F1 %46,6. Yerel katkı Fpz–Cz başlangıcı ve ayrı zamansal ablasyon. [Yayın veya yazar metni](https://arxiv.org/pdf/1703.04046)

## TinySleepNet: An Efficient Deep Learning Model for Sleep Stage Scoring based on Raw Single-Channel EEG

Akara Supratak, Yike Guo (2020). DOI 10.1109/EMBC44109.2020.9176741.

Sleep-EDF SC; diğer veri kümeleri için ayrıntı doğrulanmadı grubunda Tek EEG; yazar kodunda Fpz–Cz varsayılanı kullanıldı. Değerlendirme Yayımlanan kat ataması doğrulanmadı. Model Kompakt CNN + LSTM. Yazarların bulgusu Özet benzer başarı ve daha az hesaplama bildiriyor; kesin SC skoru doğrulanmadı. Yerel katkı Küçük CNN ve tek yönlü bağlamı ayrı sınama. [Yayın veya yazar metni](https://pubmed.ncbi.nlm.nih.gov/33018069/)

## U-Time: A Fully Convolutional Network for Time Series Segmentation Applied to Sleep Staging

Mathias Perslev, Michael Hejselbak Jensen, Sune Darkner, Poul Jørgen Jennum, Christian Igel (2019). DOI 10.48550/arXiv.1910.11162 (ön baskı).

Sleep-EDF SC39 ve SC153; ayrıca beş kohort grubunda Fpz–Cz kullanıldı. Değerlendirme Kişi bazlı 20 ve 10 kat. Model 1D U-Net kodlayıcı–çözücü. Yazarların bulgusu SC39 macro-F1 0,79; SC153 0,76. Yerel katkı CNN tabanlı karşılaştırma, kişi bazlı ölçüm. [Yayın veya yazar metni](https://proceedings.neurips.cc/paper_files/paper/2019/file/57bafb2c2dfeefba931bb03a835b1fa9-Paper.pdf)

## Intra- and inter-epoch temporal context network (IITNet) using sub-epoch features for automatic sleep scoring on raw single-channel EEG

Hogeon Seo, Seunghyeok Back, Seongju Lee, Deokhwan Park, Tae Kim, Kyoobin Lee (2020). DOI 10.1016/j.bspc.2020.102037.

SleepEDF SC39 (2013); ayrıca MASS SS3 ve SHHS-1 grubunda Fpz–Cz kullanıldı. Değerlendirme Kişi bazlı çapraz doğrulama. Model ResNet-50 ve LSTM ile önceki epoch bağlamı. Yazarların bulgusu SleepEDF L=10: %83,9 / %77,6 / 0,78. Yerel katkı Bağlam uzunluğu ve aynı girdide karşılaştırma. [Yayın veya yazar metni](https://scholar.gist.ac.kr/bitstream/local/12045/2/1_s2.0_S1746809420301932_main.pdf)

## RefineSleepNet: Task-Driven Signal-Domain Transformation for EEG/EOG Sleep Staging

Zhaoyan Zhu, Bo Yin, Pengyu Jiang, Yue-Ting Sun (2026). DOI 10.3390/bioengineering13101146.

Sleep-EDF SC39, SC153, ISRUC-3 grubunda Fpz–Cz ve yatay EOG kullanıldı. Değerlendirme Kişi bağımsız 10 kat. Model İki U-Net dalı ve sıra dikkati. Yazarların bulgusu SC39 %84,5 / %79,8; SC153 %83,5 / %78,1. Yerel katkı EOG ekleme ablasyonu; mimariyi kopyalamadan. [Yayın veya yazar metni](https://www.mdpi.com/2306-5354/13/10/1146)

TinySleepNet’in erişilen yayın özeti ayrıntılı sonuç tablosunu göstermiyor. EDF eşleme ve 30 dakika yöntemi yazarın hazırlık betiğinden doğrulandı. Model ve değerlendirme ayrıntıları için tabloda doğrulama durumu belirtildi. [IEEE](https://ieeexplore.ieee.org/document/9176741/) · [Yazarın hazırlık betiği](https://github.com/akaraspt/tinysleepnet/blob/main/prepare_sleepedf.py)

PhysioNet SC/ST ayrımı, 100 ve 1 Hz edinim, R&K etiketleri ve EDF biçimini belgeliyor. MNE tutorial 30 saniye epoch, S3/S4 birleşimi ve etiket tabanlı 30 dakika kırpma örneği veriyor. Bu eşleme R&K referansından beş hedef yaratır. EEG montajı ve AASM'nin ayrıntılı puanlama kuralları yerinde kalır. [PhysioNet](https://www.physionet.org/content/sleep-edfx/1.0.0/) · [MNE](https://mne.tools/stable/auto_tutorials/clinical/60_sleep.html)


IITNet SC tablosunda 8.285 W ve 42.308 toplam bölüm bildiriyor. Yerel ±30 dakika hesabında 8.284 W ve 42.307 toplam var, dört uyku evresinin sayıları birebir aynı. Yayındaki tek W farkının uygulama sınırı veya farklı kayıt sürümüyle ilişkisi olasıdır, yazarın epoch listesi olmadan nedeni doğrulanamadı. [IITNet, Tablo 1](https://doi.org/10.1016/j.bspc.2020.102037)

U-Time, her kaydın medyanı ve IQR’ıyla ölçekleme ve 20×IQR uç değer kuralı kullandı. Projenin canlı akış hedefi için eğitim katı sabit istatistikleri önerildi. RefineSleepNet ±30 dakika, 20 epoch sıra ve sınıfa özgü focal loss kullandı. Bu ayrıntılar makro F1 kıyasının yöntem koşullarını değiştirir. [U-Time, §3](https://arxiv.org/abs/1910.11162) · [RefineSleepNet, §2](https://doi.org/10.3390/bioengineering13101146)
