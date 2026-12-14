# Proje Raporu — Tek Kanallı EEG ile Uyku Evresi Sınıflandırma

**Yapay Sinir Ağları dersi projesi.** Bu rapor projenin tamamını özetler: problem, veri, yöntem, deneyler, nihai model ve bağımsız test. Her aşamanın ayrıntılı raporu `reports/ASAMA_*.md` dosyalarındadır.

## Özet

Sleep-EDF Expanded (Sleep Cassette) verisinde tek EEG kanalından (Fpz–Cz, 100 Hz) her 30 saniyelik bölümü beş uyku evresinden birine (W, N1, N2, N3, REM) atayan küçük bir **nedensel CNN–LSTM** (15.605 parametre) geliştirildi.

Model, aynı gecenin önceki 4 bölümünü bağlam olarak kullanır (toplam 150 sn). Gelecek bölümler hiç kullanılmaz.

Bütün tasarım kararları 3 seed ve aynı 12 doğrulama kişisi üzerinde verildi. Nihai checkpoint testten önce seçildi; ayrılmış 12 kişilik test kümesi tek bir koşuda değerlendirildi:

- Macro-F1 **0,7374**
- Accuracy 0,8995
- Cohen κ 0,7993
- Önceden tanımlanmış ikincil seed karşılaştırması (üç seed): Macro-F1 0,7344 ± 0,0034

Ana sonuçtan ayrı tutulan ek deneyler (Bölüm 9–10):

- 4 katlı kişi bazlı çapraz doğrulama: Macro-F1 0,768 ± 0,008.
- Klasik model karşılaştırması: aynı katlarda 0,650; CNN–LSTM 78 kişinin 76'sında daha iyi.
- Hiperparametre duyarlılık taraması.
- SHAP ile frekans bandı düzeyinde açıklama.

## 1. Problem

Uyku uzmanları polisomnografi kayıtlarını 30 saniyelik bölümlere ayırıp elle evrelendirir. Bir gece yaklaşık 1.000 bölüm demektir. Bu iş zaman alıcıdır ve puanlayıcılar arasında farklılık gösterir. Amacımız, tek ve kolay erişilen bir EEG kanalından bu puanlamayı otomatik yapan bir sinir ağı kurmak ve onu **hiç görmediği kişilerde** dürüstçe ölçmekti.

## 2. Veri

| Özellik | Değer |
| --- | --- |
| Kaynak | PhysioNet Sleep-EDF Expanded v1.0.0, Sleep Cassette (kamuya açık veri seti; Kemp ve ark., 2000) |
| Kapsam | 78 kişi, 153 gece, 306 EDF (SHA-256 ile doğrulandı) |
| Kanal | EEG Fpz–Cz, 100 Hz → bölüm başına 3.000 örnek |
| Etiketler | W, N1, N2, N3 (N3+N4 birleşik), REM; hareket ve puanlanmamış bölümler hariç |
| Ayrım | Kişi bazlı: 54 eğitim / 12 doğrulama / 12 test |

Tüm kayıtta bölümlerin %69'u uyanıklık (W). Kayıtlar uykudan saatler önce başlıyor. N1 (%5) ve N3 (%3) az görülüyor.

## 3. Ön işleme

1. EDF okuma, etiketlerin 30 sn bölümlere hizalanması, kalite kapısı (sabit/kırpılmış sinyal ve kayıt dışı bölümler).
2. **Wake30:** Eğitim hedeflerinde uykunun 30 dk öncesi ve sonrası dışındaki W bölümleri çıkarıldı. Bu, 133.309 eğitim hedefi bıraktı. Doğrulama ve testte kırpma yok.
3. **Normalizasyon:** Ortalama ve standart sapma yalnız eğitim kişilerinden hesaplandı ve diğer kümelere aynen uygulandı.
4. **Nedensel bağlam:** Her hedef için aynı gecenin ardışık, sinyali geçerli önceki 4 bölümü kullanıldı. Eksik bağlam maskelendi. Bağlam geceyi aşmaz.

## 4. Model

```
5 × 30 sn EEG → 1D-CNN (her bölüme ortak) → 48 özellik/bölüm → LSTM(32) → Dropout 0,15 → Lineer(5)
```

**CNN, 4.944 parametre.** Üç evrişim bloğundan oluşur. Çekirdek boyutları 31 (adım 4), 9 ve 7; kanal sayıları 12, 16 ve 24. Her blokta BatchNorm, ReLU ve MaxPool vardır. Çıkışta ortalama ve maksimum havuzlama birleştirilir.

**LSTM, 10.496 parametre.** Bölümleri sırayla okur. Son adımın gizli durumu sınıflandırılır.

**Çıkış katmanı, 165 parametre.**

Tüm ağ rastgele başlatıldı ve uçtan uca eğitildi. Bu kurulum "E06" olarak adlandırılır.

## 5. Eğitim

- AdamW, öğrenme oranı 0,001, weight decay 0,0001, batch 32 (epoch başına 4.166 adım).
- Kayıp çapraz entropi. Gradyan normu 1,0 ile kırpıldı.
- Deterministik CPU eğitimi. Her deney 3 seed ile tekrarlandı (20261210, 20261211, 20261212).
- **Erken durdurma:** Her epoch sonunda doğrulama Macro-F1 ölçüldü. En iyi checkpoint (`best.pt`) saklandı. 3 epoch iyileşme olmazsa eğitim durdu.

## 6. Deneyler ve kararlar

Karar ölçütü her zaman ortalama doğrulama Macro-F1 oldu. Test kümesi hiçbir kararda kullanılmadı.

| Aşama | Karşılaştırma | Doğrulama Macro-F1 | Karar |
| --- | --- | ---: | --- |
| 05 | Tek bölüm CNN: tam veri / Wake kırpma / sınıf ağırlığı | 0,696 / 0,705 / 0,684 | Wake kırpma (E02) |
| 06.1 | Bağlamsız / 5 bölüm LSTM bağlamı | 0,702 / 0,750 | Bağlam eklendi |
| 06.3 | Dondurulmuş CNN + LSTM / uçtan uca (E06) | 0,762 / 0,768 | E06 |
| 06.4 | Ek eğitim: sabit LR / ReduceLROnPlateau | 0,768 → 0,772 | Ek eğitim tutuldu; iki kol aynı ağırlığı seçti, zamanlayıcı elendi |
| 06.5 | İkinci kanal Pz–Oz | 0,767 | Elendi |
| 06.6 | Bağlam 5 / 10 bölüm | 0,7726 / 0,7734 | 5 bölüm korundu (fark gürültü düzeyinde, 2,4× yavaş) |
| 06.7-A | Sınıf ağırlıklı kayıp | 0,765 | Elendi |
| 06.7-B | Focal Loss | 0,767 | Elendi |

**Sonuç: aday E06 c5.** 06.6'da 5 bölüm bağlamla seçilen üç checkpoint'in ortalama doğrulama Macro-F1 değeri 0,772628 ± 0,003668'dir. Sonraki hiçbir deney bu adayı geçemedi.

## 7. Nihai model ve bağımsız test (Aşama 07)

**Seçim testten önce yapıldı.** Model, checkpoint, seçim kuralı ve metrikler testten **önce** [stage07_final.json](../configs/stage07_final.json) dosyasına kilitlendi.

- **Kural:** üç E06 c5 checkpoint'i içinde doğrulama Macro-F1'ı en yüksek olan seed. Bu seed **20261212** (0,7768); diğerleri 0,7709 ve 0,7702.
- **Kodda denetim:** değerlendirme betiği teste dokunmadan önce kazananın kilitteki seed olduğunu doğrular (`src/evaluation/evaluate_stage07_test.py`, 93–99. satırlar). Ardından üç checkpoint'in doğrulama skorlarını birebir yeniden üretir.
- **Tek kullanım:** `test_results.json` varsa betik yeniden çalışmayı reddeder.
- **Zaman sırası:** kilit dosyası 13:21'de yazıldı. Test tahminleri 13:25–13:26 arasında, tek bir koşuda üretildi (`logs/stage07_test.log`).

**İkincil sonuçlar.** Diğer iki checkpoint, kilitte önceden tanımlanan **ikincil seed karşılaştırmasında** aynı test hedefleriyle değerlendirildi ("test sonuçları seçimi asla değiştirmez"). Bu nedenle resmi sonuç **0,7374**'tür; 0,7344 ± 0,0034 seed duyarlılığını gösterir.

**Test kümesi:** 12 kişi, 24 gece, 65.377 bölüm.

| | Macro-F1 | Accuracy | Balanced acc. | κ |
| --- | ---: | ---: | ---: | ---: |
| **Nihai model (seed 20261212)** | **0,7374** | 0,8995 | 0,7467 | 0,7993 |
| İkincil: üç seed ortalaması | 0,7344 ± 0,0034 | 0,8968 ± 0,0043 | | 0,7919 ± 0,0119 |

Evre bazında F1:

| W | N1 | N2 | N3 | REM |
| ---: | ---: | ---: | ---: | ---: |
| 0,983 | 0,472 | 0,811 | 0,710 | 0,712 |

Kişi bazında test Macro-F1 değeri 0,54 ile 0,83 arasında.

**Yorum:**

- En zor evre N1. Gerçek N1'lerin üçte biri N2 olarak tahmin edildi.
- Doğrulamadan teste yaklaşık 0,04'lük düşüş, yeni kişilere genellemenin bedeli.

Ayrıntılar: [Aşama 07 raporu](ASAMA_07_RAPORU.md).

## 8. Sunum ve demo (Aşama 08)

`streamlit run app/streamlit_app.py` komutu projeyi anlatan 13 bölümlük sunumu açar. Bölümler:

- problem, veri, ön işleme, model, eğitim,
- deneyler, deney ayrıntıları, nihai test,
- ek deneyler, açıklanabilirlik (SHAP),
- tekrarlanabilirlik, canlı demo, sonuç.

**Canlı demo.** Kullanıcı bir Sleep-EDF PSG dosyası (isteğe bağlı olarak hipnogramıyla) yükler ya da arşivden bir test gecesi seçer. Kilitli nihai model tüm geceyi CPU'da yaklaşık 10 saniyede puanlar. Ekranda otomatik uyku raporu, evre süreleri ve hipnogram görünür. Hipnogram yüklendiyse sonuçlar uzmanınkiyle karşılaştırılır.

Bir test gecesinde canlı tahminler, kayıtlı test tahminleriyle 2.700 bölümün 2.700'ünde aynı çıktı.

**Kendi değerlerinizle deneme.** Kullanıcı gecenin bir anını seçer. Ardından şu üç değeri değiştirip tahminin nasıl değiştiğini izler:

- bağlam uzunluğu,
- sinyal genliği,
- eklenen gürültü.

Seçilen bölüm için frekans bandı SHAP açıklaması da anında hesaplanır. Değiştirilmiş girdilerle üretilen tahminler yalnız gösterim içindir; test skoruna dahil değildir.

## 9. Ek deneyler

Bu deneyler nihai modeli, resmi test sonucunu ve demodaki checkpoint'i **değiştirmez**.

### 9.1 Kişi bazlı 4 katlı çapraz doğrulama

**Kurulum:**

- 78 kişinin hepsi 4 kata ayrıldı.
- Her katta 19–20 kişi test, kalan kişilerden 10'u iç doğrulama (erken durdurma), 48–49 kişi eğitim oldu.
- Modeller **sıfırdan** başlatıldı. Normalizasyon her katta yalnız o katın eğitim kişilerinden hesaplandı.
- Tarif E06 c5 ile aynı. Bütçe kısaltıldı: en fazla 5 epoch, sabır 2.
- Kod: `src/training/train_cnn_lstm_cv_rep.py`.

| Kat | Test kişisi | Macro-F1 | Accuracy | κ |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 20 | 0,767 | 0,916 | 0,823 |
| 1 | 20 | 0,760 | 0,908 | 0,816 |
| 2 | 19 | 0,766 | 0,907 | 0,813 |
| 3 | 19 | 0,779 | 0,917 | 0,833 |
| **Ortalama** | 78 | **0,768 ± 0,008** | 0,912 | 0,821 |

Evre bazında F1 (ortalama): W 0,979 · N1 0,443 · N2 0,845 · N3 0,803 · REM 0,769. Kişi bazında Macro-F1 0,49 ile 0,86 arasında.

**Yorum ve sınırlar:**

- Katlar arası standart sapma küçük (0,008). Sonuç, hangi kişilerin teste düştüğüne fazla duyarlı değil.
- Bu ayrı bir deneydir. Orijinal 12 test kişisi bazı katlarda eğitime girer. E06 c5 tarifi seçilirken kullanılan 12 doğrulama kişisi de bazı test katlarındadır; bu, sonucu hafifçe iyimser yapabilir.
- 0,768 ile 0,7374 farklı ayrım ve bütçelerden geldiği için doğrudan karşılaştırılmaz.

### 9.2 Klasik modelle karşılaştırma

**Kurulum:**

- **Özellikler:** her bölümden elle 20 özellik çıkarıldı: 6 frekans bandının logaritmik ve göreli gücü, Hjorth hareketlilik ve karmaşıklığı, genlik istatistikleri, tepe frekansı.
- **Bağlam:** aynı 5 bölümlük geçmiş, toplam 100 özellik.
- **Model:** çok sınıflı lojistik regresyon.
- **Adil karşılaştırma:** aynı katlar, aynı iç doğrulamayla erken durdurma, aynı test kuralları.
- Kod: `src/training/train_baseline_cv_rep.py`. scikit-learn bu bilgisayarın uygulama denetimi politikası tarafından engellendiği için model PyTorch ile yazıldı.

| Model | Macro-F1 | Accuracy | κ | N1 F1 | REM F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| **CNN–LSTM** | **0,768 ± 0,008** | 0,912 | 0,821 | 0,443 | 0,769 |
| Klasik (bant gücü + LR) | 0,650 ± 0,019 | 0,854 | 0,707 | 0,247 | 0,536 |

**Sonuç:**

- CNN–LSTM, 78 kişinin 76'sında daha iyi. Kişi başına ortalama fark +0,125; eşleştirilmiş Wilcoxon testi p = 2,9 × 10⁻¹⁴.
- En büyük fark N1 ve REM'de.

![CNN–LSTM ve klasik model](figures/supplementary/01_cv_cnn_lstm_vs_klasik.png)

### 9.3 Hiperparametre duyarlılık taraması

**Kurulum:**

- Referans tarifin (öğrenme oranı 1e-3, LSTM 32 birim, dropout 0,15) çevresinde üç hiperparametre **tek tek** değiştirildi.
- Orijinal 54/12 ayrımı kullanıldı; test kişilerine dokunulmadı.
- Her kol **tek seed** ve **3 epoch** eğitildi.
- Kod: `src/training/train_hparam_sweep_rep.py`.

Bu, sınırlı bir **duyarlılık deneyidir**. Nihai model buna göre değiştirilmedi.

| Kol | Öğrenme oranı | LSTM | Dropout | Parametre | En iyi doğr. Macro-F1 (epoch) | Son eğitim kaybı | Son doğr. kaybı |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Referans** | 1e-3 | 32 | 0,15 | 15.605 | **0,7637** (3) | 0,416 | 0,243 |
| lr3e-4 | 3e-4 | 32 | 0,15 | 15.605 | 0,7367 (3) | 0,437 | 0,289 |
| lr3e-3 | 3e-3 | 32 | 0,15 | 15.605 | 0,7627 (1) | 0,415 | 0,260 |
| h16 | 1e-3 | 16 | 0,15 | 9.253 | 0,7592 (3) | 0,435 | 0,262 |
| h64 | 1e-3 | 64 | 0,15 | 34.453 | 0,7548 (3) | 0,406 | 0,279 |
| drop0 | 1e-3 | 32 | 0 | 15.605 | 0,7618 (3) | 0,403 | 0,265 |
| drop0.3 | 1e-3 | 32 | 0,30 | 15.605 | 0,7540 (1) | 0,429 | 0,270 |

**Yorum:**

- **Öğrenme oranı en etkili ayar.** 3e-4 bu bütçede yavaş öğrendi (0,737). 3e-3 en iyi skoruna 1. epoch'ta ulaştı, sonra dalgalandı.
- **LSTM boyutu ve dropout:** diğer kollar referansın 0,01 yakınında. Tek seed'de bu fark, 06.3'te ölçülen seed'ler arası oynamayla (SS ≈ 0,008) aynı büyüklükte; bu yüzden anlamlı bir üstünlük sayılmaz.
- **Kapasite:** 4 kat parametreli h64 daha iyi değil. Küçük model bu veri için yeterli görünüyor.
- **Ezberleme:** eğitim kaybı her kolda düzenli azaldı. Doğrulama kaybı çoğu kolda 2. epoch'ta yükselip 3. epoch'ta geri indi; kalıcı bir ayrışma görülmedi. Bu kadar kısa eğitimden ezberleme hakkında güçlü bir sonuç çıkarılamaz. Uzun eğitimlerde ezberlemeye karşı koruma, doğrulamaya dayalı erken durdurmadır (Bölüm 5).
- **Ortak 2. epoch düşüşü:** kolların çoğunda 2. epoch'ta doğrulama skoru düştü ve 3. epoch'ta toparlandı. Kollar aynı seed ve veri sırasını paylaştığı için bu düşüş ortak; erken durdurmanın tek bir epoch'a değil sabra (patience 3) dayanmasının nedeni de bu.
- **Doğrulama kaybı neden eğitim kaybından düşük?** Eğitim kümesinde kolay W bölümleri kırpıldı (Wake30), doğrulamada tüm W bölümleri duruyor. Ayrıca dropout yalnız eğitimde açık.

![Hiperparametre öğrenme eğrileri](figures/supplementary/03_hiperparametre_egrileri.png)

### 9.4 06.4 ve 06.5 kararlarının farklı protokolle sınanması

Bu iki aşamanın kararları, farklı bir eğitim protokolüyle ikinci bir bilgisayarda yeniden sınandı.

- **Protokol farkı:** Aşama 06.4'te ek eğitim, 06.3'ün 5. epoch ağırlıklarından yeni bir AdamW ile devam ediyordu. Burada aynı soru, modeli **sıfırdan 10 epoch** eğiterek soruldu (3 seed, sabır 3).
- **ReduceLROnPlateau ayarı:** `patience=1` ve çarpan 0,5. Öğrenme oranı iki epoch üst üste iyileşme olmazsa yarıya iner.

| Kol | En iyi doğrulama Macro-F1 (3 seed) |
| --- | ---: |
| Sabit LR (C10) | 0,7687 ± 0,0057 |
| ReduceLROnPlateau (P10) | 0,7703 ± 0,0036 |
| Fpz–Cz + Pz–Oz (D2) | 0,7642 ± 0,0040 |

Farklı başlangıç protokolünde de aynı kararlar desteklendi:

- Zamanlayıcının belirgin bir faydası yok; fark, seed'ler arası oynamanın içinde.
- İkinci kanal bu ayarlarda tek kanalı geçmedi.

## 10. Açıklanabilirlik (SHAP)

**Yöntem:**

- **Oyuncular:** EEG'nin 6 frekans bandı: delta 0,5–4, theta 4–8, alfa 8–12, sigma 12–15, beta 15–30, gama 30–50 Hz.
- **Bandı çıkarmak:** o bandın Fourier katsayılarını 5 bağlam bölümünün hepsinde sıfırlamak.
- **Kesinlik:** 64 alt kümenin hepsi değerlendirildiği için Shapley değerleri kesindir. Her bölümde katkıların toplamı, "tüm bantlar" ile "hiç bant yok" arasındaki olasılık farkına eşittir; bu, kodda kontrol edilir.
- Kod: `src/evaluation/band_shap.py`.

**İki model grubu açıklandı:**

- **Nihai model** (demodaki checkpoint): 12 doğrulama kişisinden 400 bölüm; test kümesi yeniden açılmadı.
- **Çapraz doğrulama modelleri:** her katın kendi test kişilerinden 800 bölüm.

Her bandın, doğru evrenin olasılığına ortalama katkısı (nihai model):

| Evre | delta | theta | alfa | sigma | beta | gama |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| W | +0,23 | −0,12 | +0,12 | −0,13 | +0,06 | +0,22 |
| N1 | −0,08 | −0,05 | +0,05 | −0,06 | +0,13 | +0,03 |
| N2 | **+0,53** | −0,02 | −0,13 | **+0,41** | −0,03 | −0,04 |
| N3 | **+0,76** | −0,01 | −0,02 | +0,03 | −0,01 | −0,01 |
| REM | +0,35 | **+0,45** | −0,03 | −0,11 | +0,01 | −0,01 |

**Yorum:**

- N3 delta bandına (yavaş dalgalar) dayanıyor.
- N2 delta ve sigma bandına dayanıyor; sigma, uyku iğciklerinin bandıdır.
- REM theta bandına dayanıyor.
- W'de alfa, beta ve gama ile birlikte delta da katkı yapıyor. Delta katkısının alın elektrodundaki göz hareketlerinden gelmesi **olası bir açıklamadır**; bu analizle kanıtlanmadı.
- N1 için baskın bir bant yok; bu, modelin N1'deki zayıflığıyla uyumlu.
- Çapraz doğrulama modelleri aynı deseni gösterdi.

SHAP modelin hangi bantlara dayandığını gösterir; kararın klinik doğruluğunu tek başına kanıtlamaz.

![SHAP bant × evre](figures/supplementary/02_shap_bant_sinif.png)

## 11. Tekrarlanabilirlik

Veri ham EDF'lerden yeniden indirilip hazırlandı. Bu yeniden kurulumla şu sonuçlar doğrulandı:

- **EDF dosyaları:** 306 / 306 SHA-256 eşleşti.
- **Eğitim istatistikleri:** Yayımlananlarla aynı.
- **06.3 dosyaları:** `scripts/verify_stage06_3.py` iki ayrı denetim yapar. 100 dosyanın SHA-256 özeti eşleşti. Ayrıca 6 koşunun en iyi ve son ağırlığı (12 ağırlık) yüklenip çalıştırıldı.
- **06.4 karşılaştırması:** sıfırdan eğitimde C10'un 1–5. epoch'ları, seed 20261211 ve 20261212'de 06.3 koşularıyla birebir aynı çıktı (karışıklık matrisleri dahil).
- **Nihai aday:** üç checkpoint'in doğrulama skorları testten önce birebir yeniden üretildi.

Nihai checkpoint'in SHA-256 özeti kilit dosyasında kayıtlıdır.

## 12. Sınırlılıklar ve gelecek çalışma

- N1 performansı düşük (F1 0,47).
- Tek kanal ve tek veri seti kullanıldı (Sleep Cassette, sağlıklı bireyler). Başka cihaz veya hasta gruplarına genelleme ölçülmedi.
- Resmi test kümesi 12 kişi ve kişiler arası değişkenlik büyük.
- Ek çapraz doğrulama kısaltılmış bütçeyle yapıldı. Ayrıca orijinal ayrımla kişi kesişimleri var (Bölüm 9.1).
- Hiperparametre taraması tek seed ve 3 epoch'la sınırlı bir duyarlılık deneyidir.
- **Klinik kullanım için değildir.**
- Gelecek çalışma: tam bütçeli iç içe çapraz doğrulama, daha çok kanal ve veri seti, N1'e yönelik yöntemler, gerçek zamanlı akış.

## Kaynakça

Tüm kaynaklar: [KAYNAKCA.md](KAYNAKCA.md).

## Ekler

- [Model kartı](../docs/MODEL_KARTI.md)
- [Proje devir rehberi](../docs/PROJE_DEVIR_REHBERI.md)
- [Kurulum rehberi](../docs/KURULUM_REHBERI.md)
- Aşama raporları: [04](ASAMA_04_RAPORU.md) · [05](ASAMA_05_RAPORU.md) · [05.1](ASAMA_05_1_RAPORU.md) · [06 pilot](ASAMA_06_PILOT_RAPORU.md) · [06.1](ASAMA_06_1_RAPORU.md) · [06.2](ASAMA_06_2_RAPORU.md) · [06.3](ASAMA_06_3_RAPORU.md) · [06.4](ASAMA_06_4_RAPORU.md) · [06.5](ASAMA_06_5_RAPORU.md) · [06.6](ASAMA_06_6_RAPORU.md) · [06.7-A](ASAMA_06_7A_RAPORU.md) · [06.7-B](ASAMA_06_7B_RAPORU.md) · [07](ASAMA_07_RAPORU.md)

Veri atfı: Kemp B. ve ark., Sleep-EDF Database Expanded, PhysioNet (doi:10.13026/C2X676). Goldberger A. ve ark., PhysioBank, PhysioToolkit and PhysioNet, Circulation 2000.
