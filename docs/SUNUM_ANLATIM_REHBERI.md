# Sunum anlatım rehberi

Uygulama `streamlit run app/streamlit_app.py` ile açılır. Önerilen toplam süre yaklaşık 15 dakika: 12 dakika anlatım, 3 dakika demo. Her bölüm için bir ana mesaj ve "Sorulursa" notları aşağıda.

## Ana akış (1–8)

**1 · Problem ve amaç** (1 dk)
Uzmanlar bir geceyi 30 sn'lik yaklaşık 1.000 bölüme ayırıp elle puanlıyor. Biz bunu tek EEG kanalıyla otomatik yapıp hiç görülmemiş kişilerde ölçtük. "Sunumun akışı" şemasıyla yol haritasını gösterin.

**2 · Veri seti** (1 dk)
Sleep-EDF: 78 kişi, 153 gece. Kayıtların %69'u uyanıklık; bu yüzden Wake30 kırpması yapıldı. N1 ve N3 az görülüyor.

**3 · Ön işleme ve ayrım** (1,5 dk)
Kişi bazlı 54 / 12 / 12 ayrımı. Normalizasyon yalnız eğitim kişilerinden hesaplandı. Model nedensel bağlam kullanıyor: önceki 4 bölüm.
- *Sorulursa:* Kişi bazlı ayrım olmasaydı model kişiyi tanıyarak skor kazanırdı (veri sızıntısı).

**4 · Model mimarisi** (2 dk)
Şemayı soldan sağa okuyun:
- 5 bölüm × 3.000 örnek girer.
- 3 CNN bloğundan geçip 48 sayılık özellik vektörüne iner.
- LSTM bu vektörleri sırayla okur (32 gizli birim).
- Dropout ve Linear katmandan sonra 5 olasılık çıkar.

Tabloda her katmanın görevini gösterin.
- *Sorulursa:* CNN ağırlıkları 5 bölümde ortak. Toplam 15.605 parametre.

**5 · Eğitim** (1,5 dk)
Eğitim adımı şemasını okuyun: ileri yayılım → çapraz entropi → geri yayılım → gradyan kırpma → AdamW. Ardından erken durdurma: en iyi epoch 6 (0,7768); sonraki 3 epoch iyileşmediği için eğitim durdu.

**6 · Deneyler** (1,5 dk)
Her satır bir soru. Ana sonuçlar:
- Bağlam eklemek en büyük kazancı verdi (+0,048).
- Uçtan uca eğitim seçildi.
- İkinci kanal, uzun bağlam ve N1 için kayıp ayarları elendi.

**7 · Deney ayrıntıları** (isteğe bağlı)
Soru gelirse ilgili sekmeyi açın. Seed bazında bakmak, küçük farkların rastlantı olup olmadığını gösteriyor.

**8 · Nihai model ve test** (2 dk)
Seçim → kilit → denetim → tek koşu. Test sonuçları: Macro-F1 0,737, accuracy 0,90, κ 0,80. Ardından "Hangi sayı neyi ölçüyor?" tablosunu gösterin.
- *Sorulursa:* Nihai modele neden çapraz doğrulama (CV) yapmadınız? CV bir tarifi değerlendirir; nihai model ise kilitlenip bağımsız testle ölçüldü. CV'yi tarifin kararlılığını görmek için sonradan ek olarak yaptık. CV'de orijinal test kişileri bazı katlarda eğitime girdiği için resmi sonucun yerine geçmez.

## Destekleyici analizler (9–11)

**9 · Ek deneyler**
- 4 katlı CV sonucu 0,768 ± 0,008: tarif kararlı.
- Klasik modelin Macro-F1'ı 0,650; CNN–LSTM 78 kişinin 76'sında daha iyi.
- Hiperparametre taramasında en etkili ayar öğrenme oranı çıktı.

**10 · SHAP**
Isı haritasında hangi evrenin hangi banda dayandığını gösterin:
- N3 → delta
- N2 → delta + sigma (iğcikler)
- REM → theta
- N1'de baskın bir bant yok.

Nihai model 12 **doğrulama** kişisinde açıklandı; test kümesi yeniden açılmadı.

**11 · Tekrarlanabilirlik**
Dosyaların SHA-256 özetleri doğrulandı ve nihai aday başka bir bilgisayarda birebir yeniden üretildi.

## Demo ve kapanış (12–13)

**12 · Canlı demo** (3 dk)
1. Arşivden bir test gecesi açılır: uyku raporu, evre süreleri ve hipnogramı gösterin.
2. Bir N3 anı seçin; olasılıkları ve SHAP grafiğini gösterin (delta kararı destekliyor).
3. İsterseniz "İleri analiz" panelinde gürültüyü artırın: model W'ye kayar.

Kendi dosya için `scripts/make_synthetic_night.py` ile sentetik bir gece üretilebilir.

**13 · Sonuç**
- Başarılar: 0,737 test sonucu, kilitli protokol, açıklanabilirlik.
- Sınırlılıklar: N1 zayıf, tek kanal, 12 test kişisi.
- Gelecek çalışma.
