# Model Kartı — E06 c5 (Aşama 07 nihai modeli)

| Alan | Değer |
| --- | --- |
| Görev | 30 sn EEG bölümünden 5 sınıflı uyku evresi (W, N1, N2, N3, REM) |
| Mimari | Nedensel CNN–LSTM: 1D-CNN (4.944) → LSTM 32 (10.496) → Dropout 0,15 → Lineer 5 (165); toplam 15.605 parametre |
| Ağırlık | [`experiments/cnn_lstm_stage06_6/E06_c5_s20261212/best.pt`](../experiments/cnn_lstm_stage06_6/E06_c5_s20261212/best.pt) |
| SHA-256 | `858ec738f879da77a0d5caf7a1cf895e60a8e3ee5b163bd642eb9dbbf5c59be4` |
| Kilit | [`configs/stage07_final.json`](../configs/stage07_final.json) |
| Çerçeve | PyTorch 2.15 (CPU), Python 3.12 |

## Girdi sözleşmesi

- **Kanal:** EEG Fpz–Cz, 100 Hz. Her bölüm 3.000 örnek (30 sn).
- **Normalizasyon:** Ortalama ve standart sapma `configs/stage03_training_statistics.json` → `runs.final.wake30` değerleri, yalnız eğitim kişilerinden.
- **Girdi biçimi:** (N, 5, 1, 3000) ve boolean maske (N, 5). Son konum hedef bölümdür.
- **Bağlam:** Aynı gecenin ardışık, sinyali geçerli en fazla 4 önceki bölümü. Eksik konumlar maskelenir. Gelecek bölüm kullanılmaz.
- **Çıkış:** 5 sınıf logit. Softmax ile olasılık elde edilir.
- **Yükleme:** Örnek kod [`app/inference.py`](../app/inference.py) dosyasındadır. Kod, yüklemeden önce checkpoint'in SHA-256 özetini kilitle karşılaştırır.

## Eğitim

- **Veri:** Sleep-EDF Expanded Sleep Cassette, 54 eğitim kişisi, 133.309 hedef bölüm (Wake30).
- **Ayarlar:** AdamW (öğrenme oranı 1e-3, weight decay 1e-4), batch 32, gradyan kırpma 1,0, seed 20261212.
- **Seçim:** Erken durdurma (patience 3) ve en iyi doğrulama Macro-F1'ın checkpoint'i.

## Değerlendirme

| Küme | Kişi | Bölüm | Macro-F1 | Accuracy | κ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Doğrulama | 12 | 65.082 | 0,7768 | 0,9132 | 0,8239 |
| Bağımsız test (tek koşu) | 12 | 65.377 | **0,7374** | 0,8995 | 0,7993 |

Test F1 değerleri:

| W | N1 | N2 | N3 | REM |
| ---: | ---: | ---: | ---: | ---: |
| 0,983 | 0,472 | 0,811 | 0,710 | 0,712 |

**Seçim ve ikincil sonuçlar.** Bu checkpoint testten önce, kilit dosyasındaki kurala göre seçildi: üç E06 c5 seed'i içinde doğrulama Macro-F1'ı en yüksek olan (`configs/stage07_final.json`). Değerlendirme betiği bu kuralı teste dokunmadan önce denetler. Diğer iki checkpoint, önceden tanımlanan ikincil seed karşılaştırmasında değerlendirildi: üç seed test Macro-F1 0,7344 ± 0,0034.

**Ek deneyler** (bu modeli değiştirmez; ayrıntılar proje raporunun 9–10. bölümlerinde):

- **4 katlı kişi bazlı çapraz doğrulama:** aynı tarifle sıfırdan eğitilen modeller Macro-F1 0,768 ± 0,008 verdi. Orijinal test kişileri bazı katlarda eğitime girdiği için bu sonuç resmi testin yerine geçmez.
- **Klasik model:** bant gücü + lojistik regresyon aynı katlarda 0,650 verdi.
- **Frekans bandı SHAP'ı:** bu model 400 doğrulama bölümünde açıklandı. N3 kararları delta bandına, N2 delta ve sigma bandına, REM theta bandına dayanıyor.

## Kullanım sınırları

- Ders ve araştırma amaçlıdır. **Klinik tanı veya karar için kullanılmamalıdır.**
- Yalnızca sağlıklı bireylerin ev tipi kayıtlarıyla (Sleep Cassette) eğitildi ve test edildi. Farklı cihaz, elektrot yerleşimi, örnekleme hızı veya hasta grubunda performans bilinmiyor.
- N1 tespiti zayıf. Kişiden kişiye Macro-F1 0,54–0,83 arasında değişiyor.
- Accuracy W bölümlerinin çokluğundan etkilenir. Karşılaştırmalarda Macro-F1 ve κ kullanılmalıdır.

## Veri atfı

Kemp B. ve ark., Sleep-EDF Database Expanded v1.0.0, PhysioNet. doi:10.13026/C2X676 (ODC-By 1.0). Kamuya açık veri setidir. Tüm kaynaklar: [KAYNAKCA.md](../reports/KAYNAKCA.md).
