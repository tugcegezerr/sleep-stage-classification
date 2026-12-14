# Aşama 07 — Nihai model ve bağımsız test

**Nihai model: E06 c5, seed 20261212.** Ayrılmış 12 kişilik test kümesinde Macro-F1 **0,7374**, accuracy 0,8995, Cohen κ 0,7993. Üç seed'in test ortalaması 0,7344 ± 0,0034 (örneklem SS). Test kümesi yalnız bir kez değerlendirildi. Sonuçlar modeli seçmek için kullanılmadı.

## Kilitlenen protokol

Testten önce [stage07_final.json](../configs/stage07_final.json) yazıldı. Dosya model, checkpoint, seçim kuralı, metrikler ve test hedeflerini sabitler.

- **Model:** E06 c5. CNN–LSTM, Fpz–Cz tek kanal, 5 nedensel 30 sn'lik bölüm (150 sn), LSTM 32, dropout 0,15, 15.605 parametre. Normalizasyon final/wake30 eğitim istatistikleri.
- **Aday:** [06.7-B candidate.json](../experiments/cnn_lstm_stage06_7b/candidate.json) (SHA-256 kilitte). 06.4–06.7-B'nin hiçbiri bu üç checkpoint'i doğrulamada geçemedi.
- **Seçim kuralı:** Üç adaydan doğrulama Macro-F1'ı en yüksek olan. Seed 20261212, 0,776845.
- **İkincil sonuç:** Diğer iki seed aynı test hedeflerinde raporlanır. Test sonucu seçimi değiştirmez.
- **Test hedefleri:** `final_role == test` ve `valid`. Wake kırpması yok, doğrulamayla aynı kural. Nedensel bağlam aynı gecenin `signal_valid` bölümlerinden kurulur.
- **Tek kullanım:** [Değerlendirme betiği](../src/evaluation/evaluate_stage07_test.py) `test_results.json` varsa çalışmayı reddeder.

## Değerlendirme öncesi kontrol

Üç checkpoint de bu makinede (veri yeniden indirilip hazırlandı) kayıtlı doğrulama Macro-F1 ve karışıklık matrislerini **birebir** yeniden üretti: 0,770859, 0,770181, 0,776845. Kontrol geçmeseydi betik teste geçmeden dururdu. Test kişileri eğitim ve doğrulama kişileriyle kesişmiyor.

## Sonuçlar

Test: 65.377 bölüm, 12 kişi, 24 gece. Destekler W 44.604, N1 3.532, N2 10.866, N3 1.980, REM 4.395.

| Seed | Doğrulama Macro-F1 | Test Macro-F1 | Test accuracy | Test κ |
| --- | ---: | ---: | ---: | ---: |
| 20261210 | 0,7709 | 0,7308 | 0,8919 | 0,7783 |
| 20261211 | 0,7702 | 0,7351 | 0,8990 | 0,7983 |
| **20261212 (nihai)** | **0,7768** | **0,7374** | **0,8995** | **0,7993** |
| Ortalama ± SS | 0,7726 ± 0,0037 | 0,7344 ± 0,0034 | 0,8968 ± 0,0043 | 0,7919 ± 0,0119 |

Doğrulamada en yüksek olan seed testte de en yüksek çıktı. Doğrulamadan teste ortalama düşüş yaklaşık 0,038 Macro-F1.

| Evre | Precision | Recall | F1 |
| --- | ---: | ---: | ---: |
| W | 0,985 | 0,980 | 0,983 |
| N1 | 0,465 | 0,480 | 0,472 |
| N2 | 0,804 | 0,817 | 0,811 |
| N3 | 0,649 | 0,782 | 0,710 |
| REM | 0,755 | 0,674 | 0,712 |

Nihai model, balanced accuracy 0,7467, weighted-F1 0,9001.

![Karışıklık matrisi](../experiments/stage07_final_test/figures/01_test_karisiklik.png)
![Evre F1](../experiments/stage07_final_test/figures/02_sinif_f1.png)
![Katılımcılar](../experiments/stage07_final_test/figures/03_test_katilimcilar.png)
![Seed karşılaştırması](../experiments/stage07_final_test/figures/04_seed_karsilastirma.png)

## Yorum

- **N1 en zor evre.** Gerçek N1'lerin %33'ü N2, %12'si W olarak tahmin edildi. N1, W ile N2 arasında geçiş evresidir ve uzmanlar arasında da en az uyuşulan evredir.
- **N3 ve REM** doğrulamaya göre en çok düşen evreler. N3'ün %18'i N2'ye kayıyor, REM'in %14'ü N1'e, %12'si N2'ye.
- **Accuracy yüksek görünüyor** (0,90), çünkü test bölümlerinin %68'i W. Bu yüzden birincil ölçüt sınıfları eşit tartan Macro-F1.
- Doğrulama ile test arasındaki fark, 12 farklı kişiye genellemenin maliyetidir. Tek kanal ve 150 sn bağlamla elde edildi. Klinik kullanım için yeterli değildir; ders/araştırma gösterimidir.

## Dosyalar

- [test_results.json](../experiments/stage07_final_test/test_results.json): kilit, doğrulama kontrolü, üç seed'in tüm test metrikleri, sınıf ve kişi skorları, karışıklık matrisleri.
- [metrics.csv](../experiments/stage07_final_test/metrics.csv), [summary_by_seed.csv](../experiments/stage07_final_test/summary_by_seed.csv), [test_participants.csv](../experiments/stage07_final_test/test_participants.csv).
- `test_predictions_s*.csv`: bölüm bazında test tahminleri (Streamlit sunumundaki hipnogram için).
- [Rapor ve grafik kodu](../src/evaluation/report_stage07.py).
