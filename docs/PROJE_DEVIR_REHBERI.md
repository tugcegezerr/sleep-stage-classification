# Uyku evresi sınıflandırma · Proje devir rehberi

## Başlangıç noktası

**Proje tamamlandı (Aşama 01–09).** [Proje raporu](../reports/PROJE_RAPORU.md) · [Model kartı](MODEL_KARTI.md) · Sunum: `streamlit run app/streamlit_app.py`. Nihai model E06 c5, seed 20261212 ([best.pt](../experiments/cnn_lstm_stage06_6/E06_c5_s20261212/best.pt)). Tek seferlik bağımsız testte Macro-F1 **0,7374**, accuracy 0,8995, κ 0,7993; üç seed test ortalaması 0,7344 ± 0,0034. Ayrıntılar [Aşama 07 raporunda](../reports/ASAMA_07_RAPORU.md).

[06.7-B aday kaydı](../experiments/cnn_lstm_stage06_7b/candidate.json) 06.6 c5 ağırlıklarını koruyor. 20261212 için ilk ek epoch, Macro-F1 değerini 0,774325’ten 0,776845’e çıkardı. Diğer iki seed başlangıç ağırlıklarını korudu.

| Seed | Toplam epoch | Doğrulama Macro-F1 | Ağırlık |
| --- | ---: | ---: | --- |
| 20261210 | 5 | 0,770859 | [best.pt](../experiments/cnn_lstm_stage06_6/E06_c5_s20261210/best.pt) |
| 20261211 | 8 | 0,770181 | [best.pt](../experiments/cnn_lstm_stage06_6/E06_c5_s20261211/best.pt) |
| 20261212 | 6 | 0,776845 | [best.pt](../experiments/cnn_lstm_stage06_6/E06_c5_s20261212/best.pt) |

SHA-256 değerlerini aday kaydındaki `sha256` alanıyla karşılaştırmak için depo kökünde PowerShell ile `Get-FileHash experiments/cnn_lstm_stage06_6/E06_c5_s*/best.pt -Algorithm SHA256` çalıştırın. 06.4–06.7-B için en iyi ve son ağırlıklar depoda, devam dosyaları ve örnek bazlı tahminler yerel arşivdedir.

## 06.3 başlangıç karşılaştırması

**E06, sonraki iyileştirme deneylerinin temel modeli. E04-B, düşük maliyetli karşılaştırma modeli.** E06 sıfırdan eğitilen CNN–LSTM, E04-B ise aynı boyuttaki LSTM başlığını dondurulmuş E02 CNN üzerine kurar. İkisi de Fpz–Cz tek kanalı ve en fazla beş nedensel 30 saniyelik epoch kullanır.

| Yöntem | Üç seed doğrulama Macro-F1 | Kullanım |
| --- | ---: | --- |
| E06 | 0,7681 ± 0,0080 | İyileştirme deneylerinin temel modeli |
| E04-B | 0,7617 ± 0,0041 | Düşük maliyetli karşılaştırma |

E06'nın en iyi tek koşusu seed 20261212 ile 0,7743 Macro-F1. Puanlar ortak 65.082 doğrulama hedefine aittir. E04-B ortalama N1 F1'da, E06 ise N3 ve REM F1'da önde. Ayrım 54 eğitim, 12 doğrulama ve 12 bağımsız test kişisinden oluşur. Bağımsız test kümesi, model ve protokol sabitlenene kadar saklanır.

## Tamamlanan aşamalar

| Aşama | Çıktı |
| --- | --- |
| 01–02.1 | [Pilot veri kontrolü](../reports/ASAMA_01_RAPORU.md), [yöntem analizi](../reports/ASAMA_02_RAPORU.md) ve [tam Sleep Cassette kapsamı](../reports/ASAMA_02_1_RAPORU.md) |
| 03 | [Sabit kişi ayrımı, sinyal deposu, kalite kapısı ve eğitim normalizasyonu](../reports/ASAMA_03_RAPORU.md) |
| 04–05.1 | [Pilot CNN](../reports/ASAMA_04_RAPORU.md), [tam veri CNN karşılaştırması](../reports/ASAMA_05_RAPORU.md) ve [eşit adımlı üç seed doğrulaması](../reports/ASAMA_05_1_RAPORU.md) |
| 06 | [Dondurulmuş CNN ile 2.000 adımlık nedensel CNN–LSTM pilotu](../reports/ASAMA_06_PILOT_RAPORU.md) |
| 06.1 | [1 ve 5 epoch ablatif karşılaştırması, kısmi fine-tuning, sıfırdan eğitim pilotu](../reports/ASAMA_06_1_RAPORU.md) |
| 06.2 | [Tek seed, beş epoch üst sınırı ve checkpoint seçimi](../reports/ASAMA_06_2_RAPORU.md) |
| 06.3 | [E04-B ve E06'nın üç seed doğrulaması](../reports/ASAMA_06_3_RAPORU.md) |
| 06.4 | [Sabit öğrenme oranı ve scheduler](../reports/ASAMA_06_4_RAPORU.md) · [Notebook](../notebooks/06_4_scheduler.ipynb) · [Config](../configs/cnn_lstm_stage06_4.json) · [Özet](../experiments/cnn_lstm_stage06_4/summary.csv) |
| 06.5 | [Tek ve çift EEG kanalı](../reports/ASAMA_06_5_RAPORU.md) · [Notebook](../notebooks/06_5_channels.ipynb) · [Config](../configs/cnn_lstm_stage06_5.json) · [Özet](../experiments/cnn_lstm_stage06_5/summary.csv) |
| 06.6 | [150 ve 300 saniye bağlam](../reports/ASAMA_06_6_RAPORU.md) · [Notebook](../notebooks/06_6_context.ipynb) · [Config](../configs/cnn_lstm_stage06_6.json) · [Özet](../experiments/cnn_lstm_stage06_6/summary.csv) |
| 06.7-A | [Sınıf ağırlıklandırması](../reports/ASAMA_06_7A_RAPORU.md) · [Notebook](../notebooks/06_7a_class_weight.ipynb) · [Config](../configs/cnn_lstm_stage06_7a.json) · [Özet](../experiments/cnn_lstm_stage06_7a/summary.csv) |
| 06.7-B | [Focal Loss ve CE](../reports/ASAMA_06_7B_RAPORU.md) · [Notebook](../notebooks/06_7b_focal_loss.ipynb) · [Config](../configs/cnn_lstm_stage06_7b.json) · [Özet](../experiments/cnn_lstm_stage06_7b/summary.csv) |
| 07 | [Nihai model ve bağımsız test](../reports/ASAMA_07_RAPORU.md) · [Kilit](../configs/stage07_final.json) · [Sonuçlar](../experiments/stage07_final_test/test_results.json) |

### 06.7-B sonuçlarını klonda kontrol etme

Kurulumdan sonra notebook hücrelerini sırayla çalıştırın. Ham veri gerekmez. Notebook, üç kaynak ile altı koşunun best ve last dosyalarının SHA-256 değerlerini kontrol eder. [Karar kaydı](../experiments/cnn_lstm_stage06_7b/decision.json) yalnız doğrulama kararını gösterir. Altı koşuda da ek epoch 0 seçildi. Yeniden eğitim veya bağımsız değerlendirme gerekmez.

## Kurulum ve kontrol

Windows x64, Python 3.12 ve Git kullanın. Özel depo için erişim davetini kabul ettikten sonra PowerShell'de çalıştırın.

```powershell
git clone https://github.com/illydaltns/sleep-stage-classification.git
cd sleep-stage-classification
.\scripts\setup.ps1
.\.venv-repro\Scripts\python.exe scripts/verify_stage06_3.py
.\.venv-repro\Scripts\python.exe -m jupyterlab
```

06.3 doğrulama betiği yayımlanan dosyaların SHA-256 özetlerini, altı koşunun en iyi ve son ağırlıklarını, değerlendirme eşleşmesini ve yapay girişte CPU çıkarımını kontrol eder. Ham veri gerektirmez. [06.3 notebook'u](../notebooks/06_3_cnn_lstm_coklu_seed.ipynb) ve kayıtlı grafikler aynı şekilde açılabilir. Veri indirme sırası, sabit ayrımla ön işleme ve test komutları [kurulum rehberinde](KURULUM_REHBERI.md).

## 06.3 karşılaştırma ağırlıkları

| Seed | Temel E06 | Karşılaştırma E04-B |
| --- | --- | --- |
| 20261210 | [stage06_2_E06_best.pt](../models/stage06_2_E06_best.pt) | [stage06_2_E04-B_best.pt](../models/stage06_2_E04-B_best.pt) |
| 20261211 | [stage06_3_E06_s20261211_best.pt](../models/stage06_3_E06_s20261211_best.pt) | [stage06_3_E04-B_s20261211_best.pt](../models/stage06_3_E04-B_s20261211_best.pt) |
| 20261212 | [stage06_3_E06_s20261212_best.pt](../models/stage06_3_E06_s20261212_best.pt) | [stage06_3_E04-B_s20261212_best.pt](../models/stage06_3_E04-B_s20261212_best.pt) |

[Seçim kaydı](../configs/cnn_lstm_stage06_3_selection.json) en iyi ve son yolları, konfigürasyonları, değerlendirme dosyalarını ve bütünlük özetlerini saklar. 20261210 için 06.2 ağırlıkları yeniden kullanıldı. [Koşu tablosu](../experiments/cnn_lstm_stage06_3/runs.csv) seed, adım ve maliyet bilgilerini içerir. Yeni deneyler için farklı çıktı dizini ve model adı kullanın. Optimizer ve RNG içeren devam dosyaları ile epoch başına doğrulama tahminleri yerel arşivde saklanır. E04-B ve E06 yayımlanan çıkarım ağırlıklarından yeni optimizer ile başlangıç yapılabilir. Birebir devam için aynı koşuya ait yerel devam dosyası gerekir.

## 07–09 yol haritası

Yeni deneylerde ortak seed'leri (20261210–20261212), E02 hedeflerini, 65.082 doğrulama örneğini ve birincil Macro-F1 ölçütünü koruyun. N1 precision, recall ve F1 ile N3/REM performansını, eşleştirilmiş katılımcı farklarını ve hesap maliyetini ayrıca raporlayın.

| Aşama | Kontrollü deney ve çıkış ölçütü |
| --- | --- |
| 07 | **Nihai model ve bağımsız değerlendirme.** Konfigürasyon, checkpoint, ön işleme ve karar ölçütlerini doğrulamada kilitleyin. Ayrılmış test kümesine ancak onay ve protokol kilidinden sonra tek nihai değerlendirme için geçin. |
| 08 | **Streamlit entegrasyonu.** Seçilen çıkarım hattını kanal sırası, normalizasyon ve eksik bağlam kontrolleriyle bağlayın. Model çıktısını model sürümü ve geçerli bağlamla gösterin. |
| 09 | **Sürüm ve devir.** Model kartını, veri atfını, bağımlılıkları, test raporunu ve doğrulanmış ağırlık özetlerini paketleyin. Temiz klonda CPU çıkarımı ve notebook görüntülemeyi doğrulayın. |

Aşama 07 (nihai seçim ve tek seferlik bağımsız test), 08 (Streamlit sunumu ve canlı demo) ve 09 (proje raporu, model kartı) tamamlandı. Test kümesi kullanıldığı için yeni model kararları artık bu test sonucuna bakılarak verilmemelidir.
