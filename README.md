# EEG ile uyku evresi sınıflandırma

## Projenin amacı

Sleep-EDF kayıtlarındaki 30 saniyelik EEG bölümlerini sınıflandırmak ve veri hazırlama ile eğitim kararlarının doğrulama başarısına etkisini ölçmek.

## Uyku evreleri

W (uyanıklık), N1, N2, N3 (derin uyku) ve REM. Orijinal 3 ve 4 etiketleri N3 altında birleştirilir. Hareket ve puanlanmamış bölümler eğitimden çıkarılır.

## Veri seti

[Sleep-EDF Database Expanded v1.0.0](https://physionet.org/content/sleep-edfx/1.0.0/) (kamuya açık veri seti) içindeki Sleep Cassette alt koleksiyonu 78 katılımcı, 153 gece ve 306 EDF dosyası içerir. Pilot ayrım 16 eğitim ve 4 doğrulama kişisinden oluşur. Nihai ayrım 54 eğitim, 12 doğrulama, 12 test kişisidir. Ayrımlar `data/splits/` altında saklanır. Bu projedeki ayrımlar, veri özetleri ve deney çıktıları Bob Kemp'in PhysioNet'te [ODC Attribution v1.0](https://physionet.org/content/sleep-edfx/view-license/1.0.0/) ile yayımlanan veri setinden üretilmiştir.

## Kullanılan teknolojiler

Python 3.12, NumPy, pandas, SciPy, MNE, PyTorch CPU, Matplotlib ve JupyterLab.

## Model mimarileri

Temel model, 100 Hz Fpz–Cz kanalından bir epoch alan 6.245 parametreli 1D-CNN'dir. Aşama 06 pilotu aynı CNN'i dondurup en fazla beş nedensel epoch'un özelliklerini tek yönlü LSTM ile birleştirir. Nihai model E06 c5 uçtan uca eğitilmiş nedensel CNN–LSTM'dir (15.605 parametre); Streamlit sunumu `app/` altındadır.

## Proje klasör yapısı

- `src/` veri indirme, hazırlama, eğitim ve değerlendirme kodu.
- `configs/` deney ayarları ve eğitim istatistikleri.
- `data/splits/` sabit katılımcı ayrımları. Ham ve işlenmiş veri yerelde üretilir.
- `notebooks/` Aşama 01–05.1 analizleri.
- `reports/` aşama, literatür ve yöntem raporları ile grafikler.
- `experiments/` deney ayarları, kayıplar ve doğrulama metrikleri.
- `models/` tamamlanmış koşuların seçili ağırlıkları ve Aşama 05.1'in en iyi ve son ağırlıkları.
- `scripts/`, `tests/`, `docs/` kurulum, doğrulama, test ve ekip rehberi.

## Tamamlanan aşamalar

- [01](reports/ASAMA_01_RAPORU.md) pilot kapsam ve veri bütünlüğü.
- [02](reports/ASAMA_02_RAPORU.md) yöntem analizi ve [02.1](reports/ASAMA_02_1_RAPORU.md) Sleep Cassette kapsamının genişletilmesi.
- [03](reports/ASAMA_03_RAPORU.md) katılımcı ayrımları, EEG deposu ve kalite denetimi.
- [04](reports/ASAMA_04_RAPORU.md) pilot CNN.
- [05](reports/ASAMA_05_RAPORU.md) nihai ayrımda üç CNN koşulunun karşılaştırılması.
- [05.1](reports/ASAMA_05_1_RAPORU.md) eşit adım bütçesiyle altı CNN koşusu ve üç seed üzerinden karşılaştırma.
- [06](reports/ASAMA_06_PILOT_RAPORU.md) E02 ile tek seed, 2.000 adım ve beş epoch bağlamlı CNN–LSTM pilotu.
- [06.1](reports/ASAMA_06_1_RAPORU.md) bağlam ablasyonu, kısmi fine-tuning ve sıfırdan eğitim pilotları.
- [06.2](reports/ASAMA_06_2_RAPORU.md) tek seed genişletilmiş eğitim ve checkpoint seçimi.
- [06.3](reports/ASAMA_06_3_RAPORU.md) E04-B ve E06 üç seed doğrulaması.
- [06.4](reports/ASAMA_06_4_RAPORU.md) Sabit öğrenme oranı ve scheduler.
- [06.5](reports/ASAMA_06_5_RAPORU.md) Tek ve çift EEG kanalı.
- [06.6](reports/ASAMA_06_6_RAPORU.md) 150 ve 300 saniye bağlam.
- [06.7-A](reports/ASAMA_06_7A_RAPORU.md) Sınıf ağırlıklandırması.
- [07](reports/ASAMA_07_RAPORU.md) Nihai model ve bağımsız test.
- 08 Streamlit sunumu ve canlı demo ([app/streamlit_app.py](app/streamlit_app.py)).
- 09 [Proje raporu](reports/PROJE_RAPORU.md) ve [model kartı](docs/MODEL_KARTI.md).
- [06.7-B](reports/ASAMA_06_7B_RAPORU.md) Focal Loss ve CE karşılaştırması · [Notebook](notebooks/06_7b_focal_loss.ipynb)

## Güncel proje durumu

**Proje tamamlandı (Aşama 01–09).** Özet: [Proje raporu](reports/PROJE_RAPORU.md) · [Model kartı](docs/MODEL_KARTI.md). Sunum ve canlı demo: `streamlit run app/streamlit_app.py`. Nihai model E06 c5, seed 20261212 ([best.pt](experiments/cnn_lstm_stage06_6/E06_c5_s20261212/best.pt)); testten önce kilitli kurala göre seçildi. Bağımsız testte Macro-F1 **0,7374**, accuracy 0,8995, κ 0,7993. Önceden tanımlanan ikincil seed karşılaştırması: 0,7344 ± 0,0034. Ek deneyler (modeli değiştirmez): 4 katlı kişi bazlı çapraz doğrulama 0,768 ± 0,008, klasik model 0,650, hiperparametre duyarlılık taraması ve frekans bandı SHAP'ı. [Kaynakça](reports/KAYNAKCA.md). Ayrıntılar [Aşama 07 raporunda](reports/ASAMA_07_RAPORU.md).

[Aday kaydı](experiments/cnn_lstm_stage06_7b/candidate.json) · [Ağırlıklar ve yol haritası](docs/PROJE_DEVIR_REHBERI.md)

## Gerçek deney sonuçları

- Aşama 04 pilot doğrulama accuracy 0,9402, Macro-F1 0,7760.
- Aşama 05 E01 (tam eğitim) accuracy 0,8934, Macro-F1 0,6960.
- Aşama 05 E02 (eğitimde Wake kırpma) accuracy 0,8924, Macro-F1 0,7053 ve N1 F1 0,3582.
- Aşama 05 E03 (sınıf ağırlıkları) accuracy 0,8235, Macro-F1 0,6839 ve N1 recall 0,6642.
- Aşama 05.1 en iyi ağırlıkların doğrulama Macro-F1 ortalaması ve örneklem standart sapması E01 için 0,6932 ± 0,0050, E02 için 0,7055 ± 0,0029 (üç seed). E01_s20261212'nin 1.557,35 dakikalık duvar süresi eğitim kesintisini içerdiği için süre karşılaştırmasından çıkarıldı.
- Aşama 06 tek seed pilotunda aynı 65.082 doğrulama hedefinde Macro-F1 0,7493, N1 F1 0,4396 ve REM F1 0,7522 ölçüldü. Pilot, doğrulamada seçilmiş E02 CNN ağırlığından başlatıldı.
- Aşama 06.3'te E06 ortalama Macro-F1 **0,7681 ± 0,0080**, E04-B **0,7617 ± 0,0041**. E06'nın en iyi koşusu seed 20261212 ile **0,7743**.
- Aşama 06.4'te ek eğitim ortalamayı 0,768'den 0,772'ye çıkardı, 06.6'da 5 bölüm bağlamlı E06 c5 adayı (0,7726 ± 0,0037) seçildi. LR zamanlayıcı, ikinci kanal, 10 bölüm bağlam, sınıf ağırlığı ve Focal Loss fayda göstermedi.
- **Aşama 07 bağımsız test (12 kişi, tek koşu):** nihai model Macro-F1 **0,7374**, accuracy 0,8995, κ 0,7993. İkincil seed karşılaştırması 0,7344 ± 0,0034.

## Projenin sınırlılıkları

Test kümesi yalnız 12 kişidir ve kişi bazında Macro-F1 0,54–0,83 arasında değişir. Model yalnız sağlıklı bireylerin Sleep Cassette kayıtlarıyla eğitildi; klinik kullanım için değildir. CNN–LSTM tek EEG kanalı ve en fazla beş nedensel epoch kullanır. N1 performansı sınıf dengesizliğine duyarlıdır.

## Kurulum ve çalıştırma

Windows x64 ve Python 3.12 ile proje kökünde `./scripts/setup.ps1` çalıştırın. Ardından `./.venv-repro/Scripts/python.exe scripts/verify_stage06_3.py` ile altı CNN–LSTM koşusunun ağırlıklarını doğrulayın. [Kurulum rehberi](docs/KURULUM_REHBERI.md) veri hazırlama, notebook, test ve eğitim komutlarını içerir. Sunumu açmak için `./.venv-repro/Scripts/streamlit.exe run app/streamlit_app.py` çalıştırın; canlı demo `data/processed/eeg.npy` gerektirir, diğer bölümler yalnız depodaki sonuç dosyalarıyla çalışır. Demoyu gerçek kayıt olmadan denemek için `./.venv-repro/Scripts/python.exe scripts/make_synthetic_night.py` sentetik bir gece (`data/synthetic/` altında PSG + hipnogram EDF) üretir; bu dosyalar demoda "Kendi EDF dosyamı yükleyeceğim" seçeneğiyle yüklenebilir.

## Ekip üyelerinin GitHub üzerinden çalışma yöntemi

Güncel `main` üzerinden görev dalı açın ve değişiklikleri pull request ile incelemeye gönderin. Erişim, dal koruması ve çakışma çözümü [kurulum rehberinde](docs/KURULUM_REHBERI.md#ekip-çalışması) açıklanır.

