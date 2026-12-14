# Windows kurulum rehberi

## 1–4. Git, Python ve bağımlılıklar

[Git for Windows](https://git-scm.com/install/windows) ve [Python 3.12 x64](https://www.python.org/downloads/windows/) kurun. Python Launcher kurulu olmalı. Özel depo erişimi için depo sahibinin davetini kabul edin.

```powershell
git --version
py -3.12 --version
git clone https://github.com/illydaltns/sleep-stage-classification.git
cd sleep-stage-classification
.\scripts\setup.ps1
```

Betik Python 3.12 x64 ile `.venv-repro` oluşturur ve PyTorch'un CPU paketini resmî paket dizininden kurar. Elle kurulum için aynı adımları proje kökünden uygulayın.

```powershell
py -3.12 -m venv .venv-repro
.\.venv-repro\Scripts\Activate.ps1
python -m pip install --index-url https://pypi.org/simple -r requirements.txt
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0+cpu
python -m pip check
python -m ipykernel install --sys-prefix --name sleep_stage --display-name "Python (Sleep Stage CPU)"
python -c "import mne, numpy, pandas, torch; print(torch.__version__, torch.version.cuda); assert torch.version.cuda is None"
```

Sonraki komutlar için etkin ortamda `python` kullanın. PowerShell betik yürütmeyi engelliyorsa aktivasyon gerektirmeden `.\.venv-repro\Scripts\python.exe` yolunu kullanarak Python komutlarını çalıştırabilirsiniz.

## 5. Veri setini indirme ve doğrulama

Kaynak [Sleep-EDF Database Expanded v1.0.0, PhysioNet, DOI 10.13026/C2X676](https://physionet.org/content/sleep-edfx/1.0.0/). Sleep Cassette EDF dosyaları `data/raw/sleep_edf/` altında düz bir dizinde bulunur. Betiği iki modda çalıştırın. İlk komut özgün 20 kişilik pilot manifestini, ikincisi tam koleksiyon manifestini oluşturur ve aynı yerel dosyaları yeniden kullanır.

```powershell
python src/data_acquisition/download_sleep_edf.py
python src/data_acquisition/download_sleep_edf.py --full-cassette
python src/data_processing/validate_dataset.py
python src/data_processing/dataset_inventory.py
python src/data_processing/dataset_inventory.py --full-cassette
```

Betik `RECORDS-v1`, `RECORDS`, `SC-subjects.xls` ve `SHA256SUMS.txt` dosyalarını `data/interim/` altına alır. İndirilen veya önceden yerleştirilmiş EDF dosyaları resmî SHA-256 değerleriyle kontrol edilir. Tam indirme 78 katılımcı, 153 PSG–hipnogram çifti ve 306 EDF bekler.

PhysioNet, veri tabanını [ODC Attribution 1.0](https://physionet.org/content/sleep-edfx/view-license/1.0.0/) ile sunar. Veri tabanı veya türevi paylaşılırsa lisans ve kaynağa atıf korunmalı, veri tabanından üretilen çalışmalar için de kaynak belirtilmelidir. Bu proje ham EDF'leri ve yeniden üretilen sinyal deposunu yerelde tutar.

## 6. Veri hazırlama

İndirme adımlarından sonra proje kökünde çalıştırın.

```powershell
python src/data_processing/prepare_dataset.py
python src/data_processing/quality_gate.py
python src/data_processing/audit_preparation.py
```

Hazırlık, `data/splits/pilot_subjects.json` ve `final_subjects.json` içindeki katılımcıları kullanır ve iki kanallı EEG deposunu `data/processed/eeg.npy` dosyasına, epoch üstverisini `data/processed/epochs.csv` dosyasına yazar. Kalite kapısı maskeleri ve eğitimden öğrenilen kanal ortalaması, standart sapma ve sınıf ağırlıklarını günceller. `configs/stage03_training_statistics.json` içindeki her senaryonun `row_sha256` değerini deney konfigürasyonundaki `fit_row_sha256` ile karşılaştırabilirsiniz. Hazırlık raporları yeniden üretilir ve süre ile kaynak ölçümleri makineye göre değişebilir.

## 7. Jupyter Notebook

```powershell
python -m jupyterlab
```

`notebooks/` içindeki 01–06.3 dosyalarını açın ve **Python (Sleep Stage CPU)** çekirdeğini seçin. Kaydedilmiş çıktılar veri indirmeden görüntülenebilir. Aşama 06.3 notebook'u yayımlanan CSV ve grafikleri kullanır. Aşama 01 notebook'u mevcut analiz özetini kullanır ve özet eksikse yerel EDF analizi yapar.

## 8. Mevcut modeli yükleme ve doğrulama

```powershell
python scripts/verify_model.py
python scripts/verify_stage06_3.py
```

İlk komut E02 CNN'i, ikinci komut altı CNN–LSTM koşusunun en iyi ve son ağırlığını `weights_only=True` ile CPU'da yükler. E06 temel model ve E04-B karşılaştırma modelidir. Ağırlık yolları [proje devir rehberinde](PROJE_DEVIR_REHBERI.md). CNN–LSTM girdisi en fazla beş nedensel epoch, tek Fpz–Cz kanalı ve epoch başına 3.000 örnek içerir. Gerçek EEG girişleri final/wake30 eğitim parametreleriyle standardize edilir.

## 9. Gerektiğinde eğitim

Hazırlanmış veriyle ve deney çıktılarını değiştirebileceğiniz ayrı bir klonda çalıştırın. Her eğitim kendi sonuçlarını ve ağırlıklarını yazar.

```powershell
python src/training/train_pilot_cnn.py
python src/evaluation/report_pilot_cnn.py
python src/training/train_cnn_experiments.py
python src/evaluation/report_cnn_experiments.py
python src/training/train_cnn_stage05_1.py --run-id E02_s20261212
```

Aşama 05'te tek koşu için eğitim komutuna `--experiment E02` ekleyin. 05.1 betiği argümansız çalıştırıldığında altı koşuyu ele alır ve tamamlanmış `evaluation.json` dosyası bulunan koşuları atlar. Altı koşuyu sıfırdan üretmek için ayrı klondaki `experiments/cnn_stage05_1/` klasörünü önce depo dışına arşivleyin, ardından betiği argümansız çalıştırın. Bütün koşuların yerel tahmin dosyaları oluşunca `python src/evaluation/report_cnn_stage05_1.py` ile toplu raporu oluşturun. Depodaki seçili ağırlıklar çıkarım içindir. Eğitim kaldığı yerden devam edecekse aynı koşunun kendi yerel devam checkpoint'i gerekir.

### Aşama 06 pilotu

[Pilot notebook'u](../notebooks/06_cnn_lstm_pilot.ipynb) kayıtlı metrik ve grafikleri açar. Grafiklerin yeniden üretilmesi için ham veriye ihtiyaç yoktur.

```powershell
python src/evaluation/report_cnn_lstm_pilot.py
python -m unittest discover -s tests -p test_stage_06.py -v
```

Pilotun yeniden üretilmesi için veri hazırlığını tamamladığınız ve Aşama 06 çıktılarını arşivlediğiniz ayrı bir çalışma kopyasında `python src/training/train_cnn_lstm_pilot.py` çalıştırın. Betik, E02 seed 20261210 kaynak ağırlığını okur ve en fazla 2.000 adım uygular. Mevcut pilot checkpoint’i veya değerlendirmesi varsa betik üzerine yazmayı reddeder.

### Aşama 06.3 kayıtlı sonuçları

`python src/evaluation/report_cnn_lstm_stage06_3.py` yayımlanan değerlendirme kayıtlarından grafik ve CSV sonuçlarını yeniden üretir. Kayıtlı sonuçların referans kopyalarını korumak için bu komutu ayrı bir çalışma kopyasında çalıştırın. Yeni deney protokolleri ve yerel devam checkpoint'lerinin kullanım koşulları [devir rehberinde](PROJE_DEVIR_REHBERI.md).

## 10. Testler

Veri indirmeden modeli, epoch mantığını ve seed parmak izlerini kontrol edebilirsiniz. Checkpoint testi sentetik veriyle geçici bir dizinde çalışır.

```powershell
python scripts/verify_model.py
python -m unittest discover -s tests -p test_stage_01.py -k EpochTests -v
python -m unittest discover -s tests -p test_stage_05_1.py -k test_initial_weights_match_per_seed_and_differ_across_seeds -v
```

Veri hazırlığından sonra `python -m unittest discover -s tests -v` çalıştırın. Aşama 05.1 toplu çıktı testi, rapor varsa yayımlanan ağırlıkları, deney geçmişini, sonuç tablolarını ve grafikleri de denetler.

## 11. Sık karşılaşılan hatalar

- `py -3.12` bulunamıyorsa x64 Python 3.12 kurulumunu ve Python Launcher kaydını kontrol edin.
- Bir EDF'nin SHA-256 özeti uyuşmuyorsa ilgili dosyayı inceleyin ve yalnızca bozuk kopyayı ayırdıktan sonra aynı indirme komutunu tekrarlayın.
- Manifest eksikse indirme betiğinin iki modunu da tamamlayın. Tam EDA özeti eksikse `dataset_inventory.py --full-cassette` çalıştırın.
- `eeg.npy` zaten varsa hazırlık betiği üzerine yazmaz. Sıfırdan hazırlık için temiz bir klon kullanın.
- Çekirdek görünmüyorsa `ipykernel install --sys-prefix` komutunu Jupyter'i başlattığınız ortamda tekrar çalıştırın.

## 12. Disk alanı ve donanım

SSD üzerinde en az 25 GB boş alan planlayın. EEG deposu yaklaşık 10 GB ve epoch üstverisi yaklaşık 62 MB yer kaplar. Ön işleme sırasında ölçülen tepe RSS 9,56 GiB olduğundan 16 GB RAM önerilir. Eğitim CPU üzerinde dört iş parçacığıyla ölçüldü ve Aşama 05'te tepe RSS en fazla 5,69 GiB oldu. GPU gerekmez.

## Ekip çalışması

```powershell
git switch main
git pull --ff-only origin main
git switch -c feature/eda-iyilestirme
git add notebooks/01_sleep_edf_eda.ipynb
git diff --cached
git commit -m "EDA notebook analizini güncelle"
git push -u origin feature/eda-iyilestirme
```

GitHub'da **Compare & pull request** ile hedefi `main` seçin. Değişikliğin amacını ve çalıştırdığınız kontrolleri açıklayın. Depo ayarlarından `main` için pull request ve inceleme gereksinimi uygulayın.

Çakışmada görev dalınızda `git fetch origin` ve `git merge origin/main` çalıştırın. `git status` ile çakışan dosyaları bulun, işaretli bölümleri düzenleyin ve kontrolleri çalıştırın. Çözülen dosyaları `git add` ile işaretleyip `git commit` ve `git push` çalıştırın. Birleştirmeyi bırakmak için `git merge --abort` kullanın.
