# Streamlit sunum uygulaması: revizyon raporu

Tarih: 2026-12-13 · Dosya: `app/streamlit_app.py`

## Korunanlar

- 13 bölüm, sırası ve adları.
- Renk paleti: kartlar, evre renkleri, vurgu turuncusu, açık zeminler, siyah yazı. Yeni öğeler yalnız mevcut tonları kullanır.
- Model ağırlıkları, kilit dosyası, test sonuçları ve deney çıktıları. Hiçbiri değiştirilmedi; model yeniden eğitilmedi.
  - Nihai checkpoint SHA-256 değeri kilitteki değerle aynı: `858ec738…59be4`.
- Bütün deney tabloları, grafikleri ve sekmeleri.
- SHAP hesapları ve canlı demo: EDF yükleme, arşiv gecesi, rapor, hipnogram, olasılıklar, uzman karşılaştırması ve bölüm bazında SHAP.

## Değişenler

| Bölüm | Değişiklik |
|---|---|
| Kenar çubuğu | Bölümler dört başlık altında gruplandı: Giriş ve veri (01–03), Yapay sinir ağı ve eğitim (04–05), Deneyler ve değerlendirme (06–09), Açıklanabilirlik ve uygulama (10–13). Seçili bölüm açık mavi zeminle gösteriliyor. |
| Tümü | Başlığın altına "ne yaptık, neden, sonuç" özetini veren tek paragraflık giriş eklendi. Sayfanın üstüne "Bölüm k / 13" göstergesi eklendi. Alttaki düğmeler artık önceki ve sonraki bölümün adını gösteriyor. Kenar çubuğuna akış notu eklendi: ana akış 1–8, destekleyici analizler 9–11, demo ve kapanış 12–13. |
| 1 · Problem | "Sunumun akışı" şeması eklendi: Veri → Model → Deneyler → Test → Demo. |
| 3 · Ön işleme | Açılır paneldeki bilgi görünür hale getirildi. Dört adım şema olarak gösteriliyor; kümelerin rolü ve "neden böyle?" iki sütunda. |
| 3 · Ön işleme (ek) | Klasik modelin 20 elle çıkarılmış özelliği için korelasyon matrisi eklendi (köşegen 1). Hesap yalnız eğitim kişilerinin Wake30 bölümleriyle yapıldı (133.309 bölüm): `scripts/feature_correlation.py` → `reports/data_preparation/feature_correlation.csv`. |
| 4 · Mimari | EEG girdisinden 5 sınıflı çıktıya kadar bütünleşik bir şema eklendi. Her blokta tensör boyutu yazıyor. Katman tablosu eklendi: Conv1D, BatchNorm, ReLU, MaxPool, özellik vektörü, LSTM, Dropout, Linear + Softmax; her biri için çıkış boyutu, parametre sayısı ve görevi. |
| 5 · Eğitim | Eğitim adımı şeması eklendi: ileri yayılım → kayıp → geri yayılım → gradyan kırpma → AdamW. Mevcut Macro-F1 eğrisinin yanına doğrulama kaybı eğrisi eklendi. "Her deney 3 seed" ifadesi "ana deneyler (Aşama 05–06.7) 3 seed" olarak düzeltildi, çünkü ek deneylerde tek seed kullanıldı. |
| 6 · Deneyler | Tabloya her deneyin araştırma sorusu eklendi. |
| 8 · Test | Seçim → kilit → denetim → tek koşu şeması eklendi. "Hangi sayı neyi ölçüyor?" tablosu eklendi: doğrulama, bağımsız test, ikincil seed karşılaştırması, 4 katlı çapraz doğrulama ve hiperparametre taraması ayrı satırlarda; her satırda veri, seed sayısı ve rol yazıyor. |
| 12 · Demo | Açılışta arşivdeki bir test gecesi gelir, böylece sonuçlar hemen görünür. Bölüm inceleme yalnız zaman seçimi gösterir. Genlik, gürültü ve bağlam ayarları "İleri analiz" panelinde. Ayar değiştirilmezse grafikler yalnız orijinal sinyali ve evre renkli olasılıkları gösterir. Yükleme notuna sentetik gece betiği eklendi. |

## Doğrulama

- **Mimari boyutları ve parametreleri** koddan hesaplandı (`pilot_cnn.py`, `cnn_lstm.py`):

  | Blok | Çıkış boyutu | Parametre |
  |---|---|---|
  | CNN blok 1 | 12×250 | 408 |
  | CNN blok 2 | 16×125 | 1.776 |
  | CNN blok 3 | 24×125 | 2.760 |
  | LSTM | 32 | 10.496 |
  | Linear | 5 | 165 |
  | **Toplam** | | **15.605** |

- **Tablodaki sayılar** sonuç dosyalarından okunuyor: `test_results.json`, `cnn_lstm_cv_rep/folds.csv`, `hparam_sweep_rep/summary.csv`.
  - Doğrulama ortalaması 0,7726 (3 seed).
  - Test 0,7374.
  - İkincil seed karşılaştırması 0,7344 ± 0,0034.
  - Çapraz doğrulama 0,768 ± 0,008.
  - Tarama 0,737–0,764.
- **Tarayıcı:** 13 bölüm sırayla açıldı, hiçbirinde hata yok.
- **Demo, arşiv gecesi:** 2.700 bölüm puanlandı; uzmanla uyum %89,4.
- **Demo, ileri analiz:** gürültü 60 µV yapılınca model N3 yerine W dedi; bilgi notu göründü.
- **Testler:** 46 test, 38 geçti. 8 hata revizyondan önce de vardı; ham veri ve aşama çıktıları bu bilgisayarda olmadığı için oluşuyor.

## Çözülemeyen veya bilerek yapılmayanlar

- **EDF yükleme ekranı** tarayıcı panelinden denenemedi, çünkü dosya yükleme aracı yok. Yükleme, doğrulanmış okuma yolunu (`inference.read_night`) kullanıyor.
- **SHAP için beeswarm ve waterfall grafikleri eklenmedi.** Kayıtlı sonuçlar evre bazında ortalama bant katkıları. Demodaki tek bölüm açıklaması zaten bir waterfall eşdeğeri: katkılar, olasılık farkına toplanıyor.
- **Bölüm 6 ve 7 ayrı kaldı.** 6 genel tablo, 7 seed bazında ayrıntı; ikisi aynı deneylerin iki düzeyi.
