# Streamlit canlı sunum tasarımı

Arşiv PSG yükleme ve artımlı gösterim, ilk ders sunumu için uygulanabilir. Eğitimde ve model seçiminde görülmemiş kişinin PSG’si onaylı protokolden ayrılır. Model, sınıf sırası, EDF kanal/montajları, örnekleme hızı, birim, eğitim normalizasyon istatistikleri ve varsa filtre durum sözleşmesi birlikte sürümlenir.

1. PSG yüklenir. Dosya türü, başlangıç ve kanal sözleşmesi doğrulanır. Eksik kanal ve zaman kopması açıkça gösterilir.
2. Eğitimle aynı kalibrasyon ve sabit ölçekleme, ardından tam 30 saniyelik pencereler. Tek yönlü bağlam ve kısa başlangıç politikası aynı tutulur. Artımlı tahminde gelecek epoch kullanılmaz.
3. Beş sınıf olasılıkları ve tahmini hipnogram gösterilir. Wake ve uyku süreleri geçerli tahminlerin 30 sn toplamıdır. Boşluklar ve son eksik bölüm ayrıca sayılır.
4. İsteğe bağlı EDF+ dosyası tahminden sonra ve ayrı akışta yüklenir. Zaman/kimlik eşleşmesi doğrulanır. Gerçek hipnogram tahminin girdisi olamaz ve tahmin ön işleme sınırlarını değiştiremez.
5. Uzman M/? aralıkları ve sinyal kalitesi yetersiz bölümler farklı açıklamalarla görünür. M/? yalnızca uzman karşılaştırma paydasından çıkarılır. Kapsama yüzdesi ve geçerli bölüm ölçütleri birlikte gösterilir.

Tam PSG dosyasının yüklenmesi gerçek sensör akışıyla aynı değildir. İleride akışta ilk tahmin için 30 saniye veri, işleme ve arayüz gecikmesi gerekir. Büyük EDF aktarımı için bir gece bloklu okunur, tarayıcıya hipnogram ve gerektiğinde küçültülmüş önizleme verilir. Girdi verisi ve hipnogram oturum bazında tutulur. Sunum araştırma/ders gösterimidir. Sinyal sözleşmesi, gösterim gecikmesi ve test kişisi kullanımı onay bekler.

