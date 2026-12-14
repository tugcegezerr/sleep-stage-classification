# Veri ayrımı protokolü

20 kişinin tamamında beş evre var, N1 desteği 31–303. Gece başına ve kişi başına yük farklı. Aynı kişinin tüm geceleri her eğitim koşusunda aynı role atanır. Rastgele epoch ayrımı komşuluk ve kişi kimliği sızıntısına yol açabilir. [U-Time](https://arxiv.org/abs/1910.11162) · [GroupKFold](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupKFold.html)

- **Sabit 14/3/3** her aday için bir ilk eğitim, hızlı hata ayıklama. Üç test kişisiyle tek kişinin etkisi büyük, sonuç dar kapsamlı. Test katı saklanır, seçim yalnızca üç doğrulama kişisinde yapılır.
- **Önerilen dört dış grup katı** yaklaşık 5 test kişisi/kat, kalan 15 kişi içinde yaklaşık 12 eğitim/3 doğrulama. Her zorunlu aday için dört eğitim ve kişi başına tek dış tahmin. Tüm adaylar aynı önceden sabitlenmiş katları kullanır. Sabit deney kuralları önceden kayda geçer. Model/erken durdurma/kanal veya ağırlık seçimi yalnızca dış katın eğitim tarafındaki doğrulama ile yapılır. Dış sonuçlar önceden tanımlanmış adayların karşılaştırması ve doğrulamayla seçilen prosedürün ölçümü olarak raporlanır. Dış sonuca göre yeniden ayar yapılırsa yeni bağımsız test gerekir.
- **LOSO** 20 eğitim/aday, her seferinde bir test kişisi. Geniş dış kişi kapsaması ve yakın eğitim boyutları sağlar, tek kat skoru oynaktır ve eğitimler örtüşür. Zorunlu kapsam için dört kat daha uygun.
- Bölme öncesinde sınıf adetlerini kişi vektörü olarak denetle. Grup tabanlı stratifikasyon veya önceden belirlenmiş kişi düzeyi dengeleme ölçütüyle N1, toplam epoch ve sınıf desteğini dağıt. Kat ataması ve tohum onaydan sonra sabitlenir. Fold kalibrasyonu test metrikleriyle yapılmaz.
- Zaman dizisinde kişi, PSG kimliği, veri rolü ve ardışık 30 saniye koşulu birlikte zorunlu. Eğitimde M/? veya kırpma ile çıkarılan aralıklar diziyi böler. Test ve sunumda uzman etiketi maske olarak yalnızca metrikte kullanılır. Bağlamı kesecek kesintiler yalnızca sinyalden belirlenir, böylece gerçek etiket test çıkarımına girmez. Kısa başlangıçta padding maskesi veya sıfırlanmış durumla hedef kapsaması korunur.

Kullanıcı onayı gerektiren karar kat sayısı, geliştirme/test tasarımı ve bütçedir. Bu dosya protokoldür, kişi ataması üretilmedi.

