# MammosighTR Veri Setinde Çoklu Görünüm Bağlamsal Füzyonu ve Hibrit Topluluk Öğrenmesi ile Mamografi BI-RADS Sınıflandırması

Bu açık kaynaklı yazılım deposu, T.C. Sağlık Bakanlığı Ulusal Kanser Tarama Programı (KETEM) kapsamında derlenen **MammosighTR (`MG_EGITIM_1`)** ulusal mamografi veri kümesi (Koç ve ark., 2025) üzerinde üç sınıflı klinik triyaj odaklı **BI-RADS sınıflandırması (`BI-RADS 0`, `BI-RADS 1-2`, `BI-RADS 4-5`)** gerçekleştirmek amacıyla geliştirilmiş veri ön işleme, derin öğrenme model eğitimi, vaka bazlı çoklu projeksiyon (multi-view) bağlamsal füzyon, ağırlıklı klinik logit kalibrasyonu ve Grad-CAM açıklanabilirlik (XAI) betiklerini barındırmaktadır.

## 1. Depo Yapısı ve İçerik

| Dosya Adı | İçerik ve Metodolojik Kapsam |
| :--- | :--- |
| `mammosight_dataset_prep.ipynb` | **Akışlı DICOM Ön İşleme ve Veri Hazırlama:** Çok parçalı DICOM arşivlerinin yerel diske bütünüyle açılmadan `stream-unzip` ile akışlı okunması, vaka numarası (`case_id`) bazında tabakalı (%70 eğitim, %15 doğrulama, %15 test) veri ayrımı, fotometrik polarite düzeltmesi (`MONOCHROME1` -> `MONOCHROME2`), bağlı bileşen analizi ile kurşun yön etiketi temizliği, en-boy oranını koruyan 512x512 letterbox ölçekleme ve 3 kanallı çoklu kontrast kodlama (Gamma + CLAHE Fine + CLAHE Detail/Unsharp). |
| `mammosight_yolov8.ipynb` | **YOLOv8m-cls Eğitimi ve Değerlendirmesi:** C2f tabanlı YOLOv8m-cls mimarisinin 2 aşamalı progresif çözünürlük (Aşama 1: 512x512 [50 ep], Aşama 2: 576x576 FixRes [12 ep]) stratejisiyle eğitimi, çok ölçekli test zamanı veri artırma (TTA), vaka bazlı 4-yön (`RCC`, `LCC`, `RMLO`, `LMLO`) bağlamsal olasılık füzyonu ve ağırlıklı klinik logit kalibrasyonu. |
| `mammosight_yolo11.ipynb` | **YOLO11m-cls Eğitimi ve Değerlendirmesi:** C3k2 ve C2PSA (Kısmi Öz-Dikkat) bloklarına sahip YOLO11m-cls mimarisinin 2 aşamalı (512x512 -> 576x576 FixRes) eğitimi, TTA çıkarımı, vaka bazlı 4-yön bağlamsal füzyon ve klinik logit kalibrasyonu. |
| `mammosight_efficientnet.ipynb` | **EfficientNet-B0 (GeM + Kalite MLP) Eğitimi ve Değerlendirmesi:** Genelleştirilmiş Ortalama Havuzlama (`GeM`) ve 12 boyutlu görüntü kalitesi/konumlandırma öznitelik vektörünü işleyen yardımcı MLP kolu ile zenginleştirilmiş EfficientNet-B0 mimarisi; `FocalCrossEntropyLoss`, `ModelEMA` ve `CoarseDropout` düzenlileştirmesi. |
| `mammosight_sota_ensemble.ipynb` | **Hibrit Topluluk Öğrenmesi (Ensemble) ve Grad-CAM Analizi:** `ConvNeXt-Small (GeM + Quality-MLP)` ve `YOLO11m-cls` (ve isteğe bağlı üçüncü üye olarak `EfficientNet-B0`) modellerinin olasılık düzeyinde dışbükey ağırlıklı birleştirilmesi, vaka bazlı 4-yön çoklu görünüm füzyonu ve sınıf bazlı Grad-CAM görsel açıklanabilirlik haritalarının (`mammosight_gradcam.png`) üretimi. |
| `mammosight_case_level_evaluation.ipynb` | **Vaka Düzeyi Değerlendirme, Ablasyon ve İstatistik:** Model eğitmez; kayıtlı ağırlık ve tahmin önbelleklerinden vaka düzeyi (dört görünüm, tek karar) sonuçları, birleştirme kuralı ve kalibrasyon ablasyonunu, McNemar ve vaka düzeyi bootstrap testlerini, sabit eşik ve kalibrasyon hatası sonuçlarını üretir. Bölüm 3'teki vaka düzeyi değerlerin kaynağıdır. |

## 2. Veri Seti ve Klinik Sınıflandırma Şeması

Deneysel çalışmalar, MammosighTR koleksiyonunun `MG_EGITIM_1` alt kümesinde yer alan dört standart bilateral projeksiyonu (`RCC, LCC, RMLO, LMLO`) eksiksiz 3.979 vakaya (incelemeye) ait 15.916 mamogramlık çalışma kohortu üzerinde yürütülmüştür. Radyolog referans BI-RADS etiketleri klinik sevk zincirine uygun olarak üç hedef sınıfta modellenmiştir:
- **BI-RADS 0:** Ek görüntüleme veya önceki tetkiklerle karşılaştırma gerektiren eksik değerlendirmeler.
- **BI-RADS 1-2:** Rutin tarama takibinde kalan negatif veya iyi huylu (benign) bulgular.
- **BI-RADS 4-5:** Biyopsi / histopatolojik doğrulama sevki gerektiren kuşkulu bulgular.

Sınıf dağılımı 734 (BI-RADS 0), 1.749 (BI-RADS 1-2) ve 1.496 (BI-RADS 4-5) vakadır. Aynı vakanın görüntülerinin farklı kümelere düşmemesi için veri, görüntü satırları yerine **vaka numarası (`case_id`, `random_state=42`)** bazında tabakalı olarak ayrılmıştır: %70 eğitim (2.785 vaka / 11.140 projeksiyon; sınıf dengeleme sonrası 14.688), %15 doğrulama (597 vaka / 2.388 projeksiyon) ve %15 test (597 vaka / 2.388 projeksiyon).

> **Sınırlılık:** Veri setinde hasta kimliği yoktur ve bir katılımcının birden fazla vakası olup olmadığı belirtilmemiştir. Bu nedenle kümelerin hasta düzeyinde bağımsızlığı doğrulanamamıştır; tekrar eden hastalar varsa sonuçlar iyimser olabilir.

## 3. Deneysel Sonuçlar ve Ablasyon Analizi

Test kümesi 597 vaka / 2.388 projeksiyondur: 110 vaka BI-RADS 0, 263 vaka BI-RADS 1-2, 224 vaka BI-RADS 4-5. Birincil değerlendirme birimi vakadır; projeksiyon düzeyi değerler tanımlayıcıdır, çünkü füzyondan sonra aynı vakanın dört görünümü birbirinden bağımsız değildir.

Vaka düzeyi değerler `mammosight_case_level_evaluation.ipynb` ile yeniden hesaplanmıştır ve bu dosyanın önceki sürümlerindeki değerlerin yerini alır.

### 3.1. Vaka Düzeyi Sonuçlar ($N=597$)

| Model | Doğruluk (%) [%95 GA] | 4-5 Duyarlılık (%) | 4-5 Özgüllük (%) | 4-5 ROC-AUC |
| :--- | :---: | :---: | :---: | :---: |
| Tek görünümlü taban (YOLO11m, çoğunluk oyu) | 67,67 [63,8–71,3] | 73,21 | 86,33 | 0,883 |
| YOLO11m (4-Yön) | 70,52 [66,7–74,0] | 84,82 | 79,62 | 0,891 |
| EfficientNet-B0 (4-Yön) | 71,19 [67,4–74,7] | 79,46 | **87,94** | 0,889 |
| YOLOv8m (4-Yön) | 72,36 [68,6–75,8] | 81,70 | 87,13 | 0,908 |
| ConvNeXt-Small (4-Yön) | **74,71** [71,1–78,0] | **87,50** | 84,18 | **0,927** |
| Hibrit Topluluk (ConvNeXt-Small + YOLO11m, 4-Yön) | 74,54 [70,9–77,9] | 87,05 | 83,65 | 0,926 |

- **Topluluk ile taban:** doğruluk farkı +6,87 puan (McNemar χ² = 17,98, b = 65, $c=24$, Holm düzeltmeli p = 0,0001); AUC farkı +0,042 (%95 GA 0,029–0,057).
- **Topluluk ile ConvNeXt-Small:** topluluk tek başına ConvNeXt-Small'dan daha iyi değildir (doğruluk farkı −0,17 puan, p = 1,00; duyarlılık farkı −0,45 puan, p = 1,00). İkinci omurga hesaplama maliyetini artırmış, ölçülebilir bir kazanç sağlamamıştır.
- **Topluluk ile YOLOv8m:** duyarlılık +5,36 puan (Holm düzeltmeli p = 0,024); doğruluk farkı anlamlı değildir (+2,18 puan, p = 0,166).
- **Olasılık kalitesi:** topluluğun vaka olasılıkları iyi kalibre değildir (beklenen kalibrasyon hatası 0,244; Brier 0,461) ve risk tahmini olarak okunmamalıdır.

### 3.2. Birleştirme Kuralı ve Logit Kalibrasyonu (Topluluk, Vaka Düzeyi)

| Birleştirme Kuralı | Kalibrasyon | Doğruluk (%) | 4-5 Duyarlılık (%) | 4-5 Özgüllük (%) | 4-5 ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Çoğunluk oyu | Yok | 73,03 | 77,68 | 89,01 | 0,919 |
| Çoğunluk oyu | Var | 72,03 | 80,36 | 86,60 | 0,919 |
| Ortalama | Yok | 74,54 | 82,14 | 87,40 | 0,919 |
| Ortalama | Var | 74,04 | 84,82 | 84,45 | 0,919 |
| Maksimum | Yok | 75,54 | 84,82 | 87,13 | 0,922 |
| Maksimum | Var | 75,54 | 88,39 | 83,11 | 0,922 |
| Bu çalışmadaki kural | Yok | 75,71 | 86,16 | 85,79 | 0,926 |
| Bu çalışmadaki kural | Var | 74,54 | 87,05 | 83,65 | 0,926 |

Bu çalışmadaki füzyon kuralı, ortalama havuzlamaya göre doğruluğu anlamlı biçimde artırmamıştır (+0,50 puan, p = 0,646). Füzyonun çoğunluk oyuna göre asıl etkisi BI-RADS 4-5 duyarlılığındadır; kalibrasyon ise ayırt ediciliği değil çalışma noktasını değiştirir. Çoğunluk oyu sürekli skor üretmediğinden bu satırlardaki AUC, dört görünüm olasılığının ortalamasından hesaplanmıştır.

### 3.3. Projeksiyon Düzeyi Sonuçlar ($N=2.388$)

| Performans Metriği | Tekil Taban (YOLO11m) | YOLO11m (4-Yön) | YOLOv8m (4-Yön) | EffNet-B0 (4-Yön) | ConvNeXt-S (4-Yön) | Hibrit Topluluk (4-Yön) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Parametre (M) / GFLOPs (512px)** | 10,4 / 25,3 | 10,4 / 25,3 | 17,0 / 26,8 | 5,4 / 2,05 | 50,2 / 44,6 | 60,6 / 69,9 |
| **Doğruluk (%)** | 61,18 | 69,26 | 71,15 | 69,43 | **73,70** | **73,70** |
| **BI-RADS 4-5 Duyarlılık (%)** | 60,38 | 82,03 | 79,58 | 76,67 | 86,27 | **86,50** |
| **BI-RADS 4-5 Özgüllük (%)** | 83,31 | 80,50 | **86,53** | 86,13 | 84,12 | 82,64 |
| **BI-RADS 4-5 Dengeli Doğruluk (%)** | 71,85 | 81,26 | 83,05 | 81,40 | **85,19** | 84,57 |
| **BI-RADS 4-5 Kesinlik (%)** | 68,48 | 71,64 | **78,01** | 76,85 | 76,53 | 74,95 |
| **Doğrulamada sabitlenen eşikte duyarlılık [gerçekleşen özgüllük] (%)** | 60,38 [84,12] | 76,90 [83,91] | 80,25 [85,92] | 76,34 [84,45] | 84,93 [83,58] | 86,16 [81,97] |
| **Testte %85 özgüllükte duyarlılık (%)** | 58,93 | 76,23 | 80,69 | 76,00 | **84,26** | 84,04 |
| **BI-RADS 4-5 ROC-AUC** | 0,804 | 0,884 | 0,902 | 0,880 | **0,922** | 0,920 |
| **BI-RADS 1-2 ROC-AUC** | 0,769 | 0,839 | 0,847 | 0,846 | **0,877** | **0,877** |
| **BI-RADS 0 ROC-AUC** | 0,681 | 0,741 | 0,752 | 0,670 | 0,807 | **0,809** |
| **ROC-AUC (Makro Ortalama)** | 0,751 | 0,821 | 0,834 | 0,799 | **0,869** | **0,869** |
| **BI-RADS 4-5 F1-Skoru** | 0,6418 | 0,7648 | 0,7878 | 0,7676 | **0,8111** | 0,8031 |
| **BI-RADS 1-2 F1-Skoru** | 0,6827 | 0,7413 | 0,7580 | 0,7584 | 0,7582 | **0,7734** |
| **BI-RADS 0 F1-Skoru** | 0,3053 | 0,3191 | 0,3733 | 0,2031 | **0,5173** | 0,4615 |
| **Makro F1-Skoru (3-Sınıf)** | 0,5432 | 0,6084 | 0,6397 | 0,5764 | **0,6956** | 0,6793 |
| **2x2 Koşullu Tanısal Doğruluk (%)†** | 75,83 | 84,41 | 86,75 | 85,69 | 87,37 | **87,40** |

*† Gerçek etiketi ve tahmini BI-RADS 1-2 veya 4-5 olan projeksiyonlar üzerinden hesaplanır; paydası modele göre değişir (1.766–1.866).*

BI-RADS 0 en zor sınıftır; topluluğun bu sınıftaki projeksiyon düzeyi duyarlılığı %38,86'dır. Sonuçlar tek bir veri ayrımına ve tek bir rastgelelik tohumuna dayanır, bağımsız bir veri setinde doğrulanmamıştır; klinik kullanım için uygun değildir.

## 4. Donanım Ortamı ve Çalıştırma Sırası

Betikler Kaggle (`2x NVIDIA Tesla T4 GPU`, 32 GB VRAM) veya yerel CUDA destekli çalışma ortamlarıyla uyumludur. Uzun süreli oturumlarda kesintisiz çalışmayı güvence altına almak amacıyla tüm defterlerde durum izleme (`prep_checkpoint.json`, `stage_state.json`) ve çıkarım önbellekleme (`*_tta_cache.npz`) mekanizmaları tanımlanmıştır.

Önerilen çalıştırma sırası:
1. `mammosight_dataset_prep.ipynb` çalıştırılarak ön işlenmiş `yolo_dataset.zip` arşivi oluşturulur.
2. `mammosight_yolov8.ipynb`, `mammosight_yolo11.ipynb` ve `mammosight_efficientnet.ipynb` betikleriyle bireysel mimariler eğitilir ve test metrikleri kaydedilir.
3. `mammosight_sota_ensemble.ipynb` çalıştırılarak `ConvNeXt-Small` modeli eğitilir, mimarilerin olasılık tahminleri vaka bazlı çoklu projeksiyon füzyonu altında birleştirilir ve Grad-CAM analiz çıktıları üretilir.
4. `mammosight_case_level_evaluation.ipynb` çalıştırılarak vaka düzeyi sonuçlar, ablasyon ve istatistik testleri hesaplanır.

## 5. Lisans ve Atıf

Bu yazılım deposu akademik araştırma ve yeniden üretilebilirlik amacıyla açık kaynaklı olarak paylaşılmıştır. Çalışmayı kullanmanız durumunda ilgili makaleye ve MammosighTR veri setine (Koç ve ark., 2025, *Radiology: Artificial Intelligence*) atıf yapılması rica olunur.
