# CargoVision – Akıllı Kargo Hasar Tespit Sistemi

## 1. Projenin Amacı

CargoVision, kargo kutularının görüntü işleme ve yapay sinir ağı algoritmaları kullanılarak sağlam veya hasarlı olarak sınıflandırılmasını amaçlayan bir final projesidir.

Proje Python, NumPy, OpenCV ve Matplotlib kullanılarak geliştirilmiştir. Yapay sinir ağı hazır makine öğrenmesi kütüphaneleri kullanılmadan, matematiksel işlemler temel alınarak sıfırdan kodlanmıştır.

## 2. Kullanılan Teknolojiler

- Python
- NumPy
- OpenCV
- Matplotlib
- Git ve GitHub
- Tkinter (planlanan kullanıcı arayüzü)

## 3. Proje Aşamaları

| Aşama | Açıklama | Durum |
|---|---|---|
| 01-ImageProcessing | Temel görüntü işleme | Tamamlandı |
| 02-DamageDetection | Yapay sinir ağı ve hasar sınıflandırması | Tamamlandı |
| 03-App | Masaüstü kullanıcı arayüzü | Geliştirilecek |

## 4. Görüntü İşleme

Birinci aşamada aşağıdaki görüntü işleme yöntemleri uygulanmıştır:

- Görüntülerin matris olarak okunması
- BGR ve RGB renk dönüşümleri
- Piksel analizi
- Grayscale
- Cropping
- Resize ve Lanczos interpolasyonu
- Flip
- Normalizasyon
- Binary Thresholding
- Salt and Pepper Noise
- Erosion
- Dilation
- Opening
- Closing
- Sentetik görüntü oluşturma
- Boolean Masking
- Şüpheli hasar bölgelerinin işaretlenmesi

### Görüntü İşleme Sonuçları

![Görüntü İşleme](01-ImageProcessing/outputs/01_temel_goruntu_isleme.png)

![Hasar Analizi](01-ImageProcessing/outputs/07_hasar_analizi.png)

## 5. Yapay Sinir Ağı (ANN)

İkinci aşamada kargo fotoğraflarından sayısal özellikler çıkarılmış ve bu özellikler yapay sinir ağının eğitilmesinde kullanılmıştır.

### Veri Seti

- 6 sağlam kargo fotoğrafı
- 6 hasarlı kargo fotoğrafı
- 10 eğitim fotoğrafı
- 2 test fotoğrafı
- 2 ek değerlendirme fotoğrafı

Sağlam kargolar 0, hasarlı kargolar 1 olarak etiketlenmiştir.

### Geliştirilmiş Görüntü Ön İşleme

- 128 × 128 görüntü boyutlandırma
- En-boy oranının korunması
- Gri tonlama ve normalizasyon
- Otsu Thresholding
- Dinamik eşikleme
- Morphological Closing
- Kontur analizi
- Arka plan ayırma

![Görüntü Ön İşleme](02-DamageDetection/preprocessing_result.png)

![Kargo Maskeleme](02-DamageDetection/mask_result.png)

### Özellik Çıkarımı

V2 modelinde her görüntüden altı sayısal özellik çıkarılmaktadır:

1. Ortalama parlaklık
2. Standart sapma
3. Koyu piksel oranı
4. Kenar yoğunluğu
5. Ortalama gradyan büyüklüğü
6. Solidity (şekil doluluk oranı)

Özellikler, eğitim verilerinden hesaplanan ortalama ve standart sapma değerleri kullanılarak standartlaştırılmıştır.

### Yapay Sinir Ağı Mimarisi

| Katman | Nöron Sayısı | Aktivasyon Fonksiyonu |
|---|---:|---|
| Giriş katmanı | 6 | - |
| Gizli katman | 4 | ReLU |
| Çıkış katmanı | 1 | Sigmoid |

Toplam öğrenilebilir parametre sayısı: 33

### Eğitim Algoritmaları

- Weight ve Bias Initialization
- ReLU Activation Function
- Sigmoid Activation Function
- Forward Propagation
- Binary Cross Entropy Loss
- Backward Propagation
- Gradient Descent

### Eğitim Parametreleri

| Parametre | Değer |
|---|---|
| Epoch | 5000 |
| Learning Rate | 0.01 |
| Loss Function | Binary Cross Entropy |
| Optimizer | Gradient Descent |
| Random Seed | 42 |
| Karar Eşiği | 0.5 |

## 6. Model Geliştirme Sonuçları

İlk modelin sınıflandırma performansını iyileştirmek amacıyla görüntü ön işleme, arka plan ayırma ve özellik çıkarımı yöntemleri geliştirilmiştir. Daha sonra eğitim süresi artırılmıştır.

| Ölçüm | V1 | V2 (1000 Epoch) | V2 (5000 Epoch) |
|---|---:|---:|---:|
| Eğitim başarısı | %90 | %80 | %100 |
| Test başarısı | %50 | %100 | %100 |
| Ek fotoğraflardaki başarı | %0 | %50 | %100 |
| Eğitim Loss | 0.434670 | 0.507819 | 0.152403 |
| Test Loss | 0.686708 | 0.444769 | 0.143726 |

### Eğitim Grafikleri

**V1 Modeli**

![V1 Eğitim Grafiği](02-DamageDetection/training_loss.png)

**V2 Modeli**

![V2 Eğitim Grafiği](02-DamageDetection/training_loss_v2.png)

### Nihai Modelin Ek Fotoğraf Sonuçları

| Fotoğraf | Model Tahmini | Hasar Tahmin Skoru |
|---|---|---:|
| yeni_hasarli.jpg | Hasarlı | %91,76 |
| yeni_saglam.jpg | Sağlam | %15,42 |

## 7. Proje Dosya Yapısı

```text
CargoVision-ImageProcessing/
├── 01-ImageProcessing/
│   ├── images/
│   ├── outputs/
│   └── main.py
├── 02-DamageDetection/
│   ├── dataset/
│   │   ├── saglam/
│   │   └── hasarli/
│   ├── models/
│   ├── test_images/
│   ├── image_utils.py
│   ├── neural_network.py
│   ├── preprocessing.py
│   ├── preprocessing_v2.py
│   ├── train.py
│   ├── train_v2.py
│   ├── predict.py
│   └── predict_v2.py
├── 03-App/
├── .gitignore
├── README.md
└── requirements.txt
```

## 8. Kurulum ve Çalıştırma

Gerekli kütüphanelerin kurulması:

```bash
pip install -r requirements.txt
```

Birinci aşamanın çalıştırılması:

```bash
cd 01-ImageProcessing
python main.py
```

İkinci aşamanın çalıştırılması:

```bash
cd 02-DamageDetection
python train_v2.py
```

Kaydedilmiş model ile yeniden eğitim yapmadan tahmin gerçekleştirilmesi:

```bash
python predict_v2.py
```

Komutlar ilgili proje klasöründen ve uygun Python ortamından çalıştırılmalıdır.

## 9. Projenin Sınırlılıkları

Bu proje eğitim amaçlı bir prototiptir.

- Veri seti sınırlı sayıda fotoğraftan oluşmaktadır.
- Işık, gölge ve karmaşık arka planlar tahmin sonuçlarını etkileyebilir.
- Arka plan ayırma algoritması her görüntüde kusursuz çalışmayabilir.
- Değerlendirme fotoğrafları model geliştirme sırasında tekrar kullanılmıştır.
- Elde edilen %100 başarı, bağımsız ve geniş kapsamlı bir test başarısı anlamına gelmemektedir.
- Hasar tahmin skoru, kutunun fiziksel hasar yüzdesini ifade etmemektedir.

## 10. Gelecek Geliştirmeler

- Tkinter ile masaüstü kullanıcı arayüzü
- Kullanıcı tarafından fotoğraf seçilmesi
- Otomatik kargo sınıflandırması
- Görsel analiz sonuçlarının gösterilmesi
- Veri setinin genişletilmesi
- Bağımsız test verileriyle model performansının değerlendirilmesi

## 11. Geliştirici

GitHub: [faikkerem](https://github.com/faikkerem)

CargoVision – Görüntü İşleme ve Yapay Sinir Ağları Final Projesi