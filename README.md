# CargoVision - Akıllı Kargo Hasar Tespit Sistemi

## Projenin Amacı

CargoVision, görüntü işleme ve yapay sinir ağı algoritmaları kullanarak kargo kutularının sağlam veya hasarlı olarak sınıflandırılmasını sağlayan bir final projesidir.

Proje kapsamında görüntü işleme algoritmaları uygulanmış, NumPy kullanılarak sıfırdan bir yapay sinir ağı geliştirilmiş ve bu sistem masaüstü uygulamasına entegre edilmiştir.

## Kullanılan Teknolojiler

- Python
- NumPy
- OpenCV
- Matplotlib
- Jupyter Notebook
- Tkinter
- Pillow
- Git ve GitHub

## Proje Geliştirme Aşamaları

| Gün | Tarih | Yapılan Çalışma |
|---|---|---|
| 1. Gün | 15.12.2026 | Görüntü işleme algoritmaları |
| 2. Gün | 16.12.2026 | Yapay sinir ağı ve model eğitimi |
| 3. Gün | 17.12.2026 | Masaüstü uygulaması ve bölge analizi |

## 1. Görüntü İşleme

- Görüntü okuma ve matris analizi
- RGB ve BGR dönüşümleri
- Grayscale
- Cropping
- Resize ve Lanczos interpolasyonu
- Flip
- Normalizasyon
- Binary Thresholding
- Salt and Pepper Noise
- Erosion ve Dilation
- Opening ve Closing
- Sentetik görüntü oluşturma
- Boolean Masking
- Renkli bölge işaretleme

![Görüntü İşleme](01-ImageProcessing/outputs/01_temel_goruntu_isleme.png)

![Hasar Analizi](01-ImageProcessing/outputs/07_hasar_analizi.png)

Görüntü işleme çalışmaları Jupyter Notebook içerisinde kodları ve görsel çıktılarıyla birlikte incelenebilir.

## 2. Yapay Sinir Ağı

Yapay sinir ağı, hazır makine öğrenmesi kütüphaneleri kullanılmadan NumPy ile geliştirilmiştir.

### Veri Seti

- 6 sağlam kargo fotoğrafı
- 6 hasarlı kargo fotoğrafı
- 10 eğitim fotoğrafı
- 2 başlangıç test fotoğrafı
- 2 ek geliştirme fotoğrafı
- 6 yeni değerlendirme fotoğrafı

### Özellik Çıkarımı

Her görüntüden altı sayısal özellik çıkarılmaktadır:

1. Ortalama parlaklık
2. Standart sapma
3. Koyu piksel oranı
4. Kenar yoğunluğu
5. Ortalama gradyan büyüklüğü
6. Solidity

### ANN Mimarisi

| Katman | Nöron Sayısı | Aktivasyon |
|---|---:|---|
| Giriş | 6 | - |
| Gizli | 4 | ReLU |
| Çıkış | 1 | Sigmoid |

Toplam öğrenilebilir parametre sayısı: 33

### Eğitim Algoritmaları

- Weight ve Bias Initialization
- Forward Propagation
- Backward Propagation
- ReLU
- Sigmoid
- Binary Cross Entropy Loss
- Gradient Descent

### Eğitim Parametreleri

| Parametre | Değer |
|---|---|
| Epoch | 5000 |
| Learning Rate | 0.01 |
| Random Seed | 42 |
| Karar Eşiği | 0.5 |

### Model Karşılaştırması

| Ölçüm | V1 | V2 - 1000 Epoch | V2 - 5000 Epoch |
|---|---:|---:|---:|
| Eğitim başarısı | %90 | %80 | %100 |
| Başlangıç test başarısı | %50 | %100 | %100 |
| Ek geliştirme fotoğrafları | %0 | %50 | %100 |
| Eğitim Loss | 0.434670 | 0.507819 | 0.152403 |
| Test Loss | 0.686708 | 0.444769 | 0.143726 |

Başlangıç testleri model geliştirme sırasında tekrar kullanıldığı için bağımsız performans ölçümü olarak değerlendirilmemelidir.

### Eğitim Grafiği

![ANN Eğitim Grafiği](02-DamageDetection/training_loss_v2.png)

### Kargo Maskeleme

![Kargo Maskesi](02-DamageDetection/mask_result.png)

## 3. Masaüstü Uygulaması

Tkinter kullanılarak geliştirilen masaüstü uygulaması, görüntü işleme algoritmaları ile eğitilmiş yapay sinir ağını bir araya getirmektedir.

### Uygulama Özellikleri

- Bilgisayardan fotoğraf seçme
- Orijinal görüntüyü gösterme
- Otomatik görüntü ön işleme
- Yapay sinir ağı ile sınıflandırma
- Hasar ve sağlam sınıf tahmin skorları
- Şüpheli hasar maskesi oluşturma
- Şüpheli bölgeleri kırmızıyla işaretleme
- Dikdörtgen ile bölge gösterimi
- Sağlam kargolarda yeşil çerçeve
- Hasarlı kargolarda kırmızı çerçeve

### Bölge Tespit Algoritması

- Orantılı görüntü boyutlandırma
- Grayscale
- Gaussian Blur
- Arka plan maskeleme
- Dinamik eşikleme
- Morfolojik işlemler
- Kontur analizi
- Küçük bölgelerin filtrelenmesi
- Renkli maskeleme

Bölge analizi, yapay sinir ağı hasarlı sınıf tahmini yaptığında uygulanmaktadır.

## 4. Yeni Fotoğraflarla Değerlendirme

Model yeniden eğitilmeden üç sağlam ve üç hasarlı kargo fotoğrafıyla değerlendirilmiştir.

| Fotoğraf | Gerçek Durum | Model Tahmini | Hasar Tahmin Skoru | Sonuç |
|---|---|---|---:|---|
| hsr1.jpg | Hasarlı | Hasarlı | %91.99 | Doğru |
| hsr2.jpg | Hasarlı | Hasarlı | %91.99 | Doğru |
| hsr3.jpg | Hasarlı | Hasarlı | %85.15 | Doğru |
| sgl1.jpg | Sağlam | Sağlam | %0.90 | Doğru |
| sgl2.jpg | Sağlam | Sağlam | %10.30 | Doğru |
| sgl3.jpg | Sağlam | Hasarlı | %91.99 | Yanlış |

### Değerlendirme Sonucu

- Toplam fotoğraf: 6
- Doğru tahmin: 5
- Yanlış tahmin: 1
- Sınıflandırma başarısı: %83.33

Hasarlı kargoların tamamı doğru sınıflandırılmıştır. Karmaşık arka plana sahip bir sağlam kargo fotoğrafı yanlış sınıflandırılmıştır.

Bu başarı oranı yalnızca kullanılan altı değerlendirme fotoğrafına aittir.

## 5. Proje Dosya Yapısı

```text
CargoVision-ImageProcessing/
├── 01-ImageProcessing/
│   ├── images/
│   ├── outputs/
│   ├── image_processing.ipynb
│   └── main.py
├── 02-DamageDetection/
│   ├── dataset/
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
│   ├── app.py
│   └── damage_region.py
├── .gitignore
├── README.md
└── requirements.txt
```

## 6. Kurulum

```bash
git clone https://github.com/faikkerem/CargoVision-ImageProcessing.git
cd CargoVision-ImageProcessing
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Görüntü İşleme

```bash
python 01-ImageProcessing/main.py
```

Bu aşama ayrıca ilgili Jupyter Notebook dosyası üzerinden çalıştırılabilir. Python dosyasını çalıştırırken gerekirse önce `01-ImageProcessing` klasörüne geçilmelidir.

### Model Eğitimi

```bash
python 02-DamageDetection/train_v2.py
```

### Model Tahmini

```bash
python 02-DamageDetection/predict_v2.py
```

### Masaüstü Uygulaması

```bash
python 03-App/app.py
```

Masaüstü uygulaması mevcut eğitilmiş modeli kullanmaktadır. Uygulamayı çalıştırmak için modelin yeniden eğitilmesi gerekmez.

## 7. Projenin Sınırlılıkları

- Model sınırlı sayıda fotoğrafla eğitilmiştir.
- Karmaşık arka planlar, gölgeler ve ışık değişimleri tahmin sonuçlarını etkileyebilir.
- Kargo bantları ve etiketler yanlışlıkla şüpheli bölge olarak işaretlenebilir.
- Bölge analizi kesin hasar tespiti değil, görüntü işleme tabanlı şüpheli bölge tespitidir.
- Model sağlam tahmini yaptığında bölge analizi uygulanmaz.
- Tahmin skorları kutunun fiziksel hasar yüzdesini ifade etmez.
- Proje eğitim amaçlı bir prototiptir.

## Geliştirici

GitHub: [faikkerem](https://github.com/faikkerem)

CargoVision - Görüntü İşleme ve Yapay Sinir Ağları Final Projesi