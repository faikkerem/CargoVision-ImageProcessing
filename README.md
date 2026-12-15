# CargoVision – Image Processing

## Proje Hakkında

CargoVision, kargo paketlerinin dış yüzeyindeki potansiyel hasarları görüntü işleme teknikleri ve yapay sinir ağları kullanarak tespit etmeyi amaçlayan bir final projesidir.

Bu repository, projenin birinci aşaması olan temel görüntü işleme uygulamalarını içermektedir.

## Kullanılan Teknolojiler

- Python
- NumPy
- OpenCV
- Matplotlib
- Visual Studio Code

## Uygulanan Görüntü İşleme Teknikleri

- Görüntü okuma ve piksel analizi
- BGR ve RGB renk dönüşümleri
- Grayscale dönüşümü
- Cropping (Görüntü kırpma)
- Resize ve Lanczos4 interpolasyonu
- Yatay, dikey ve çift yönlü Flip
- Normalizasyon
- Binary görüntü oluşturma
- Salt ve Pepper Noise
- Erosion ve Dilation
- Opening ve Closing
- 5x5 ve 9x9 kernel karşılaştırması
- NumPy ile sentetik görüntü oluşturma
- Boolean maskeleme
- Renk manipülasyonu
- Dinamik çerçeve oluşturma
- Şüpheli hasar bölgelerinin işaretlenmesi

## Deney Sonuçları

| Ölçüm | Sağlam Kargo | Hasarlı Kargo |
|---|---:|---:|
| Toplam piksel | 160000 | 160000 |
| Binary beyaz piksel | 3158 | 9935 |
| Temizlenmiş beyaz piksel | 576 | 6769 |
| Şüpheli piksel oranı | %0.36 | %4.23 |

Hasarlı kargo görüntüsünde sağlam kargoya göre yaklaşık 11.75 kat daha fazla şüpheli piksel tespit edilmiştir.

## Morfolojik İşlem Sonuçları

| İşlem | Beyaz Piksel Sayısı |
|---|---:|
| Orijinal Binary | 9935 |
| Erosion 5x5 | 3903 |
| Erosion 9x9 | 2179 |
| Dilation 5x5 | 18700 |
| Dilation 9x9 | 25358 |

## Kurulum

Python kurulu olmalıdır.

Gerekli kütüphaneleri yüklemek için:

`python -m pip install -r requirements.txt`

Programı çalıştırmak için:

`python main.py`

Analiz edilecek fotoğraflar images klasöründe saglam.jpg ve hasarli.jpg isimleriyle bulunmalıdır.

## Proje Çıktıları

Program, outputs klasörüne 13 PNG görüntüsü ve 1 adet analiz raporu kaydetmektedir.

## Mevcut Sınırlamalar

- Gölgeler ve kutu kenarları yanlışlıkla hasar olarak işaretlenebilir.
- Şüpheli piksel oranı kesin fiziksel hasar oranı değildir.
- Gürültü temizleme işlemleri bazı gerçek görüntü detaylarını silebilir.
- Görüntülere uygulanan kırpma işlemleri henüz standartlaştırılmamıştır.
- Sistem henüz otomatik hasar sınıflandırması yapmamaktadır.
- Mevcut sonuçlar iki gerçek fotoğraf üzerinde yapılan deneylere dayanmaktadır.

## Proje Geliştirme Aşamaları

- [x] Aşama 1: Temel görüntü işleme ve hasar adaylarının işaretlenmesi
- [ ] Aşama 2: Özellik çıkarımı ve NumPy tabanlı yapay sinir ağı
- [ ] Aşama 3: Grafiksel kullanıcı arayüzü ve sistem entegrasyonu

## Projenin Amacı

Görüntü işleme dersi kapsamında öğrenilen algoritmaların gerçek hayattaki hasarlı kargo tespiti problemine uygulanmasıdır.