import cv2
import numpy as np
import matplotlib.pyplot as plt

img = cv2.imread("images/saglam.jpg")

rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
print("Goruntu tipi:", type(rgb_img))
print("Goruntu boyutlari:", rgb_img.shape)
print("Yukseklik:", rgb_img.shape[0])
print("Genislik:", rgb_img.shape[1])
print("Kanal sayisi:", rgb_img.shape[2])
print("Toplam piksel:", rgb_img.shape[0] * rgb_img.shape[1])
print("Toplam matris elemani:", rgb_img.size)
print("Veri tipi:", rgb_img.dtype)
print("Ilk pikselin RGB degeri:", rgb_img[0, 0])
print("Minimum deger:", np.min(rgb_img))
print("Maksimum deger:", np.max(rgb_img))
gray_img = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2GRAY)
cropped_img = rgb_img[200:1300, 200:1800]
resized_img = cv2.resize(
    cropped_img,
    (400, 400),
    interpolation=cv2.INTER_LANCZOS4
)
vertical_img = resized_img[::-1, :, :]

horizontal_img = resized_img[:, ::-1, :]

both_img = resized_img[::-1, ::-1, :]

cv_vertical = cv2.flip(resized_img, 0)
cv_horizontal = cv2.flip(resized_img, 1)
cv_both = cv2.flip(resized_img, -1)

print("Dikey flip esit mi:", np.array_equal(vertical_img, cv_vertical))
print("Yatay flip esit mi:", np.array_equal(horizontal_img, cv_horizontal))
print("Cift flip esit mi:", np.array_equal(both_img, cv_both))

print("Resize sonrasi boyut:", resized_img.shape)

print("Kirpilmis goruntu boyutlari:", cropped_img.shape)

print("Gri goruntu boyutlari:", gray_img.shape)
print("Gri goruntu eleman sayisi:", gray_img.size)
normalized_img = resized_img.astype(np.float32) / 255.0

print("Normalizasyon oncesi minimum:", np.min(resized_img))
print("Normalizasyon oncesi maksimum:", np.max(resized_img))

print("Normalizasyon sonrasi minimum:", np.min(normalized_img))
print("Normalizasyon sonrasi maksimum:", np.max(normalized_img))

print("Normalizasyon sonrasi veri tipi:", normalized_img.dtype)
damaged_img = cv2.imread("images/hasarli.jpg")

damaged_rgb = cv2.cvtColor(damaged_img, cv2.COLOR_BGR2RGB)


damaged_resized = cv2.resize(
    damaged_rgb,
    (400, 400),
    interpolation=cv2.INTER_LANCZOS4
)

healthy_gray = cv2.cvtColor(resized_img, cv2.COLOR_RGB2GRAY)
damaged_gray = cv2.cvtColor(damaged_resized, cv2.COLOR_RGB2GRAY)

threshold = 80

healthy_binary = np.zeros(healthy_gray.shape, dtype=np.uint8)
damaged_binary = np.zeros(damaged_gray.shape, dtype=np.uint8)

healthy_binary[healthy_gray < threshold] = 255
damaged_binary[damaged_gray < threshold] = 255

print("Saglam binary degerleri:", np.unique(healthy_binary))
print("Hasarli binary degerleri:", np.unique(damaged_binary))
kernel_5 = np.ones((5, 5), dtype=np.uint8)
kernel_9 = np.ones((9, 9), dtype=np.uint8)

print("5x5 Kernel:")
print(kernel_5)

print("9x9 Kernel:")
print(kernel_9)
eroded_5 = cv2.erode(
    damaged_binary,
    kernel_5,
    iterations=1
)

eroded_9 = cv2.erode(
    damaged_binary,
    kernel_9,
    iterations=1
)

dilated_5 = cv2.dilate(
    damaged_binary,
    kernel_5,
    iterations=1
)

dilated_9 = cv2.dilate(
    damaged_binary,
    kernel_9,
    iterations=1
)

print("Orijinal beyaz piksel:", np.sum(damaged_binary == 255))
print("Erosion 5x5:", np.sum(eroded_5 == 255))
print("Erosion 9x9:", np.sum(eroded_9 == 255))
print("Dilation 5x5:", np.sum(dilated_5 == 255))
print("Dilation 9x9:", np.sum(dilated_9 == 255))
noise_ratio = 0.05

noise = np.random.randint(
    0, 10000,
    size=damaged_binary.shape
)


salt_img = damaged_binary.copy()
pepper_img = damaged_binary.copy()
salt_pepper_img = damaged_binary.copy()

salt_img[noise < noise_ratio * 10000] = 255

pepper_img[noise < noise_ratio * 10000] = 0

salt_pepper_img[noise < noise_ratio * 5000] = 255

salt_pepper_img[
    (noise >= noise_ratio * 5000) &
    (noise < noise_ratio * 10000)
] = 0

print("Gurultu matrisi boyutu:", noise.shape)
print("Gurultu orani:", noise_ratio * 100, "%")

opened_img = cv2.morphologyEx(
    salt_img,
    cv2.MORPH_OPEN,
    kernel_5
)

closed_img = cv2.morphologyEx(
    pepper_img,
    cv2.MORPH_CLOSE,
    kernel_5
)

cleaned_noise = cv2.morphologyEx(
    salt_pepper_img,
    cv2.MORPH_OPEN,
    kernel_5
)

cleaned_noise = cv2.morphologyEx(
    cleaned_noise,
    cv2.MORPH_CLOSE,
    kernel_5
)
healthy_cleaned = cv2.morphologyEx(
    healthy_binary,
    cv2.MORPH_OPEN,
    kernel_5
)

healthy_cleaned = cv2.morphologyEx(
    healthy_cleaned,
    cv2.MORPH_CLOSE,
    kernel_5
)

damaged_cleaned = cv2.morphologyEx(
    damaged_binary,
    cv2.MORPH_OPEN,
    kernel_5
)

damaged_cleaned = cv2.morphologyEx(
    damaged_cleaned,
    cv2.MORPH_CLOSE,
    kernel_5
)

print("Saglam temizleme oncesi:", np.sum(healthy_binary == 255))
print("Saglam temizleme sonrasi:", np.sum(healthy_cleaned == 255))

print("Hasarli temizleme oncesi:", np.sum(damaged_binary == 255))
print("Hasarli temizleme sonrasi:", np.sum(damaged_cleaned == 255))
error_before = np.sum(salt_pepper_img != damaged_binary)

error_after = np.sum(cleaned_noise != damaged_binary)

print("Temizleme oncesi hatali piksel:", error_before)
print("Temizleme sonrasi hatali piksel:", error_after)

height = 400
width = 400
channel = 3

synthetic_healthy = np.zeros(
    (height, width, channel),
    dtype=np.uint8
)

synthetic_healthy[:, :, :] = [235, 235, 235]

synthetic_healthy[50:350, 50:350, :] = [185, 140, 90]

synthetic_healthy[50:350, 180:220, :] = [220, 190, 145]

synthetic_healthy[90:160, 80:160, :] = [245, 245, 245]

for i in range(100, 150, 10):
    synthetic_healthy[110:140, i:i+3, :] = [20, 20, 20]

synthetic_damaged = synthetic_healthy.copy()

synthetic_damaged[230:285, 250:300, :] = [35, 25, 15]

for i in range(45):

    satir = 170 + i
    sutun = 90 + i

    synthetic_damaged[
        satir:satir+5,
        sutun:sutun+8,
        :
    ] = [45, 30, 20]

print("Sentetik saglam boyutu:", synthetic_healthy.shape)
print("Sentetik hasarli boyutu:", synthetic_damaged.shape)
healthy_marked = resized_img.copy()
damaged_marked = damaged_resized.copy()

healthy_mask = (healthy_cleaned == 255)
damaged_mask = (damaged_cleaned == 255)

healthy_marked[healthy_mask] = [255, 0, 0]
damaged_marked[damaged_mask] = [255, 0, 0]

healthy_pixels = np.sum(healthy_mask)
damaged_pixels = np.sum(damaged_mask)

healthy_ratio = healthy_pixels / healthy_cleaned.size * 100
damaged_ratio = damaged_pixels / damaged_cleaned.size * 100

print("Saglam supheli piksel:", healthy_pixels)
print("Hasarli supheli piksel:", damaged_pixels)

print(f"Saglam supheli bolge orani: %{healthy_ratio:.2f}")
print(f"Hasarli supheli bolge orani: %{damaged_ratio:.2f}")
def cerceve_ekle(img, renk, oran=0.02):

    copy_img = img.copy()

    height, width = copy_img.shape[:2]

    yuzde_satir = max(1, int(height * oran))
    yuzde_sutun = max(1, int(width * oran))

    copy_img[:yuzde_satir, :, :] = renk

    copy_img[-yuzde_satir:, :, :] = renk

    copy_img[:, :yuzde_sutun, :] = renk

    copy_img[:, -yuzde_sutun:, :] = renk

    return copy_img


healthy_result = cerceve_ekle(
    healthy_marked, [0, 0, 255]
)

damaged_result = cerceve_ekle(
    damaged_marked, [0, 0, 255]
)
plt.figure(figsize=(12, 6))
plt.subplot(2, 4, 1)
plt.imshow(rgb_img)
plt.title("Orijinal Kargo")
plt.axis("off")

plt.subplot(2, 4, 2)
plt.imshow(gray_img, cmap="gray")
plt.title("Grayscale")
plt.axis("off")

plt.subplot(2, 4, 3)
plt.imshow(cropped_img)
plt.title("Cropping")
plt.axis("off")

plt.subplot(2, 4, 4)
plt.imshow(resized_img)
plt.title("Resize 400x400")
plt.axis("off")

plt.subplot(2, 4, 5)
plt.imshow(vertical_img)
plt.title("Dikey Flip")
plt.axis("off")

plt.subplot(2, 4, 6)
plt.imshow(horizontal_img)
plt.title("Yatay Flip")
plt.axis("off")

plt.subplot(2, 4, 7)
plt.imshow(both_img)
plt.title("Cift Flip")
plt.axis("off")
plt.subplot(2, 4, 8)
plt.imshow(normalized_img)
plt.title("Normalizasyon")
plt.axis("off")
plt.tight_layout()

plt.figure(figsize=(12, 6))

plt.subplot(2, 3, 1)
plt.imshow(resized_img)
plt.title("Saglam Kargo")
plt.axis("off")

plt.subplot(2, 3, 2)
plt.imshow(healthy_gray, cmap="gray", vmin=0, vmax=255)
plt.title("Saglam Grayscale")
plt.axis("off")

plt.subplot(2, 3, 3)
plt.imshow(healthy_binary, cmap="gray", vmin=0, vmax=255)
plt.title("Saglam Binary")
plt.axis("off")

plt.subplot(2, 3, 4)
plt.imshow(damaged_resized)
plt.title("Hasarli Kargo")
plt.axis("off")

plt.subplot(2, 3, 5)
plt.imshow(damaged_gray, cmap="gray", vmin=0, vmax=255)
plt.title("Hasarli Grayscale")
plt.axis("off")

plt.subplot(2, 3, 6)
plt.imshow(damaged_binary, cmap="gray", vmin=0, vmax=255)
plt.title("Hasarli Binary")
plt.axis("off")

plt.tight_layout()
plt.figure(figsize=(12, 6))

plt.subplot(2, 2, 1)
plt.imshow(damaged_binary, cmap="gray", vmin=0, vmax=255)
plt.title("Orijinal Binary")
plt.axis("off")

plt.subplot(2, 2, 2)
plt.imshow(salt_img, cmap="gray", vmin=0, vmax=255)
plt.title("Salt Noise")
plt.axis("off")

plt.subplot(2, 2, 3)
plt.imshow(pepper_img, cmap="gray", vmin=0, vmax=255)
plt.title("Pepper Noise")
plt.axis("off")

plt.subplot(2, 2, 4)
plt.imshow(salt_pepper_img, cmap="gray", vmin=0, vmax=255)
plt.title("Salt & Pepper Noise")
plt.axis("off")

plt.tight_layout()
plt.figure(figsize=(12, 7))

plt.subplot(2, 3, 1)
plt.imshow(damaged_binary, cmap="gray", vmin=0, vmax=255)
plt.title("Orijinal Binary")
plt.axis("off")

plt.subplot(2, 3, 2)
plt.imshow(eroded_5, cmap="gray", vmin=0, vmax=255)
plt.title("Erosion 5x5")
plt.axis("off")

plt.subplot(2, 3, 3)
plt.imshow(eroded_9, cmap="gray", vmin=0, vmax=255)
plt.title("Erosion 9x9")
plt.axis("off")

plt.subplot(2, 3, 4)
plt.imshow(damaged_binary, cmap="gray", vmin=0, vmax=255)
plt.title("Orijinal Binary")
plt.axis("off")

plt.subplot(2, 3, 5)
plt.imshow(dilated_5, cmap="gray", vmin=0, vmax=255)
plt.title("Dilation 5x5")
plt.axis("off")

plt.subplot(2, 3, 6)
plt.imshow(dilated_9, cmap="gray", vmin=0, vmax=255)
plt.title("Dilation 9x9")
plt.axis("off")

plt.tight_layout()
plt.figure(figsize=(12, 8))

plt.subplot(4, 2, 1)
plt.imshow(salt_img, cmap="gray", vmin=0, vmax=255)
plt.title("Salt Noise")
plt.axis("off")

plt.subplot(4, 2, 2)
plt.imshow(opened_img, cmap="gray", vmin=0, vmax=255)
plt.title("Opening")
plt.axis("off")

plt.subplot(4, 2, 3)
plt.imshow(pepper_img, cmap="gray", vmin=0, vmax=255)
plt.title("Pepper Noise")
plt.axis("off")

plt.subplot(4, 2, 4)
plt.imshow(closed_img, cmap="gray", vmin=0, vmax=255)
plt.title("Closing")
plt.axis("off")

plt.subplot(4, 2, 5)
plt.imshow(healthy_binary, cmap="gray", vmin=0, vmax=255)
plt.title("Saglam Binary")
plt.axis("off")

plt.subplot(4, 2, 6)
plt.imshow(healthy_cleaned, cmap="gray", vmin=0, vmax=255)
plt.title("Saglam Temizlenmis")
plt.axis("off")

plt.subplot(4, 2, 7)
plt.imshow(damaged_binary, cmap="gray", vmin=0, vmax=255)
plt.title("Hasarli Binary")
plt.axis("off")

plt.subplot(4, 2, 8)
plt.imshow(damaged_cleaned, cmap="gray", vmin=0, vmax=255)
plt.title("Hasarli Temizlenmis")
plt.axis("off")

plt.tight_layout()
plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.imshow(synthetic_healthy)
plt.title("Sentetik Saglam Kargo")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(synthetic_damaged)
plt.title("Sentetik Hasarli Kargo")
plt.axis("off")

plt.tight_layout()
plt.figure(figsize=(12, 7))

plt.subplot(2, 3, 1)
plt.imshow(resized_img)
plt.title("Saglam Kargo")
plt.axis("off")

plt.subplot(2, 3, 2)
plt.imshow(healthy_cleaned, cmap="gray", vmin=0, vmax=255)
plt.title("Saglam Maske")
plt.axis("off")

plt.subplot(2, 3, 3)
plt.imshow(healthy_result)
plt.title(f"Supheli Alan: %{healthy_ratio:.2f}")
plt.axis("off")

plt.subplot(2, 3, 4)
plt.imshow(damaged_resized)
plt.title("Hasarli Kargo")
plt.axis("off")

plt.subplot(2, 3, 5)
plt.imshow(damaged_cleaned, cmap="gray", vmin=0, vmax=255)
plt.title("Hasarli Maske")
plt.axis("off")

plt.subplot(2, 3, 6)
plt.imshow(damaged_result)
plt.title(f"Supheli Alan: %{damaged_ratio:.2f}")
plt.axis("off")

plt.suptitle("CargoVision - Hasar Analizi")

plt.tight_layout()
figure_names = [
    "01_temel_goruntu_isleme",
    "02_binary_analizi",
    "03_gurultu_analizi",
    "04_erosion_dilation",
    "05_opening_closing",
    "06_sentetik_kargolar",
    "07_hasar_analizi"
]

for i in range(7):

    fig = plt.figure(i + 1)

    fig.savefig(
        f"outputs/{figure_names[i]}.png",
        dpi=150,
        bbox_inches="tight"
    )

print("Tum analiz pencereleri kaydedildi.")
plt.imsave("outputs/saglam_sonuc.png", healthy_result)
plt.imsave("outputs/hasarli_sonuc.png", damaged_result)

plt.imsave(
    "outputs/saglam_maske.png",
    healthy_cleaned,
    cmap="gray",
    vmin=0,
    vmax=255
)

plt.imsave(
    "outputs/hasarli_maske.png",
    damaged_cleaned,
    cmap="gray",
    vmin=0,
    vmax=255
)

plt.imsave("outputs/sentetik_saglam.png", synthetic_healthy)
plt.imsave("outputs/sentetik_hasarli.png", synthetic_damaged)

print("Kargo goruntuleri ve maskeler kaydedildi.")
with open("outputs/analiz_raporu.txt", "w", encoding="utf-8") as file:

    file.write("CARGOVISION - GORUNTU ISLEME RAPORU\n")
    file.write("=" * 50 + "\n\n")

    file.write("1. GORUNTU BILGILERI\n")
    file.write(f"Orijinal boyut: {rgb_img.shape}\n")
    file.write(f"Kirpilmis boyut: {cropped_img.shape}\n")
    file.write(f"Resize boyutu: {resized_img.shape}\n\n")

    file.write("2. MORFOLOJIK ISLEMLER\n")
    file.write(f"Orijinal beyaz piksel: {np.sum(damaged_binary == 255)}\n")
    file.write(f"Erosion 5x5: {np.sum(eroded_5 == 255)}\n")
    file.write(f"Erosion 9x9: {np.sum(eroded_9 == 255)}\n")
    file.write(f"Dilation 5x5: {np.sum(dilated_5 == 255)}\n")
    file.write(f"Dilation 9x9: {np.sum(dilated_9 == 255)}\n\n")

    file.write("3. GURULTU ANALIZI\n")
    file.write(f"Gurultu orani: %{noise_ratio * 100}\n")
    file.write(f"Temizleme oncesi hata: {error_before}\n")
    file.write(f"Temizleme sonrasi hata: {error_after}\n\n")

    file.write("4. KARGO HASAR ANALIZI\n")
    file.write(f"Saglam supheli piksel: {healthy_pixels}\n")
    file.write(f"Hasarli supheli piksel: {damaged_pixels}\n")
    file.write(f"Saglam supheli alan: %{healthy_ratio:.2f}\n")
    file.write(f"Hasarli supheli alan: %{damaged_ratio:.2f}\n\n")

    file.write("5. SINIRLAMALAR\n")
    file.write("Supheli alanlar kesin hasar anlamina gelmez.\n")
    file.write("Golgeler ve kutu kenarlari yanlis isaretlenebilir.\n")
    file.write("Fotograflara farkli kirpma islemleri uygulanmistir.\n")
    file.write("ANN modeli ikinci asamada gelistirilecektir.\n")

print("Analiz raporu kaydedildi.")
print("Tum sonuclar outputs klasorunde!")

plt.show()
