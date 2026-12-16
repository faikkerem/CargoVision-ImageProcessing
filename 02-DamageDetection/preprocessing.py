import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"

images = []
labels = []

classes = {
    "saglam": 0,
    "hasarli": 1
}

for class_name, label in classes.items():

    folder = DATASET_DIR / class_name

    for image_path in sorted(folder.glob("*.jpg")):

        image = cv2.imread(str(image_path))

        if image is None:
            print("Goruntu okunamadi:", image_path.name)
            continue

        images.append(image)
        labels.append(label)

        print(
            image_path.name,
            "| Boyut:", image.shape,
            "| Etiket:", label
        )

labels = np.array(labels)

print("\nToplam goruntu:", len(images))
print("Saglam kargo:", np.sum(labels == 0))
print("Hasarli kargo:", np.sum(labels == 1))
print("Etiketler:", labels)

IMG_SIZE = 128

processed_images = []

for image in images:

    resized = cv2.resize(
        image,
        (IMG_SIZE, IMG_SIZE),
        interpolation=cv2.INTER_AREA
    )

    gray = cv2.cvtColor(
        resized,
        cv2.COLOR_BGR2GRAY
    )

    normalized = gray.astype(np.float32) / 255.0

    processed_images.append(normalized)

processed_images = np.array(processed_images)

print("\n--- ON ISLEME SONUCLARI ---")
print("Veri seti boyutu:", processed_images.shape)
print("Veri tipi:", processed_images.dtype)
print("Minimum deger:", processed_images.min())
print("Maksimum deger:", processed_images.max())

fig, axes = plt.subplots(2, 3, figsize=(12, 8))

selected_indices = [0, 6]

for row, index in enumerate(selected_indices):

    original = cv2.cvtColor(
        images[index],
        cv2.COLOR_BGR2RGB
    )

    resized = cv2.resize(
        original,
        (IMG_SIZE, IMG_SIZE),
        interpolation=cv2.INTER_AREA
    )

    normalized = processed_images[index]

    class_name = "Saglam" if labels[index] == 0 else "Hasarli"

    axes[row, 0].imshow(original)
    axes[row, 0].set_title(class_name + " - Orijinal")

    axes[row, 1].imshow(resized)
    axes[row, 1].set_title("Resize 128x128")

    axes[row, 2].imshow(
        normalized,
        cmap="gray",
        vmin=0,
        vmax=1
    )
    axes[row, 2].set_title("Grayscale + Normalizasyon")

    for ax in axes[row]:
        ax.axis("off")

fig.suptitle(
    "CargoVision - Goruntu On Isleme",
    fontsize=16
)

plt.tight_layout()

plt.savefig(
    BASE_DIR / "preprocessing_result.png",
    dpi=150
)

plt.show()

def extract_features(image):

    mean = np.mean(image)

    std = np.std(image)

    dark_ratio = np.mean(image < 0.3)

    image_uint8 = (image * 255).astype(np.uint8)

    edges = cv2.Canny(image_uint8, 50, 150)
    edge_density = np.mean(edges > 0)

    gradient_x = cv2.Sobel(image, cv2.CV_32F, 1, 0)
    gradient_y = cv2.Sobel(image, cv2.CV_32F, 0, 1)

    gradient = np.sqrt(
        gradient_x ** 2 + gradient_y ** 2
    )

    gradient_mean = np.mean(gradient)

    variance = np.var(image)

    return [
        mean,
        std,
        dark_ratio,
        edge_density,
        gradient_mean,
        variance
    ]


features = []

for image in processed_images:
    features.append(extract_features(image))

X = np.array(features, dtype=np.float32)
y = labels.reshape(-1, 1)

print("\n--- OZELLIK CIKARIMI ---")
print("Giris matrisi boyutu:", X.shape)
print("Etiket matrisi boyutu:", y.shape)

print("\nOzellik matrisi:")
print(np.round(X, 4))

print("\nEtiketler:")
print(y)

np.random.seed(42)

saglam_indices = np.where(labels == 0)[0]
hasarli_indices = np.where(labels == 1)[0]

np.random.shuffle(saglam_indices)
np.random.shuffle(hasarli_indices)

train_indices = np.concatenate([
    saglam_indices[:5],
    hasarli_indices[:5]
])

test_indices = np.concatenate([
    saglam_indices[5:],
    hasarli_indices[5:]
])

np.random.shuffle(train_indices)

X_train = X[train_indices]
y_train = y[train_indices]

X_test = X[test_indices]
y_test = y[test_indices]

print("\n--- EGITIM VE TEST VERILERI ---")

print("X_train boyutu:", X_train.shape)
print("y_train boyutu:", y_train.shape)

print("X_test boyutu:", X_test.shape)
print("y_test boyutu:", y_test.shape)

print("Egitim indeksleri:", train_indices)
print("Test indeksleri:", test_indices)

print("Egitim etiketleri:", y_train.ravel())
print("Test etiketleri:", y_test.ravel())

feature_mean = np.mean(X_train, axis=0)

feature_std = np.std(X_train, axis=0)

feature_std = np.where(
    feature_std == 0,
    1,
    feature_std
)

X_train_scaled = (X_train - feature_mean) / feature_std

X_test_scaled = (X_test - feature_mean) / feature_std

print("\n--- OZELLIK OLCEKLENDIRME ---")

print("Ozellik ortalamalari:")
print(np.round(feature_mean, 4))

print("Ozellik standart sapmalari:")
print(np.round(feature_std, 4))

print("\nOlceklendirilmis egitim verileri:")
print(np.round(X_train_scaled, 4))

print("\nYeni ortalamalar:")
print(np.round(np.mean(X_train_scaled, axis=0), 4))

print("Yeni standart sapmalar:")
print(np.round(np.std(X_train_scaled, axis=0), 4))

print("\nOlceklendirilmis test verileri:")
print(np.round(X_test_scaled, 4))