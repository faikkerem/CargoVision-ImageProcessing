import cv2
import numpy as np
from pathlib import Path

from image_utils import (
    preprocess_image,
    extract_features
)

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"

features = []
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
            raise ValueError(f"Goruntu okunamadi: {image_path}")

        processed = preprocess_image(image)

        feature_values = extract_features(processed)

        features.append(feature_values)
        labels.append(label)

X = np.array(features, dtype=np.float32)
labels = np.array(labels)
y = labels.reshape(-1, 1)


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



feature_mean = np.mean(X_train, axis=0)
feature_std = np.std(X_train, axis=0)

feature_std = np.where(
    feature_std == 0,
    1,
    feature_std
)

X_train_scaled = (X_train - feature_mean) / feature_std
X_test_scaled = (X_test - feature_mean) / feature_std



if __name__ == "__main__":

    print("--- CARGOVISION V2 ---")

    print("Toplam goruntu:", len(X))
    print("Ozellik matrisi:", X.shape)

    print("Egitim boyutu:", X_train_scaled.shape)
    print("Test boyutu:", X_test_scaled.shape)

    print("Egitim indeksleri:", train_indices)
    print("Test indeksleri:", test_indices)

    print("\nYeni ozellik matrisi:")
    print(np.round(X, 4))

    print("\nYeni ortalamalar:")
    print(np.round(X_train_scaled.mean(axis=0), 4))

    print("Yeni standart sapmalar:")
    print(np.round(X_train_scaled.std(axis=0), 4))