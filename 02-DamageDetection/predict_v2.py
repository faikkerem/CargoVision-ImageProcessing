import cv2
import numpy as np
from pathlib import Path

from neural_network import forward_propagation

from image_utils import (
    preprocess_image,
    extract_features
)

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "cargo_model_v2.npz"


with np.load(MODEL_PATH) as model:

    W1 = model["W1"]
    b1 = model["b1"]

    W2 = model["W2"]
    b2 = model["b2"]

    feature_mean = model["feature_mean"]
    feature_std = model["feature_std"]



def predict_image(image_path):

    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError("Goruntu okunamadi!")

    processed = preprocess_image(image)

    features = extract_features(processed)

    features = np.array(
        [features],
        dtype=np.float32
    )

    features_scaled = (
        features - feature_mean
    ) / feature_std

    _, _, _, output = forward_propagation(
        features_scaled,
        W1, b1, W2, b2
    )

    damage_score = float(output[0, 0])

    prediction = 1 if damage_score >= 0.5 else 0

    return prediction, damage_score



if __name__ == "__main__":

    TEST_DIR = BASE_DIR / "test_images"

    print("\n--- CARGOVISION V2 TAHMIN SONUCLARI ---")

    for image_path in sorted(TEST_DIR.glob("*.jpg")):

        prediction, damage_score = predict_image(image_path)

        result = "HASARLI" if prediction == 1 else "SAGLAM"

        print("\nFotograf:", image_path.name)
        print("Model tahmini:", result)

        print(
            "Hasar tahmin skoru: %",
            round(damage_score * 100, 2)
        )

        print(
            "Saglam tahmin skoru: %",
            round((1 - damage_score) * 100, 2)
        )

        print("-" * 40)