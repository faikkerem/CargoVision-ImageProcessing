import cv2
import numpy as np
from pathlib import Path

from neural_network import forward_propagation

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "cargo_model.npz"


with np.load(MODEL_PATH) as model:
    W1 = model["W1"]
    b1 = model["b1"]

    W2 = model["W2"]
    b2 = model["b2"]

    feature_mean = model["feature_mean"]
    feature_std = model["feature_std"]




def preprocess_image(image):

    resized = cv2.resize(
        image,
        (128, 128),
        interpolation=cv2.INTER_AREA
    )

    gray = cv2.cvtColor(
        resized,
        cv2.COLOR_BGR2GRAY
    )

    normalized = gray.astype(np.float32) / 255.0

    return normalized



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

    return np.array([[
        mean,
        std,
        dark_ratio,
        edge_density,
        gradient_mean,
        variance
    ]], dtype=np.float32)




def predict_image(image_path):

    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError("Goruntu okunamadi!")

    processed = preprocess_image(image)

    features = extract_features(processed)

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

    print("\n--- CARGOVISION YENI KARGO ANALIZI ---")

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