import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

IMG_SIZE = 128




def resize_with_padding(image):

    height, width = image.shape[:2]

    scale = IMG_SIZE / max(height, width)

    new_width = max(1, int(width * scale))
    new_height = max(1, int(height * scale))

    resized = cv2.resize(
        image,
        (new_width, new_height),
        interpolation=cv2.INTER_AREA
    )

    canvas = np.full(
        (IMG_SIZE, IMG_SIZE, 3),
        255,
        dtype=np.uint8
    )

    x_offset = (IMG_SIZE - new_width) // 2
    y_offset = (IMG_SIZE - new_height) // 2

    canvas[
        y_offset:y_offset + new_height,
        x_offset:x_offset + new_width
    ] = resized

    return canvas




def preprocess_image(image):

    resized = resize_with_padding(image)

    gray = cv2.cvtColor(
        resized,
        cv2.COLOR_BGR2GRAY
    )

    normalized = gray.astype(np.float32) / 255.0

    return normalized



def create_cargo_mask(image):

    image_uint8 = (image * 255).astype(np.uint8)

    
    otsu_threshold, _ = cv2.threshold(
        image_uint8,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    adaptive_threshold = min(otsu_threshold + 20, 230)

    
    _, mask = cv2.threshold(
        image_uint8,
        adaptive_threshold,
        255,
        cv2.THRESH_BINARY_INV
    )

    kernel = np.ones((5, 5), dtype=np.uint8)

    
    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        kernel
    )

    
    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    cargo_mask = np.zeros_like(mask)

    if contours:

        largest = max(contours, key=cv2.contourArea)

        cv2.drawContours(
            cargo_mask,
            [largest],
            -1,
            255,
            -1
        )

    return cargo_mask


if __name__ == "__main__":

    BASE_DIR = Path(__file__).resolve().parent

    image_paths = [
        BASE_DIR / "dataset" / "saglam" / "saglam.1.jpg",
        BASE_DIR / "dataset" / "hasarli" / "hasarli.1.jpg"
    ]

    fig, axes = plt.subplots(2, 4, figsize=(15, 8))

    for row, image_path in enumerate(image_paths):

        image = cv2.imread(str(image_path))

        if image is None:
            raise ValueError(f"Goruntu okunamadi: {image_path}")

        original = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        processed = preprocess_image(image)

        mask = create_cargo_mask(processed)

        
        masked_image = np.where(
            mask > 0,
            processed,
            0
        )

        axes[row, 0].imshow(original)
        axes[row, 0].set_title(image_path.name)

        axes[row, 1].imshow(
            processed, cmap="gray", vmin=0, vmax=1
        )
        axes[row, 1].set_title("En-Boy Orani Korumali")

        axes[row, 2].imshow(
            mask, cmap="gray", vmin=0, vmax=255
        )
        axes[row, 2].set_title("Kargo Maskesi")

        axes[row, 3].imshow(
            masked_image, cmap="gray", vmin=0, vmax=1
        )
        axes[row, 3].set_title("Arka Plan Ayirma")

        for ax in axes[row]:
            ax.axis("off")

        cargo_ratio = np.mean(mask > 0) * 100

        print(
            image_path.name,
            "| Kargo bolgesi orani: %",
            round(cargo_ratio, 2)
        )

    fig.suptitle(
        "CargoVision - Gelistirilmis Goruntu On Isleme",
        fontsize=16
    )

    plt.tight_layout()

    plt.savefig(
        BASE_DIR / "mask_result.png",
        dpi=150
    )

    plt.show()
   

def extract_features(image):

    mask = create_cargo_mask(image)

    
    cargo_pixels = image[mask > 0]

    if cargo_pixels.size == 0:
        raise ValueError("Kargo bolgesi bulunamadi!")

    
    mean = np.mean(cargo_pixels)

    
    std = np.std(cargo_pixels)

   
    dark_ratio = np.mean(cargo_pixels < 0.3)

    image_uint8 = (image * 255).astype(np.uint8)

   
    kernel = np.ones((3, 3), dtype=np.uint8)

    inner_mask = cv2.erode(mask, kernel)

    region = inner_mask > 0

    if not np.any(region):
        region = mask > 0

    
    edges = cv2.Canny(image_uint8, 50, 150)

    edge_density = np.mean(edges[region] > 0)

    
    gradient_x = cv2.Sobel(image, cv2.CV_32F, 1, 0)
    gradient_y = cv2.Sobel(image, cv2.CV_32F, 0, 1)

    gradient = np.sqrt(
        gradient_x ** 2 + gradient_y ** 2
    )

    gradient_mean = np.mean(gradient[region])

    
    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    solidity = 0.0

    if contours:

        largest = max(contours, key=cv2.contourArea)

        area = cv2.contourArea(largest)

        hull = cv2.convexHull(largest)

        hull_area = cv2.contourArea(hull)

        if hull_area > 0:
            solidity = area / hull_area

    return [
        mean,
        std,
        dark_ratio,
        edge_density,
        gradient_mean,
        solidity
    ]

if __name__ == "__main__":

    BASE_DIR = Path(__file__).resolve().parent

    print("\n--- GELISTIRILMIS OZELLIK CIKARIMI ---")

    feature_names = [
        "Ortalama parlaklik",
        "Standart sapma",
        "Koyu piksel orani",
        "Kenar yogunlugu",
        "Gradyan",
        "Solidity"
    ]

    for class_name in ["saglam", "hasarli"]:

        folder = BASE_DIR / "dataset" / class_name

        for image_path in sorted(folder.glob("*.jpg")):

            image = cv2.imread(str(image_path))

            if image is None:
                print("Goruntu okunamadi:", image_path.name)
                continue

            processed = preprocess_image(image)

            features = extract_features(processed)

            print("\nFotograf:", image_path.name)

            for name, value in zip(feature_names, features):

                print(name, ":", round(float(value), 4))

            print("-" * 40)