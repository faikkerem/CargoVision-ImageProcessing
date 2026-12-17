import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


def detect_damage_region(image):

    height, width = image.shape[:2]

    scale = 400 / max(height, width)

    new_width = max(1, int(width * scale))
    new_height = max(1, int(height * scale))

    resized = cv2.resize(
        image,
        (new_width, new_height),
        interpolation=cv2.INTER_AREA
    )

    gray = cv2.cvtColor(
        resized,
        cv2.COLOR_BGR2GRAY
    )

    blurred = cv2.GaussianBlur(
        gray,
        (5, 5),
        0
    )

    _, cargo_mask = cv2.threshold(
        blurred,
        230,
        255,
        cv2.THRESH_BINARY_INV
    )

    kernel = np.ones(
        (5, 5),
        dtype=np.uint8
    )

    cargo_mask = cv2.morphologyEx(
        cargo_mask,
        cv2.MORPH_CLOSE,
        kernel
    )

    contours, _ = cv2.findContours(
        cargo_mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if not contours:

        return resized, np.zeros_like(gray)

    cargo_mask = np.zeros_like(gray)

    largest_contour = max(
        contours,
        key=cv2.contourArea
    )

    cv2.drawContours(
        cargo_mask,
        [largest_contour],
        -1,
        255,
        -1
    )

    cargo_mask = cv2.erode(
        cargo_mask,
        kernel,
        iterations=2
    )

    cargo_pixels = gray[cargo_mask > 0]

    if cargo_pixels.size == 0:

        return resized, np.zeros_like(gray)

    threshold = (
        np.mean(cargo_pixels) -
        np.std(cargo_pixels)
    )

    damage_mask = np.zeros_like(gray)

    damage_mask[
        (gray < threshold) &
        (cargo_mask > 0)
    ] = 255

    damage_mask = cv2.morphologyEx(
        damage_mask,
        cv2.MORPH_OPEN,
        kernel
    )

    damage_mask = cv2.morphologyEx(
        damage_mask,
        cv2.MORPH_CLOSE,
        kernel
    )

    contours, _ = cv2.findContours(
        damage_mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    filtered_mask = np.zeros_like(damage_mask)

    for contour in contours:

        if cv2.contourArea(contour) > 500:

            cv2.drawContours(
                filtered_mask,
                [contour],
                -1,
                255,
                -1
            )

    damage_mask = filtered_mask

    result = resized.copy()

    overlay = resized.copy()

    overlay[damage_mask > 0] = [0, 0, 255]

    result = cv2.addWeighted(
        result,
        0.6,
        overlay,
        0.4,
        0
    )

    contours, _ = cv2.findContours(
        damage_mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    for contour in contours:

        x, y, w, h = cv2.boundingRect(contour)

        cv2.rectangle(
            result,
            (x, y),
            (x + w, y + h),
            (0, 0, 255),
            2
        )

    return result, damage_mask


if __name__ == "__main__":

    BASE_DIR = Path(__file__).resolve().parent.parent

    image_path = (
        BASE_DIR /
        "02-DamageDetection" /
        "test_images" /
        "yeni_hasarli.jpg"
    )

    image = cv2.imread(str(image_path))

    if image is None:

        raise ValueError("Goruntu okunamadi!")

    result, damage_mask = detect_damage_region(image)

    plt.figure(figsize=(15, 5))

    plt.subplot(1, 3, 1)

    plt.imshow(
        cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    )

    plt.title("Orijinal Goruntu")
    plt.axis("off")

    plt.subplot(1, 3, 2)

    plt.imshow(
        damage_mask,
        cmap="gray",
        vmin=0,
        vmax=255
    )

    plt.title("Supheli Hasar Maskesi")
    plt.axis("off")

    plt.subplot(1, 3, 3)

    plt.imshow(
        cv2.cvtColor(result, cv2.COLOR_BGR2RGB)
    )

    plt.title("Supheli Hasar Bolgeleri")
    plt.axis("off")

    plt.tight_layout()
    plt.show()