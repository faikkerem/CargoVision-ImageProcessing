import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from preprocessing_v2 import (
    X_train_scaled,
    y_train,
    X_test_scaled,
    y_test,
    feature_mean,
    feature_std
)

from neural_network import (
    initialize_parameters,
    forward_propagation,
    compute_loss,
    backward_propagation,
    update_parameters
)



epochs = 5000
learning_rate = 0.01

loss_history = []

W1, b1, W2, b2 = initialize_parameters()

print("\n--- MODEL EGITIMI BASLADI ---")


for epoch in range(epochs):

    Z1, A1, Z2, A2 = forward_propagation(
        X_train_scaled,
        W1, b1, W2, b2
    )

    loss = compute_loss(y_train, A2)

    loss_history.append(loss)

    dW1, db1, dW2, db2 = backward_propagation(
        X_train_scaled,
        y_train,
        Z1, A1, A2, W2
    )

    W1, b1, W2, b2 = update_parameters(
        W1, b1, W2, b2,
        dW1, db1, dW2, db2,
        learning_rate
    )

    if (epoch + 1) % 100 == 0:

        print(
            "Epoch:", epoch + 1,
            "| Loss:", round(loss, 6)
        )

print("\n--- MODEL EGITIMI TAMAMLANDI ---")

_, _, _, train_output = forward_propagation(
    X_train_scaled,
    W1, b1, W2, b2
)

train_predictions = (train_output >= 0.5).astype(int)

train_accuracy = np.mean(
    train_predictions == y_train
) * 100

print("Baslangic Loss:", round(loss_history[0], 6))
print("Son Loss:", round(compute_loss(y_train, train_output), 6))
print("Egitim basarisi: %", round(train_accuracy, 2))


BASE_DIR = Path(__file__).resolve().parent

plt.figure(figsize=(10, 6))

plt.plot(
    range(1, epochs + 1),
    loss_history,
    color="blue",
    linewidth=2,
    label="Training Loss"
)

plt.title("CargoVision - ANN Egitim Grafigi")
plt.xlabel("Epoch")
plt.ylabel("Binary Cross Entropy Loss")

plt.grid(True, alpha=0.3)
plt.legend()

plt.tight_layout()

plt.savefig(
    BASE_DIR / "training_loss_v2.png",
    dpi=150
)

plt.show()



_, _, _, test_output = forward_propagation(
    X_test_scaled,
    W1, b1, W2, b2
)


test_predictions = (test_output >= 0.5).astype(int)


test_loss = compute_loss(y_test, test_output)


test_accuracy = np.mean(
    test_predictions == y_test
) * 100

print("\n--- MODEL TEST SONUCLARI ---")

print("Test Loss:", round(test_loss, 6))
print("Test basarisi: %", round(test_accuracy, 2))

print("\nGercek etiketler:", y_test.ravel())
print("Tahmin edilen etiketler:", test_predictions.ravel())


for i in range(len(y_test)):

    actual = "Saglam" if y_test[i, 0] == 0 else "Hasarli"

    predicted = (
        "Saglam" if test_predictions[i, 0] == 0
        else "Hasarli"
    )

    damage_score = test_output[i, 0] * 100

    print("\nTest fotografi:", i + 1)
    print("Gercek durum:", actual)
    print("Model tahmini:", predicted)
    print("Hasar tahmin skoru: %", round(damage_score, 2))
    print("Dogru tahmin:", y_test[i, 0] == test_predictions[i, 0])


MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(exist_ok=True)

MODEL_PATH = MODEL_DIR / "cargo_model_v2.npz"
np.savez(
    MODEL_PATH,
    W1=W1,
    b1=b1,
    W2=W2,
    b2=b2,
    feature_mean=feature_mean,
    feature_std=feature_std
)

print("\n--- MODEL KAYDEDILDI ---")
print("Model dosyasi:", MODEL_PATH)
print("Model kaydedildi mi:", MODEL_PATH.exists())