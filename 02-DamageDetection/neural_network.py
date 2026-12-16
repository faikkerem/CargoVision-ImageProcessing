import numpy as np


def relu(x):
    return np.maximum(0, x)


def relu_derivative(x):
    return (x > 0).astype(float)


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


if __name__ == "__main__":

    test_values = np.array([-2, -1, 0, 1, 2])

    print("Giris degerleri:", test_values)
    print("ReLU:", relu(test_values))
    print("ReLU turevi:", relu_derivative(test_values))
    print("Sigmoid:", np.round(sigmoid(test_values), 4))


def initialize_parameters():

    np.random.seed(42)

    input_size = 6
    hidden_size = 4
    output_size = 1

    W1 = np.random.randn(input_size, hidden_size) * 0.1

    b1 = np.zeros((1, hidden_size))

    W2 = np.random.randn(hidden_size, output_size) * 0.1

    b2 = np.zeros((1, output_size))

    return W1, b1, W2, b2


if __name__ == "__main__":

    W1, b1, W2, b2 = initialize_parameters()

    print("\n--- WEIGHT VE BIAS ---")

    print("W1 boyutu:", W1.shape)
    print("b1 boyutu:", b1.shape)
    print("W2 boyutu:", W2.shape)
    print("b2 boyutu:", b2.shape)

    print("\nW1 matrisi:")
    print(np.round(W1, 4))

    print("\nb1 matrisi:")
    print(b1)

    print("\nW2 matrisi:")
    print(np.round(W2, 4))

    print("\nb2 matrisi:")
    print(b2)

    print("\nToplam parametre:",
          W1.size + b1.size + W2.size + b2.size)


def forward_propagation(X, W1, b1, W2, b2):

    Z1 = np.dot(X, W1) + b1

    A1 = relu(Z1)

    Z2 = np.dot(A1, W2) + b2

    A2 = sigmoid(Z2)

    return Z1, A1, Z2, A2


if __name__ == "__main__":

    X_sample = np.array([
        [0.5, -0.3, -0.6, -0.4, -0.7, -0.5]
    ])

    Z1, A1, Z2, A2 = forward_propagation(
        X_sample, W1, b1, W2, b2
    )

    print("\n--- FORWARD PROPAGATION ---")

    print("Giris verisi:")
    print(X_sample)

    print("\nZ1:")
    print(np.round(Z1, 4))

    print("\nA1 - ReLU sonrasi:")
    print(np.round(A1, 4))

    print("\nZ2:")
    print(np.round(Z2, 4))

    print("\nA2 - Sigmoid sonrasi:")
    print(np.round(A2, 4))

    prediction = (A2 >= 0.5).astype(int)

    print("\nTahmin edilen etiket:", prediction)


def compute_loss(y, y_pred):

    epsilon = 1e-8

    y_pred = np.clip(
        y_pred,
        epsilon,
        1 - epsilon
    )

    loss = -np.mean(
        y * np.log(y_pred) +
        (1 - y) * np.log(1 - y_pred)
    )

    return loss


if __name__ == "__main__":

    y_sample = np.array([[1]])

    loss = compute_loss(y_sample, A2)

    print("\n--- LOSS FUNCTION ---")

    print("Gercek etiket:", y_sample)

    print("Model tahmini:", np.round(A2, 4))

    print("Loss degeri:", round(loss, 4))
  

def backward_propagation(X, y, Z1, A1, A2, W2):

    m = X.shape[0]

    dZ2 = A2 - y

    dW2 = np.dot(A1.T, dZ2) / m

    db2 = np.sum(
        dZ2, axis=0, keepdims=True
    ) / m

    dA1 = np.dot(dZ2, W2.T)

    dZ1 = dA1 * relu_derivative(Z1)

    dW1 = np.dot(X.T, dZ1) / m

    db1 = np.sum(
        dZ1, axis=0, keepdims=True
    ) / m

    return dW1, db1, dW2, db2


if __name__ == "__main__":

    dW1, db1, dW2, db2 = backward_propagation(
        X_sample,
        y_sample,
        Z1,
        A1,
        A2,
        W2
    )

    print("\n--- BACKWARD PROPAGATION ---")

    print("dW1 boyutu:", dW1.shape)
    print("db1 boyutu:", db1.shape)
    print("dW2 boyutu:", dW2.shape)
    print("db2 boyutu:", db2.shape)

    print("\ndW1:")
    print(np.round(dW1, 4))

    print("\ndb1:")
    print(np.round(db1, 4))

    print("\ndW2:")
    print(np.round(dW2, 4))

    print("\ndb2:")
    print(np.round(db2, 4))


def update_parameters(
    W1, b1, W2, b2,
    dW1, db1, dW2, db2,
    learning_rate
):

    W1 = W1 - learning_rate * dW1
    W2 = W2 - learning_rate * dW2

    b1 = b1 - learning_rate * db1
    b2 = b2 - learning_rate * db2

    return W1, b1, W2, b2


if __name__ == "__main__":

    learning_rate = 0.01

    old_loss = compute_loss(y_sample, A2)

    W1, b1, W2, b2 = update_parameters(
        W1, b1, W2, b2,
        dW1, db1, dW2, db2,
        learning_rate
    )

   
    Z1, A1, Z2, A2 = forward_propagation(
        X_sample, W1, b1, W2, b2
    )

    new_loss = compute_loss(y_sample, A2)

    print("\n--- GRADIENT DESCENT ---")

    print("Learning Rate:", learning_rate)
    print("Eski Loss:", round(old_loss, 6))
    print("Yeni Loss:", round(new_loss, 6))

    print("Loss azaldi mi:", new_loss < old_loss)

    print("Yeni tahmin:", np.round(A2, 6))