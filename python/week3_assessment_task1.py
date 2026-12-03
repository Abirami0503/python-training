import numpy as np
import matplotlib.pyplot as plt
import torch

X = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
], dtype=float)

y = np.array([
    [0],
    [1],
    [1],
    [0]
], dtype=float)

def relu(x):
    return np.maximum(0, x)

def sigmoid(x):
    x = np.clip(x, -500, 500)
    return 1 / (1 + np.exp(-x))

def softmax(x):
    exp_x = np.exp(x - np.max(x))
    return exp_x / np.sum(exp_x)

def mse(y_true, y_pred):
    return np.mean((y_true - y_pred) ** 2)


def cross_entropy(y_true, y_pred):
    y_pred = np.clip(y_pred, 1e-7, 1 - 1e-7)

    return -np.mean(
        y_true * np.log(y_pred) +
        (1 - y_true) * np.log(1 - y_pred)
    )

print("========== ACTIVATION FUNCTIONS ==========")

print("Softmax:", np.round(
    softmax(np.array([2.0, 1.0, 0.1])), 3
))

print("\n========== LOSS FUNCTIONS ==========")

print("MSE:", mse(
    np.array([1, 0]),
    np.array([0.8, 0.2])
))

print("Cross Entropy:", cross_entropy(
    np.array([[1], [0]]),
    np.array([[0.8], [0.2]])
))

def train_network(learning_rate, epochs=5000):

    rng = np.random.RandomState(0)

    W1 = rng.randn(2, 4) * 1.0
    b1 = np.zeros((1, 4))

    W2 = rng.randn(4, 1) * 1.0
    b2 = np.zeros((1, 1))

    losses = []

    for epoch in range(epochs):

        Z1 = np.dot(X, W1) + b1
        A1 = relu(Z1)

        Z2 = np.dot(A1, W2) + b2
        A2 = sigmoid(Z2)

        loss = cross_entropy(y, A2)
        losses.append(loss)

        dZ2 = (A2 - y) / len(X)

        dW2 = np.dot(A1.T, dZ2)
        db2 = np.sum(dZ2, axis=0, keepdims=True)

        dZ1 = np.dot(dZ2, W2.T) * (Z1 > 0)

        dW1 = np.dot(X.T, dZ1)
        db1 = np.sum(dZ1, axis=0, keepdims=True)

        W1 -= learning_rate * dW1
        b1 -= learning_rate * db1

        W2 -= learning_rate * dW2
        b2 -= learning_rate * db2

    Z1 = np.dot(X, W1) + b1
    A1 = relu(Z1)

    Z2 = np.dot(A1, W2) + b2
    predictions = sigmoid(Z2)

    return losses, predictions

losses, predictions = train_network(learning_rate=0.5)

print("\n========== XOR PREDICTIONS ==========")

print(np.round(predictions.flatten(), 2))

print("\nFinal Training Loss:", losses[-1])

loss_slow, _ = train_network(learning_rate=0.01)

loss_normal, _ = train_network(learning_rate=0.5)

loss_high, _ = train_network(learning_rate=5)

print("\n========== LEARNING RATE COMPARISON ==========")

print("LR 0.01 - Final Loss:", loss_slow[-1])
print("LR 0.5  - Final Loss:", loss_normal[-1])
print("LR 5    - Final Loss:", loss_high[-1])

print("LR 5 - Maximum Loss:", max(loss_high))

plt.figure(figsize=(10, 5))

plt.plot(loss_slow, label="Learning Rate 0.01")
plt.plot(loss_normal, label="Learning Rate 0.5")
plt.plot(loss_high, label="Learning Rate 5")

plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.title("Comparison of Learning Rates")

plt.legend()
plt.grid(True)
plt.show()

w = 1
x = 2
b = 0
t = 10

gradient_w = 2 * (w * x + b - t) * x

gradient_b = 2 * (w * x + b - t)

print("\n========== MANUAL GRADIENT ==========")

print("Gradient w:", gradient_w)
print("Gradient b:", gradient_b)

w_torch = torch.tensor(1.0, requires_grad=True)

b_torch = torch.tensor(0.0, requires_grad=True)

x_torch = torch.tensor(2.0)

t_torch = torch.tensor(10.0)

loss = (w_torch * x_torch + b_torch - t_torch) ** 2

loss.backward()

print("\n========== PYTORCH AUTOGRAD ==========")

print("w.grad:", w_torch.grad.item())

print("b.grad:", b_torch.grad.item())

print("\n========== REGULARIZATION CONCEPTS ==========")

print("Dropout: Randomly disables some neurons during training to reduce overfitting.")

print("BatchNorm: Normalizes layer inputs to make training more stable.")

print("Early Stopping: Stops training when validation performance stops improving.")