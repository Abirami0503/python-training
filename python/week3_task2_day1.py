import numpy as np
import matplotlib.pyplot as plt

def softmax(logits):
    exp_values = np.exp(logits - np.max(logits))
    probabilities = exp_values / np.sum(exp_values)
    return probabilities

logits = np.array([2.0, 1.0, 0.1])

softmax_output = softmax(logits)

print("========== SOFTMAX ==========")
print("Input Logits:", logits)
print("Softmax Output:", softmax_output)
print("Sum of Probabilities:", np.sum(softmax_output))

def relu(x):
    return np.maximum(0, x)

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def tanh(x):
    return np.tanh(x)

x = np.linspace(-6, 6, 200)

relu_values = relu(x)
sigmoid_values = sigmoid(x)
tanh_values = tanh(x)

plt.figure(figsize=(10, 6))

plt.plot(x, relu_values, label="ReLU")
plt.plot(x, sigmoid_values, label="Sigmoid")
plt.plot(x, tanh_values, label="Tanh")

plt.title("ReLU, Sigmoid and Tanh Activation Functions")
plt.xlabel("Input")
plt.ylabel("Output")

plt.legend()
plt.grid(True)

plt.show()

def mse(y_true, y_pred):
    return np.mean((y_true - y_pred) ** 2)

def cross_entropy(y_true, y_prob):

    epsilon = 1e-15

    y_prob = np.clip(y_prob, epsilon, 1 - epsilon)

    loss = -np.mean(
        np.sum(y_true * np.log(y_prob), axis=1)
    )

    return loss

y_true = np.array([
    [1, 0],
    [0, 1],
    [1, 0]
])

y_pred = np.array([
    [0.8, 0.2],
    [0.3, 0.7],
    [0.6, 0.4]
])

mse_result = mse(y_true, y_pred)

cross_entropy_result = cross_entropy(y_true, y_pred)


print("\n========== LOSS FUNCTION RESULTS ==========")

print("Actual Values:")
print(y_true)

print("\nPredicted Probabilities:")
print(y_pred)

print("\nMean Squared Error:")
print(mse_result)

print("\nCross-Entropy Loss:")
print(cross_entropy_result)

actual = np.array([[1, 0]])

confident_wrong = np.array([[0.01, 0.99]])

uncertain = np.array([[0.4, 0.6]])

wrong_loss = cross_entropy(actual, confident_wrong)

uncertain_loss = cross_entropy(actual, uncertain)


print("\n========== CONFIDENT WRONG VS UNCERTAIN ==========")

print("Actual Answer:", actual)

print("\nConfident Wrong Prediction:")
print(confident_wrong)

print("\nUncertain Prediction:")
print(uncertain)

print("\nConfident Wrong Cross-Entropy:")
print(wrong_loss)

print("\nUncertain Cross-Entropy:")
print(uncertain_loss)

print("\nComparison:")
if wrong_loss > uncertain_loss:
    print("Confident wrong prediction gives a much higher")
    print("cross-entropy loss than an uncertain prediction.")

print("\n========== APPLICATIONS ==========")

print("1. House Price Prediction: Use Linear activation")
print("   and MSE loss for continuous numerical values.")

print("2. Spam Detection (Yes/No): Use Sigmoid activation")
print("   and Binary Cross-Entropy loss for binary classification.")

print("3. 5-Class Image Classification: Use Softmax activation")
print("   and Categorical Cross-Entropy loss for multiclass classification.")

print("\n========== TASK 2 COMPLETED SUCCESSFULLY ==========")