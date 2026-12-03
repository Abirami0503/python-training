import numpy as np
import matplotlib.pyplot as plt

def relu(x):
    return np.maximum(0, x)

def leaky_relu(x):
    return np.maximum(0.01 * x, x)

x = np.linspace(-6, 6, 200)

relu_values = relu(x)
leaky_relu_values = leaky_relu(x)

print("========== LEAKY RELU BONUS CHALLENGE ==========")

print("\nInput Values:")
print(x[:10])

print("\nReLU Output:")
print(relu_values[:10])

print("\nLeaky ReLU Output:")
print(leaky_relu_values[:10])

plt.figure(figsize=(10, 6))

plt.plot(x, relu_values, label="ReLU")
plt.plot(x, leaky_relu_values, label="Leaky ReLU")

plt.title("ReLU vs Leaky ReLU")
plt.xlabel("Input")
plt.ylabel("Output")

plt.legend()
plt.grid(True)
plt.show()

print("\nBonus Challenge Completed Successfully!")