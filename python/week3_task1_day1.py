import numpy as np
import matplotlib.pyplot as plt

np.random.seed(1)

w1 = np.random.randn(3, 4)
b1 = np.zeros((1, 4))

w2 = np.random.randn(4, 1)
b2 = np.zeros((1, 1))

print("w1 Shape:", w1.shape)
print("b1 Shape:", b1.shape)
print("w2 Shape:", w2.shape)
print("b2 Shape:", b2.shape)

def relu(x):
    return np.maximum(0, x)     

def sigmoid(x):
    return 1 / (1 + np.exp(-x)) 

def forward(X):
    z1 = np.dot(X, w1) + b1
    a1 = relu(z1)
    z2 = np.dot(a1, w2) + b2
    output = sigmoid(z2)
    return a1, output

x = np.array([[0.5, -1.2, 3.0]])


hidden_values, output_probability = forward(x)

print("\n========== FORWARD PASS RESULTS ==========")

print("\nInput Values:")
print(x)

print("\nHidden Layer Values (After ReLU):")
print(hidden_values)

print("\nOutput Probability (After Sigmoid):")
print(output_probability)
print("\n========== NETWORK ARCHITECTURE ==========")

print("Input Layer  : 3 Neurons")
print("Hidden Layer : 4 Neurons (ReLU)")
print("Output Layer : 1 Neuron (Sigmoid)")

print("\nWeight and Bias Dimensions:")
print("W1 =", w1.shape)
print("b1 =", b1.shape)
print("W2 =", w2.shape)
print("b2 =", b2.shape)

print("\n========== TASK 1 COMPLETED ==========")