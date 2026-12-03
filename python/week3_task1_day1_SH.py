x = 2
t = 10 
w = 1
b = 0

y = w * x + b

loss = (y - t) ** 2

dw = 2 * (y - t) * x
db = 2 * (y - t)

print("Predicted value (y):", y)
print("Loss:", loss)
print("Gradient w (w):", dw)
print("Gradient b (b):", db)

w = 1
b = 0
learning_rate = 0.05

for step in range(1, 51):

    y = w * x + b
    loss = (y - t) ** 2
    dw = 2 * (y - t) * x
    db = 2 * (y - t)

    w = w - learning_rate * dw
    b = b - learning_rate * db

    if step % 10 == 0:
        print("Step:", step, "Loss:", loss)
        
print("Final Weights (w):", w)
print("Final Bias: (b):", b)

import matplotlib.pyplot as plt

x = 2
t = 10 

learning_rate = [0.001, 0.05, 0.5]

for lr in learning_rate:
    w = 1
    b = 0
    losses = []

    for step in range(50):

        y = w * x + b
        loss = (y - t) ** 2
        losses.append(loss)

        dw = 2 * (y - t) * x
        db = 2 * (y - t)

        w = w - lr * dw
        b = b - lr * db

    plt.plot(range(1, 51), losses, label=f'Learning Rate: {lr}')

plt.xlabel("Steps")
plt.ylabel("Loss")
plt.title("Learning Rate Comparison")
plt.legend()
plt.grid(True)
plt.show()

# ================= GRADIENT DESCENT EXPLANATION =================

# 1. A gradient tells us how much the loss changes with respect to a parameter.
# 2. It helps us understand the direction in which the loss increases.
# 3. We subtract the gradient to move in the opposite direction and reduce the loss.
# 4. The learning rate controls how big each parameter update will be.


# ================= BATCH SIZE AND EPOCHS =================

# Batch Size:
# Batch size is the number of training samples processed at one time.

# Epoch:
# An epoch means one complete pass through the entire training dataset.