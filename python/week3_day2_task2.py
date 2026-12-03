import torch

# 1. Create tensors with gradient tracking
w = torch.tensor(1.0, requires_grad=True)
b = torch.tensor(0.0, requires_grad=True)

# 2. Compute loss and gradients
loss = (w * 2 + b - 10) ** 2

loss.backward()

print("========== INITIAL GRADIENTS ==========")
print("w.grad =", w.grad.item())
print("b.grad =", b.grad.item())

# Clear initial gradients before gradient descent
w.grad.zero_()
b.grad.zero_()

# 3. Manual Gradient Descent for 30 steps
print("\n========== MANUAL GRADIENT DESCENT ==========")

learning_rate = 0.01

for step in range(30):

    loss = (w * 2 + b - 10) ** 2

    loss.backward()

    with torch.no_grad():
        w -= learning_rate * w.grad
        b -= learning_rate * b.grad

    w.grad.zero_()
    b.grad.zero_()

    if (step + 1) % 10 == 0:
        print(f"Step {step + 1}, Loss: {loss.item():.4f}")

print("Final w:", w.item())
print("Final b:", b.item())

# 4. Demonstrate Gradient Accumulation
print("\n========== GRADIENT ACCUMULATION ==========")

x = torch.tensor(1.0, requires_grad=True)

y = x * 2
y.backward()

print("Gradient after first backward:", x.grad.item())

y = x * 2
y.backward()

print("Gradient after second backward without zeroing:", x.grad.item())

# 5. requires_grad and detach()
print("\n========== REQUIRES_GRAD AND DETACH ==========")

detached_w = w.detach()

print("Original w requires_grad:", w.requires_grad)
print("Detached w requires_grad:", detached_w.requires_grad)

# Explanation:
# requires_grad=True tells PyTorch to track operations for gradient calculation.
# detach() creates a tensor disconnected from the current computation graph.
# The detached tensor does not track gradients through that graph.