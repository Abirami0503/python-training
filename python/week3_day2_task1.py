import torch
import numpy as np

# 1. Tensor Creation
print("========== TENSOR CREATION ==========")

a = torch.tensor([[1, 2, 3], [4, 5, 6]])
b = torch.zeros(2, 3)
c = torch.ones(2, 3)
d = torch.arange(0, 10)
e = torch.randn(2, 3)

print("torch.tensor():\n", a)
print("torch.zeros():\n", b)
print("torch.ones():\n", c)
print("torch.arange():\n", d)
print("torch.randn():\n", e)

# 2. Shape, Dtype and Device
print("\n========== TENSOR PROPERTIES ==========")

print("Shape:", a.shape)
print("Dtype:", a.dtype)
print("Device:", a.device)

# 3. Slicing Rows and Columns
print("\n========== TENSOR SLICING ==========")

print("First Row:", a[0, :])
print("Second Column:", a[:, 1])

# 4. Reshaping
print("\n========== RESHAPING ==========")

x = torch.arange(1, 7)

print("Original Tensor:", x)
print("Using view():\n", x.view(2, 3))
print("Using reshape():\n", x.reshape(3, 2))

# 5. Transpose
print("\n========== TRANSPOSE ==========")

print("Original Tensor:\n", a)
print("Transposed Tensor:\n", a.T)

# 6. Matrix Multiplication
print("\n========== MATRIX MULTIPLICATION ==========")

m1 = torch.randn(3, 4)
m2 = torch.randn(4, 2)

result1 = m1 @ m2
result2 = torch.matmul(m1, m2)

print("First Matrix Shape:", m1.shape)
print("Second Matrix Shape:", m2.shape)
print("Using @ Result Shape:", result1.shape)
print("Using torch.matmul() Result Shape:", result2.shape)

# 7. NumPy and PyTorch Conversion
print("\n========== NUMPY INTEROP ==========")

numpy_array = np.array([1, 2, 3, 4])

tensor_from_numpy = torch.from_numpy(numpy_array)
numpy_from_tensor = tensor_from_numpy.numpy()

print("Original NumPy Array:", numpy_array)
print("NumPy to Tensor:", tensor_from_numpy)
print("Tensor to NumPy:", numpy_from_tensor)

# 8. Device Handling
print("\n========== DEVICE HANDLING ==========")

if torch.cuda.is_available():
    device = torch.device("cuda")
    print("GPU Available")
else:
    device = torch.device("cpu")
    print("GPU Not Available, Using CPU")

tensor_on_device = a.to(device)

print("Final Device:", tensor_on_device.device)