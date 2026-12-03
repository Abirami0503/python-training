import torch
import time

# 1. Create large matrices
size = 2000

a = torch.randn(size, size)
b = torch.randn(size, size)

print("========== CPU MATRIX MULTIPLICATION ==========")

# Warm-up
torch.matmul(a, b)

# Measure CPU time
start_time = time.perf_counter()

for _ in range(3):
    cpu_result = torch.matmul(a, b)

end_time = time.perf_counter()

cpu_time = (end_time - start_time) / 3

print("Matrix Size:", size, "x", size)
print("CPU Average Time:", round(cpu_time, 4), "seconds")

# 2. Check GPU availability
print("\n========== GPU MATRIX MULTIPLICATION ==========")

if torch.cuda.is_available():

    device = torch.device("cuda")

    a_gpu = a.to(device)
    b_gpu = b.to(device)

    # Warm-up
    for _ in range(2):
        torch.matmul(a_gpu, b_gpu)

    torch.cuda.synchronize()

    start_time = time.perf_counter()

    for _ in range(5):
        gpu_result = torch.matmul(a_gpu, b_gpu)

    torch.cuda.synchronize()

    end_time = time.perf_counter()

    gpu_time = (end_time - start_time) / 5

    print("GPU Device:", torch.cuda.get_device_name(0))
    print("GPU Average Time:", round(gpu_time, 4), "seconds")

    # 3. Compare CPU and GPU
    print("\n========== PERFORMANCE COMPARISON ==========")

    print("CPU Time:", round(cpu_time, 4), "seconds")
    print("GPU Time:", round(gpu_time, 4), "seconds")

    if gpu_time < cpu_time:
        print("GPU is faster than CPU")
        print("Speedup:", round(cpu_time / gpu_time, 2), "times")
    else:
        print("CPU is faster than GPU")

else:
    print("GPU is not available on this system.")
    print("Run this program in Google Colab with GPU enabled.")
    