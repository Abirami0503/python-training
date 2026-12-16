import numpy as np
import matplotlib.pyplot as plt
from transformers import pipeline

print("\n===== SINGLE-HEAD SELF-ATTENTION =====")

X = np.array([
    [1, 0, 1, 0],
    [0, 1, 0, 1],
    [1, 1, 0, 0],
    [0, 0, 1, 1]
])

Q = X
K = X
V = X

scores = np.dot(Q, K.T) / np.sqrt(4)

def softmax(x):
    exp_values = np.exp(x - np.max(x, axis=1, keepdims=True))
    return exp_values / np.sum(exp_values, axis=1, keepdims=True)

attention = softmax(scores)

output = np.dot(attention, V)

print("Attention Matrix:")
print(attention)

print("\nAttention Output:")
print(output)

print("\nRow Sums:")
print(np.sum(attention, axis=1))

print("\n===== MULTI-HEAD ATTENTION =====")

head1 = X[:, :2]
head2 = X[:, 2:]

def calculate_attention(data):
    Q = data
    K = data
    V = data

    scores = np.dot(Q, K.T) / np.sqrt(data.shape[1])
    weights = softmax(scores)
    return np.dot(weights, V)

output1 = calculate_attention(head1)
output2 = calculate_attention(head2)

combined_output = np.concatenate((output1, output2), axis=1)

W_o = np.array([
    [1, 0, 1, 0],
    [0, 1, 0, 1],
    [1, 0, 0, 1],
    [0, 1, 1, 0]
])

final_output = np.dot(combined_output, W_o)

print("Head 1 Output:")
print(output1)

print("\nHead 2 Output:")
print(output2)

print("\nConcatenated Output:")
print(combined_output)

print("\nFinal Output after Projection:")
print(final_output)

print("\n===== POSITIONAL ENCODING =====")

positions = 10
dimensions = 8

positional_encoding = np.zeros((positions, dimensions))

for pos in range(positions):
    for i in range(0, dimensions, 2):
        angle = pos / (10000 ** (i / dimensions))

        positional_encoding[pos, i] = np.sin(angle)
        positional_encoding[pos, i + 1] = np.cos(angle)

print("Positional Encoding:")
print(positional_encoding)

plt.figure(figsize=(8, 5))
plt.imshow(positional_encoding, cmap="viridis", aspect="auto")
plt.colorbar()
plt.xlabel("Dimensions")
plt.ylabel("Positions")
plt.title("Sinusoidal Positional Encoding")
plt.show()

print("\n===== BERT FILL-MASK =====")

fill_mask = pipeline(
    "fill-mask",
    model="bert-base-uncased"
)

bert_result = fill_mask("The capital of France is [MASK].")

print("BERT Prediction:")
for result in bert_result[:3]:
    print(result["token_str"], result["score"])


print("\n===== GPT-2 TEXT GENERATION =====")

text_generator = pipeline(
    "text-generation",
    model="gpt2"
)

gpt_result = text_generator(
    "Artificial intelligence is",
    max_new_tokens=30,
    num_return_sequences=1,
    pad_token_id=50256
)

print("GPT-2 Generated Text:")
print(gpt_result[0]["generated_text"])

print("\n===== TRANSFORMER CONCEPTS =====")

explanations = [
    "1. Encoder-only Transformers are mainly used for understanding text.",
    "2. BERT is an example of an encoder-only Transformer.",
    "3. Decoder-only Transformers are mainly used for generating text.",
    "4. GPT-2 is an example of a decoder-only Transformer.",
    "5. Transformers use attention to understand relationships between words.",
    "6. Transformers replaced RNNs in many tasks because they process tokens in parallel and capture long-range relationships more effectively."
]

for line in explanations:
    print(line)

print("\n===== TASK 3 COMPLETED =====")