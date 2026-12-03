import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from torch.utils.data import TensorDataset, DataLoader


# 1. Generate make_moons dataset

torch.manual_seed(42)

X, y = make_moons(
    n_samples=1000,
    noise=0.2,
    random_state=42
)

X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

X_train = torch.tensor(X_train, dtype=torch.float32)
X_val = torch.tensor(X_val, dtype=torch.float32)

y_train = torch.tensor(y_train, dtype=torch.float32).reshape(-1, 1)
y_val = torch.tensor(y_val, dtype=torch.float32).reshape(-1, 1)

class MoonModel(nn.Module):

    def __init__(self):
        super().__init__()

        self.model = nn.Sequential(
            nn.Linear(2, 16),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(16, 16),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(16, 1)
        )

    def forward(self, x):
        return self.model(x)

learning_rate = 0.01
batch_size = 32
epochs = 100
patience = 10

criterion = nn.BCEWithLogitsLoss()

train_dataset = TensorDataset(X_train, y_train)

train_loader = DataLoader(
    train_dataset,
    batch_size=batch_size,
    shuffle=True
)

def train_model(optimizer_name):

    model = MoonModel()

    if optimizer_name == "SGD":
        optimizer = optim.SGD(
            model.parameters(),
            lr=learning_rate
        )

    elif optimizer_name == "SGD with Momentum":
        optimizer = optim.SGD(
            model.parameters(),
            lr=learning_rate,
            momentum=0.9
        )

    elif optimizer_name == "Adam":
        optimizer = optim.Adam(
            model.parameters(),
            lr=learning_rate
        )

    train_losses = []
    val_losses = []

    best_val_loss = float("inf")
    best_weights = None
    patience_counter = 0

    for epoch in range(epochs):

        model.train()
        total_loss = 0

        for inputs, targets in train_loader:

            optimizer.zero_grad()

            outputs = model(inputs)

            loss = criterion(outputs, targets)

            loss.backward()

            optimizer.step()

            total_loss += loss.item() * inputs.size(0)

        train_loss = total_loss / len(train_dataset)
        train_losses.append(train_loss)

        model.eval()

        with torch.no_grad():
            val_outputs = model(X_val)
            val_loss = criterion(val_outputs, y_val).item()

        val_losses.append(val_loss)

        # Early stopping

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_weights = {
                key: value.clone()
                for key, value in model.state_dict().items()
            }
            patience_counter = 0

        else:
            patience_counter += 1

        if patience_counter >= patience:
            print(
                optimizer_name,
                "Early stopping at epoch",
                epoch + 1
            )
            break

    model.load_state_dict(best_weights)

    print(
        optimizer_name,
        "Best Validation Loss:",
        round(best_val_loss, 4)
    )

    return model, train_losses, val_losses

sgd_model, sgd_train, sgd_val = train_model("SGD")

momentum_model, momentum_train, momentum_val = train_model(
    "SGD with Momentum"
)

adam_model, adam_train, adam_val = train_model("Adam")

plt.figure(figsize=(9, 5))

plt.plot(sgd_train, label="SGD")
plt.plot(momentum_train, label="SGD with Momentum")
plt.plot(adam_train, label="Adam")

plt.xlabel("Epoch")
plt.ylabel("Training Loss")
plt.title("Loss Comparison of Optimisers")
plt.legend()
plt.grid(True)
plt.show()

print("\nVALIDATION LOSS COMPARISON")

print("SGD:", round(min(sgd_val), 4))
print("SGD with Momentum:", round(min(momentum_val), 4))
print("Adam:", round(min(adam_val), 4))

print("\nADAM VS ADAMW")

print("Adam uses weight decay through its gradient update.")
print("AdamW applies weight decay separately from the gradient update.")
print("AdamW often provides better regularisation.")

print("\nHYPERPARAMETER COMPARISON")

print(
    f"{'Hyperparameter':<20}"
    f"{'Value':<15}"
    f"{'Explanation'}"
)

print(
    f"{'Learning Rate':<20}"
    f"{learning_rate:<15}"
    f"{'Controls weight update size'}"
)

print(
    f"{'Batch Size':<20}"
    f"{batch_size:<15}"
    f"{'Samples processed per update'}"
)

print(
    f"{'Dropout':<20}"
    f"{0.3:<15}"
    f"{'Reduces overfitting'}"
)

print(
    f"{'Momentum':<20}"
    f"{0.9:<15}"
    f"{'Helps SGD converge faster'}"
)