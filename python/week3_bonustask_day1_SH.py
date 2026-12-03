import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from torch.utils.data import TensorDataset, DataLoader

# Create dataset
X, y = make_moons(n_samples=1000, noise=0.2, random_state=42)

X = torch.tensor(X, dtype=torch.float32)
y = torch.tensor(y, dtype=torch.float32).reshape(-1, 1)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create DataLoader
train_dataset = TensorDataset(X_train, y_train)
train_loader = DataLoader(
    train_dataset, batch_size=32, shuffle=True
)

# Define neural network
class MoonModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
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
        return self.network(x)


# Initialize model, loss function and optimizer
model = MoonModel()
criterion = nn.BCEWithLogitsLoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)

# Add StepLR scheduler
scheduler = optim.lr_scheduler.StepLR(
    optimizer,
    step_size=20,
    gamma=0.5
)

# Train model and record learning rate
epochs = 100
learning_rates = []

for epoch in range(epochs):

    model.train()

    current_lr = optimizer.param_groups[0]["lr"]
    learning_rates.append(current_lr)

    for inputs, targets in train_loader:

        optimizer.zero_grad()

        outputs = model(inputs)
        loss = criterion(outputs, targets)

        loss.backward()
        optimizer.step()

    # Update learning rate after each epoch
    scheduler.step()

    if (epoch + 1) % 10 == 0:
        print(
            f"Epoch {epoch + 1}, "
            f"Learning Rate: {current_lr:.6f}"
        )

# Plot learning rate over time
plt.figure(figsize=(8, 5))

plt.plot(
    range(1, epochs + 1),
    learning_rates,
    label="StepLR Learning Rate"
)

plt.xlabel("Epoch")
plt.ylabel("Learning Rate")
plt.title("Learning Rate Schedule Using StepLR")
plt.legend()
plt.grid(True)

plt.savefig("week3_day1_bonus_lr.png")
plt.show()

print("\nBonus Challenge Completed!")
print("Learning rate graph saved successfully.")