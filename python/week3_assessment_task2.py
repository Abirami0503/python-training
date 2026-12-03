import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Device:", device)

data = load_breast_cancer()

X = data.data
y = data.target

X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)

feature_names = data.feature_names

train_df = pd.DataFrame(X_train, columns=feature_names)
train_df["target"] = y_train
train_df["split"] = "train"

val_df = pd.DataFrame(X_val, columns=feature_names)
val_df["target"] = y_val
val_df["split"] = "validation"

dataset_df = pd.concat(
    [train_df, val_df],
    ignore_index=True
)

csv_path = "breast_cancer_scaled.csv"

dataset_df.to_csv(csv_path, index=False)

print("\nCSV dataset created:", csv_path)

class CsvDataset(Dataset):

    def __init__(self, csv_file, split):

        df = pd.read_csv(csv_file)

        df = df[df["split"] == split]

        self.features = torch.tensor(
            df.drop(columns=["target", "split"]).values,
            dtype=torch.float32
        )

        self.labels = torch.tensor(
            df["target"].values,
            dtype=torch.float32
        ).view(-1, 1)

    def __len__(self):
        return len(self.features)

    def __getitem__(self, index):

        return self.features[index], self.labels[index]


train_dataset = CsvDataset(csv_path, "train")

val_dataset = CsvDataset(csv_path, "validation")

train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=32,
    shuffle=False
)

print("\nTraining samples:", len(train_dataset))
print("Validation samples:", len(val_dataset))

class MLP(nn.Module):

    def __init__(self, input_size):

        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(input_size, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(32, 1)
        )

    def forward(self, x):

        return self.network(x)

input_size = X_train.shape[1]

model = MLP(input_size).to(device)

total_params = sum(
    parameter.numel()
    for parameter in model.parameters()
)

print("\n========== MODEL INFORMATION ==========")
print("Parameters:", total_params)

criterion = nn.BCEWithLogitsLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)

def evaluate(model, loader):

    model.eval()

    all_predictions = []
    all_labels = []

    with torch.no_grad():

        for features, labels in loader:

            features = features.to(device)

            outputs = model(features)

            probabilities = torch.sigmoid(outputs)

            predictions = (probabilities >= 0.5).float()

            all_predictions.extend(
                predictions.cpu().numpy().flatten()
            )

            all_labels.extend(
                labels.numpy().flatten()
            )

    accuracy = accuracy_score(
        all_labels,
        all_predictions
    )

    return accuracy

epochs = 40
patience = 8

best_accuracy = 0.0
best_epoch = 0
epochs_without_improvement = 0

training_losses = []

model_path = "best_breast_cancer_model.pth"

print("\n========== MODEL TRAINING ==========")

for epoch in range(epochs):

    model.train()

    running_loss = 0.0

    for features, labels in train_loader:

        features = features.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(features)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

    epoch_loss = running_loss / len(train_loader)

    training_losses.append(epoch_loss)

    val_accuracy = evaluate(model, val_loader)

    print(
        f"Epoch [{epoch + 1}/{epochs}] "
        f"Training Loss: {epoch_loss:.4f} "
        f"Validation Accuracy: {val_accuracy:.4f}"
    )

    if val_accuracy > best_accuracy:

        best_accuracy = val_accuracy
        best_epoch = epoch + 1

        epochs_without_improvement = 0

        torch.save(model.state_dict(), model_path)

    else:

        epochs_without_improvement += 1

    if epochs_without_improvement >= patience:

        print("\nEarly stopping triggered.")

        break

print("\n========== TRAINING RESULTS ==========")
print("Best Validation Accuracy:", round(best_accuracy, 4))
print("Best Epoch:", best_epoch)
print("Training epochs completed:", len(training_losses))

model.load_state_dict(
    torch.load(
        model_path,
        map_location=device,
        weights_only=True
    )
)

model.eval()

new_model = MLP(input_size).to(device)

new_model.load_state_dict(
    torch.load(
        model_path,
        map_location=device,
        weights_only=True
    )
)

new_model.eval()

original_accuracy = evaluate(model, val_loader)

reloaded_accuracy = evaluate(new_model, val_loader)

print("\n========== MODEL RELOADING ==========")
print("Original Model Accuracy:", original_accuracy)
print("Reloaded Model Accuracy:", reloaded_accuracy)
print(
    "Accuracy Identical:",
    original_accuracy == reloaded_accuracy
)

logistic_model = LogisticRegression(
    max_iter=1000,
    random_state=42
)

logistic_model.fit(X_train, y_train)

logistic_predictions = logistic_model.predict(X_val)

logistic_accuracy = accuracy_score(
    y_val,
    logistic_predictions
)

print("\n========== MODEL COMPARISON ==========")
print("PyTorch MLP Accuracy:", round(reloaded_accuracy, 4))
print("Logistic Regression Accuracy:", round(logistic_accuracy, 4))
print("\nTraining loss values:", training_losses)
print("\nTask 2 execution completed.")