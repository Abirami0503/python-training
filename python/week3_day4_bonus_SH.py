from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding
)
from sklearn.metrics import accuracy_score, f1_score
import numpy as np
import time

dataset = load_dataset("dair-ai/emotion")
small_dataset = dataset["train"].shuffle(seed=42).select(range(2000))

split = small_dataset.train_test_split(
    test_size=0.2,
    seed=42,
    stratify_by_column="label"
)

train_data = split["train"]
validation_data = split["test"]

tokenizer = AutoTokenizer.from_pretrained(
    "distilbert-base-uncased"
)

def tokenize(batch):
    return tokenizer(
        batch["text"],
        truncation=True,
        max_length=128
    )

train_dataset = train_data.map(
    tokenize, batched=True, remove_columns=["text"]
)

validation_dataset = validation_data.map(
    tokenize, batched=True, remove_columns=["text"]
)

train_dataset = train_dataset.rename_column("label", "labels")
validation_dataset = validation_dataset.rename_column("label", "labels")

label_names = dataset["train"].features["label"].names
num_labels = len(label_names)

model = AutoModelForSequenceClassification.from_pretrained(
    "distilbert-base-uncased",
    num_labels=num_labels
)

for parameter in model.distilbert.parameters():
    parameter.requires_grad = False

print("DistilBERT layers frozen.")
print("Only classifier head will be trained.")

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)

    return {
        "accuracy": accuracy_score(labels, predictions),
        "f1": f1_score(labels, predictions, average="weighted")
    }

training_args = TrainingArguments(
    output_dir="./emotion_bonus_results",
    eval_strategy="epoch",
    logging_strategy="epoch",
    learning_rate=2e-5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    num_train_epochs=3,
    report_to="none"
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=validation_dataset,
    processing_class=tokenizer,
    data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
    compute_metrics=compute_metrics
)

print("\n========== BONUS TRAINING ==========")

start_time = time.perf_counter()

trainer.train()

training_time = time.perf_counter() - start_time

print("\n========== BONUS EVALUATION ==========")

results = trainer.evaluate()

bonus_accuracy = results["eval_accuracy"]
bonus_f1 = results["eval_f1"]

print("Bonus Accuracy:", round(bonus_accuracy, 4))
print("Bonus F1:", round(bonus_f1, 4))
print("Training Time:", round(training_time, 2), "seconds")

print("\n========== MODEL COMPARISON ==========")

print("Full Fine-tuning Accuracy: 0.7800")
print("Frozen Model Accuracy:", round(bonus_accuracy, 4))

print("Full Fine-tuning Time: 730.4 seconds")
print("Frozen Model Time:", round(training_time, 2), "seconds")

print("\n========== BONUS COMPLETED ==========")