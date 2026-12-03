from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding
)
from collections import Counter
from sklearn.metrics import accuracy_score, f1_score
import numpy as np

print("========== LOADING DATASET ==========")

dataset = load_dataset("dair-ai/emotion")

small_dataset = dataset["train"].shuffle(seed=42).select(range(2000))

print("Dataset loaded successfully!")

print("\n========== DATASET SPLITTING ==========")

split_dataset = small_dataset.train_test_split(
    test_size=0.2,
    seed=42,
    stratify_by_column="label"
)

train_dataset = split_dataset["train"]
validation_dataset = split_dataset["test"]

print("Training Samples:", len(train_dataset))
print("Validation Samples:", len(validation_dataset))

print("\n========== TOKENIZATION ==========")

tokenizer = AutoTokenizer.from_pretrained(
    "distilbert-base-uncased"
)

def tokenize(batch):
    return tokenizer(
        batch["text"],
        truncation=True,
        max_length=128
    )

train_dataset = train_dataset.map(
    tokenize,
    batched=True,
    remove_columns=["text"]
)

validation_dataset = validation_dataset.map(
    tokenize,
    batched=True,
    remove_columns=["text"]
)

train_dataset = train_dataset.rename_column("label", "labels")
validation_dataset = validation_dataset.rename_column("label", "labels")

print("Tokenization completed!")

label_names = dataset["train"].features["label"].names
num_labels = len(label_names)

print("\n========== LABEL INFORMATION ==========")
print("Number of Labels:", num_labels)
print("Label Names:", label_names)

print("\n========== DATASET SIZE ==========")

print("Total Samples:", len(small_dataset))
print("Training Samples:", len(train_dataset))
print("Validation Samples:", len(validation_dataset))

print("\n========== LABEL DISTRIBUTION ==========")

label_counts = Counter(small_dataset["label"])

for label_id, label_name in enumerate(label_names):
    print(label_name, ":", label_counts[label_id])

print("\n========== LOADING MODEL ==========")

model = AutoModelForSequenceClassification.from_pretrained(
    "distilbert-base-uncased",
    num_labels=num_labels,
    id2label={i: name for i, name in enumerate(label_names)},
    label2id={name: i for i, name in enumerate(label_names)}
)

print("DistilBERT model loaded successfully!")

def compute_metrics(eval_pred):

    logits, labels = eval_pred

    predictions = np.argmax(logits, axis=-1)

    accuracy = accuracy_score(labels, predictions)

    f1 = f1_score(
        labels,
        predictions,
        average="weighted"
    )

    return {
        "accuracy": accuracy,
        "f1": f1
    }

training_args = TrainingArguments(
    output_dir="./emotion_model",
    eval_strategy="epoch",
    save_strategy="epoch",
    logging_strategy="epoch",
    learning_rate=2e-5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    num_train_epochs=3,
    weight_decay=0.01,
    load_best_model_at_end=True,
    metric_for_best_model="f1",
    report_to="none"
)

data_collator = DataCollatorWithPadding(
    tokenizer=tokenizer
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=validation_dataset,
    processing_class=tokenizer,
    data_collator=data_collator,
    compute_metrics=compute_metrics
)

print("\n========== TRAINER READY ==========")
print("Trainer prepared successfully!")