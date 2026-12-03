from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
    pipeline
)
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import numpy as np

dataset = load_dataset("dair-ai/emotion")
small_dataset = dataset["train"].shuffle(seed=42).select(range(2000))

split = small_dataset.train_test_split(
    test_size=0.2,
    seed=42,
    stratify_by_column="label"
)

train_data = split["train"]
validation_data = split["test"]

train_texts = train_data["text"]
train_labels = train_data["label"]
validation_texts = validation_data["text"]
validation_labels = validation_data["label"]

tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")

def tokenize(batch):
    return tokenizer(batch["text"], truncation=True, max_length=128)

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
    num_labels=num_labels,
    id2label={i: name for i, name in enumerate(label_names)},
    label2id={name: i for i, name in enumerate(label_names)}
)

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)

    return {
        "accuracy": accuracy_score(labels, predictions),
        "f1": f1_score(labels, predictions, average="weighted")
    }

training_args = TrainingArguments(
    output_dir="./emotion_task2_results",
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

print("========== MODEL TRAINING ==========")
trainer.train()

print("\n========== EPOCH METRICS ==========")
for log in trainer.state.log_history:
    if "eval_accuracy" in log:
        print(
            "Epoch:", log["epoch"],
            "| Accuracy:", round(log["eval_accuracy"], 4),
            "| F1:", round(log["eval_f1"], 4)
        )

print("\n========== VALIDATION EVALUATION ==========")
results = trainer.evaluate()
print("Evaluation metrics:", results)

predictions = trainer.predict(validation_dataset)
predicted_labels = np.argmax(predictions.predictions, axis=1)

cm = confusion_matrix(
    predictions.label_ids,
    predicted_labels,
    labels=list(range(num_labels))
)

print("\n========== CONFUSION MATRIX ==========")
print("Label order:", label_names)
print(cm)

model_path = "./emotion_finetuned_model"

trainer.save_model(model_path)
tokenizer.save_pretrained(model_path)

print("\nModel and tokenizer saved successfully!")

classifier = pipeline(
    "text-classification",
    model=model_path,
    tokenizer=model_path
)

print("Saved model reloaded successfully!")

print("\n========== FIVE NEW SENTENCES ==========")

test_sentences = [
    "I am very happy today.",
    "I feel sad and lonely.",
    "I am extremely angry about this situation.",
    "I am afraid of what might happen.",
    "I love spending time with my family."
]

for sentence in test_sentences:
    result = classifier(sentence)[0]

    print("\nSentence:", sentence)
    print("Predicted label:", result["label"])
    print("Confidence:", round(result["score"], 4))

print("\n========== TF-IDF BASELINE ==========")

vectorizer = TfidfVectorizer()

X_train = vectorizer.fit_transform(train_texts)
X_validation = vectorizer.transform(validation_texts)

baseline_model = LogisticRegression(max_iter=1000)
baseline_model.fit(X_train, train_labels)

baseline_predictions = baseline_model.predict(X_validation)

baseline_accuracy = accuracy_score(
    validation_labels, baseline_predictions
)
baseline_f1 = f1_score(
    validation_labels, baseline_predictions, average="weighted"
)

print("\n========== MODEL COMPARISON ==========")

print("DistilBERT Accuracy:", round(results["eval_accuracy"], 4))
print("DistilBERT F1:", round(results["eval_f1"], 4))

print("TF-IDF Accuracy:", round(baseline_accuracy, 4))
print("TF-IDF F1:", round(baseline_f1, 4))

print("\n========== TASK 2 COMPLETED ==========")