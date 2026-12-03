import os
import sys
import time
import inspect
import numpy as np
import torch

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    pipeline,
    Trainer,
    TrainingArguments,
    DataCollatorWithPadding
)

from datasets import Dataset
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

print("\n========== 1. DISTILBERT TOKENIZER ==========")

model_name = "distilbert-base-uncased"

tokenizer = AutoTokenizer.from_pretrained(model_name)

sentences = [
    "I am learning natural language processing.",
    "Hugging Face provides powerful NLP models."
]

for sentence in sentences:
    encoded = tokenizer(
        sentence,
        padding=True,
        truncation=True,
        return_tensors="pt"
    )

    print("\nOriginal Sentence:", sentence)
    print("Tokens:", tokenizer.tokenize(sentence))
    print("Input IDs:", encoded["input_ids"].tolist())
    print("Attention Mask:", encoded["attention_mask"].tolist())

print("\n========== 2. SENTIMENT ANALYSIS ==========")

sentiment_analyzer = pipeline("sentiment-analysis")

sentiment_sentences = [
    "I really enjoyed this product.",
    "The service was terrible and disappointing.",
    "The experience was absolutely wonderful."
]

for sentence in sentiment_sentences:
    result = sentiment_analyzer(sentence)
    print("\nSentence:", sentence)
    print("Sentiment Result:", result)

print("\n========== 3. NAMED ENTITY RECOGNITION ==========")

ner_analyzer = pipeline(
    "ner",
    model="dslim/bert-base-NER",
    aggregation_strategy="simple"
)

ner_sentences = [
    "Sundar Pichai works at Google in California.",
    "Elon Musk founded SpaceX in the United States.",
    "Apple was founded by Steve Jobs in California."
]

for sentence in ner_sentences:
    result = ner_analyzer(sentence)
    print("\nSentence:", sentence)
    print("Named Entities:", result)

print("\n========== 4. DATASET PREPARATION ==========")

positive_phrases = [
    "This product is excellent",
    "I really love this product",
    "The quality is amazing",
    "The service is wonderful",
    "I am very happy with this purchase",
    "This is a fantastic experience",
    "The product works perfectly",
    "I highly recommend this item",
    "The delivery was fast and good",
    "I am completely satisfied"
]

negative_phrases = [
    "This product is terrible",
    "I really dislike this product",
    "The quality is very poor",
    "The service is disappointing",
    "I am unhappy with this purchase",
    "This is a horrible experience",
    "The product does not work",
    "I cannot recommend this item",
    "The delivery was late and bad",
    "I am completely dissatisfied"
]

prefixes = [
    "Honestly, ",
    "In my opinion, ",
    "After trying it, ",
    "From my experience, ",
    "I feel that "
]

suffixes = [
    " overall.",
    " definitely.",
    " for me.",
    " these days.",
    " without doubt."
]

texts = []
labels = []

for phrase in positive_phrases:
    for prefix in prefixes:
        for suffix in suffixes:
            texts.append(prefix + phrase + suffix)
            labels.append(1)

for phrase in negative_phrases:
    for prefix in prefixes:
        for suffix in suffixes:
            texts.append(prefix + phrase + suffix)
            labels.append(0)

print("Total texts:", len(texts))
print("Positive texts:", labels.count(1))
print("Negative texts:", labels.count(0))

X_train, X_test, y_train, y_test = train_test_split(
    texts,
    labels,
    test_size=0.20,
    random_state=42,
    stratify=labels
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))

print("\n========== 5. TF-IDF BASELINE MODEL ==========")
tfidf_vectorizer = TfidfVectorizer(max_features=3000)

X_train_tfidf = tfidf_vectorizer.fit_transform(X_train)
X_test_tfidf = tfidf_vectorizer.transform(X_test)

tfidf_model = LogisticRegression(max_iter=1000)

tfidf_start = time.time()
tfidf_model.fit(X_train_tfidf, y_train)
tfidf_training_time = time.time() - tfidf_start

tfidf_inference_start = time.time()
tfidf_predictions = tfidf_model.predict(X_test_tfidf)
tfidf_inference_time = time.time() - tfidf_inference_start

tfidf_accuracy = accuracy_score(y_test, tfidf_predictions)
tfidf_f1 = f1_score(y_test, tfidf_predictions, average="macro")

print("TF-IDF Accuracy:", round(tfidf_accuracy, 4))
print("TF-IDF Macro F1:", round(tfidf_f1, 4))

print("\n========== 6. DISTILBERT FINE-TUNING ==========")
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", device)

train_dataset = Dataset.from_dict({
    "text": X_train,
    "label": y_train
})

test_dataset = Dataset.from_dict({
    "text": X_test,
    "label": y_test
})


def tokenize_data(examples):
    return tokenizer(
        examples["text"],
        truncation=True,
        max_length=128
    )

train_dataset = train_dataset.map(
    tokenize_data,
    batched=True,
    remove_columns=["text"]
)

test_dataset = test_dataset.map(
    tokenize_data,
    batched=True,
    remove_columns=["text"]
)

model = AutoModelForSequenceClassification.from_pretrained(
    model_name,
    num_labels=2,
    id2label={0: "NEGATIVE", 1: "POSITIVE"},
    label2id={"NEGATIVE": 0, "POSITIVE": 1}
)


def calculate_metrics(eval_prediction):
    logits, labels = eval_prediction
    predictions = np.argmax(logits, axis=-1)

    return {
        "accuracy": accuracy_score(labels, predictions),
        "f1": f1_score(labels, predictions, average="macro")
    }

training_parameters = inspect.signature(
    TrainingArguments.__init__
).parameters

if "eval_strategy" in training_parameters:
    evaluation_argument = {"eval_strategy": "epoch"}
else:
    evaluation_argument = {"evaluation_strategy": "epoch"}

training_arguments = TrainingArguments(
    output_dir="./task4_training_output",
    num_train_epochs=2,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    learning_rate=2e-5,
    weight_decay=0.01,
    save_strategy="epoch",
    logging_steps=20,
    report_to="none",
    **evaluation_argument
)

trainer_parameters = inspect.signature(Trainer.__init__).parameters

trainer_options = {
    "model": model,
    "args": training_arguments,
    "train_dataset": train_dataset,
    "eval_dataset": test_dataset,
    "data_collator": DataCollatorWithPadding(tokenizer=tokenizer),
    "compute_metrics": calculate_metrics
}

if "processing_class" in trainer_parameters:
    trainer_options["processing_class"] = tokenizer
else:
    trainer_options["tokenizer"] = tokenizer

trainer = Trainer(**trainer_options)

distilbert_training_start = time.time()
trainer.train()
distilbert_training_time = time.time() - distilbert_training_start

evaluation_results = trainer.evaluate()

distilbert_accuracy = evaluation_results["eval_accuracy"]
distilbert_f1 = evaluation_results["eval_f1"]

print("\nDistilBERT Accuracy:", round(distilbert_accuracy, 4))
print("DistilBERT Macro F1:", round(distilbert_f1, 4))

print("\n========== 7. DISTILBERT INFERENCE ==========")
distilbert_model = trainer.model
distilbert_model.eval()
distilbert_model.to(device)

all_predictions = []

distilbert_inference_start = time.time()

for start in range(0, len(X_test), 8):
    batch_texts = X_test[start:start + 8]

    batch_inputs = tokenizer(
        batch_texts,
        padding=True,
        truncation=True,
        max_length=128,
        return_tensors="pt"
    )

    batch_inputs = {
        key: value.to(device)
        for key, value in batch_inputs.items()
    }

    with torch.no_grad():
        outputs = distilbert_model(**batch_inputs)

    predictions = torch.argmax(outputs.logits, dim=1)
    all_predictions.extend(predictions.cpu().numpy().tolist())

distilbert_inference_time = time.time() - distilbert_inference_start

print("DistilBERT test predictions:", len(all_predictions))

print("\n========== 8. SAVING MODEL ==========")
model_directory = "task4_distilbert_model"

distilbert_model.save_pretrained(model_directory)
tokenizer.save_pretrained(model_directory)

print("Model saved successfully in:", model_directory)

print("\n========== 9. MODEL COMPARISON ==========")
print(
    "\n{:<15} {:<12} {:<12} {:<18} {:<18}".format(
        "Model",
        "Accuracy",
        "Macro F1",
        "Training Time",
        "Inference Time"
    )
)

print("-" * 78)

print(
    "{:<15} {:<12.4f} {:<12.4f} {:<18.6f} {:<18.6f}".format(
        "TF-IDF",
        tfidf_accuracy,
        tfidf_f1,
        tfidf_training_time,
        tfidf_inference_time
    )
)

print(
    "{:<15} {:<12.4f} {:<12.4f} {:<18.6f} {:<18.6f}".format(
        "DistilBERT",
        distilbert_accuracy,
        distilbert_f1,
        distilbert_training_time,
        distilbert_inference_time
    )
)

print("\n========== 10. BERT VS GPT ==========")
print("1. BERT is an encoder-based Transformer model.")
print("2. BERT understands context from both left and right sides.")
print("3. GPT is a decoder-based Transformer model.")
print("4. GPT is mainly designed to generate text one token at a time.")
print("5. BERT/DistilBERT is suitable for sentiment classification tasks.")

print("\n========== 11. FASTAPI SETUP ==========")
app = FastAPI(title="DistilBERT Sentiment Prediction API")

api_model = None
api_tokenizer = None
api_device = "cuda" if torch.cuda.is_available() else "cpu"

class PredictionRequest(BaseModel):
    text: str = Field(..., min_length=1)

def load_api_model():
    global api_model, api_tokenizer

    api_tokenizer = AutoTokenizer.from_pretrained(model_directory)

    api_model = AutoModelForSequenceClassification.from_pretrained(
        model_directory
    )

    api_model.to(api_device)
    api_model.eval()

    print("API model loaded successfully.")


@app.post("/predict")
def predict_sentiment(request: PredictionRequest):

    if not request.text.strip():
        raise HTTPException(
            status_code=422,
            detail="Text cannot be empty."
        )

    inputs = api_tokenizer(
        request.text,
        return_tensors="pt",
        truncation=True,
        max_length=128
    )

    inputs = {
        key: value.to(api_device)
        for key, value in inputs.items()
    }

    with torch.no_grad():
        outputs = api_model(**inputs)

    probabilities = torch.softmax(outputs.logits, dim=1)[0]

    predicted_id = int(torch.argmax(probabilities).item())

    label = api_model.config.id2label[predicted_id]
    confidence = float(probabilities[predicted_id].item())

    return {
        "text": request.text,
        "label": label,
        "confidence": round(confidence, 4)
    }

if __name__ == "__main__":

    if "--serve" in sys.argv:
        import uvicorn

        load_api_model()

        uvicorn.run(
            app,
            host="127.0.0.1",
            port=8000
        )
    else:
        print("\n========== TASK 4 COMPLETED ==========")
        print("To start the API after training, run:")
        print("python week3_task4.py --serve")