import os
import re
import gzip
import urllib.request
import time
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

products = [
    "phone", "laptop", "camera", "headphones", "watch",
    "tablet", "speaker", "keyboard", "charger", "screen"
]

positive_words = [
    "excellent", "amazing", "great", "wonderful", "fantastic"
]

negative_words = [
    "terrible", "poor", "bad", "disappointing", "awful"
]

positive_templates = [
    "the {} is {}",
    "i am happy with the {} because it is {}",
    "this {} works {}",
    "i really like this {} it is {}",
    "the quality of this {} is {}"
]

negative_templates = [
    "the {} is {}",
    "i am unhappy with the {} because it is {}",
    "this {} works {}",
    "i really dislike this {} it is {}",
    "the quality of this {} is {}"
]

texts = []
labels = []

for product in products:
    for word in positive_words:
        for template in positive_templates:
            texts.append(template.format(product, word))
            labels.append(1)

for product in products:
    for word in negative_words:
        for template in negative_templates:
            texts.append(template.format(product, word))
            labels.append(0)

print("========== DATASET INFORMATION ==========")
print("Total texts:", len(texts))
print("Positive texts:", labels.count(1))
print("Negative texts:", labels.count(0))

def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", "", text)
    tokens = text.split()
    return " ".join(tokens)


cleaned_texts = [clean_text(text) for text in texts]

print("\n========== TEXT PREPROCESSING ==========")
print("Original text:", texts[0])
print("Cleaned text:", cleaned_texts[0])
print("Tokens:", cleaned_texts[0].split())

X_train, X_test, y_train, y_test = train_test_split(
    cleaned_texts,
    labels,
    test_size=0.2,
    random_state=42,
    stratify=labels
)

print("\n========== DATA SPLIT ==========")
print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

tfidf_model = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("classifier", LogisticRegression(max_iter=1000))
])

start_time = time.time()
tfidf_model.fit(X_train, y_train)
tfidf_training_time = time.time() - start_time

start_time = time.time()
tfidf_predictions = tfidf_model.predict(X_test)
tfidf_inference_time = time.time() - start_time

tfidf_accuracy = accuracy_score(y_test, tfidf_predictions)

tfidf_f1 = f1_score(
    y_test,
    tfidf_predictions,
    average="macro"
)

print("\n========== TF-IDF MODEL RESULTS ==========")
print("Accuracy:", round(tfidf_accuracy, 4))
print("Macro F1 Score:", round(tfidf_f1, 4))
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, tfidf_predictions, labels=[0, 1]))

vectorizer = tfidf_model.named_steps["tfidf"]
classifier = tfidf_model.named_steps["classifier"]

feature_names = vectorizer.get_feature_names_out()
coefficients = classifier.coef_[0]

top_positive_indices = np.argsort(coefficients)[-10:][::-1]
top_negative_indices = np.argsort(coefficients)[:10]

print("\n========== TOP 10 POSITIVE WORDS ==========")

for index in top_positive_indices:
    print(feature_names[index], round(coefficients[index], 4))

print("\n========== TOP 10 NEGATIVE WORDS ==========")

for index in top_negative_indices:
    print(feature_names[index], round(coefficients[index], 4))

glove_file = "glove-wiki-gigaword-50.gz"

glove_url = (
    "https://github.com/RaRe-Technologies/gensim-data/"
    "releases/download/glove-wiki-gigaword-50/"
    "glove-wiki-gigaword-50.gz"
)

if not os.path.exists(glove_file):

    print("\n========== DOWNLOADING GLOVE VECTORS ==========")
    print("Download may take some time because the file is large.")

    request = urllib.request.Request(
        glove_url,
        headers={"User-Agent": "Mozilla/5.0"}
    )

    with urllib.request.urlopen(request, timeout=60) as response:
        with open(glove_file, "wb") as output_file:
            while True:
                chunk = response.read(1024 * 1024)

                if not chunk:
                    break

                output_file.write(chunk)

    print("GloVe download completed.")

else:
    print("\nGloVe file already exists. Using downloaded file.")

print("\n========== LOADING GLOVE VECTORS ==========")

word_to_index = {}
words = []

with gzip.open(glove_file, "rt", encoding="utf-8") as file:

    first_line = file.readline().strip().split()

    total_words = int(first_line[0])
    embedding_dimension = int(first_line[1])

    glove_vectors = np.zeros(
        (total_words, embedding_dimension),
        dtype=np.float32
    )

    for index, line in enumerate(file):

        parts = line.rstrip().split(" ")

        word = parts[0]
        vector = np.asarray(parts[1:], dtype=np.float32)

        if len(vector) != embedding_dimension:
            continue

        words.append(word)
        word_to_index[word] = len(words) - 1
        glove_vectors[len(words) - 1] = vector

print("Total loaded words:", len(words))
print("Embedding dimensions:", embedding_dimension)

def find_nearest_words(word, top_n=5):

    if word not in word_to_index:
        print("Word not found:", word)
        return

    word_vector = glove_vectors[word_to_index[word]]

    vector_norms = np.linalg.norm(glove_vectors, axis=1)
    word_norm = np.linalg.norm(word_vector)

    similarities = np.dot(glove_vectors, word_vector) / (
        vector_norms * word_norm + 1e-10
    )

    similarities[word_to_index[word]] = -1

    nearest_indices = np.argsort(similarities)[-top_n:][::-1]

    print("\nNearest words to:", word)

    for index in nearest_indices:
        print(words[index], round(float(similarities[index]), 4))


print("\n========== WORD SIMILARITY ==========")

find_nearest_words("good", 5)
find_nearest_words("bad", 5)
print("\n========== WORD ANALOGY ==========")

required_words = ["king", "man", "woman"]

if all(word in word_to_index for word in required_words):

    king_vector = glove_vectors[word_to_index["king"]]
    man_vector = glove_vectors[word_to_index["man"]]
    woman_vector = glove_vectors[word_to_index["woman"]]

    analogy_vector = king_vector - man_vector + woman_vector

    vector_norms = np.linalg.norm(glove_vectors, axis=1)
    analogy_norm = np.linalg.norm(analogy_vector)

    similarities = np.dot(glove_vectors, analogy_vector) / (
        vector_norms * analogy_norm + 1e-10
    )

    for word in required_words:
        similarities[word_to_index[word]] = -1

    analogy_indices = np.argsort(similarities)[-5:][::-1]

    print("king - man + woman:")

    for index in analogy_indices:
        print(words[index], round(float(similarities[index]), 4))

else:
    print("One or more analogy words were not found.")

def sentence_vector(sentence):

    tokens = sentence.split()

    word_vectors = [
        glove_vectors[word_to_index[word]]
        for word in tokens
        if word in word_to_index
    ]

    if len(word_vectors) == 0:
        return np.zeros(embedding_dimension, dtype=np.float32)

    return np.mean(word_vectors, axis=0)

X_train_embeddings = np.array([
    sentence_vector(sentence) for sentence in X_train
])

X_test_embeddings = np.array([
    sentence_vector(sentence) for sentence in X_test
])

print("\n========== SENTENCE EMBEDDINGS ==========")
print("Training embedding shape:", X_train_embeddings.shape)
print("Testing embedding shape:", X_test_embeddings.shape)

embedding_model = LogisticRegression(max_iter=1000)

start_time = time.time()
embedding_model.fit(X_train_embeddings, y_train)
embedding_training_time = time.time() - start_time

start_time = time.time()
embedding_predictions = embedding_model.predict(X_test_embeddings)
embedding_inference_time = time.time() - start_time

embedding_accuracy = accuracy_score(
    y_test,
    embedding_predictions
)

embedding_f1 = f1_score(
    y_test,
    embedding_predictions,
    average="macro"
)

print("\n========== GLOVE EMBEDDING MODEL RESULTS ==========")
print("Accuracy:", round(embedding_accuracy, 4))
print("Macro F1 Score:", round(embedding_f1, 4))

print("\n========== MODEL COMPARISON ==========")
print(
    "{:<25} {:<12} {:<12} {:<18} {:<18}".format(
        "Model",
        "Accuracy",
        "Macro F1",
        "Training Time (s)",
        "Inference Time (s)"
    )
)

print("-" * 90)

print(
    "{:<25} {:<12.4f} {:<12.4f} {:<18.6f} {:<18.6f}".format(
        "TF-IDF",
        tfidf_accuracy,
        tfidf_f1,
        tfidf_training_time,
        tfidf_inference_time
    )
)

print(
    "{:<25} {:<12.4f} {:<12.4f} {:<18.6f} {:<18.6f}".format(
        "GloVe Embeddings",
        embedding_accuracy,
        embedding_f1,
        embedding_training_time,
        embedding_inference_time
    )
)

print("\n========== TASK 3 COMPLETED ==========")