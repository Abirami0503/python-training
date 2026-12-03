from transformers import AutoTokenizer, pipeline

tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")

sentences = [
    "I am learning deep learning.",
    "Hugging Face provides NLP models.",
    "Artificial intelligence is interesting."
]

encoded = tokenizer(sentences, padding=True, truncation=True)

print("========== TOKENIZATION ==========")

for i, sentence in enumerate(sentences):
    print("\nSentence:", sentence)
    print("Tokens:", tokenizer.tokenize(sentence))
    print("Input IDs:", encoded["input_ids"][i])
    print("Attention Mask:", encoded["attention_mask"][i])

print("\n========== SUB-WORD TOKENIZATION ==========")

rare_word = "unbelievably"

print("Rare Word:", rare_word)
print("Sub-word Tokens:", tokenizer.tokenize(rare_word))

print("\n========== SENTIMENT ANALYSIS ==========")

sentiment_analyzer = pipeline("sentiment-analysis")

sentiment_sentences = [
    "I love learning artificial intelligence.",
    "This project is very interesting.",
    "I am happy with my new job.",
    "The service was terrible.",
    "I am disappointed with the results."
]

sentiment_results = sentiment_analyzer(sentiment_sentences)

for sentence, result in zip(sentiment_sentences, sentiment_results):
    print("\nSentence:", sentence)
    print("Label:", result["label"])
    print("Score:", result["score"])

print("\n========== NAMED ENTITY RECOGNITION ==========")

ner_analyzer = pipeline("ner", aggregation_strategy="simple")

text = "Ravi from Yoho Technologies paid Rs. 45000 in Chennai on 12 March"

ner_results = ner_analyzer(text)

for entity in ner_results:
    print(
        "Entity:", entity["word"],
        "| Label:", entity["entity_group"],
        "| Score:", entity["score"]
    )

print("\n========== ZERO-SHOT CLASSIFICATION ==========")

classifier = pipeline("zero-shot-classification")

ticket = "I was charged twice for my monthly subscription."

candidate_labels = ["Billing", "Technical", "Account"]

result = classifier(
    ticket,
    candidate_labels=candidate_labels
)

print("Ticket:", ticket)
print("Predicted Category:", result["labels"][0])
print("Scores:")

for label, score in zip(result["labels"], result["scores"]):
    print(label, ":", score)